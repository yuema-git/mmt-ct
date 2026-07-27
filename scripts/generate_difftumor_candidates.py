from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from mmc_ct.image_side import GenerationConfig, build_image_benchmark_rows, generate_best_image, write_image_benchmark_package
from mmc_ct.image_side.adapters import DiffTumorModel
from mmc_ct.image_side.nifti_io import load_request, save_result, validated_affine_spacing
from mmc_ct.text_side import TextCaseInput, analyze_text_case
from mmc_ct.text_side.anatomical_regions import resolve_liver_segments
from mmc_ct.text_side.nifti_io import build_complete_lesion_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 4-8 mask-conditioned DiffTumor candidates, rank them by automatic QC, and save the best result.")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--organ", required=True, choices=("liver", "kidney", "pancreas"))
    parser.add_argument("--ct", required=True)
    parser.add_argument("--organ-mask", required=True)
    parser.add_argument("--organ-label", type=int)
    parser.add_argument("--seed-voxel", type=int, nargs=3, required=True)
    parser.add_argument("--target-diameter-mm", type=float, required=True)
    parser.add_argument("--phase", default="unknown")
    parser.add_argument("--stage", choices=("early", "noearly"))
    parser.add_argument("--candidate-count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--weights-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--output-root",
        default=os.environ.get("MMC_OUTPUT_ROOT"),
        help="Trusted generation root. --output-dir must be a strict child. May also be set with MMC_OUTPUT_ROOT.",
    )
    parser.add_argument("--benchmark-output", help="Optional final ImageConflictSet JSONL. Requires --source-annotation.")
    parser.add_argument("--source-annotation", help="Authoritative full-case pre-edit label map A.")
    parser.add_argument("--source-lesion-label", action="append", default=[], metavar="LABEL=FINDING", help="Map every source lesion label to its finding.")
    parser.add_argument("--liver-segment-mask", action="append", default=[], metavar="SEGMENT=PATH", help="Optional aligned Couinaud mask; may be repeated, for example 7=/path/S7.nii.gz.")
    parser.add_argument("--liver-segments-dir", help="Reuse a complete aligned S1-S8 directory for the benchmark source report.")
    parser.add_argument("--liver-segments-output-dir", help="Generated S1-S8 directory; defaults below --output-dir.")
    parser.add_argument("--pancreas-subregions-dir", help="Aligned MedFormerPanTS pancreas_head/body/tail mask directory.")
    parser.add_argument(
        "--totalsegmentator-executable",
        default=os.environ.get("MMC_TOTALSEGMENTATOR_EXECUTABLE", "/data/my/conda-envs/totalseg/bin/TotalSegmentator"),
    )
    parser.add_argument(
        "--totalsegmentator-device",
        default=os.environ.get("MMC_TOTALSEGMENTATOR_DEVICE", "gpu"),
    )
    parser.add_argument(
        "--totalsegmentator-home",
        default=os.environ.get("MMC_TOTALSEG_HOME_DIR", "/data/my/models/abdomen_ct/TotalSegmentator_home"),
    )
    parser.add_argument("--generated-finding", default="nodule", choices=("nodule", "cystic lesion", "cystic focus"))
    parser.add_argument("--laterality")
    args = parser.parse_args()
    if not args.output_root:
        parser.error("--output-root or MMC_OUTPUT_ROOT is required")
    if args.benchmark_output and not args.source_annotation:
        parser.error("--benchmark-output requires --source-annotation for image A")
    if args.liver_segment_mask and args.liver_segments_dir:
        parser.error("Use either --liver-segment-mask or --liver-segments-dir, not both.")
    request, reference = load_request(
        case_id=args.case_id, organ=args.organ, ct_path=args.ct, organ_mask_path=args.organ_mask,
        seed_voxel=tuple(args.seed_voxel), target_diameter_mm=args.target_diameter_mm,
        phase=args.phase, organ_label=args.organ_label, stage=args.stage,
    )
    model = DiffTumorModel(args.repo_root, args.weights_root, args.device, args.ddim_steps)
    model.validate_assets()
    config = GenerationConfig(args.candidate_count, args.seed)
    result = generate_best_image(request, model, config)
    manifest = save_result(
        args.output_dir,
        request,
        reference,
        result,
        config,
        allowed_output_root=args.output_root,
    )
    if result.status != "selected":
        print({"case_id": result.case_id, "status": result.status, "selected": result.selected_candidate_id, "candidates": len(result.candidates), "manifest": str(manifest)})
        raise SystemExit(2)
    benchmark_rows = 0
    if args.benchmark_output:
        source_values = load_aligned_label_map(args.source_annotation, reference, role="source_annotation")
        organ_values = load_aligned_label_map(args.organ_mask, reference, role="organ")
        source_label_findings = parse_source_label_findings(args.source_lesion_label)
        source_lesion_mask, source_organ_mask, source_evidence, authoritative_source_mask = build_complete_lesion_evidence(
            source_values=source_values,
            organ_values=organ_values,
            organ_labels=None if args.organ_label is None else (args.organ_label,),
            source_label_findings=source_label_findings,
        )
        liver_segment_values = list(args.liver_segment_mask)
        if request.organ.lower() == "liver" and not liver_segment_values:
            segment_dir = resolve_liver_segments(
                organ=request.organ,
                ct_path=args.ct,
                precomputed_dir=args.liver_segments_dir,
                generated_dir=args.liver_segments_output_dir or (Path(args.output_dir).resolve() / "anatomical_regions" / "liver_segments"),
                executable=args.totalsegmentator_executable,
                device=args.totalsegmentator_device,
                home_dir=args.totalsegmentator_home,
            )
            assert segment_dir is not None
            liver_segment_values = [f"{index}={segment_dir / f'liver_segment_{index}.nii.gz'}" for index in range(1, 9)]
        liver_segment_masks = load_liver_segment_masks(liver_segment_values, reference)
        if request.organ.lower() == "liver" and set(liver_segment_masks) != set(range(1, 9)):
            missing = sorted(set(range(1, 9)) - set(liver_segment_masks))
            raise ValueError(f"required_liver_segments_missing:{missing}")
        pancreas_subregion_masks = load_pancreas_subregion_masks(args.pancreas_subregions_dir, reference)
        if request.organ.lower() == "pancreas" and set(pancreas_subregion_masks) != {"head", "body", "tail"}:
            missing = sorted({"head", "body", "tail"} - set(pancreas_subregion_masks))
            raise ValueError(f"required_pancreas_subregions_missing:{missing}")
        original_path = Path(args.ct).resolve()
        source_case = TextCaseInput(
            case_id=request.case_id,
            organ=request.organ,
            edited_ct=request.original_ct,
            lesion_mask=source_lesion_mask,
            organ_mask=source_organ_mask,
            spacing_mm=request.spacing_mm,
            phase=request.phase,
            laterality=args.laterality,
            liver_segment_masks=liver_segment_masks,
            pancreas_subregion_masks=pancreas_subregion_masks,
            metadata={"volume_path": str(original_path), "volume_sha256": sha256_file(original_path)},
            lesion_evidence=tuple(source_evidence),
            source_annotation_mask=authoritative_source_mask,
        )
        source_text = analyze_text_case(source_case, rewriter=None)
        if not source_text.validation.passed:
            codes = [issue.code for issue in source_text.validation.issues]
            raise ValueError(f"image_benchmark_source_text_validation_failed:{request.case_id}:{codes}")
        rows = build_image_benchmark_rows(
            result,
            request=request,
            config=config,
            source_case=source_case,
            source_text=source_text,
            original_volume_path=str(original_path),
            edited_volume_path=str(Path(args.output_dir).resolve() / "edited_ct.nii.gz"),
            generated_finding=args.generated_finding,
            rewriter=None,
        )
        benchmark_rows = len(write_image_benchmark_package(rows, args.benchmark_output))
    print({"case_id": result.case_id, "status": result.status, "selected": result.selected_candidate_id, "candidates": len(result.candidates), "manifest": str(manifest), "benchmark_rows": benchmark_rows, "benchmark_output": args.benchmark_output})


def load_aligned_binary_mask(path: str, reference: object, *, role: str) -> np.ndarray:
    nib = __import__("nibabel")
    image = nib.as_closest_canonical(nib.load(path))
    if tuple(image.shape[:3]) != tuple(reference.shape[:3]) or not np.allclose(image.affine, reference.affine, rtol=0.0, atol=1e-4):
        raise ValueError(f"{role}_geometry_mismatch:{path}")
    if not np.allclose(validated_affine_spacing(image), validated_affine_spacing(reference), rtol=1e-4, atol=1e-4):
        raise ValueError(f"{role}_spacing_mismatch:{path}")
    values = np.asarray(image.dataobj)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{role}_mask_values_invalid:{path}")
    return values > 0


def load_pancreas_subregion_masks(directory: str | None, reference: object) -> dict[str, np.ndarray]:
    if directory is None:
        return {}
    root = Path(directory).resolve()
    return {
        name: load_aligned_binary_mask(str(root / f"pancreas_{name}.nii.gz"), reference, role=f"pancreas_{name}")
        for name in ("head", "body", "tail")
    }


def load_aligned_label_map(path: str, reference: object, *, role: str) -> np.ndarray:
    nib = __import__("nibabel")
    image = nib.as_closest_canonical(nib.load(path))
    if tuple(image.shape[:3]) != tuple(reference.shape[:3]) or not np.allclose(image.affine, reference.affine, rtol=0.0, atol=1e-4):
        raise ValueError(f"{role}_geometry_mismatch:{path}")
    if not np.allclose(validated_affine_spacing(image), validated_affine_spacing(reference), rtol=1e-4, atol=1e-4):
        raise ValueError(f"{role}_spacing_mismatch:{path}")
    values = np.asarray(image.dataobj)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.allclose(values, np.round(values)):
        raise ValueError(f"{role}_labels_invalid:{path}")
    return values.astype(np.int32)


def parse_source_label_findings(values: list[str]) -> dict[int, str]:
    mappings: dict[int, str] = {}
    allowed = {"nodule", "cystic lesion", "cystic focus"}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid_source_lesion_label_mapping:{value}")
        label_text, finding = value.split("=", 1)
        label = int(label_text)
        if label <= 0 or label in mappings or finding not in allowed:
            raise ValueError(f"invalid_source_lesion_label_mapping:{value}")
        mappings[label] = finding
    return mappings


def load_liver_segment_masks(values: list[str], reference: object) -> dict[int, np.ndarray]:
    masks: dict[int, np.ndarray] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"invalid_liver_segment_mask_argument:{raw}")
        segment_text, path = raw.split("=", 1)
        try:
            segment = int(segment_text)
        except ValueError as exc:
            raise ValueError(f"invalid_liver_segment_number:{segment_text}") from exc
        if segment not in range(1, 9) or segment in masks:
            raise ValueError(f"invalid_or_duplicate_liver_segment:{segment}")
        masks[segment] = load_aligned_binary_mask(path, reference, role=f"liver_segment_{segment}")
    return masks


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


if __name__ == "__main__":
    main()
