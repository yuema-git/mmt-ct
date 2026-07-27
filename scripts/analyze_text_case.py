from __future__ import annotations

import argparse
import os
from pathlib import Path

from mmc_ct.text_side import generate_text_case
from mmc_ct.text_side.anatomical_regions import resolve_liver_segments
from mmc_ct.text_side.nifti_io import load_text_case_input, write_json
from mmc_ct.text_side.qwen import TransformersQwenRewriter


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract validated English abdominal CT facts and report text from aligned NIfTI files.")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--organ", required=True, choices=["liver", "kidney", "pancreas"])
    parser.add_argument("--edited-ct", required=True)
    parser.add_argument("--organ-mask", required=True)
    parser.add_argument("--organ-labels", type=int, nargs="+", help="Non-zero labels belonging to the organ when organ-mask is a multi-label map.")
    parser.add_argument("--source-annotation", required=True, help="Authoritative full-case source label map; every non-organ lesion label must be mapped.")
    parser.add_argument("--source-lesion-label", action="append", default=[], metavar="LABEL=FINDING", help="Map a source label to its finding; repeat for every source lesion label.")
    parser.add_argument("--generated-lesion-mask", help="Optional aligned mask for the newly generated lesion.")
    parser.add_argument("--generated-finding", default="nodule", choices=["nodule", "cystic lesion", "cystic focus"])
    parser.add_argument("--original-ct")
    parser.add_argument("--liver-segments-dir", help="Reuse a complete aligned S1-S8 directory instead of running TotalSegmentator.")
    parser.add_argument("--liver-segments-output-dir", help="Generated S1-S8 output directory; defaults beside the result JSON.")
    parser.add_argument("--pancreas-subregions-dir", help="Aligned MedFormerPanTS pancreas_head/body/tail mask directory.")
    parser.add_argument(
        "--totalsegmentator-executable",
        default=os.environ.get("MMC_TOTALSEGMENTATOR_EXECUTABLE", "/data/my/conda-envs/totalseg/bin/TotalSegmentator"),
        help="TotalSegmentator CLI used for automatic liver_segments inference.",
    )
    parser.add_argument(
        "--totalsegmentator-device",
        default=os.environ.get("MMC_TOTALSEGMENTATOR_DEVICE", "gpu"),
        help="TotalSegmentator device, normally gpu or cpu.",
    )
    parser.add_argument(
        "--totalsegmentator-home",
        default=os.environ.get("MMC_TOTALSEG_HOME_DIR", "/data/my/models/abdomen_ct/TotalSegmentator_home"),
        help="Weight/cache root passed to TotalSegmentator as TOTALSEG_HOME_DIR.",
    )
    parser.add_argument("--phase", default="unknown")
    parser.add_argument("--laterality", choices=["left", "right"])
    parser.add_argument(
        "--qwen-model",
        default=os.environ.get("MMC_QWEN_TEXT_MODEL", "/data/my/models/qwen/models/Qwen--Qwen3-8B/snapshots/master"),
        help="Local Qwen instruct checkpoint used by default; override with MMC_QWEN_TEXT_MODEL or this option.",
    )
    parser.add_argument("--no-qwen", action="store_true", help="Disable Qwen only for deterministic debugging; production defaults to Qwen.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.organ == "pancreas" and not args.pancreas_subregions_dir:
        parser.error("--pancreas-subregions-dir is required for formal pancreas location extraction")
    source_label_findings = parse_source_label_findings(args.source_lesion_label)
    default_segments_dir = (
        Path(args.output).resolve().parent
        / "anatomical_regions"
        / args.case_id
        / "liver_segments"
    )
    liver_segments_dir = resolve_liver_segments(
        organ=args.organ,
        ct_path=args.edited_ct,
        precomputed_dir=args.liver_segments_dir,
        generated_dir=args.liver_segments_output_dir or default_segments_dir,
        executable=args.totalsegmentator_executable,
        device=args.totalsegmentator_device,
        home_dir=args.totalsegmentator_home,
    )

    case = load_text_case_input(
        case_id=args.case_id,
        organ=args.organ,
        edited_ct_path=args.edited_ct,
        organ_mask_path=args.organ_mask,
        original_ct_path=args.original_ct,
        liver_segments_dir=None if liver_segments_dir is None else str(liver_segments_dir),
        pancreas_subregions_dir=args.pancreas_subregions_dir,
        phase=args.phase,
        laterality=args.laterality,
        organ_labels=tuple(args.organ_labels) if args.organ_labels else None,
        source_annotation_path=args.source_annotation,
        source_label_findings=source_label_findings,
        generated_lesion_mask_path=args.generated_lesion_mask,
        generated_finding=args.generated_finding,
    )
    rewriter = None if args.no_qwen else TransformersQwenRewriter(args.qwen_model)
    result = generate_text_case(case, rewriter=rewriter)
    write_json(args.output, result.to_dict())
    print({"case_id": result.case_id, "lesions": len(result.lesions), "validation_passed": result.validation.passed, "report_source": result.report_source, "output": args.output})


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


if __name__ == "__main__":
    main()
