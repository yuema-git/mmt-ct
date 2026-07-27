from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from nibabel.processing import resample_from_to


REGIONS = ("head", "body", "tail")


def load_aligned(
    path: Path,
    reference: nib.Nifti1Image,
    *,
    aligned_output: Path | None = None,
) -> np.ndarray:
    image = nib.as_closest_canonical(nib.load(path))
    if image.shape[:3] != reference.shape[:3] or not np.allclose(image.affine, reference.affine, atol=1e-4):
        image = resample_from_to(image, reference, order=0)
    values = np.asanyarray(image.dataobj)
    if aligned_output is not None:
        aligned_output.parent.mkdir(parents=True, exist_ok=True)
        header = reference.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(
            nib.Nifti1Image((values > 0).astype(np.uint8), reference.affine, header),
            aligned_output,
        )
    return values


def largest_component_fraction(mask: np.ndarray) -> float:
    labeled, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    if count == 0:
        return 0.0
    sizes = np.bincount(labeled.ravel())[1:]
    return float(sizes.max() / sizes.sum())


def overlap_fractions(lesion: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, float]:
    denominator = max(int(lesion.sum()), 1)
    return {name: float(np.sum(lesion & mask) / denominator) for name, mask in regions.items()}


def save_mask(mask: np.ndarray, reference: nib.Nifti1Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), reference.affine, header), path)


def partition_pancreas(
    pancreas: np.ndarray,
    raw_regions: dict[str, np.ndarray],
    spacing_mm: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    summed = sum(mask.astype(np.uint8) for mask in raw_regions.values())
    cores = {name: mask & (summed == 1) for name, mask in raw_regions.items()}
    if any(not np.any(core) for core in cores.values()):
        raise ValueError("pancreas_subregion_core_empty")
    distances = np.stack([
        ndimage.distance_transform_edt(~cores[name], sampling=spacing_mm)
        for name in REGIONS
    ])
    assignment = np.argmin(distances, axis=0)
    return {
        name: pancreas & (assignment == index)
        for index, name in enumerate(REGIONS)
    }


def location_from_overlap(overlaps: dict[str, float]) -> str | None:
    ordered = sorted(overlaps.items(), key=lambda item: (-item[1], item[0]))
    primary, primary_score = ordered[0]
    alternative, alternative_score = ordered[1]
    if primary_score >= 0.60 and primary_score - alternative_score >= 0.20:
        return f"pancreas_{primary}"
    if primary_score >= 0.25 and alternative_score >= 0.25 and primary_score + alternative_score >= 0.70:
        return f"pancreas_{primary}/{alternative}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--source-label", type=Path, required=True)
    parser.add_argument("--generated-lesion", type=Path, required=True)
    parser.add_argument("--aligned-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = nib.as_closest_canonical(nib.load(args.ct))
    labels = load_aligned(args.source_label, reference)
    generated_lesion = load_aligned(args.generated_lesion, reference) > 0
    source_lesion = labels == 2
    trusted_pancreas = labels > 0
    predicted_pancreas = load_aligned(
        args.predictions / "pancreas.nii.gz",
        reference,
        aligned_output=args.aligned_output / "pancreas.nii.gz",
    ) > 0
    predicted_lesion = load_aligned(
        args.predictions / "pancreatic_lesion.nii.gz",
        reference,
        aligned_output=args.aligned_output / "pancreatic_lesion.nii.gz",
    ) > 0
    raw_regions = {
        name: load_aligned(
            args.predictions / f"pancreas_{name}.nii.gz",
            reference,
        ) > 0
        for name in REGIONS
    }
    raw_union = np.logical_or.reduce(list(raw_regions.values()))
    raw_summed = sum(mask.astype(np.uint8) for mask in raw_regions.values())
    spacing = tuple(float(value) for value in reference.header.get_zooms()[:3])
    regions = partition_pancreas(predicted_pancreas, raw_regions, spacing)
    for name, mask in regions.items():
        save_mask(mask, reference, args.aligned_output / f"pancreas_{name}.nii.gz")
    union = np.logical_or.reduce(list(regions.values()))
    summed = sum(mask.astype(np.uint8) for mask in regions.values())

    def dice(left: np.ndarray, right: np.ndarray) -> float:
        return float(2 * np.sum(left & right) / max(int(left.sum() + right.sum()), 1))

    payload = {
        "shape": list(reference.shape[:3]),
        "spacing_mm": list(spacing),
        "aligned_output": str(args.aligned_output.resolve()),
        "voxel_counts": {
            "trusted_pancreas": int(trusted_pancreas.sum()),
            "predicted_pancreas": int(predicted_pancreas.sum()),
            "predicted_pancreatic_lesion": int(predicted_lesion.sum()),
            "source_lesion": int(source_lesion.sum()),
            "generated_lesion": int(generated_lesion.sum()),
            **{f"pancreas_{name}": int(mask.sum()) for name, mask in regions.items()},
        },
        "pancreas_dice_vs_source": dice(predicted_pancreas, trusted_pancreas),
        "raw_subregion_union_coverage_vs_predicted_pancreas": float(np.sum(raw_union & predicted_pancreas) / max(int(predicted_pancreas.sum()), 1)),
        "raw_subregion_union_leakage_vs_predicted_pancreas": float(np.sum(raw_union & ~predicted_pancreas) / max(int(raw_union.sum()), 1)),
        "raw_mutually_overlapping_subregion_voxels": int(np.sum(raw_summed > 1)),
        "subregion_union_coverage_vs_predicted_pancreas": float(np.sum(union & predicted_pancreas) / max(int(predicted_pancreas.sum()), 1)),
        "subregion_union_leakage_vs_predicted_pancreas": float(np.sum(union & ~predicted_pancreas) / max(int(union.sum()), 1)),
        "subregion_union_coverage_vs_source_pancreas": float(np.sum(union & trusted_pancreas) / max(int(trusted_pancreas.sum()), 1)),
        "subregion_union_leakage_vs_source_pancreas": float(np.sum(union & ~trusted_pancreas) / max(int(union.sum()), 1)),
        "mutually_overlapping_subregion_voxels": int(np.sum(summed > 1)),
        "largest_component_fraction": {
            name: largest_component_fraction(mask) for name, mask in regions.items()
        },
        "source_lesion_overlap": overlap_fractions(source_lesion, regions),
        "generated_lesion_overlap": overlap_fractions(generated_lesion, regions),
        "source_lesion_location": location_from_overlap(overlap_fractions(source_lesion, regions)),
        "generated_lesion_location": location_from_overlap(overlap_fractions(generated_lesion, regions)),
        "predicted_lesion_dice_vs_source_lesion": dice(predicted_lesion, source_lesion),
        "predicted_lesion_dice_vs_all_known_lesions": dice(predicted_lesion, source_lesion | generated_lesion),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
