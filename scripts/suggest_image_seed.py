from __future__ import annotations

import argparse

import nibabel as nib
import numpy as np

from mmc_ct.image_side.nifti_io import validated_affine_spacing
from mmc_ct.image_side.tissue import suggest_safe_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Suggest the deepest intraparenchymal seed voxel from an aligned organ mask.")
    parser.add_argument("--ct", required=True, help="Raw-HU CT aligned with the organ mask.")
    parser.add_argument("--organ-mask", required=True)
    parser.add_argument("--organ-label", type=int)
    parser.add_argument("--target-diameter-mm", type=float, required=True)
    args = parser.parse_args()
    ct_image = nib.load(args.ct)
    image = nib.load(args.organ_mask)
    if tuple(ct_image.shape[:3]) != tuple(image.shape[:3]) or not np.allclose(ct_image.affine, image.affine, rtol=0.0, atol=1e-4):
        raise ValueError("ct_and_organ_mask_geometry_mismatch")
    ct = np.asarray(ct_image.dataobj, dtype=np.float32)
    labels = np.asarray(image.dataobj)
    mask = labels > 0 if args.organ_label is None else labels == args.organ_label
    if not mask.any():
        raise ValueError("empty_organ_mask")
    spacing = validated_affine_spacing(ct_image)
    if not np.allclose(spacing, validated_affine_spacing(image), rtol=1e-4, atol=1e-4):
        raise ValueError("ct_and_organ_mask_spacing_mismatch")
    seed, assessment, depth_mm = suggest_safe_seed(ct, mask, spacing, args.target_diameter_mm)
    print({
        "seed_voxel": seed,
        "depth_mm": round(depth_mm, 3),
        "spacing_mm": spacing,
        "source_tissue_passed": assessment.passed,
        "source_tissue_metrics": {key: round(value, 5) for key, value in assessment.metrics.items()},
    })


if __name__ == "__main__":
    main()
