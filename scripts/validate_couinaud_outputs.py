from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from mmc_ct.text_side.facts import largest_component_fraction
from mmc_ct.text_side.nifti_io import load_canonical, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate TotalSegmentator S1-S8 masks against an aligned liver reference mask.")
    parser.add_argument("--liver-mask", required=True, help="Binary liver mask or label map; every non-zero voxel is treated as liver.")
    parser.add_argument("--segments-dir", required=True)
    parser.add_argument("--lesion-mask", help="Optional lesion mask used to report segment overlap fractions.")
    parser.add_argument("--lesion-label", type=int, help="Optional positive label value when lesion-mask is a multi-label map.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    reference, liver = load_canonical(args.liver_mask, mask=True)
    lesion = None
    if args.lesion_mask:
        _, lesion_values = load_canonical(args.lesion_mask, mask=False, reference=reference)
        lesion = lesion_values == args.lesion_label if args.lesion_label is not None else lesion_values > 0
    segments = {}
    for index in range(1, 9):
        path = Path(args.segments_dir) / f"liver_segment_{index}.nii.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        _, segments[index] = load_canonical(str(path), mask=True, reference=reference)

    union = np.logical_or.reduce(list(segments.values()))
    coverage = float(np.sum(union & liver) / max(int(liver.sum()), 1))
    leakage = float(np.sum(union & ~liver) / max(int(union.sum()), 1))
    pairwise_overlap = sum(int(np.sum(segments[i] & segments[j])) for i in range(1, 9) for j in range(i + 1, 9))
    stats = {}
    for index, mask in segments.items():
        _, components = ndimage.label(mask)
        stats[f"S{index}"] = {
            "voxels": int(mask.sum()),
            "components": int(components),
            "largest_component_fraction": round(largest_component_fraction(mask), 5),
            "lesion_overlap_fraction": None if lesion is None else round(float(np.sum(mask & lesion) / max(int(lesion.sum()), 1)), 5),
        }
    minimum_component_fraction = min(value["largest_component_fraction"] for value in stats.values())
    payload = {
        "passed": coverage >= 0.80 and leakage <= 0.10 and pairwise_overlap == 0 and minimum_component_fraction >= 0.98,
        "coverage": round(coverage, 5),
        "leakage": round(leakage, 5),
        "pairwise_overlap_voxels": pairwise_overlap,
        "minimum_largest_component_fraction": minimum_component_fraction,
        "segments": stats,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
