from __future__ import annotations

from pathlib import Path

import numpy as np

from mmc_ct import AbdomenSourceCase, compute_mask_evidence, scan_abdomen_core
from mmc_ct.masks import canonicalize_nifti_pair


def test_mask_evidence_extracts_kidney_lesion_component() -> None:
    seg = np.zeros((10, 8, 6), dtype=np.int16)
    seg[2:4, 2:4, 2:4] = 2
    source = AbdomenSourceCase("case_001", "KiTS23", "imaging.nii.gz", "segmentation.nii.gz", "kidney", {1: "kidney", 2: "kidney_tumor"})

    evidence = compute_mask_evidence(source, seg, spacing_mm=(2.0, 1.0, 1.0))

    assert evidence.lesion_count == 1
    assert evidence.lesions[0].max_diameter_mm == 4.0
    assert evidence.lesions[0].laterality == "left"


def test_nifti_pair_is_canonicalized_to_ras_before_laterality() -> None:
    nib = __import__("nibabel")
    seg = np.zeros((10, 4, 4), dtype=np.int16)
    seg[1:3, 1:3, 1:3] = 2
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    ct_image = nib.Nifti1Image(np.zeros_like(seg, dtype=np.float32), affine)
    seg_image = nib.Nifti1Image(seg, affine)

    _, canonical_seg, spacing, orientation = canonicalize_nifti_pair(ct_image, seg_image)
    source = AbdomenSourceCase("flipped", "KiTS23", "ct", "seg", "kidney", {2: "kidney_tumor"})
    evidence = compute_mask_evidence(source, canonical_seg, spacing_mm=spacing)

    assert orientation == ("R", "A", "S")
    assert evidence.lesions[0].laterality == "right"


def test_scan_abdomen_core_uses_downloaded_layout(tmp_path: Path) -> None:
    liver = tmp_path / "MSD" / "Task03_Liver"
    pancreas = tmp_path / "MSD" / "Task07_Pancreas"
    kits = tmp_path / "KiTS23" / "kits23" / "dataset" / "case_00000"
    for task in (liver, pancreas):
        (task / "imagesTr").mkdir(parents=True)
        (task / "labelsTr").mkdir(parents=True)
        (task / "imagesTr" / "case_001.nii.gz").write_text("")
        (task / "labelsTr" / "case_001.nii.gz").write_text("")
    kits.mkdir(parents=True)
    (kits / "imaging.nii.gz").write_text("")
    (kits / "segmentation.nii.gz").write_text("")

    cases = scan_abdomen_core(tmp_path)

    assert [case.source_dataset for case in cases] == ["MSD_Liver", "MSD_Pancreas", "KiTS23"]
