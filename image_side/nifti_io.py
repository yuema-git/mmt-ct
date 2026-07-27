from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any
import uuid

import numpy as np

from .schema import ImageGenerationRequest, ImageGenerationResult
from .schema import GenerationConfig
from .validation import audit_image_generation_result


def load_request(
    *, case_id: str, organ: str, ct_path: str, organ_mask_path: str,
    seed_voxel: tuple[int, int, int], target_diameter_mm: float,
    phase: str, organ_label: int | None = None, stage: str | None = None,
) -> tuple[ImageGenerationRequest, Any]:
    import nibabel as nib

    source_ct_image = nib.load(ct_path)
    source_mask_image = nib.load(organ_mask_path)
    if source_ct_image.shape[:3] != source_mask_image.shape[:3] or not np.allclose(
        source_ct_image.affine, source_mask_image.affine, atol=1e-4
    ):
        raise ValueError("ct_and_organ_mask_geometry_mismatch")
    validated_affine_spacing(source_ct_image)
    validated_affine_spacing(source_mask_image)
    ct_image = nib.as_closest_canonical(source_ct_image)
    mask_image = nib.as_closest_canonical(source_mask_image)
    if ct_image.shape[:3] != mask_image.shape[:3] or not np.allclose(ct_image.affine, mask_image.affine, atol=1e-4):
        raise ValueError("canonical_ct_and_organ_mask_geometry_mismatch")
    ct = np.asarray(ct_image.dataobj, dtype=np.float32)
    labels = np.asarray(mask_image.dataobj)
    if not np.isfinite(labels).all() or np.any(labels < 0):
        raise ValueError("organ_mask_labels_must_be_finite_and_nonnegative")
    positive_labels = np.unique(labels[labels > 0])
    if organ_label is None:
        if positive_labels.size > 1:
            raise ValueError("multilabel_organ_mask_requires_label")
        organ_mask = labels > 0
    else:
        if not np.isfinite(organ_label) or organ_label <= 0:
            raise ValueError("organ_label_must_be_positive")
        organ_mask = labels == organ_label
    spacing = validated_affine_spacing(ct_image)
    mask_spacing = validated_affine_spacing(mask_image)
    if not np.allclose(mask_spacing, spacing, atol=1e-4, rtol=1e-4):
        raise ValueError("ct_and_organ_mask_spacing_mismatch")
    canonical_seed = transform_voxel(seed_voxel, source_ct_image.affine, ct_image.affine, ct.shape)
    request = ImageGenerationRequest(case_id, organ, ct, organ_mask, spacing, canonical_seed, target_diameter_mm, phase, stage)
    return request, ct_image


def transform_voxel(
    voxel: tuple[int, int, int],
    source_affine: np.ndarray,
    target_affine: np.ndarray,
    target_shape: tuple[int, ...],
) -> tuple[int, int, int]:
    source = np.asarray(voxel, dtype=float)
    if source.shape != (3,) or np.any(~np.isfinite(source)):
        raise ValueError("invalid_seed_voxel")
    world = np.asarray(source_affine, dtype=float) @ np.r_[source, 1.0]
    target = np.linalg.inv(np.asarray(target_affine, dtype=float)) @ world
    rounded = np.rint(target[:3]).astype(int)
    if not np.allclose(target[:3], rounded, atol=1e-4, rtol=0.0):
        raise ValueError("seed_voxel_does_not_map_to_canonical_grid")
    if any(value < 0 or value >= int(target_shape[index]) for index, value in enumerate(rounded)):
        raise ValueError("seed_voxel_outside_canonical_volume")
    return tuple(int(value) for value in rounded)


def validated_affine_spacing(image: Any) -> tuple[float, float, float]:
    affine = np.asarray(image.affine, dtype=float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("invalid_nifti_affine")
    linear = affine[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= 0) or abs(float(np.linalg.det(linear))) < 1e-8:
        raise ValueError("singular_nifti_affine")
    directions = linear / spacing
    gram = directions.T @ directions
    if not np.allclose(gram, np.eye(3), atol=1e-4, rtol=0.0):
        raise ValueError("sheared_nifti_affine_not_supported")
    header_spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
    if not np.allclose(header_spacing, spacing, atol=1e-4, rtol=1e-4):
        raise ValueError("nifti_header_affine_spacing_mismatch")
    return tuple(float(value) for value in spacing)


def save_result(
    output_dir: str | Path,
    request: ImageGenerationRequest,
    reference: Any,
    result: ImageGenerationResult,
    config: GenerationConfig,
    *,
    allowed_output_root: str | Path,
) -> Path:
    import nibabel as nib

    audit_image_generation_result(request, result, config)
    if tuple(reference.shape[:3]) != request.original_ct.shape:
        raise ValueError("reference_shape_mismatch")
    reference_spacing = validated_affine_spacing(reference)
    if not np.allclose(reference_spacing, request.spacing_mm, atol=1e-4, rtol=1e-4):
        raise ValueError("reference_spacing_mismatch")
    root = validated_output_directory(output_dir, allowed_output_root)
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.tmp-", dir=root.parent))
    backup = root.parent / f".{root.name}.backup-{uuid.uuid4().hex}"
    try:
        _write_result(staging, request, reference, result, config, nib)
        if root.exists():
            os.replace(root, backup)
        os.replace(staging, root)
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        if backup.exists() and not root.exists():
            os.replace(backup, root)
        raise
    return root / "generation_manifest.json"


def validated_output_directory(output_dir: str | Path, allowed_output_root: str | Path) -> Path:
    root = Path(output_dir).resolve()
    allowed = Path(allowed_output_root).resolve()
    if root == root.parent or allowed == allowed.parent or root == allowed:
        raise ValueError("unsafe_output_directory")
    allowed_tokens = {
        token for token in re.split(r"[^a-z0-9]+", allowed.name.lower()) if token
    }
    marker = allowed / ".mmc_generation_output_root"
    if not (allowed_tokens & {"output", "outputs", "result", "results", "run", "runs", "generation"}) and not marker.is_file():
        raise ValueError(f"unsafe_allowed_output_root:{allowed}")
    try:
        relative = root.relative_to(allowed)
    except ValueError as exc:
        raise ValueError(f"output_directory_outside_allowed_root:{root}") from exc
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("unsafe_output_directory")
    return root


def _write_result(root: Path, request: ImageGenerationRequest, reference: Any, result: ImageGenerationResult, config: GenerationConfig, nib: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    arrays = {
        "edited_ct.nii.gz": (result.edited_ct, np.float32),
        "planned_lesion_mask.nii.gz": (result.planned_lesion_mask, np.uint8),
        "full_lesion_mask.nii.gz": (result.full_lesion_mask, np.uint8),
        "lesion_core_mask.nii.gz": (result.lesion_core_mask, np.uint8),
        "intra_organ_mask.nii.gz": (result.intra_organ_mask, np.uint8),
        "extra_organ_mask.nii.gz": (result.extra_organ_mask, np.uint8),
        "blend_mask.nii.gz": (result.blend_mask, np.uint8),
        "actual_change_mask.nii.gz": (result.actual_change_mask, np.uint8),
        "edit_support_mask.nii.gz": (result.edit_support_mask, np.uint8),
        "displacement_mask.nii.gz": (result.displacement_mask, np.uint8),
    }
    for name, (array, dtype) in arrays.items():
        nib.save(nib.Nifti1Image(np.asarray(array, dtype=dtype), reference.affine, reference.header), root / name)
    candidate_rows = []
    candidates_root = root / "candidates"
    candidates_root.mkdir(exist_ok=True)
    for candidate in result.candidates:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", candidate.candidate_id) or ".." in candidate.candidate_id:
            raise ValueError("unsafe_candidate_id")
        candidate_root = candidates_root / candidate.candidate_id
        candidate_root.mkdir(exist_ok=True)
        start = np.asarray([value.start for value in candidate.roi_slices], dtype=float)
        affine = reference.affine.copy()
        affine[:3, 3] = (reference.affine @ np.r_[start, 1.0])[:3]
        inner = candidate.roi_inner_slices
        for name, array, dtype in (
            ("generated_roi_hu.nii.gz", candidate.generated_roi_hu[inner], np.float32),
            ("condition_mask_roi.nii.gz", candidate.condition_mask_roi[inner], np.uint8),
            ("alpha_roi.nii.gz", candidate.alpha_roi[inner], np.float32),
        ):
            nib.save(nib.Nifti1Image(np.asarray(array, dtype=dtype), affine), candidate_root / name)
        candidate_rows.append({
            "candidate_id": candidate.candidate_id, "seed": candidate.seed, "rank": candidate.rank,
            "qc": candidate.qc.to_dict(), "provenance": candidate.provenance,
        })
    manifest = root / "generation_manifest.json"
    manifest.write_text(json.dumps({
        "case_id": result.case_id, "status": result.status,
        "selected_candidate_id": result.selected_candidate_id,
        "model_provenance": result.model_provenance, "failures": result.failures,
        "generation_config": {
            "candidate_count": config.candidate_count, "seed": config.seed,
            "roi_shape": list(config.roi_shape), "hu_window": list(config.hu_window),
            "boundary_sigma_mm": config.boundary_sigma_mm,
            "changed_hu_threshold": config.changed_hu_threshold,
        },
        "candidates": candidate_rows,
    }, indent=2, ensure_ascii=True), encoding="utf-8")
