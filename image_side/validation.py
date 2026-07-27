from __future__ import annotations

import numpy as np

from .geometry import alpha_from_mask, condition_mask, extract_roi, largest_seed_component
from .qc import evaluate_candidate
from .schema import GenerationConfig, ImageGenerationRequest, ImageGenerationResult


def audit_image_generation_result(
    request: ImageGenerationRequest,
    result: ImageGenerationResult,
    config: GenerationConfig,
) -> None:
    """Reject internally inconsistent image outputs before they can be saved."""
    if result.case_id != request.case_id:
        raise ValueError("result_case_id_mismatch")
    if result.status not in {"selected", "failed"}:
        raise ValueError("invalid_result_status")
    expected_shape = request.original_ct.shape
    array_fields = (
        "edited_ct",
        "planned_lesion_mask",
        "full_lesion_mask",
        "lesion_core_mask",
        "intra_organ_mask",
        "extra_organ_mask",
        "blend_mask",
        "actual_change_mask",
        "edit_support_mask",
        "displacement_mask",
    )
    for field in array_fields:
        if np.asarray(getattr(result, field)).shape != expected_shape:
            raise ValueError(f"result_shape_mismatch:{field}")
    if not np.isfinite(result.edited_ct).all():
        raise ValueError("edited_ct_contains_non_finite_values")
    if len(result.candidates) != config.candidate_count:
        raise ValueError("candidate_count_mismatch")
    candidate_ids = [candidate.candidate_id for candidate in result.candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("duplicate_candidate_id")
    original_roi, placement = extract_roi(request.original_ct, request.seed_voxel, config.roi_shape, fill=config.hu_window[0])
    organ_roi, organ_placement = extract_roi(request.organ_mask, request.seed_voxel, config.roi_shape, fill=False)
    if placement != organ_placement:
        raise ValueError("ct_and_mask_roi_placement_mismatch")
    organ_roi = largest_seed_component(organ_roi, placement.seed_in_roi)
    expected_seeds = {
        f"{request.case_id}_candidate_{index + 1:02d}": stable_candidate_seed(config.seed, request.case_id, index)
        for index in range(config.candidate_count)
    }
    for candidate in result.candidates:
        if candidate.candidate_id not in expected_seeds or candidate.seed != expected_seeds[candidate.candidate_id]:
            raise ValueError(f"candidate_identity_mismatch:{candidate.candidate_id}")
        if candidate.roi_slices != placement.volume_slices or candidate.roi_inner_slices != placement.roi_slices:
            raise ValueError(f"candidate_roi_placement_mismatch:{candidate.candidate_id}")
        if candidate.generated_roi_hu.shape != config.roi_shape:
            raise ValueError(f"candidate_generated_shape_mismatch:{candidate.candidate_id}")
        if candidate.condition_mask_roi.shape != config.roi_shape or candidate.alpha_roi.shape != config.roi_shape:
            raise ValueError(f"candidate_mask_shape_mismatch:{candidate.candidate_id}")
        if not np.isfinite(candidate.generated_roi_hu).all() or not np.isfinite(candidate.alpha_roi).all():
            raise ValueError(f"candidate_contains_non_finite_values:{candidate.candidate_id}")
        if candidate.condition_mask_roi.dtype != np.bool_ or np.any(candidate.alpha_roi < 0) or np.any(candidate.alpha_roi > 1):
            raise ValueError(f"candidate_mask_value_mismatch:{candidate.candidate_id}")
        expected_condition = condition_mask(
            organ_roi, placement.seed_in_roi, request.target_diameter_mm, request.spacing_mm, candidate.seed,
        )
        expected_alpha = alpha_from_mask(expected_condition, request.spacing_mm, config.boundary_sigma_mm) * organ_roi
        if not np.array_equal(candidate.condition_mask_roi, expected_condition):
            raise ValueError(f"candidate_condition_not_reproducible:{candidate.candidate_id}")
        if not np.allclose(candidate.alpha_roi, expected_alpha, rtol=0.0, atol=1e-6):
            raise ValueError(f"candidate_alpha_not_reproducible:{candidate.candidate_id}")
        condition_inner = candidate.condition_mask_roi[candidate.roi_inner_slices]
        organ_inner = request.organ_mask[candidate.roi_slices].astype(bool)
        if np.any(condition_inner & ~organ_inner):
            raise ValueError(f"candidate_condition_outside_organ:{candidate.candidate_id}")
        isolated_failure = set(candidate.qc.failures) & {"model_generation_error", "invalid_model_output"}
        if isolated_failure:
            if candidate.qc.passed or candidate.qc.score != 0.0 or not np.array_equal(candidate.generated_roi_hu, original_roi):
                raise ValueError(f"candidate_failure_placeholder_mismatch:{candidate.candidate_id}")
        else:
            composed = original_roi * (1.0 - candidate.alpha_roi) + candidate.generated_roi_hu * candidate.alpha_roi
            recomputed = evaluate_candidate(
                request, original_roi, composed, candidate.condition_mask_roi, organ_roi,
                candidate.alpha_roi, candidate.generated_roi_hu,
            )
            if recomputed.to_dict() != candidate.qc.to_dict():
                raise ValueError(f"candidate_qc_mismatch:{candidate.candidate_id}")
    expected_order = sorted(result.candidates, key=lambda value: (not value.qc.passed, -value.qc.score, value.candidate_id))
    if result.candidates != expected_order or [candidate.rank for candidate in result.candidates] != list(range(1, config.candidate_count + 1)):
        raise ValueError("candidate_rank_order_mismatch")
    if result.status == "failed":
        audit_failed_result(request, result)
        return
    audit_selected_result(request, result, config)


def audit_failed_result(request: ImageGenerationRequest, result: ImageGenerationResult) -> None:
    if result.selected_candidate_id is not None or any(candidate.qc.passed for candidate in result.candidates):
        raise ValueError("failed_result_contains_accepted_candidate")
    if not np.array_equal(result.edited_ct, request.original_ct):
        raise ValueError("failed_result_changed_original_ct")
    for field in (
        "full_lesion_mask",
        "planned_lesion_mask",
        "lesion_core_mask",
        "intra_organ_mask",
        "extra_organ_mask",
        "blend_mask",
        "actual_change_mask",
        "edit_support_mask",
        "displacement_mask",
    ):
        if np.any(getattr(result, field)):
            raise ValueError(f"failed_result_has_nonempty_mask:{field}")


def audit_selected_result(
    request: ImageGenerationRequest,
    result: ImageGenerationResult,
    config: GenerationConfig,
) -> None:
    selected = [candidate for candidate in result.candidates if candidate.candidate_id == result.selected_candidate_id]
    if len(selected) != 1 or not selected[0].qc.passed or selected[0].rank != 1:
        raise ValueError("selected_candidate_is_not_top_ranked_passing_candidate")
    candidate = selected[0]
    if result.model_provenance != candidate.provenance:
        raise ValueError("selected_model_provenance_mismatch")
    if not config.allow_test_model and result.model_provenance.get("production_eligible") is not True:
        raise ValueError("untrusted_model_result")
    if result.failures:
        raise ValueError("selected_result_contains_failures")
    if np.any(result.displacement_mask):
        raise ValueError("intraparenchymal_result_has_displacement")
    if not np.array_equal(result.intra_organ_mask, result.full_lesion_mask & request.organ_mask.astype(bool)):
        raise ValueError("intra_organ_mask_mismatch")
    if not np.array_equal(result.extra_organ_mask, result.full_lesion_mask & ~request.organ_mask.astype(bool)):
        raise ValueError("extra_organ_mask_mismatch")
    if np.any(result.lesion_core_mask & ~result.full_lesion_mask):
        raise ValueError("lesion_core_outside_full_lesion")
    if np.any(result.edit_support_mask & ~request.organ_mask.astype(bool)):
        raise ValueError("intraparenchymal_edit_support_outside_organ")
    if np.any(result.actual_change_mask & ~result.edit_support_mask):
        raise ValueError("actual_change_outside_edit_support")
    if not np.array_equal(result.full_lesion_mask, result.planned_lesion_mask & result.actual_change_mask):
        raise ValueError("visible_lesion_mask_mismatch")
    if not np.array_equal(result.blend_mask, result.edit_support_mask & ~result.full_lesion_mask):
        raise ValueError("blend_mask_mismatch")
    if not np.array_equal(result.edited_ct[~result.edit_support_mask], request.original_ct[~result.edit_support_mask]):
        raise ValueError("ct_changed_outside_edit_support")
    expected_actual = np.abs(result.edited_ct - request.original_ct) >= config.changed_hu_threshold
    if not np.array_equal(result.actual_change_mask, expected_actual):
        raise ValueError("actual_change_mask_mismatch")
    volume_slices, inner = candidate.roi_slices, candidate.roi_inner_slices
    expected_lesion = np.zeros_like(result.planned_lesion_mask, dtype=bool)
    expected_lesion[volume_slices] = candidate.condition_mask_roi[inner]
    if not np.array_equal(result.planned_lesion_mask, expected_lesion):
        raise ValueError("selected_condition_mask_writeback_mismatch")
    expected_support = np.zeros_like(result.edit_support_mask, dtype=bool)
    expected_support[volume_slices] = candidate.alpha_roi[inner] > 0
    if not np.array_equal(result.edit_support_mask, expected_support):
        raise ValueError("selected_alpha_writeback_mismatch")
    alpha = candidate.alpha_roi[inner]
    expected_edited = request.original_ct[volume_slices] * (1.0 - alpha) + candidate.generated_roi_hu[inner] * alpha
    if not np.allclose(result.edited_ct[volume_slices], expected_edited, rtol=0.0, atol=1e-4):
        raise ValueError("selected_ct_composition_mismatch")


def stable_candidate_seed(seed: int, case_id: str, index: int) -> int:
    import hashlib

    value = f"{seed}:{case_id}:{index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")
