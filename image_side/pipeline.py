from __future__ import annotations

import hashlib
import re

import numpy as np
from scipy import ndimage

from .geometry import alpha_from_mask, condition_mask, extract_roi, largest_seed_component
from .model import LearnedImageModel
from .qc import evaluate_candidate
from .schema import CandidateQC, GenerationConfig, ImageCandidate, ImageGenerationRequest, ImageGenerationResult, ModelInput
from .tissue import assess_seed_neighborhood
from .validation import audit_image_generation_result


def generate_best_image(request: ImageGenerationRequest, model: LearnedImageModel, config: GenerationConfig | None = None) -> ImageGenerationResult:
    config = config or GenerationConfig()
    validate_request(request)
    production_eligible = is_official_difftumor_adapter(model)
    if not production_eligible and not config.allow_test_model:
        raise ValueError("production_requires_difftumor_adapter")
    low, high = config.hu_window
    original_roi, placement = extract_roi(request.original_ct, request.seed_voxel, config.roi_shape, fill=low)
    organ_roi, organ_placement = extract_roi(request.organ_mask.astype(bool), request.seed_voxel, config.roi_shape, fill=False)
    if placement != organ_placement:
        raise ValueError("ct_and_mask_roi_placement_mismatch")
    organ_roi = largest_seed_component(organ_roi, placement.seed_in_roi)
    normalized = np.clip((original_roi - low) / (high - low), 0.0, 1.0).astype(np.float32)
    stage = request.stage or ("early" if request.target_diameter_mm < 20.0 else "noearly")
    candidates: list[ImageCandidate] = []
    for index in range(config.candidate_count):
        candidate_seed = stable_candidate_seed(config.seed, request.case_id, index)
        lesion = condition_mask(organ_roi, placement.seed_in_roi, request.target_diameter_mm, request.spacing_mm, candidate_seed)
        alpha = alpha_from_mask(lesion, request.spacing_mm, config.boundary_sigma_mm) * organ_roi.astype(np.float32)
        provenance = {"model_name": model.name, "stage": stage, "production_eligible": production_eligible}
        try:
            model_output = model.generate(ModelInput(normalized.copy(), organ_roi.copy(), lesion.copy(), request.organ, stage, candidate_seed, request.phase))
            normalized_output = np.asarray(model_output.normalized_ct, dtype=np.float32)
            reserved = {"model_name", "stage", "production_eligible"} & set(model_output.provenance)
            if reserved:
                raise ValueError("model_output_attempted_reserved_provenance_override")
            provenance.update(model_output.provenance)
            if (
                normalized_output.shape != normalized.shape
                or not np.isfinite(normalized_output).all()
                or float(normalized_output.min()) < -1e-6
                or float(normalized_output.max()) > 1.0 + 1e-6
            ):
                generated_hu = original_roi.copy()
                qc = CandidateQC(False, 0.0, ["invalid_model_output"], [], {})
            else:
                generated_hu = normalized_output * (high - low) + low
                composed_roi = original_roi * (1.0 - alpha) + generated_hu * alpha
                qc = evaluate_candidate(request, original_roi, composed_roi, lesion, organ_roi, alpha, generated_hu)
        except Exception as exc:
            generated_hu = original_roi.copy()
            qc = CandidateQC(False, 0.0, ["model_generation_error"], [], {})
            provenance["error_type"] = type(exc).__name__
            provenance["error_message"] = str(exc).replace("\n", " ")[:240]
            provenance["error_fingerprint"] = hashlib.sha256(
                f"{type(exc).__name__}:{exc}".encode("utf-8", errors="replace")
            ).hexdigest()[:16]
        candidates.append(ImageCandidate(
            f"{request.case_id}_candidate_{index + 1:02d}", candidate_seed, 0, qc, generated_hu, lesion, alpha,
            placement.volume_slices, placement.roi_slices,
            provenance,
        ))
    candidates.sort(key=lambda value: (not value.qc.passed, -value.qc.score, value.candidate_id))
    for rank, candidate in enumerate(candidates, start=1):
        candidate.rank = rank
    accepted = next((candidate for candidate in candidates if candidate.qc.passed), None)
    if accepted is None:
        empty = np.zeros_like(request.organ_mask, dtype=bool)
        result = ImageGenerationResult(
            case_id=request.case_id, status="failed", selected_candidate_id=None, candidates=candidates,
            edited_ct=request.original_ct.copy(), planned_lesion_mask=empty, full_lesion_mask=empty.copy(),
            lesion_core_mask=empty.copy(), intra_organ_mask=empty.copy(), extra_organ_mask=empty.copy(),
            blend_mask=empty.copy(), actual_change_mask=empty.copy(), edit_support_mask=empty.copy(),
            displacement_mask=empty.copy(), model_provenance={"model_name": model.name, "production_eligible": production_eligible},
            failures=["no_candidate_passed_qc"],
        )
        audit_image_generation_result(request, result, config)
        return result
    edited = request.original_ct.copy()
    volume_slices, roi_slices = accepted.roi_slices, accepted.roi_inner_slices
    original_inner = request.original_ct[volume_slices]
    generated_inner = accepted.generated_roi_hu[roi_slices]
    alpha_inner = accepted.alpha_roi[roi_slices]
    edited[volume_slices] = original_inner * (1.0 - alpha_inner) + generated_inner * alpha_inner
    planned_full = np.zeros_like(request.organ_mask, dtype=bool)
    planned_full[volume_slices] = accepted.condition_mask_roi[roi_slices]
    alpha_full = np.zeros_like(request.original_ct, dtype=np.float32)
    alpha_full[volume_slices] = alpha_inner
    actual = np.abs(edited - request.original_ct) >= config.changed_hu_threshold
    lesion_full = planned_full & actual
    core = ndimage.distance_transform_edt(lesion_full, sampling=request.spacing_mm) > 1.5
    if int(core.sum()) < 16:
        core = lesion_full.copy()
    support = alpha_full > 0
    result = ImageGenerationResult(
        case_id=request.case_id, status="selected", selected_candidate_id=accepted.candidate_id,
        candidates=candidates, edited_ct=edited, planned_lesion_mask=planned_full, full_lesion_mask=lesion_full,
        lesion_core_mask=core, intra_organ_mask=lesion_full & request.organ_mask,
        extra_organ_mask=lesion_full & ~request.organ_mask, blend_mask=support & ~lesion_full,
        actual_change_mask=actual, edit_support_mask=support, displacement_mask=np.zeros_like(lesion_full),
        model_provenance=accepted.provenance,
    )
    audit_image_generation_result(request, result, config)
    return result


def validate_request(request: ImageGenerationRequest) -> None:
    if request.original_ct.ndim != 3 or request.organ_mask.shape != request.original_ct.shape:
        raise ValueError("ct_and_organ_mask_must_be_aligned_3d_arrays")
    if not np.isfinite(request.original_ct).all():
        raise ValueError("ct_contains_non_finite_values")
    if not isinstance(request.case_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", request.case_id) or ".." in request.case_id:
        raise ValueError("unsafe_case_id")
    if request.organ not in {"liver", "kidney", "pancreas"}:
        raise ValueError("unsupported_organ")
    if len(request.seed_voxel) != 3 or any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) for value in request.seed_voxel):
        raise ValueError("seed_voxel_must_have_three_coordinates")
    if not all(0 <= request.seed_voxel[i] < request.original_ct.shape[i] for i in range(3)):
        raise ValueError("seed_outside_volume")
    if request.organ_mask.dtype != np.bool_:
        raise ValueError("organ_mask_must_be_boolean")
    if not request.organ_mask.any():
        raise ValueError("organ_mask_must_be_nonempty")
    if not bool(request.organ_mask[request.seed_voxel]):
        raise ValueError("seed_outside_target_organ")
    if not np.isfinite(request.target_diameter_mm) or not 0 < request.target_diameter_mm <= 200:
        raise ValueError("target_diameter_must_be_positive")
    if len(request.spacing_mm) != 3 or any(not np.isfinite(value) or value <= 0 or value > 20 for value in request.spacing_mm):
        raise ValueError("spacing_must_be_positive")
    if request.stage not in {None, "early", "noearly"}:
        raise ValueError("invalid_tumor_stage")
    if not isinstance(request.phase, str) or not request.phase.strip():
        raise ValueError("phase_must_be_nonempty")
    if float(np.ptp(request.original_ct)) <= 4.0 and float(np.max(np.abs(request.original_ct))) <= 4.0:
        raise ValueError("ct_must_be_raw_hu_not_normalized_tensor")
    source_assessment, organ_coverage = assess_seed_neighborhood(
        request.original_ct,
        request.organ_mask,
        request.seed_voxel,
        request.target_diameter_mm,
        request.spacing_mm,
    )
    if organ_coverage < 0.85 or not source_assessment.passed:
        reasons = list(source_assessment.failures)
        if organ_coverage < 0.85:
            reasons.append("insufficient_intra_organ_seed_support")
        raise ValueError("source_tissue_unsuitable_at_seed:" + ",".join(reasons))


def stable_candidate_seed(seed: int, case_id: str, index: int) -> int:
    value = f"{seed}:{case_id}:{index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def is_official_difftumor_adapter(model: LearnedImageModel) -> bool:
    from .adapters.difftumor import DiffTumorModel

    return isinstance(model, DiffTumorModel)
