from __future__ import annotations

import numpy as np
from scipy import ndimage

from .schema import CandidateQC, ImageGenerationRequest
from .tissue import assess_source_tissue


def evaluate_candidate(
    request: ImageGenerationRequest,
    original_roi_hu: np.ndarray,
    generated_roi_hu: np.ndarray,
    lesion_mask: np.ndarray,
    organ_roi: np.ndarray,
    alpha: np.ndarray,
    model_generated_roi_hu: np.ndarray | None = None,
) -> CandidateQC:
    failures: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, float] = {}
    if generated_roi_hu.shape != original_roi_hu.shape or not np.isfinite(generated_roi_hu).all():
        return CandidateQC(False, 0.0, ["invalid_model_output"], [], {})
    source_assessment = assess_source_tissue(original_roi_hu, lesion_mask)
    failures.extend(source_assessment.failures)
    metrics.update(source_assessment.metrics)
    if model_generated_roi_hu is not None:
        if model_generated_roi_hu.shape != original_roi_hu.shape or not np.isfinite(model_generated_roi_hu).all():
            return CandidateQC(False, 0.0, ["invalid_model_output"], [], {})
        if float(model_generated_roi_hu.min()) < -175.001 or float(model_generated_roi_hu.max()) > 250.001:
            failures.append("model_output_outside_normalized_hu_window")
    if float(generated_roi_hu.min()) < -1024 or float(generated_roi_hu.max()) > 3071:
        failures.append("hu_out_of_range")
    containment = float(np.sum(lesion_mask & organ_roi) / max(int(lesion_mask.sum()), 1))
    metrics["organ_containment_ratio"] = containment
    if containment < 0.98:
        failures.append("condition_outside_organ")
    coords = np.argwhere(lesion_mask)
    diameter = float(np.max((coords.max(axis=0) - coords.min(axis=0) + 1) * np.asarray(request.spacing_mm))) if coords.size else 0.0
    metrics["generated_max_diameter_mm"] = diameter
    if not 0.70 * request.target_diameter_mm <= diameter <= 1.20 * request.target_diameter_mm:
        failures.append("diameter_outside_target_tolerance")
    support = alpha > 0
    support_outside = float(np.sum(support & ~organ_roi) / max(int(support.sum()), 1))
    metrics["edit_support_outside_organ_fraction"] = support_outside
    if support_outside > 0.01:
        failures.append("blend_support_outside_organ")
    changed = np.abs(generated_roi_hu - original_roi_hu) >= 2.0
    changed_fraction = float(np.mean(changed[lesion_mask])) if lesion_mask.any() else 0.0
    metrics["lesion_changed_fraction"] = changed_fraction
    if changed_fraction < 0.90:
        failures.append("insufficient_visible_lesion_coverage")
    interior_distance = ndimage.distance_transform_edt(lesion_mask, sampling=request.spacing_mm)
    texture_mask = interior_distance >= 2.0
    if int(texture_mask.sum()) < 16:
        texture_mask = lesion_mask
    lesion_values = generated_roi_hu[texture_mask]
    reference = local_reference(original_roi_hu, lesion_mask, organ_roi, request.spacing_mm)
    if lesion_values.size < 16 or reference.size < 32:
        failures.append("insufficient_hu_support")
        delta, texture_std = 0.0, 0.0
    else:
        delta = float(np.median(lesion_values) - np.median(reference))
        texture_std = float(np.std(lesion_values))
        smoothed = ndimage.gaussian_filter(
            generated_roi_hu.astype(np.float32),
            sigma=tuple(1.5 / value for value in request.spacing_mm),
        )
        low_frequency_std = float(np.std(smoothed[texture_mask]))
        neighbor_differences = []
        for axis in range(3):
            left = [slice(None)] * 3
            right = [slice(None)] * 3
            left[axis] = slice(None, -1)
            right[axis] = slice(1, None)
            paired = texture_mask[tuple(left)] & texture_mask[tuple(right)]
            if paired.any():
                neighbor_differences.append(np.abs(generated_roi_hu[tuple(left)][paired] - generated_roi_hu[tuple(right)][paired]))
        neighbor_contrast = float(np.mean(np.concatenate(neighbor_differences))) if neighbor_differences else 0.0
        if abs(delta) < 5.0:
            failures.append("insufficient_lesion_contrast")
        if abs(delta) > 180.0:
            failures.append("implausible_lesion_contrast")
        if texture_std < 2.0 or low_frequency_std < 1.0:
            failures.append("insufficient_internal_texture")
        if neighbor_contrast > max(12.0, 1.25 * max(texture_std, 1e-6)):
            failures.append("high_frequency_texture_artifact")
        if texture_std > 90.0:
            failures.append("implausible_internal_texture")
    if lesion_values.size < 16 or reference.size < 32:
        low_frequency_std, neighbor_contrast = 0.0, 0.0
    metrics["delta_hu"] = delta
    metrics["texture_std_hu"] = texture_std
    metrics["low_frequency_texture_std_hu"] = low_frequency_std
    metrics["neighbor_contrast_hu"] = neighbor_contrast
    boundary = alpha[(alpha > 0.05) & (alpha < 0.95)]
    metrics["boundary_voxels"] = float(boundary.size)
    transition_mask = (alpha > 0.05) & (alpha < 0.95) & ~lesion_mask
    if np.any(transition_mask):
        boundary_change_p95 = float(np.percentile(np.abs(generated_roi_hu - original_roi_hu)[transition_mask], 95))
    else:
        boundary_change_p95 = 0.0
    metrics["blend_boundary_change_p95_hu"] = boundary_change_p95
    if boundary_change_p95 > 75.0:
        warnings.append("sharp_blend_boundary")
    areas = np.asarray([np.sum(lesion_mask[:, :, index]) for index in range(lesion_mask.shape[2])], dtype=float)
    positive = areas[areas >= max(float(areas.max()) * 0.10, 1.0)] if areas.size else np.asarray([], dtype=float)
    adjacent_ratio = 1.0
    if positive.size > 1:
        adjacent_ratio = float(np.max(np.maximum(positive[1:] / np.maximum(positive[:-1], 1), positive[:-1] / np.maximum(positive[1:], 1))))
    metrics["max_adjacent_slice_area_ratio"] = adjacent_ratio
    if adjacent_ratio > 4.0:
        failures.append("poor_slice_continuity")
    contrast_score = float(np.exp(-((abs(delta) - 60.0) / 70.0) ** 2))
    texture_range_score = float(np.exp(-((low_frequency_std - 10.0) / 12.0) ** 2))
    coherence_score = float(np.clip(1.0 - neighbor_contrast / max(2.0 * texture_std, 1e-6), 0.0, 1.0))
    texture_score = 0.75 * texture_range_score + 0.25 * coherence_score
    change_score = float(np.clip((changed_fraction - 0.90) / 0.10, 0.0, 1.0))
    boundary_score = float(np.exp(-(boundary_change_p95 / 60.0) ** 2))
    score = 0.27 * contrast_score + 0.30 * texture_score + 0.20 * change_score + 0.10 * containment + 0.13 * boundary_score
    if failures:
        score *= 0.1
    return CandidateQC(not failures, round(float(score), 6), failures, warnings, {key: round(value, 5) for key, value in metrics.items()})


def local_reference(ct: np.ndarray, lesion: np.ndarray, organ: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    distance = ndimage.distance_transform_edt(~lesion, sampling=spacing)
    ring = organ & ~lesion & (distance >= 2.0) & (distance <= 10.0)
    values = ct[ring]
    values = values[np.isfinite(values)]
    if values.size >= 10:
        low, high = np.percentile(values, [2, 98])
        values = values[(values >= low) & (values <= high)]
    return values
