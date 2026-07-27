from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy import ndimage

from .schema import (
    ChangeFact,
    TextCaseInput,
    DensityFact,
    GrowthFact,
    LesionFact,
    LocationFact,
    TextureFact,
    ValidationIssue,
)


MIN_LESION_COMPONENT_VOXELS = 8


def extract_lesion_facts(case: TextCaseInput) -> tuple[list[LesionFact], list[ValidationIssue]]:
    issues = validate_inputs(case)
    if any(issue.severity == "error" for issue in issues) or not np.any(case.lesion_mask):
        return [], issues

    case = crop_to_anatomical_support(case)
    facts: list[LesionFact] = []
    evidence_items = case.lesion_evidence or ()
    if not evidence_items:
        evidence_items = (type("LegacyEvidence", (), {"mask": case.lesion_mask, "finding": case.finding, "provenance": "legacy_caller", "source_label": None, "evidence_id": "legacy"})(),)
    lesion_index = 0
    for evidence in evidence_items:
        labeled, count = ndimage.label(evidence.mask.astype(bool), structure=ndimage.generate_binary_structure(3, 1))
        for component_index in range(1, count + 1):
            component = labeled == component_index
            if int(component.sum()) < MIN_LESION_COMPONENT_VOXELS:
                continue
            lesion_index += 1
            fact = extract_one(case, component, lesion_id=f"lesion_{lesion_index:03d}")
            facts.append(replace(
                fact,
                finding=evidence.finding,
                provenance=evidence.provenance,
                source_label=evidence.source_label,
                evidence_id=evidence.evidence_id,
            ))
    facts.sort(key=lambda value: (-value.volume_ml, value.lesion_id))
    return facts, issues


def validate_inputs(case: TextCaseInput) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    shape = case.edited_ct.shape
    arrays = {
        "lesion_mask": case.lesion_mask,
        "organ_mask": case.organ_mask,
        **{f"S{k}": v for k, v in case.liver_segment_masks.items()},
        **{f"pancreas_{name}": value for name, value in case.pancreas_subregion_masks.items()},
    }
    arrays.update({f"lesion_evidence:{item.evidence_id}": item.mask for item in case.lesion_evidence})
    if case.source_annotation_mask is not None:
        arrays["source_annotation_mask"] = case.source_annotation_mask
    if case.original_ct is not None:
        arrays["original_ct"] = case.original_ct
    if len(shape) != 3:
        issues.append(ValidationIssue("ct_not_3d", "error", f"CT must be 3D, got {shape}."))
    for name, value in arrays.items():
        if value.shape != shape:
            issues.append(ValidationIssue("shape_mismatch", "error", f"{name} shape {value.shape} differs from CT {shape}."))
    if not np.any(case.organ_mask):
        issues.append(ValidationIssue("empty_organ_mask", "error", "Organ mask is empty."))
    if case.source_annotation_mask is None:
        issues.append(ValidationIssue(
            "source_lesion_completeness_not_verified",
            "error",
            "A complete authoritative source annotation mask is required before report generation.",
        ))
    evidence_union = np.zeros(shape, dtype=bool)
    evidence_shapes_valid = True
    evidence_ids: set[str] = set()
    for item in case.lesion_evidence:
        if not item.evidence_id or item.evidence_id in evidence_ids:
            issues.append(ValidationIssue(
                "duplicate_lesion_evidence_id",
                "error",
                f"Lesion evidence id must be non-empty and unique: {item.evidence_id!r}.",
            ))
        evidence_ids.add(item.evidence_id)
        if item.mask.shape != shape:
            evidence_shapes_valid = False
        else:
            item_mask = item.mask.astype(bool)
            if np.any(evidence_union & item_mask):
                issues.append(ValidationIssue(
                    "overlapping_lesion_evidence",
                    "error",
                    f"Lesion evidence {item.evidence_id!r} overlaps another evidence mask.",
                ))
            evidence_union |= item_mask
    if evidence_shapes_valid and not np.array_equal(evidence_union, case.lesion_mask.astype(bool)):
        issues.append(ValidationIssue(
            "lesion_evidence_union_mismatch",
            "error",
            "The complete lesion mask differs from the union of per-lesion evidence.",
        ))
    if not np.any(case.lesion_mask):
        issues.append(ValidationIssue("empty_lesion_mask", "warning", "No lesion is available for a positive claim."))
    finite = case.edited_ct[np.isfinite(case.edited_ct)]
    if finite.size == 0:
        issues.append(ValidationIssue("non_finite_ct", "error", "CT contains no finite intensity values."))
    elif float(np.percentile(finite, 99) - np.percentile(finite, 1)) <= 4.0 and float(np.max(np.abs(finite))) <= 4.0:
        issues.append(ValidationIssue("normalized_not_hu", "error", "CT appears normalized instead of being stored in HU."))
    if any(value <= 0 for value in case.spacing_mm):
        issues.append(ValidationIssue("invalid_spacing", "error", f"Spacing must be positive, got {case.spacing_mm}."))
    if case.organ.lower() not in {"liver", "kidney", "renal", "pancreas"}:
        issues.append(ValidationIssue("unsupported_organ", "error", f"Unsupported abdominal organ: {case.organ}."))
    reportable_components = []
    slices = tuple(slice(0, size) for size in shape)
    if case.lesion_mask.shape == shape and case.organ_mask.shape == shape and np.any(case.lesion_mask):
        slices = bounding_slices(case.lesion_mask.astype(bool), case.spacing_mm)
        lesion_roi = case.lesion_mask[slices].astype(bool)
        organ_roi = case.organ_mask[slices].astype(bool)
        labeled, count = ndimage.label(lesion_roi, structure=ndimage.generate_binary_structure(3, 1))
        ignored_small = 0
        for index in range(1, count + 1):
            component = labeled == index
            voxels = int(component.sum())
            if voxels < MIN_LESION_COMPONENT_VOXELS:
                ignored_small += 1
                continue
            reportable_components.append(component)
            overlap = float(np.sum(component & organ_roi) / voxels)
            if overlap < 0.10:
                issues.append(ValidationIssue("lesion_not_connected_to_organ", "error", f"Lesion component {index} has only {overlap:.3f} overlap with the target organ."))
        if ignored_small:
            issues.append(ValidationIssue("tiny_lesion_component_ignored", "warning", f"Ignored {ignored_small} lesion component(s) smaller than {MIN_LESION_COMPONENT_VOXELS} voxels."))
        if not reportable_components:
            issues.append(ValidationIssue("no_reportable_lesion_component", "error", "No lesion component passed the minimum component quality gate."))
    if case.source_annotation_mask is not None:
        supplied_source = np.zeros(shape, dtype=bool)
        for item in case.lesion_evidence:
            if item.provenance == "source_annotation" and item.mask.shape == shape:
                supplied_source |= item.mask.astype(bool)
        missing = case.source_annotation_mask.astype(bool) & ~supplied_source
        extra = supplied_source & ~case.source_annotation_mask.astype(bool)
        if np.any(missing) or np.any(extra):
            issues.append(ValidationIssue(
                "incomplete_source_lesion_evidence",
                "error",
                f"Source lesion evidence differs from the authoritative annotation (missing={int(missing.sum())}, extra={int(extra.sum())}).",
            ))
    if case.organ.lower() in {"kidney", "renal"} and case.laterality and reportable_components:
        offset = np.asarray([value.start for value in slices])
        sides = {
            infer_kidney_side(
                component,
                frame_shape=case.edited_ct.shape,
                crop_offset=offset,
                ras_affine=case.metadata.get("ras_affine"),
            )
            for component in reportable_components
        }
        if len(sides) > 1 or (case.metadata.get("ras_affine") is not None and sides != {case.laterality}):
            issues.append(ValidationIssue("laterality_conflicts_with_geometry", "error", f"Explicit laterality {case.laterality} conflicts with lesion geometry: {sorted(sides)}."))
    return issues


def extract_one(case: TextCaseInput, lesion: np.ndarray, *, lesion_id: str) -> LesionFact:
    spacing = np.asarray(case.spacing_mm, dtype=float)
    coords = np.argwhere(lesion)
    extent = (coords.max(axis=0) - coords.min(axis=0) + 1) * spacing
    max_diameter = float(np.max(extent))
    volume_ml = float(np.sum(lesion) * np.prod(spacing) / 1000.0)
    analysis_slices = bounding_slices(lesion, case.spacing_mm, margin_mm=12.0)
    lesion_roi = lesion[analysis_slices]
    organ_roi = case.organ_mask[analysis_slices].astype(bool)
    ct_roi = case.edited_ct[analysis_slices]
    core = lesion_core(lesion_roi, case.spacing_mm)
    reference = local_reference_mask(lesion_roi, organ_roi, case.spacing_mm)
    return LesionFact(
        lesion_id=lesion_id,
        organ=case.organ,
        max_diameter_mm=round(max_diameter, 1),
        volume_ml=round(volume_ml, 3),
        location=location_fact(case, lesion),
        density=density_fact(case, ct_roi, core, reference),
        texture=texture_fact(ct_roi, core, reference, max_diameter),
        growth=growth_fact(case, lesion),
        actual_change=change_fact(case, lesion),
    )


def lesion_core(mask: np.ndarray, spacing: tuple[float, float, float], erosion_mm: float = 1.5) -> np.ndarray:
    distance = ndimage.distance_transform_edt(mask, sampling=spacing)
    core = distance > erosion_mm
    return core if int(core.sum()) >= 16 else mask.copy()


def local_reference_mask(
    lesion: np.ndarray,
    organ: np.ndarray,
    spacing: tuple[float, float, float],
    inner_mm: float = 2.0,
    outer_mm: float = 10.0,
) -> np.ndarray:
    distance_to_lesion = ndimage.distance_transform_edt(~lesion, sampling=spacing)
    distance_inside_organ = ndimage.distance_transform_edt(organ, sampling=spacing)
    return organ.astype(bool) & ~lesion & (distance_to_lesion > inner_mm) & (distance_to_lesion <= outer_mm) & (distance_inside_organ > 1.0)


def density_fact(case: TextCaseInput, ct: np.ndarray, core: np.ndarray, reference: np.ndarray) -> DensityFact:
    lesion_values = robust_values(ct[core])
    reference_values = robust_values(ct[reference])
    if lesion_values.size < 16 or reference_values.size < 32:
        return DensityFact("not_reportable", None, None, None, None, None, 0.0, False, case.phase)
    lesion_median = float(np.median(lesion_values))
    reference_median = float(np.median(reference_values))
    delta = lesion_median - reference_median
    sigma = max(1.4826 * median_absolute_deviation(reference_values), 5.0)
    threshold = max(10.0, 2.0 * sigma)
    if delta <= -threshold:
        category = "hypodense"
    elif delta >= threshold:
        category = "hyperdense"
    elif abs(delta) <= max(5.0, sigma):
        category = "isodense"
    else:
        category = "indeterminate"
    score = delta / sigma
    confidence = min(1.0, max(0.0, abs(delta) / max(threshold, 1.0))) if category != "indeterminate" else 0.4
    return DensityFact(
        category, round(lesion_median, 2), round(reference_median, 2), round(delta, 2), round(sigma, 2), round(score, 3), round(confidence, 3), category != "indeterminate", case.phase
    )


def texture_fact(ct: np.ndarray, core: np.ndarray, reference: np.ndarray, max_diameter_mm: float) -> TextureFact:
    lesion_values = robust_values(ct[core])
    reference_values = robust_values(ct[reference])
    if max_diameter_mm < 10.0 or lesion_values.size < 64 or reference_values.size < 32:
        return TextureFact("not_reportable", None, None, None, None, None, None, 0.0, False)
    lesion_range = percentile_range(lesion_values)
    reference_range = percentile_range(reference_values)
    ratio = lesion_range / max(reference_range, 5.0)
    entropy = histogram_entropy(lesion_values, bin_width=10.0)
    contrast = neighbor_contrast(ct, core)
    regional = regional_median_range(ct, core)
    heterogeneous = (lesion_range >= 25.0 and ratio >= 1.5) or regional >= 15.0
    homogeneous = lesion_range <= max(20.0, 1.25 * reference_range) and regional <= 10.0
    if heterogeneous:
        category, confidence = "heterogeneous", min(1.0, max(ratio / 3.0, regional / 30.0))
    elif homogeneous:
        category, confidence = "homogeneous", min(1.0, 1.0 - lesion_range / 50.0 + 0.3)
    else:
        category, confidence = "indeterminate", 0.4
    return TextureFact(
        category,
        round(lesion_range, 2),
        round(reference_range, 2),
        round(ratio, 3),
        round(entropy, 3),
        round(contrast, 3),
        round(regional, 2),
        round(float(confidence), 3),
        category != "indeterminate",
    )


def location_fact(case: TextCaseInput, lesion: np.ndarray) -> LocationFact:
    organ = case.organ.lower()
    if organ == "liver":
        return liver_location(case, lesion)
    if organ in {"kidney", "renal"}:
        side = case.laterality or infer_kidney_side(
            lesion,
            frame_shape=case.metadata.get("_anatomical_frame_shape"),
            crop_offset=case.metadata.get("_anatomical_crop_offset"),
            ras_affine=case.metadata.get("ras_affine"),
        )
        pole = kidney_pole(case.organ_mask, lesion, case.spacing_mm)
        fine = f"{side}_{pole}" if side and pole else side or pole
        return LocationFact(side, fine, None, 0.95 if fine else 0.0, "B", bool(fine), "mask_geometry")
    if organ == "pancreas":
        return pancreas_location(case, lesion)
    return LocationFact(organ, None, None, 1.0, "A", True, "dataset_organ_label")


def pancreas_location(case: TextCaseInput, lesion: np.ndarray) -> LocationFact:
    regions = {name: mask.astype(bool) for name, mask in case.pancreas_subregion_masks.items()}
    expected = {"head", "body", "tail"}
    if set(regions) != expected or any(not np.any(mask) for mask in regions.values()):
        return LocationFact("pancreas", None, None, 0.0, "A", False, "organ_mask", qc_passed=False)

    lesion_slices = bounding_slices(lesion, case.spacing_mm)
    intra = lesion[lesion_slices] & case.organ_mask[lesion_slices].astype(bool)
    denominator = max(int(intra.sum()), 1)
    overlaps = {
        name: float(np.sum(intra & mask[lesion_slices]) / denominator)
        for name, mask in regions.items()
    }
    ordered = sorted(overlaps.items(), key=lambda item: (-item[1], item[0]))
    primary_name, primary_score = ordered[0]
    alternative_name, alternative_score = ordered[1]

    organ_slices = bounding_slices(case.organ_mask, case.spacing_mm)
    organ_roi = case.organ_mask[organ_slices].astype(bool)
    region_rois = [mask[organ_slices] for mask in regions.values()]
    region_union = np.logical_or.reduce(region_rois)
    total_region_voxels = sum(int(mask.sum()) for mask in regions.values())
    full_region_union = np.logical_or.reduce(list(regions.values()))
    overlap_voxels = total_region_voxels - int(full_region_union.sum())
    coverage = float(np.sum(region_union & organ_roi) / max(int(organ_roi.sum()), 1))
    leakage = float(sum(count_outside_organ(mask, case.organ_mask, case.spacing_mm) for mask in regions.values()) / max(total_region_voxels, 1))
    component_fraction = min(largest_component_fraction(mask) for mask in regions.values())
    qc_ok = coverage >= 0.80 and leakage <= 0.15 and component_fraction >= 0.95 and overlap_voxels == 0 and primary_score > 0.0

    if qc_ok and primary_score >= 0.60 and primary_score - alternative_score >= 0.20:
        fine, alternative, confidence = f"pancreas_{primary_name}", None, primary_score
    elif qc_ok and primary_score >= 0.25 and alternative_score >= 0.25 and primary_score + alternative_score >= 0.70:
        fine = f"pancreas_{primary_name}/{alternative_name}"
        alternative = f"pancreas_{alternative_name}"
        confidence = primary_score + alternative_score
    else:
        fine, alternative, confidence = None, f"pancreas_{alternative_name}", primary_score
    return LocationFact(
        "pancreas",
        fine,
        alternative,
        round(confidence, 3),
        "C",
        bool(fine),
        "medformer_pants_pancreas_subregions",
        {name: round(score, 4) for name, score in overlaps.items()},
        qc_ok,
        round(coverage, 4),
        round(leakage, 4),
        round(component_fraction, 4),
    )


def liver_location(case: TextCaseInput, lesion: np.ndarray) -> LocationFact:
    lesion_slices = bounding_slices(lesion, case.spacing_mm)
    intra = lesion[lesion_slices] & case.organ_mask[lesion_slices].astype(bool)
    denominator = max(int(intra.sum()), 1)
    overlaps = {
        f"S{index}": float(np.sum(intra & mask[lesion_slices].astype(bool)) / denominator)
        for index, mask in sorted(case.liver_segment_masks.items())
    }
    if not overlaps:
        return LocationFact("liver", None, None, 0.0, "A", False, "organ_mask", qc_passed=False)
    ordered = sorted(overlaps.items(), key=lambda item: (-item[1], item[0]))
    primary_name, primary_score = ordered[0]
    alternative_name, alternative_score = ordered[1] if len(ordered) > 1 else (None, 0.0)
    organ_slices = bounding_slices(case.organ_mask, case.spacing_mm)
    organ_roi = case.organ_mask[organ_slices].astype(bool)
    segment_union = np.logical_or.reduce([mask[organ_slices].astype(bool) for mask in case.liver_segment_masks.values()])
    organ_voxels = max(int(case.organ_mask.sum()), 1)
    coverage = float(np.sum(segment_union & organ_roi) / organ_voxels)
    total_segment_voxels = sum(int(np.count_nonzero(mask)) for mask in case.liver_segment_masks.values())
    full_segment_union = np.logical_or.reduce(
        [mask.astype(bool) for mask in case.liver_segment_masks.values()]
    )
    overlap_voxels = total_segment_voxels - int(np.count_nonzero(full_segment_union))
    outside_voxels = sum(count_outside_organ(mask, case.organ_mask, case.spacing_mm) for mask in case.liver_segment_masks.values())
    leakage = float(outside_voxels / max(total_segment_voxels, 1))
    component_fractions = [largest_component_fraction(mask.astype(bool)) for mask in case.liver_segment_masks.values() if np.any(mask)]
    minimum_component_fraction = min(component_fractions, default=0.0)
    all_segments_present = set(case.liver_segment_masks) == set(range(1, 9)) and all(
        np.any(mask) for mask in case.liver_segment_masks.values()
    )
    qc_ok = (
        all_segments_present
        and coverage >= 0.80
        and leakage <= 0.10
        and minimum_component_fraction >= 0.98
        and overlap_voxels == 0
        and primary_score > 0.0
    )
    if qc_ok and primary_score >= 0.60 and primary_score - alternative_score >= 0.20:
        fine, alternative, confidence = primary_name, None, primary_score
    elif qc_ok and alternative_name and primary_score >= 0.25 and alternative_score >= 0.25 and primary_score + alternative_score >= 0.70:
        fine, alternative, confidence = f"{primary_name}/{alternative_name}", alternative_name, primary_score + alternative_score
    else:
        fine, alternative, confidence = None, alternative_name, primary_score
    segment_number = int(primary_name[1:])
    coarse = "liver" if primary_score <= 0 else "caudate_lobe" if segment_number == 1 else "left_lobe" if 2 <= segment_number <= 4 else "right_lobe"
    return LocationFact(
        coarse,
        fine,
        alternative,
        round(confidence, 3),
        "C",
        bool(fine),
        "totalsegmentator_liver_segments",
        {k: round(v, 4) for k, v in overlaps.items()},
        qc_ok,
        round(coverage, 4),
        round(leakage, 4),
        round(minimum_component_fraction, 4),
    )


def largest_component_fraction(mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    roi = mask[bounding_slices(mask, (1.0, 1.0, 1.0))]
    labeled, count = ndimage.label(roi, structure=ndimage.generate_binary_structure(3, 1))
    if count == 0:
        return 0.0
    sizes = np.bincount(labeled.ravel())[1:]
    return float(sizes.max() / max(sizes.sum(), 1))


def infer_kidney_side(
    lesion: np.ndarray,
    *,
    frame_shape: tuple[int, int, int] | list[int] | None = None,
    crop_offset: tuple[int, int, int] | list[int] | None = None,
    ras_affine: list[list[float]] | np.ndarray | None = None,
) -> str:
    offset_x = float(crop_offset[0]) if crop_offset is not None else 0.0
    centroid = np.argwhere(lesion).mean(axis=0)
    centroid_x = float(centroid[0]) + offset_x
    if ras_affine is not None:
        offset = np.asarray(crop_offset if crop_offset is not None else (0, 0, 0), dtype=float)
        world = np.asarray(ras_affine, dtype=float) @ np.r_[centroid + offset, 1.0]
        return "left" if float(world[0]) < 0.0 else "right"
    midpoint_x = float(frame_shape[0]) / 2.0 if frame_shape is not None else lesion.shape[0] / 2.0
    return "left" if centroid_x < midpoint_x else "right"


def kidney_pole(organ: np.ndarray, lesion: np.ndarray, spacing: tuple[float, float, float]) -> str | None:
    if not np.any(organ):
        return None
    organ = kidney_component_for_lesion(organ.astype(bool), lesion.astype(bool), spacing)
    organ_slices = bounding_slices(organ, spacing)
    offset = np.asarray([value.start for value in organ_slices])
    organ_coords = np.argwhere(organ[organ_slices]) + offset
    lesion_coords = np.argwhere(lesion)
    if organ_coords.size == 0 or lesion_coords.size == 0:
        return None
    physical = organ_coords * np.asarray(spacing)
    centered = physical - physical.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    axis = vectors[0]
    if axis[2] < 0:
        axis = -axis
    organ_projection = centered @ axis
    lesion_projection = (lesion_coords * np.asarray(spacing) - physical.mean(axis=0)) @ axis
    low, high = np.percentile(organ_projection, [2, 98])
    position = (float(np.median(lesion_projection)) - low) / max(high - low, 1e-6)
    return "lower_pole" if position < 1 / 3 else "upper_pole" if position > 2 / 3 else "middle"


def kidney_component_for_lesion(
    organ: np.ndarray,
    lesion: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """Select the kidney component that contains, or is nearest to, one lesion."""
    labels, count = ndimage.label(organ, structure=ndimage.generate_binary_structure(3, 1))
    if count <= 1:
        return organ
    overlapping = labels[lesion]
    overlapping = overlapping[overlapping > 0]
    if overlapping.size:
        selected = int(np.bincount(overlapping).argmax())
        return labels == selected
    lesion_centroid = np.argwhere(lesion).mean(axis=0) * np.asarray(spacing)
    component_centroids = {
        label: np.argwhere(labels == label).mean(axis=0) * np.asarray(spacing)
        for label in range(1, count + 1)
    }
    selected = min(component_centroids, key=lambda label: np.linalg.norm(component_centroids[label] - lesion_centroid))
    return labels == selected


def growth_fact(case: TextCaseInput, lesion: np.ndarray) -> GrowthFact:
    lesion_slices = bounding_slices(lesion, case.spacing_mm)
    lesion_roi = lesion[lesion_slices]
    organ_roi = case.organ_mask[lesion_slices].astype(bool)
    total = max(int(lesion_roi.sum()), 1)
    intra = float(np.sum(lesion_roi & organ_roi) / total)
    extra_mask = lesion_roi & ~organ_roi
    extra = 1.0 - intra
    changed_fraction = None
    if case.original_ct is not None and np.any(extra_mask):
        edited_roi = case.edited_ct[lesion_slices]
        original_roi = case.original_ct[lesion_slices]
        changed_fraction = float(np.mean(np.abs(edited_roi[extra_mask] - original_roi[extra_mask]) >= 5.0))
    exophytic = intra >= 0.10 and extra >= 0.10
    reportable = exophytic and (changed_fraction is None or changed_fraction >= 0.50)
    return GrowthFact(round(intra, 4), round(extra, 4), exophytic, None if changed_fraction is None else round(changed_fraction, 4), reportable)


def change_fact(case: TextCaseInput, lesion: np.ndarray) -> ChangeFact:
    if case.original_ct is None:
        return ChangeFact(None, None, None, False)
    lesion_slices = bounding_slices(lesion, case.spacing_mm)
    lesion_roi = lesion[lesion_slices]
    change = case.edited_ct[lesion_slices][lesion_roi] - case.original_ct[lesion_slices][lesion_roi]
    return ChangeFact(
        round(float(np.median(np.abs(change))), 2),
        round(float(np.std(change)), 2),
        round(float(np.mean(np.abs(change) >= 5.0)), 4),
        True,
    )


def robust_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 10:
        return values
    low, high = np.percentile(values, [2, 98])
    trimmed = values[(values >= low) & (values <= high)]
    return trimmed if trimmed.size else values


def median_absolute_deviation(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)))


def percentile_range(values: np.ndarray) -> float:
    p10, p90 = np.percentile(values, [10, 90])
    return float(p90 - p10)


def histogram_entropy(values: np.ndarray, *, bin_width: float) -> float:
    minimum, maximum = float(np.min(values)), float(np.max(values))
    if math.isclose(minimum, maximum):
        return 0.0
    bins = max(2, int(math.ceil((maximum - minimum) / bin_width)) + 1)
    counts, _ = np.histogram(values, bins=bins, range=(minimum, maximum))
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def neighbor_contrast(ct: np.ndarray, mask: np.ndarray) -> float:
    differences: list[np.ndarray] = []
    for axis in range(3):
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis] = slice(0, -1)
        right[axis] = slice(1, None)
        pair_mask = mask[tuple(left)] & mask[tuple(right)]
        if np.any(pair_mask):
            differences.append(np.abs(ct[tuple(left)][pair_mask] - ct[tuple(right)][pair_mask]))
    return float(np.mean(np.concatenate(differences))) if differences else 0.0


def regional_median_range(ct: np.ndarray, mask: np.ndarray) -> float:
    coords = np.argwhere(mask)
    if coords.shape[0] < 64:
        return 0.0
    center = np.median(coords, axis=0)
    medians: list[float] = []
    for code in range(8):
        selected = np.ones(coords.shape[0], dtype=bool)
        for axis in range(3):
            selected &= coords[:, axis] >= center[axis] if code & (1 << axis) else coords[:, axis] < center[axis]
        region = coords[selected]
        if region.shape[0] >= 8:
            medians.append(float(np.median(ct[tuple(region.T)])))
    return max(medians) - min(medians) if len(medians) >= 2 else 0.0


def bounding_slices(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    margin_mm: float = 0.0,
) -> tuple[slice, slice, slice]:
    """Return a clipped physical-margin bounding box around a non-empty mask."""
    coords = np.argwhere(mask)
    if coords.size == 0:
        return tuple(slice(0, size) for size in mask.shape)  # type: ignore[return-value]
    margin = np.ceil(margin_mm / np.asarray(spacing, dtype=float)).astype(int)
    lower = np.maximum(coords.min(axis=0) - margin, 0)
    upper = np.minimum(coords.max(axis=0) + margin + 1, np.asarray(mask.shape))
    return tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))  # type: ignore[return-value]


def crop_to_anatomical_support(case: TextCaseInput) -> TextCaseInput:
    """Crop aligned inputs once before any connected-component or feature analysis."""
    support_masks = [case.organ_mask, case.lesion_mask, *case.liver_segment_masks.values(), *case.pancreas_subregion_masks.values()]
    nonempty_coordinates = [np.argwhere(mask) for mask in support_masks if np.any(mask)]
    if not nonempty_coordinates:
        return case
    lower = np.min(np.stack([coords.min(axis=0) for coords in nonempty_coordinates]), axis=0)
    upper = np.max(np.stack([coords.max(axis=0) for coords in nonempty_coordinates]), axis=0) + 1
    margin = np.ceil(2.0 / np.asarray(case.spacing_mm, dtype=float)).astype(int)
    lower = np.maximum(lower - margin, 0)
    upper = np.minimum(upper + margin, np.asarray(case.edited_ct.shape))
    slices = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
    metadata = {
        **case.metadata,
        "_anatomical_frame_shape": tuple(int(value) for value in case.edited_ct.shape),
        "_anatomical_crop_offset": tuple(int(value) for value in lower),
    }
    return replace(
        case,
        edited_ct=case.edited_ct[slices],
        lesion_mask=case.lesion_mask[slices],
        organ_mask=case.organ_mask[slices],
        original_ct=None if case.original_ct is None else case.original_ct[slices],
        liver_segment_masks={index: mask[slices] for index, mask in case.liver_segment_masks.items()},
        pancreas_subregion_masks={name: mask[slices] for name, mask in case.pancreas_subregion_masks.items()},
        lesion_evidence=tuple(replace(item, mask=item.mask[slices]) for item in case.lesion_evidence),
        source_annotation_mask=None if case.source_annotation_mask is None else case.source_annotation_mask[slices],
        metadata=metadata,
    )


def count_outside_organ(mask: np.ndarray, organ: np.ndarray, spacing: tuple[float, float, float]) -> int:
    if not np.any(mask):
        return 0
    slices = bounding_slices(mask, spacing)
    return int(np.sum(mask[slices].astype(bool) & ~organ[slices].astype(bool)))
