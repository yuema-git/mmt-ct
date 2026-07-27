from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


DIFFTUMOR_HU_WINDOW = (-175.0, 250.0)


@dataclass(frozen=True)
class SourceTissueAssessment:
    passed: bool
    failures: tuple[str, ...]
    metrics: dict[str, float]


def assess_source_tissue(ct_hu: np.ndarray, mask: np.ndarray) -> SourceTissueAssessment:
    """Assess whether a proposed edit region is credible source parenchyma."""
    values = np.asarray(ct_hu)[np.asarray(mask, dtype=bool)]
    if values.size < 16 or not np.isfinite(values).all():
        return SourceTissueAssessment(False, ("insufficient_source_tissue_support",), {
            "source_tissue_voxel_count": float(values.size),
        })

    low, high = DIFFTUMOR_HU_WINDOW
    outside_fraction = float(np.mean((values < low) | (values > high)))
    low_fraction = float(np.mean(values < -100.0))
    high_fraction = float(np.mean(values > 250.0))
    p05, p50, p95 = (float(value) for value in np.percentile(values, [5, 50, 95]))
    robust_range = p95 - p05
    std = float(np.std(values))
    metrics = {
        "source_tissue_voxel_count": float(values.size),
        "source_training_window_outlier_fraction": outside_fraction,
        "source_low_hu_fraction": low_fraction,
        "source_high_hu_fraction": high_fraction,
        "source_tissue_p05_hu": p05,
        "source_tissue_median_hu": p50,
        "source_tissue_p95_hu": p95,
        "source_tissue_robust_range_hu": robust_range,
        "source_tissue_std_hu": std,
    }
    failures: list[str] = []
    if outside_fraction > 0.05:
        failures.append("source_tissue_outside_difftumor_window")
    if low_fraction > 0.05:
        failures.append("source_tissue_air_or_fat_contamination")
    if high_fraction > 0.05:
        failures.append("source_tissue_high_density_contamination")
    if robust_range > 250.0 or std > 120.0:
        failures.append("source_tissue_heterogeneity_implausible")
    return SourceTissueAssessment(not failures, tuple(failures), metrics)


def seed_neighborhood_mask(
    shape: tuple[int, int, int],
    seed_voxel: tuple[int, int, int],
    target_diameter_mm: float,
    spacing_mm: tuple[float, float, float],
) -> np.ndarray:
    """Return the physical spherical neighborhood that a proposed lesion will occupy."""
    bounds, local = _seed_neighborhood(shape, seed_voxel, target_diameter_mm, spacing_mm)
    result = np.zeros(shape, dtype=bool)
    result[bounds] = local
    return result


def assess_seed_neighborhood(
    ct_hu: np.ndarray,
    organ_mask: np.ndarray,
    seed_voxel: tuple[int, int, int],
    target_diameter_mm: float,
    spacing_mm: tuple[float, float, float],
) -> tuple[SourceTissueAssessment, float]:
    """Assess a seed using only its small physical neighborhood, not a full-volume copy."""
    bounds, local = _seed_neighborhood(ct_hu.shape, seed_voxel, target_diameter_mm, spacing_mm)
    local_organ = np.asarray(organ_mask[bounds], dtype=bool)
    coverage = float(np.mean(local_organ[local]))
    assessment = assess_source_tissue(ct_hu[bounds], local & local_organ)
    return assessment, coverage


def _seed_neighborhood(
    shape: tuple[int, int, int],
    seed_voxel: tuple[int, int, int],
    target_diameter_mm: float,
    spacing_mm: tuple[float, float, float],
) -> tuple[tuple[slice, slice, slice], np.ndarray]:
    radius_mm = max(float(target_diameter_mm) / 2.0, 2.0)
    bounds = []
    for axis in range(3):
        radius_voxels = int(np.ceil(radius_mm / float(spacing_mm[axis])))
        start = max(0, int(seed_voxel[axis]) - radius_voxels)
        stop = min(int(shape[axis]), int(seed_voxel[axis]) + radius_voxels + 1)
        bounds.append(slice(start, stop))
    local_shape = tuple(value.stop - value.start for value in bounds)
    coordinates = np.ogrid[tuple(slice(0, size) for size in local_shape)]
    squared_distance = np.zeros(local_shape, dtype=np.float32)
    for axis, coordinate in enumerate(coordinates):
        center = int(seed_voxel[axis]) - bounds[axis].start
        squared_distance += ((coordinate - center) * float(spacing_mm[axis])) ** 2
    local = squared_distance <= radius_mm**2
    return tuple(bounds), local


def suggest_safe_seed(
    ct_hu: np.ndarray,
    organ_mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    target_diameter_mm: float,
    *,
    max_candidates: int = 256,
) -> tuple[tuple[int, int, int], SourceTissueAssessment, float]:
    """Choose a deep intraparenchymal seed whose planned region is clean tissue."""
    ct = np.asarray(ct_hu)
    organ = np.asarray(organ_mask, dtype=bool)
    if ct.ndim != 3 or organ.shape != ct.shape or not organ.any() or not np.isfinite(ct).all():
        raise ValueError("invalid_ct_or_organ_mask_for_seed_suggestion")
    if len(spacing_mm) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing_mm):
        raise ValueError("invalid_spacing_for_seed_suggestion")
    if not np.isfinite(target_diameter_mm) or target_diameter_mm <= 0:
        raise ValueError("invalid_target_diameter_for_seed_suggestion")

    depth = ndimage.distance_transform_edt(organ, sampling=spacing_mm)
    remaining = depth
    for _ in range(max_candidates):
        flat_index = int(np.argmax(remaining))
        depth_mm = float(remaining.flat[flat_index])
        if depth_mm <= 0.0:
            break
        seed = tuple(int(value) for value in np.unravel_index(flat_index, remaining.shape))
        assessment, organ_coverage = assess_seed_neighborhood(ct, organ, seed, target_diameter_mm, spacing_mm)
        if organ_coverage >= 0.85 and assessment.passed:
            metrics = {**assessment.metrics, "seed_organ_coverage": organ_coverage, "seed_depth_mm": depth_mm}
            return seed, SourceTissueAssessment(True, (), metrics), depth_mm
        suppression_bounds, suppression = _seed_neighborhood(ct.shape, seed, target_diameter_mm * 2.0, spacing_mm)
        local_remaining = remaining[suppression_bounds]
        local_remaining[suppression] = 0.0
    raise ValueError("no_safe_intraparenchymal_seed_found")
