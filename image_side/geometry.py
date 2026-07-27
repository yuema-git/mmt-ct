from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class RoiPlacement:
    volume_slices: tuple[slice, slice, slice]
    roi_slices: tuple[slice, slice, slice]
    seed_in_roi: tuple[int, int, int]


def extract_roi(array: np.ndarray, center: tuple[int, int, int], shape: tuple[int, int, int], fill: float = 0) -> tuple[np.ndarray, RoiPlacement]:
    output = np.full(shape, fill, dtype=array.dtype)
    volume_slices = []
    roi_slices = []
    seed_in_roi = []
    for axis, (coordinate, roi_size, volume_size) in enumerate(zip(center, shape, array.shape)):
        desired_start = coordinate - roi_size // 2
        volume_start = max(0, desired_start)
        volume_stop = min(volume_size, desired_start + roi_size)
        roi_start = volume_start - desired_start
        roi_stop = roi_start + volume_stop - volume_start
        volume_slices.append(slice(volume_start, volume_stop))
        roi_slices.append(slice(roi_start, roi_stop))
        seed_in_roi.append(coordinate - volume_start + roi_start)
    placement = RoiPlacement(tuple(volume_slices), tuple(roi_slices), tuple(seed_in_roi))
    output[placement.roi_slices] = array[placement.volume_slices]
    return output, placement


def condition_mask(
    organ_roi: np.ndarray,
    center: tuple[int, int, int],
    target_diameter_mm: float,
    spacing_mm: tuple[float, float, float],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factors = rng.uniform(0.82, 1.0, size=3)
    factors[int(rng.integers(0, 3))] = 1.0
    radii_mm = target_diameter_mm * factors / 2.0
    grids = np.ogrid[tuple(slice(0, size) for size in organ_roi.shape)]
    distance = sum(((grid - center[axis]) * spacing_mm[axis] / max(radii_mm[axis], 1e-3)) ** 2 for axis, grid in enumerate(grids))
    lesion = np.asarray(distance <= 1.0) & organ_roi.astype(bool)
    if not lesion[center]:
        raise ValueError("planned_seed_not_inside_condition_mask")
    return largest_seed_component(lesion, center)


def largest_seed_component(mask: np.ndarray, seed: tuple[int, int, int]) -> np.ndarray:
    labels, _ = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    label = int(labels[seed])
    if label == 0:
        raise ValueError("empty_seed_component")
    return labels == label


def alpha_from_mask(mask: np.ndarray, spacing_mm: tuple[float, float, float], sigma_mm: float) -> np.ndarray:
    sigma = tuple(sigma_mm / value for value in spacing_mm)
    alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=sigma)
    alpha[mask] = np.maximum(alpha[mask], 0.98)
    alpha[alpha < 0.01] = 0.0
    return np.clip(alpha, 0.0, 1.0)

