from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .schema import AbdomenSourceCase, LesionEvidence, MaskEvidence


DEFAULT_LESION_TERMS = ("tumor", "lesion", "cyst", "mass")


def compute_mask_evidence(
    source: AbdomenSourceCase,
    seg: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lesion_terms: tuple[str, ...] = DEFAULT_LESION_TERMS,
) -> MaskEvidence:
    """Compute deterministic evidence from a segmentation mask.

    This function deliberately accepts an already-loaded ndarray so tests and
    future dataset adapters can share the same evidence code.
    """
    if seg.ndim != 3:
        raise ValueError(f"Expected a 3D segmentation mask, got shape={seg.shape}")
    label_map = {int(k): str(v) for k, v in source.label_map.items()}
    organ_voxel_counts: dict[str, int] = {}
    lesions: list[LesionEvidence] = []

    for label_value, label_name in sorted(label_map.items()):
        mask = seg == label_value
        voxel_count = int(mask.sum())
        if voxel_count == 0:
            continue
        organ_voxel_counts[label_name] = voxel_count
        if not is_lesion_label(label_name, lesion_terms):
            continue
        for component_index, component in enumerate(connected_components(mask), start=1):
            lesions.append(
                lesion_evidence_from_component(
                    component,
                    label_value=label_value,
                    label_name=label_name,
                    primary_organ=source.primary_organ,
                    spacing_mm=spacing_mm,
                    lesion_id=f"{label_name}_{component_index:03d}",
                )
            )

    return MaskEvidence(
        case_id=source.case_id,
        source_dataset=source.source_dataset,
        primary_organ=source.primary_organ,
        spacing_mm=spacing_mm,
        lesions=lesions,
        organ_voxel_counts=organ_voxel_counts,
        metadata={
            "ct_path": source.ct_path,
            "seg_path": source.seg_path,
            "label_map": {str(k): v for k, v in label_map.items()},
            **source.metadata,
        },
    )


def load_nifti_array(path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a NIfTI volume if nibabel is installed.

    Kept optional so mmc_ct can be imported in lightweight test environments.
    """
    try:
        import nibabel as nib  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("nibabel is required to load NIfTI files") from exc
    image = nib.load(path)
    data = np.asanyarray(image.dataobj)
    zooms = image.header.get_zooms()[:3]
    spacing = tuple(float(v) for v in zooms)
    return data, spacing  # type: ignore[return-value]


def canonicalize_nifti_pair(ct_image: Any, seg_image: Any) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], tuple[str, str, str]]:
    """Return a geometrically aligned CT/segmentation pair in canonical RAS orientation."""
    try:
        import nibabel as nib  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("nibabel is required to canonicalize NIfTI files") from exc
    if ct_image.shape[:3] != seg_image.shape[:3] or not np.allclose(ct_image.affine, seg_image.affine, atol=1e-4):
        raise ValueError("CT and segmentation must have matching shapes and affines before canonicalization")
    canonical_ct = nib.as_closest_canonical(ct_image)
    canonical_seg = nib.as_closest_canonical(seg_image)
    orientation = tuple(str(value) for value in nib.aff2axcodes(canonical_seg.affine))
    spacing = tuple(float(value) for value in canonical_seg.header.get_zooms()[:3])
    return (
        np.asanyarray(canonical_ct.dataobj),
        np.asanyarray(canonical_seg.dataobj).astype(np.int16),
        spacing,  # type: ignore[arg-type]
        orientation,  # type: ignore[arg-type]
    )


def is_lesion_label(label_name: str, lesion_terms: tuple[str, ...]) -> bool:
    lowered = label_name.lower()
    return any(term in lowered for term in lesion_terms)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    scipy_components = connected_components_with_scipy(mask)
    if scipy_components is not None:
        return scipy_components

    visited = np.zeros(mask.shape, dtype=bool)
    components: list[np.ndarray] = []
    coords = np.argwhere(mask)
    for coord in coords:
        x, y, z = (int(v) for v in coord)
        if visited[x, y, z]:
            continue
        component = np.zeros(mask.shape, dtype=bool)
        queue: deque[tuple[int, int, int]] = deque([(x, y, z)])
        visited[x, y, z] = True
        while queue:
            cx, cy, cz = queue.popleft()
            component[cx, cy, cz] = True
            for nx, ny, nz in neighbors6(cx, cy, cz, mask.shape):
                if visited[nx, ny, nz] or not mask[nx, ny, nz]:
                    continue
                visited[nx, ny, nz] = True
                queue.append((nx, ny, nz))
        components.append(component)
    return components


def connected_components_with_scipy(mask: np.ndarray) -> list[np.ndarray] | None:
    try:
        from scipy import ndimage  # type: ignore
    except ImportError:  # pragma: no cover - depends on environment
        return None

    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    labeled, count = ndimage.label(mask, structure=structure)
    return [labeled == index for index in range(1, count + 1)]


def neighbors6(x: int, y: int, z: int, shape: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for dx, dy, dz in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
        nx, ny, nz = x + dx, y + dy, z + dz
        if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
            out.append((nx, ny, nz))
    return out


def lesion_evidence_from_component(
    component: np.ndarray,
    *,
    label_value: int,
    label_name: str,
    primary_organ: str,
    spacing_mm: tuple[float, float, float],
    lesion_id: str,
) -> LesionEvidence:
    coords = np.argwhere(component)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    centroid = coords.mean(axis=0)
    extents_mm = (maxs - mins) * np.asarray(spacing_mm)
    voxel_volume_ml = float(np.prod(spacing_mm)) / 1000.0
    return LesionEvidence(
        lesion_id=lesion_id,
        label_value=label_value,
        lesion_type=label_name,
        organ=primary_organ,
        voxel_count=int(component.sum()),
        volume_ml=round(float(component.sum()) * voxel_volume_ml, 3),
        max_diameter_mm=round(float(extents_mm.max()), 1),
        centroid_voxel=tuple(round(float(v), 2) for v in centroid),  # type: ignore[assignment]
        bbox_voxel=tuple(int(v) for v in [*mins, *maxs]),  # type: ignore[assignment]
        laterality=infer_laterality(primary_organ, centroid_x=float(centroid[0]), width=component.shape[0]),
    )


def infer_laterality(primary_organ: str, *, centroid_x: float, width: int) -> str | None:
    organ = primary_organ.lower()
    if organ not in {"kidney", "renal"}:
        return None
    return "left" if centroid_x < width / 2 else "right"


def evidence_from_source_nifti(source: AbdomenSourceCase) -> MaskEvidence:
    try:
        import nibabel as nib  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("nibabel is required to load NIfTI files") from exc
    ct_image = nib.load(source.ct_path)
    seg_image = nib.load(source.seg_path)
    _, seg, spacing, orientation = canonicalize_nifti_pair(ct_image, seg_image)
    evidence = compute_mask_evidence(source, seg, spacing_mm=spacing)
    evidence.metadata["canonical_orientation"] = list(orientation)
    evidence.metadata["geometry_validated"] = True
    return evidence
