from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np


DEFAULT_RENDER_SPEC: dict[str, Any] = {
    "version": "abdomen_ct_render_v1",
    "orientation": "axial",
    "window_center": 40.0,
    "window_width": 400.0,
    "slice_count": 5,
    "selection_policy": "uniform_full_volume",
    "output_size": [512, 512],
    "montage_layout": [1, 5],
    "resize_interpolation": "nearest",
    "intensity_encoding": "uint8_png",
}
IMAGE_CONFLICT_RENDER_SPEC: dict[str, Any] = {
    **DEFAULT_RENDER_SPEC,
    "version": "abdomen_ct_render_v2",
    "selection_policy": "private_target_lesion_with_organ_context",
}
RENDERER_IMPLEMENTATION_VERSION = "abdomen_ct_render_v2.0.0"


def model_input_from_row(
    row: dict[str, Any],
    benchmark_root: str | Path,
    *,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the row volume, render it uniformly, and expose no audit/gold data."""
    root = Path(benchmark_root).resolve()
    raw_volume = str(row.get("volume_path") or "")
    expected_hash = str(row.get("volume_sha256") or "")
    report = str(row.get("candidate_report") or "").strip()
    question = str(row.get("question") or "").strip()
    if not raw_volume:
        raise ValueError(f"model_input_missing_volume:{row.get('sample_id')}")
    if not report:
        raise ValueError(f"model_input_missing_candidate_report:{row.get('sample_id')}")
    if not question:
        raise ValueError(f"model_input_missing_question:{row.get('sample_id')}")
    if row.get("subset") == "ImageConflictSet" and (
        raw_volume != str(row.get("edited_volume_path") or "")
        or expected_hash != str(row.get("edited_volume_sha256") or "")
    ):
        raise ValueError(f"model_input_image_conflict_volume_is_not_edited_volume:{row.get('sample_id')}")

    volume_path = resolve_inside(root, raw_volume, code="model_input_volume_escapes_benchmark_root")
    if not volume_path.is_file():
        raise ValueError(f"model_input_volume_not_found:{raw_volume}")
    digest = sha256_file(volume_path)
    if not expected_hash or digest != expected_hash:
        raise ValueError(f"model_input_volume_hash_mismatch:{raw_volume}")
    spec = validate_render_spec(row.get("render_spec"))
    private_render_plan = None
    if spec == IMAGE_CONFLICT_RENDER_SPEC:
        private_render_plan = validate_private_render_plan(row.get("private_render_plan"), spec)
    elif row.get("private_render_plan") is not None:
        raise ValueError("model_input_unexpected_private_render_plan")
    cache = Path(cache_root).resolve() if cache_root is not None else root / ".render_cache"
    cache.mkdir(parents=True, exist_ok=True)
    rendered = render_volume_to_png(volume_path, digest, spec, cache, private_render_plan=private_render_plan)
    return {
        "image_paths": [str(rendered)],
        "candidate_report": report,
        "question": question,
    }


def validate_render_spec(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("model_input_missing_render_spec")
    spec = dict(value)
    if spec not in (DEFAULT_RENDER_SPEC, IMAGE_CONFLICT_RENDER_SPEC):
        raise ValueError(f"unsupported_render_spec:{spec}")
    return spec


def validate_private_render_plan(value: Any, spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("model_input_missing_private_render_plan")
    required = {"version", "slice_indices", "target_visible_slice_indices", "selection_basis", "target_mask_sha256"}
    if set(value) != required or value.get("version") != "private_render_plan_v1":
        raise ValueError("model_input_invalid_private_render_plan")
    indices = value.get("slice_indices")
    visible = value.get("target_visible_slice_indices")
    if (
        not isinstance(indices, list)
        or len(indices) != int(spec["slice_count"])
        or not all(isinstance(index, int) and index >= 0 for index in indices)
        or indices != sorted(set(indices))
        or not isinstance(visible, list)
        or not visible
        or not all(isinstance(index, int) and index in indices for index in visible)
        or value.get("selection_basis") != "private_target_lesion_and_organ_context"
        or not isinstance(value.get("target_mask_sha256"), str)
        or len(value["target_mask_sha256"]) != 64
    ):
        raise ValueError("model_input_invalid_private_render_plan")
    return dict(value)


def build_private_render_plan(
    target_lesion_mask: np.ndarray,
    organ_mask: np.ndarray,
    *,
    slice_count: int,
    target_mask_sha256: str,
) -> dict[str, Any]:
    target = np.asarray(target_lesion_mask, dtype=bool)
    organ = np.asarray(organ_mask, dtype=bool)
    if target.ndim != 3 or target.shape != organ.shape or not np.any(target) or not np.any(organ):
        raise ValueError("private_render_plan_requires_aligned_nonempty_masks")
    if slice_count <= 0 or target.shape[2] < slice_count:
        raise ValueError("private_render_plan_insufficient_volume_depth")
    target_counts = np.count_nonzero(target, axis=(0, 1))
    target_index = int(np.argmax(target_counts))
    organ_indices = np.flatnonzero(np.any(organ, axis=(0, 1)))
    low, high = int(organ_indices[0]), int(organ_indices[-1])
    if high - low + 1 < slice_count:
        low = max(0, target_index - slice_count // 2)
        high = min(target.shape[2] - 1, low + slice_count - 1)
        low = max(0, high - slice_count + 1)
    indices = sorted(set(int(value) for value in np.rint(np.linspace(low, high, slice_count))))
    if len(indices) != slice_count:
        candidates = sorted(range(low, high + 1), key=lambda value: (abs(value - target_index), value))
        indices = sorted(candidates[:slice_count])
    if target_index not in indices:
        replacement = min(range(len(indices)), key=lambda index: (abs(indices[index] - target_index), index))
        indices[replacement] = target_index
        indices = sorted(indices)
    visible = [index for index in indices if int(target_counts[index]) > 0]
    if not visible:
        raise ValueError("private_render_plan_target_not_visible")
    return {
        "version": "private_render_plan_v1",
        "slice_indices": indices,
        "target_visible_slice_indices": visible,
        "selection_basis": "private_target_lesion_and_organ_context",
        "target_mask_sha256": target_mask_sha256,
    }


def render_volume_to_png(
    volume_path: Path,
    volume_hash: str,
    spec: dict[str, Any],
    cache_root: Path,
    *,
    private_render_plan: dict[str, Any] | None = None,
) -> Path:
    try:
        import nibabel as nib
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("nibabel and Pillow are required for benchmark rendering") from exc
    render_identity = {"render_spec": spec, "private_render_plan": private_render_plan}
    spec_hash = hashlib.sha256(json.dumps(render_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    output = cache_root / f"{volume_hash[:20]}_{spec_hash}.png"
    metadata_path = output.with_suffix(".json")
    expected_metadata = {
        "renderer_implementation_version": RENDERER_IMPLEMENTATION_VERSION,
        "volume_sha256": volume_hash,
        "render_spec": spec,
        "render_spec_sha256": spec_hash,
        "private_render_plan": private_render_plan,
    }
    if valid_render_cache(output, metadata_path, expected_metadata):
        return output
    image = nib.as_closest_canonical(nib.load(str(volume_path)))
    ct = np.asarray(image.dataobj, dtype=np.float32)
    if ct.ndim != 3 or not np.isfinite(ct).all():
        raise ValueError(f"model_input_invalid_ct_volume:{volume_path}")
    indices = (
        np.asarray(private_render_plan["slice_indices"], dtype=int)
        if private_render_plan is not None
        else np.rint(np.linspace(0, ct.shape[2] - 1, int(spec["slice_count"]))).astype(int)
    )
    if np.any(indices < 0) or np.any(indices >= ct.shape[2]):
        raise ValueError(f"model_input_render_plan_outside_volume:{volume_path}")
    low = float(spec["window_center"]) - float(spec["window_width"]) / 2.0
    high = float(spec["window_center"]) + float(spec["window_width"]) / 2.0
    tiles = []
    output_width, output_height = (int(value) for value in spec["output_size"])
    for index in indices:
        gray = np.clip((ct[:, :, int(index)] - low) / (high - low), 0.0, 1.0)
        gray8 = np.rot90((gray * 255.0).round().astype(np.uint8))
        tiles.append(resize_nearest(gray8, output_height, output_width))
    montage = np.concatenate(tiles, axis=1)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    Image.fromarray(montage, mode="L").save(temporary, format="PNG", compress_level=9, optimize=False)
    temporary.replace(output)
    metadata = {
        **expected_metadata,
        "canonical_volume_shape": [int(value) for value in ct.shape],
        "slice_indices": [int(value) for value in indices],
        "png_sha256": sha256_file(output),
        "png_size": [int(montage.shape[1]), int(montage.shape[0])],
        "png_mode": "L",
    }
    temporary_metadata = metadata_path.with_name(f".{metadata_path.name}.{uuid.uuid4().hex}.tmp")
    temporary_metadata.write_text(json.dumps(metadata, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    temporary_metadata.replace(metadata_path)
    return output


def resize_nearest(image: np.ndarray, output_height: int, output_width: int) -> np.ndarray:
    if image.ndim != 2 or output_height <= 0 or output_width <= 0:
        raise ValueError("model_input_invalid_render_dimensions")
    rows = np.rint(np.linspace(0, image.shape[0] - 1, output_height)).astype(int)
    columns = np.rint(np.linspace(0, image.shape[1] - 1, output_width)).astype(int)
    return image[np.ix_(rows, columns)]


def valid_render_cache(output: Path, metadata_path: Path, expected: dict[str, Any]) -> bool:
    if not output.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if any(metadata.get(key) != value for key, value in expected.items()):
        return False
    slice_indices = metadata.get("slice_indices")
    canonical_shape = metadata.get("canonical_volume_shape")
    if (
        not isinstance(slice_indices, list)
        or len(slice_indices) != int(expected["render_spec"]["slice_count"])
        or not all(isinstance(value, int) for value in slice_indices)
        or not isinstance(canonical_shape, list)
        or len(canonical_shape) != 3
        or not all(isinstance(value, int) and value > 0 for value in canonical_shape)
        or any(value < 0 or value >= canonical_shape[2] for value in slice_indices)
    ):
        return False
    digest = metadata.get("png_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or sha256_file(output) != digest:
        return False
    try:
        from PIL import Image

        with Image.open(output) as image:
            return list(image.size) == metadata.get("png_size") and image.mode == metadata.get("png_mode") == "L"
    except (ImportError, OSError):
        return False


def resolve_inside(root: Path, raw_path: str, *, code: str) -> Path:
    path = (root / raw_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{code}:{raw_path}") from exc
    return path


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
