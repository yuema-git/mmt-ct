from __future__ import annotations

import copy
import hashlib
import re
import shutil
from pathlib import Path
from typing import Any


VOLUME_FIELDS = (
    ("volume_path", "volume_sha256"),
    ("original_volume_path", "original_volume_sha256"),
    ("edited_volume_path", "edited_volume_sha256"),
)


def package_benchmark_rows(
    rows: list[dict[str, Any]],
    output_path: str | Path,
    *,
    source_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Copy authoritative NIfTI volumes beside JSONL and rewrite paths portably."""
    output = Path(output_path).resolve()
    package_root = output.parent
    volumes_root = package_root / "volumes"
    volumes_root.mkdir(parents=True, exist_ok=True)
    lookup_root = Path(source_root).resolve() if source_root is not None else Path.cwd().resolve()
    packaged = copy.deepcopy(rows)
    copied: dict[tuple[str, str], tuple[str, str]] = {}

    for row in packaged:
        if not row.get("volume_path"):
            raise ValueError(f"benchmark_case_missing_model_volume:{row.get('sample_id')}")
        for path_field, hash_field in VOLUME_FIELDS:
            raw_path = row.get(path_field)
            if raw_path is None:
                continue
            source = Path(str(raw_path))
            source = source.resolve() if source.is_absolute() else (lookup_root / source).resolve()
            if not source.is_file():
                raise ValueError(f"benchmark_volume_not_found:{row.get('sample_id')}:{raw_path}")
            if not source.name.lower().endswith((".nii", ".nii.gz")):
                raise ValueError(f"benchmark_volume_must_be_nifti:{row.get('sample_id')}:{raw_path}")
            digest = sha256_file(source)
            expected = row.get(hash_field)
            if not expected or digest != expected:
                raise ValueError(f"benchmark_volume_hash_mismatch:{row.get('sample_id')}:{raw_path}")
            cache_key = str(source), digest
            if cache_key not in copied:
                case_id = safe_name(str(row.get("source_case_id") or row.get("case_id") or "case"))
                suffix = ".nii.gz" if source.name.lower().endswith(".nii.gz") else ".nii"
                destination = volumes_root / f"{case_id}_{path_field}_{digest[:12]}{suffix}"
                if source != destination:
                    shutil.copy2(source, destination)
                relative = destination.relative_to(package_root).as_posix()
                copied[cache_key] = relative, digest
            relative, digest = copied[cache_key]
            row[path_field] = relative
            row[hash_field] = digest
        source_facts = (row.get("metadata") or {}).get("source_facts")
        if isinstance(source_facts, dict):
            source_facts["volume_path"] = row.get("original_volume_path") or row.get("volume_path")
            source_facts["volume_sha256"] = row.get("original_volume_sha256") or row.get("volume_sha256")
    return packaged


def safe_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return normalized or "case"


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
