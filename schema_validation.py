from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SCHEMA_BY_SUBSET = {
    "ImageConflictSet": "image_conflict_row.schema.json",
    "CleanSet": "text_benchmark_row.schema.json",
    "TextConflictSet": "text_benchmark_row.schema.json",
    "NearHardNegativeSet": "text_benchmark_row.schema.json",
}


def validate_benchmark_rows_schema(rows: list[dict[str, Any]]) -> None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:  # pragma: no cover - environment setup failure
        raise RuntimeError("jsonschema is required for benchmark serialization") from exc
    schema_root = Path(__file__).resolve().parent / "schemas"
    validators: dict[str, Any] = {}
    for index, row in enumerate(rows):
        subset = str(row.get("subset") or "")
        schema_name = SCHEMA_BY_SUBSET.get(subset)
        if schema_name is None:
            raise ValueError(f"benchmark_schema_unknown_subset:{index}:{subset}")
        if schema_name not in validators:
            schema = json.loads((schema_root / schema_name).read_text(encoding="utf-8"))
            Draft202012Validator.check_schema(schema)
            validators[schema_name] = Draft202012Validator(schema)
        errors = sorted(validators[schema_name].iter_errors(row), key=lambda error: list(error.absolute_path))
        if errors:
            error = errors[0]
            location = ".".join(str(value) for value in error.absolute_path) or "<row>"
            raise ValueError(
                f"benchmark_schema_validation_failed:{row.get('sample_id')}:{location}:{error.message}"
            )
