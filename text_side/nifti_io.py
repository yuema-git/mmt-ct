from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .anatomical_regions import (
    PANCREAS_SUBREGIONS,
    require_complete_liver_segments,
    require_complete_pancreas_subregions,
)
from .schema import (
    ChangeFact,
    TextCaseInput,
    DensityFact,
    GrowthFact,
    LesionFact,
    LesionEvidence,
    LocationFact,
    StructuredClaim,
    TextCaseResult,
    TextureFact,
    ValidationIssue,
    ValidationResult,
)


def load_text_case_input(
    *,
    case_id: str,
    organ: str,
    edited_ct_path: str,
    organ_mask_path: str,
    lesion_mask_path: str | None = None,
    original_ct_path: str | None = None,
    liver_segments_dir: str | None = None,
    pancreas_subregions_dir: str | None = None,
    phase: str = "unknown",
    laterality: str | None = None,
    finding: str = "nodule",
    lesion_label: int | None = None,
    organ_labels: tuple[int, ...] | None = None,
    source_annotation_path: str | None = None,
    source_label_findings: dict[int, str] | None = None,
    generated_lesion_mask_path: str | None = None,
    generated_finding: str = "nodule",
) -> TextCaseInput:
    reference, edited = load_canonical(edited_ct_path, mask=False)
    _, organ_values = load_canonical(organ_mask_path, mask=False, reference=reference)
    organ_mask = np.isin(organ_values, organ_labels) if organ_labels else organ_values > 0
    if source_annotation_path is not None:
        _, source_values = load_canonical(source_annotation_path, mask=False, reference=reference)
        generated = None
        if generated_lesion_mask_path is not None:
            _, generated_values = load_canonical(generated_lesion_mask_path, mask=False, reference=reference)
            generated = generated_values > 0
        lesion, organ_mask, evidence, source_lesion = build_complete_lesion_evidence(
            source_values=source_values,
            organ_values=organ_values,
            organ_labels=organ_labels,
            source_label_findings=dict(source_label_findings or {}),
            generated_lesion_mask=generated,
            generated_finding=generated_finding,
        )
        finding = generated_finding
    elif lesion_mask_path is not None:
        _, lesion_values = load_canonical(lesion_mask_path, mask=False, reference=reference)
        lesion = lesion_values == lesion_label if lesion_label is not None else lesion_values > 0
    else:
        raise ValueError("complete_text_input_requires_source_annotation")
    original = None
    if original_ct_path:
        _, original = load_canonical(original_ct_path, mask=False, reference=reference)
    segments = {}
    if liver_segments_dir:
        root = require_complete_liver_segments(liver_segments_dir)
        for index in range(1, 9):
            path = root / f"liver_segment_{index}.nii.gz"
            _, segments[index] = load_canonical(str(path), mask=True, reference=reference)
    pancreas_subregions = {}
    if pancreas_subregions_dir:
        root = require_complete_pancreas_subregions(pancreas_subregions_dir)
        for region in PANCREAS_SUBREGIONS:
            path = root / f"pancreas_{region}.nii.gz"
            _, pancreas_subregions[region] = load_canonical(str(path), mask=True, reference=reference)
    spacing = tuple(float(value) for value in reference.header.get_zooms()[:3])
    volume_path = str(Path(edited_ct_path).resolve())
    evidence_metadata: dict[str, Any] = {"evidence_mode": "legacy"}
    if source_annotation_path is not None:
        source_path = Path(source_annotation_path).resolve()
        evidence_metadata = {
            "evidence_mode": "complete",
            "source_annotation_path": str(source_path),
            "source_annotation_sha256": sha256_file(source_path),
            "source_label_findings": {str(key): value for key, value in sorted((source_label_findings or {}).items())},
        }
        if generated_lesion_mask_path is not None:
            generated_path = Path(generated_lesion_mask_path).resolve()
            evidence_metadata.update({
                "generated_lesion_mask_path": str(generated_path),
                "generated_lesion_mask_sha256": sha256_file(generated_path),
                "generated_finding": generated_finding,
            })
    return TextCaseInput(
        case_id, organ, edited, lesion, organ_mask, spacing, original, phase, laterality, finding, segments, pancreas_subregions,
        metadata={
            "ras_affine": reference.affine.tolist(),
            "volume_path": volume_path,
            "volume_sha256": sha256_file(Path(volume_path)),
            "liver_segments_dir": None if not segments else str(Path(liver_segments_dir).resolve()),
            "pancreas_subregions_dir": None if not pancreas_subregions else str(Path(pancreas_subregions_dir).resolve()),
            **evidence_metadata,
        },
        lesion_evidence=tuple(evidence) if source_annotation_path is not None else (),
        source_annotation_mask=source_lesion if source_annotation_path is not None else None,
    )


def build_complete_lesion_evidence(
    *,
    source_values: np.ndarray,
    organ_values: np.ndarray,
    organ_labels: tuple[int, ...] | None,
    source_label_findings: dict[int, str],
    generated_lesion_mask: np.ndarray | None = None,
    generated_finding: str = "nodule",
) -> tuple[np.ndarray, np.ndarray, list[LesionEvidence], np.ndarray]:
    if source_values.shape != organ_values.shape:
        raise ValueError("source_annotation_and_organ_mask_shape_mismatch")
    mappings = dict(source_label_findings)
    allowed_findings = {"nodule", "cystic lesion", "cystic focus"}
    invalid_mappings = {label: value for label, value in mappings.items() if label <= 0 or value not in allowed_findings}
    if invalid_mappings or generated_finding not in allowed_findings:
        raise ValueError(f"invalid_lesion_finding_mapping:{invalid_mappings or generated_finding}")
    observed = {int(value) for value in np.unique(source_values) if int(value) != 0}
    known_organ_labels = set(organ_labels or ())
    unknown = sorted(observed - known_organ_labels - set(mappings))
    if unknown:
        raise ValueError(f"unmapped_source_lesion_labels:{unknown}")
    source_lesion = np.isin(source_values, tuple(mappings)) if mappings else np.zeros(source_values.shape, dtype=bool)
    evidence = [
        LesionEvidence(
            evidence_id=f"source_label_{label}",
            mask=source_values == label,
            finding=source_finding,
            provenance="source_annotation",
            source_label=label,
        )
        for label, source_finding in sorted(mappings.items())
        if np.any(source_values == label)
    ]
    lesion = source_lesion.copy()
    organ_mask = np.isin(organ_values, organ_labels) if organ_labels else organ_values > 0
    organ_mask |= source_lesion
    if generated_lesion_mask is not None:
        generated = np.asarray(generated_lesion_mask, dtype=bool)
        if generated.shape != source_values.shape:
            raise ValueError("generated_lesion_and_source_annotation_shape_mismatch")
        if np.any(source_lesion & generated):
            raise ValueError("generated_lesion_overlaps_source_lesion")
        lesion |= generated
        if np.any(generated):
            evidence.append(LesionEvidence("generated_lesion", generated, generated_finding, "difftumor_generated"))
    return lesion, organ_mask, evidence, source_lesion


def load_canonical(path: str, *, mask: bool, reference: Any | None = None) -> tuple[Any, np.ndarray]:
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("nibabel is required for NIfTI text-side analysis") from exc
    image = nib.as_closest_canonical(nib.load(path))
    if reference is not None and (image.shape[:3] != reference.shape[:3] or not np.allclose(image.affine, reference.affine, atol=1e-4)):
        raise ValueError(f"NIfTI geometry mismatch: {path}")
    data = np.asanyarray(image.dataobj)
    return image, data > 0 if mask else data.astype(np.float32)


def result_from_dict(row: dict[str, Any]) -> TextCaseResult:
    lesions = []
    for item in row.get("lesions", []):
        lesions.append(
            LesionFact(
                item["lesion_id"],
                item["organ"],
                item["max_diameter_mm"],
                item["volume_ml"],
                LocationFact(**item["location"]),
                DensityFact(**item["density"]),
                TextureFact(**item["texture"]),
                GrowthFact(**item["growth"]),
                ChangeFact(**item["actual_change"]),
                item.get("finding", "nodule"),
                item.get("provenance", "legacy_caller"),
                item.get("source_label"),
                item.get("evidence_id"),
            )
        )
    claims = [StructuredClaim(**item) for item in row.get("claims", [])]
    issues = [ValidationIssue(**item) for item in row.get("validation", {}).get("issues", [])]
    validation = ValidationResult(row.get("validation", {}).get("passed", False), issues)
    return TextCaseResult(
        case_id=row["case_id"], organ=row["organ"], lesions=lesions, claims=claims,
        report=row["report"], validation=validation,
        version=row.get("version", "text_side_v2.0.0"),
        report_source=row.get("report_source", "deterministic_baseline"),
        report_provenance=dict(row.get("report_provenance") or {}),
        volume_path=None if row.get("volume_path") is None else str(row.get("volume_path")),
        volume_sha256=None if row.get("volume_sha256") is None else str(row.get("volume_sha256")),
        image_array_sha256=str(row.get("image_array_sha256") or ""),
        evidence_manifest=list(row.get("evidence_manifest") or []),
        completeness_audit=dict(row.get("completeness_audit") or {}),
    )


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
