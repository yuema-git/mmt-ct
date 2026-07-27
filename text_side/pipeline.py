from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from .claims import claims_from_facts
from .facts import extract_lesion_facts
from .reports import render_report, rewrite_report_safely, validate_report
from .schema import TextCaseInput, TextCaseResult, ValidationResult
from .qwen import default_qwen_rewriter


_DEFAULT_QWEN = object()


def analyze_text_case(case: TextCaseInput, *, rewriter: Callable[[str], str] | None = None) -> TextCaseResult:
    """Turn image-grounded arrays into validated, reportable clinical facts.

    This is the package's public seam. Callers provide aligned arrays in HU and
    receive both structured facts and a conservative English report.
    """
    lesions, input_issues = extract_lesion_facts(case)
    provenance = image_provenance(case)
    evidence_manifest, completeness_audit = evidence_provenance(case, input_issues)
    if any(issue.severity == "error" for issue in input_issues):
        return TextCaseResult(
            case.case_id, case.organ, [], [], "", ValidationResult(False, input_issues),
            report_provenance=baseline_report_provenance(),
            volume_path=provenance[0], volume_sha256=provenance[1], image_array_sha256=provenance[2],
            evidence_manifest=evidence_manifest, completeness_audit=completeness_audit,
        )
    claims = claims_from_facts(case, lesions)
    report = render_report(claims)
    report_validation = validate_report(report, claims)
    issues = [*input_issues, *report_validation.issues]
    validation = ValidationResult(not any(issue.severity == "error" for issue in issues), issues)
    result = TextCaseResult(
        case.case_id, case.organ, lesions, claims, report, validation,
        report_provenance=baseline_report_provenance(),
        volume_path=provenance[0], volume_sha256=provenance[1], image_array_sha256=provenance[2],
        evidence_manifest=evidence_manifest, completeness_audit=completeness_audit,
    )
    if rewriter is not None and result.validation.passed:
        result = rewrite_report_safely(result, rewriter)
    return result


def image_provenance(case: TextCaseInput) -> tuple[str | None, str | None, str]:
    volume_path = case.metadata.get("volume_path")
    volume_sha256 = case.metadata.get("volume_sha256")
    array = np.ascontiguousarray(case.edited_ct)
    hasher = hashlib.sha256()
    hasher.update(str(array.shape).encode("ascii"))
    hasher.update(array.dtype.str.encode("ascii"))
    hasher.update(array.tobytes(order="C"))
    return (
        None if volume_path is None else str(volume_path),
        None if volume_sha256 is None else str(volume_sha256),
        hasher.hexdigest(),
    )


def evidence_provenance(case: TextCaseInput, issues: list[object]) -> tuple[list[dict[str, object]], dict[str, object]]:
    manifest = []
    for item in case.lesion_evidence:
        manifest.append({
            "evidence_id": item.evidence_id,
            "finding": item.finding,
            "provenance": item.provenance,
            "source_label": item.source_label,
            "mask_sha256": array_sha256(item.mask.astype(bool)),
            "voxel_count": int(np.count_nonzero(item.mask)),
        })
    source_hash = None if case.source_annotation_mask is None else array_sha256(case.source_annotation_mask.astype(bool))
    completeness_error_codes = {
        "source_lesion_completeness_not_verified",
        "lesion_evidence_union_mismatch",
        "incomplete_source_lesion_evidence",
        "duplicate_lesion_evidence_id",
        "overlapping_lesion_evidence",
    }
    complete = case.source_annotation_mask is not None and not any(
        getattr(issue, "code", None) in completeness_error_codes for issue in issues
    )
    return manifest, {
        "passed": bool(complete),
        "mode": "complete" if complete else "legacy_unverified",
        "source_annotation_mask_sha256": source_hash,
        "source_annotation_voxel_count": None if case.source_annotation_mask is None else int(np.count_nonzero(case.source_annotation_mask)),
        "source_annotation_path": case.metadata.get("source_annotation_path"),
        "source_annotation_sha256": case.metadata.get("source_annotation_sha256"),
        "source_label_findings": dict(case.metadata.get("source_label_findings") or {}),
        "generated_lesion_mask_path": case.metadata.get("generated_lesion_mask_path"),
        "generated_lesion_mask_sha256": case.metadata.get("generated_lesion_mask_sha256"),
    }


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(str(contiguous.shape).encode("ascii"))
    hasher.update(contiguous.dtype.str.encode("ascii"))
    hasher.update(contiguous.tobytes(order="C"))
    return hasher.hexdigest()


def baseline_report_provenance() -> dict[str, object]:
    return {
        "source": "deterministic_baseline",
        "model": None,
        "decoding": "deterministic_template",
        "warning": None,
    }


def generate_text_case(
    case: TextCaseInput,
    *,
    rewriter: Callable[[str], str] | None | object = _DEFAULT_QWEN,
) -> TextCaseResult:
    """Production report interface: Qwen by default, deterministic baseline on gated fallback."""
    resolved = default_qwen_rewriter() if rewriter is _DEFAULT_QWEN else rewriter
    return analyze_text_case(case, rewriter=resolved)  # type: ignore[arg-type]
