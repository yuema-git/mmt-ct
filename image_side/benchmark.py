from __future__ import annotations

import hashlib
import copy
from pathlib import Path
from typing import Any, Callable
import uuid

import numpy as np

from mmc_ct.text_side.benchmark import audit_source_result
from mmc_ct.text_side.model_input import (
    IMAGE_CONFLICT_RENDER_SPEC,
    build_private_render_plan,
    validate_private_render_plan,
    validate_render_spec,
)
from mmc_ct.text_side.pipeline import analyze_text_case
from mmc_ct.text_side.reports import validate_report
from mmc_ct.text_side.schema import LesionEvidence, StructuredClaim, TextCaseInput, TextCaseResult

from .schema import GenerationConfig, ImageGenerationRequest, ImageGenerationResult
from .nifti_io import validated_affine_spacing
from .validation import audit_image_generation_result


QUESTION = "Does the candidate report conflict with the abdominal CT evidence? If yes, identify the conflicting field and anatomical location."


def build_image_benchmark_rows(
    result: ImageGenerationResult,
    *,
    request: ImageGenerationRequest,
    config: GenerationConfig,
    source_case: TextCaseInput,
    source_text: TextCaseResult,
    original_volume_path: str,
    edited_volume_path: str,
    generated_finding: str = "nodule",
    rewriter: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Build the single formal B+A image-conflict row and retain B facts for audit."""
    audit_image_generation_result(request, result, config)
    if result.status != "selected" or result.selected_candidate_id is None:
        return []
    if result.model_provenance.get("production_eligible") is not True or result.model_provenance.get("model_name") != "difftumor":
        raise ValueError("image_benchmark_requires_verified_difftumor_result")
    original_asset = verify_volume(
        original_volume_path,
        expected_ct=request.original_ct,
        expected_spacing=request.spacing_mm,
        role="original",
    )
    edited_asset = verify_volume(
        edited_volume_path,
        expected_ct=result.edited_ct,
        expected_spacing=request.spacing_mm,
        expected_affine=original_asset["affine"],
        role="edited",
    )
    audit_image_conflict_source(source_case, source_text, request, original_asset)

    source_lesion_mask = source_case.lesion_mask.astype(bool)
    generated_lesion_mask = result.full_lesion_mask.astype(bool)
    if np.any(source_lesion_mask & generated_lesion_mask):
        raise ValueError("image_benchmark_generated_lesion_overlaps_source_lesion")
    full_case_edited_mask = source_lesion_mask | generated_lesion_mask
    generated_evidence = LesionEvidence(
        "difftumor_generated",
        generated_lesion_mask,
        generated_finding,
        "difftumor_generated",
    )
    edited_case = TextCaseInput(
        case_id=request.case_id,
        organ=request.organ,
        edited_ct=result.edited_ct,
        lesion_mask=full_case_edited_mask,
        organ_mask=source_case.organ_mask,
        spacing_mm=request.spacing_mm,
        original_ct=request.original_ct,
        phase=request.phase,
        laterality=source_case.laterality,
        liver_segment_masks=source_case.liver_segment_masks,
        pancreas_subregion_masks=source_case.pancreas_subregion_masks,
        metadata={
            **source_case.metadata,
            "volume_path": edited_asset["path"],
            "volume_sha256": edited_asset["sha256"],
        },
        lesion_evidence=(*source_case.lesion_evidence, generated_evidence),
        source_annotation_mask=source_case.source_annotation_mask,
    )
    edited_facts = analyze_text_case(edited_case, rewriter=rewriter)
    if not edited_facts.validation.passed or not edited_facts.claims:
        raise ValueError("image_benchmark_full_case_fact_extraction_failed")
    if not validate_report(edited_facts.report, edited_facts.claims).passed:
        raise ValueError("image_benchmark_edited_report_fact_mismatch")

    generated_case = TextCaseInput(
        case_id=request.case_id,
        organ=request.organ,
        edited_ct=result.edited_ct,
        lesion_mask=generated_lesion_mask,
        organ_mask=request.organ_mask,
        spacing_mm=request.spacing_mm,
        original_ct=request.original_ct,
        phase=request.phase,
        laterality=source_case.laterality,
        liver_segment_masks=source_case.liver_segment_masks,
        pancreas_subregion_masks=source_case.pancreas_subregion_masks,
        lesion_evidence=(generated_evidence,),
        source_annotation_mask=np.zeros_like(generated_lesion_mask, dtype=bool),
    )
    generated_facts = analyze_text_case(generated_case, rewriter=None)
    if not generated_facts.validation.passed or not generated_facts.claims:
        raise ValueError("image_benchmark_generated_lesion_fact_extraction_failed")
    if validate_report(source_text.report, edited_facts.claims).passed:
        raise ValueError("image_benchmark_source_report_does_not_conflict_with_edited_image")

    source_positive_claims = [claim for claim in source_text.claims if claim.presence == "present"]
    generated_positive_claims = [claim for claim in generated_facts.claims if claim.presence == "present"]
    if len(generated_positive_claims) != 1:
        raise ValueError("image_benchmark_requires_one_generated_lesion")
    if not claims_preserved(source_positive_claims, edited_facts.claims):
        raise ValueError("image_benchmark_source_lesions_not_preserved")
    edited_generated_claims = match_claims_by_semantics(generated_positive_claims, edited_facts.claims)
    if len(edited_generated_claims) != 1:
        raise ValueError("image_benchmark_generated_lesion_missing_from_full_case_claims")

    conflict_locations = claim_locations(edited_generated_claims)
    target_claim = edited_generated_claims[0]
    image_mutation = {
        "target_lesion_id": target_claim.lesion_id,
        "target_field": "presence",
        "original_value": "absent",
        "mutated_value": "present",
        "operator": "lesion_insertion",
        "location": target_claim.location,
        "edit_mask_sha256": array_sha256(generated_lesion_mask),
        "source_claim_ids": [],
        "edited_claim_ids": [target_claim.claim_id],
    }
    private_render_plan = build_private_render_plan(
        generated_lesion_mask,
        request.organ_mask,
        slice_count=int(IMAGE_CONFLICT_RENDER_SPEC["slice_count"]),
        target_mask_sha256=image_mutation["edit_mask_sha256"],
    )
    rows = [
        {
            "sample_id": f"{result.case_id}:image-conflict:lesion_insertion",
            "source_case_id": result.case_id,
            "modality": "abdomen_ct",
            "subset": "ImageConflictSet",
            "volume_path": edited_asset["path"],
            "volume_sha256": edited_asset["sha256"],
            "original_volume_path": original_asset["path"],
            "original_volume_sha256": original_asset["sha256"],
            "edited_volume_path": edited_asset["path"],
            "edited_volume_sha256": edited_asset["sha256"],
            "render_spec": copy.deepcopy(IMAGE_CONFLICT_RENDER_SPEC),
            "private_render_plan": private_render_plan,
            "original_report": source_text.report,
            "original_claims": [claim.to_dict() for claim in source_text.claims],
            "candidate_report": source_text.report,
            "candidate_claims": [claim.to_dict() for claim in source_text.claims],
            "edited_image_audit": {
                "full_case_claims": [claim.to_dict() for claim in edited_facts.claims],
                "full_case_report": edited_facts.report,
                "generated_lesion_claims": [claim.to_dict() for claim in generated_facts.claims],
                "validation_passed": edited_facts.validation.passed,
                "validation_checks": {
                    "complete_case_annotation": True,
                    "target_change_detected": True,
                    "unchanged_lesions_preserved": True,
                    "report_claim_alignment": True,
                },
                "source_annotation_array_sha256": array_sha256(source_lesion_mask),
                "generated_annotation_array_sha256": array_sha256(generated_lesion_mask),
                "edited_annotation_array_sha256": array_sha256(full_case_edited_mask),
                "report_source": edited_facts.report_source,
                "report_provenance": dict(edited_facts.report_provenance),
                "image_array_sha256": edited_facts.image_array_sha256,
            },
            "image_mutation": image_mutation,
            "changed_fields": ["presence"],
            "mutation_operator": "lesion_insertion",
            "conflict_type": "existence_mismatch",
            "conflict_locations": conflict_locations,
            "question": QUESTION,
            "conflict_exists": True,
            "modified_side": "image",
            "gold_label": {
                "exists_conflict": True,
                "conflict_type": "existence_mismatch",
                "changed_fields": ["presence"],
                "conflict_locations": conflict_locations,
            },
            "selected_candidate_id": result.selected_candidate_id,
            "model_provenance": dict(result.model_provenance),
            "version": "image_side_v2.0.0",
        }
    ]
    audit_image_benchmark_rows(rows)
    return rows


def audit_image_benchmark_rows(rows: list[dict[str, Any]]) -> None:
    """Revalidate formal image-conflict rows at the final serialization seam."""
    sample_ids = [row.get("sample_id") for row in rows]
    if any(not value for value in sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate_or_missing_image_benchmark_sample_id")
    for row in rows:
        sample_id = row.get("sample_id")
        if row.get("subset") != "ImageConflictSet":
            raise ValueError(f"unsupported_image_subset:{sample_id}:{row.get('subset')}")
        if row.get("conflict_exists") is not True or row.get("modified_side") != "image":
            raise ValueError(f"invalid_image_conflict_identity:{sample_id}")
        if row.get("volume_path") != row.get("edited_volume_path") or row.get("volume_sha256") != row.get("edited_volume_sha256"):
            raise ValueError(f"model_volume_is_not_edited_volume:{sample_id}")
        if not row.get("original_volume_path") or not row.get("original_volume_sha256"):
            raise ValueError(f"image_benchmark_missing_original_volume:{sample_id}")
        if not row.get("edited_volume_path") or not row.get("edited_volume_sha256"):
            raise ValueError(f"image_benchmark_missing_edited_volume:{sample_id}")
        if row.get("original_volume_sha256") == row.get("edited_volume_sha256"):
            raise ValueError(f"image_benchmark_original_and_edited_volumes_identical:{sample_id}")
        render_spec = validate_render_spec(row.get("render_spec"))
        if render_spec != IMAGE_CONFLICT_RENDER_SPEC:
            raise ValueError(f"image_benchmark_requires_private_target_rendering:{sample_id}")
        private_render_plan = validate_private_render_plan(row.get("private_render_plan"), render_spec)

        original_claims = structured_claims(row.get("original_claims"), sample_id, "original")
        candidate_claims = structured_claims(row.get("candidate_claims"), sample_id, "candidate")
        if original_claims != candidate_claims or row.get("candidate_report") != row.get("original_report"):
            raise ValueError(f"image_benchmark_candidate_is_not_frozen_source_text:{sample_id}")
        if not validate_report(str(row.get("candidate_report") or ""), original_claims).passed:
            raise ValueError(f"image_benchmark_candidate_report_source_claim_mismatch:{sample_id}")

        audit = row.get("edited_image_audit")
        if not isinstance(audit, dict) or audit.get("validation_passed") is not True:
            raise ValueError(f"image_benchmark_missing_edited_image_audit:{sample_id}")
        checks = audit.get("validation_checks")
        required_checks = {
            "complete_case_annotation",
            "target_change_detected",
            "unchanged_lesions_preserved",
            "report_claim_alignment",
        }
        if not isinstance(checks, dict) or set(checks) != required_checks or any(checks.get(name) is not True for name in required_checks):
            raise ValueError(f"image_benchmark_incomplete_validation_checks:{sample_id}")
        edited_claims = structured_claims(audit.get("full_case_claims"), sample_id, "edited")
        generated_claims = structured_claims(audit.get("generated_lesion_claims"), sample_id, "generated")
        generated_positive_claims = [claim for claim in generated_claims if claim.presence == "present"]
        if len(generated_positive_claims) != 1:
            raise ValueError(f"image_benchmark_requires_one_generated_lesion:{sample_id}")
        if not validate_report(str(audit.get("full_case_report") or ""), edited_claims).passed:
            raise ValueError(f"image_benchmark_edited_report_claim_mismatch:{sample_id}")
        if validate_report(str(row.get("candidate_report") or ""), edited_claims).passed:
            raise ValueError(f"image_benchmark_candidate_does_not_conflict_with_edited_image:{sample_id}")
        if not claims_preserved([claim for claim in original_claims if claim.presence == "present"], edited_claims):
            raise ValueError(f"image_benchmark_source_lesions_not_preserved:{sample_id}")

        mutation = row.get("image_mutation")
        if not isinstance(mutation, dict) or "mutation" in row:
            raise ValueError(f"image_benchmark_missing_independent_image_mutation:{sample_id}")
        required_mutation = {
            "target_lesion_id", "target_field", "original_value", "mutated_value", "operator",
            "location", "edit_mask_sha256", "source_claim_ids", "edited_claim_ids",
        }
        if set(mutation) != required_mutation:
            raise ValueError(f"image_benchmark_image_mutation_schema_mismatch:{sample_id}")
        if (
            mutation.get("target_field") != "presence"
            or mutation.get("original_value") != "absent"
            or mutation.get("mutated_value") != "present"
            or mutation.get("operator") != "lesion_insertion"
            or mutation.get("source_claim_ids") != []
        ):
            raise ValueError(f"image_benchmark_image_mutation_value_mismatch:{sample_id}")
        edited_by_id = {claim.claim_id: claim for claim in edited_claims}
        edited_ids = mutation.get("edited_claim_ids")
        if not isinstance(edited_ids, list) or len(edited_ids) != 1 or edited_ids[0] not in edited_by_id:
            raise ValueError(f"image_benchmark_mutation_claim_binding_mismatch:{sample_id}")
        target_claim = edited_by_id[edited_ids[0]]
        if (
            not target_claim.lesion_id
            or target_claim.lesion_id != mutation.get("target_lesion_id")
            or target_claim.location != mutation.get("location")
            or claim_semantics(target_claim) != claim_semantics(generated_positive_claims[0])
        ):
            raise ValueError(f"image_benchmark_mutation_target_mismatch:{sample_id}")
        if not isinstance(mutation.get("edit_mask_sha256"), str) or len(mutation["edit_mask_sha256"]) != 64:
            raise ValueError(f"image_benchmark_edit_mask_hash_invalid:{sample_id}")
        annotation_hashes = [
            audit.get("source_annotation_array_sha256"),
            audit.get("generated_annotation_array_sha256"),
            audit.get("edited_annotation_array_sha256"),
        ]
        if any(not isinstance(value, str) or len(value) != 64 for value in annotation_hashes):
            raise ValueError(f"image_benchmark_annotation_hash_invalid:{sample_id}")
        if mutation.get("edit_mask_sha256") != audit.get("generated_annotation_array_sha256"):
            raise ValueError(f"image_benchmark_edit_mask_hash_mismatch:{sample_id}")
        if private_render_plan.get("target_mask_sha256") != mutation.get("edit_mask_sha256"):
            raise ValueError(f"image_benchmark_private_render_plan_target_mismatch:{sample_id}")
        if audit.get("source_annotation_array_sha256") == audit.get("edited_annotation_array_sha256"):
            raise ValueError(f"image_benchmark_annotation_a_and_b_identical:{sample_id}")

        expected_locations = claim_locations([target_claim])
        gold = row.get("gold_label")
        if (
            row.get("changed_fields") != ["presence"]
            or row.get("conflict_type") != "existence_mismatch"
            or row.get("mutation_operator") != "lesion_insertion"
            or row.get("conflict_locations") != expected_locations
            or not isinstance(gold, dict)
            or gold.get("exists_conflict") is not True
            or gold.get("changed_fields") != ["presence"]
            or gold.get("conflict_type") != "existence_mismatch"
            or gold.get("conflict_locations") != expected_locations
        ):
            raise ValueError(f"image_benchmark_gold_or_conflict_metadata_mismatch:{sample_id}")


def write_image_benchmark_package(
    rows: list[dict[str, Any]],
    output_path: str | Path,
    *,
    source_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Audit, package authoritative volumes, re-audit, and atomically write JSONL."""
    from mmc_ct.io import read_jsonl, write_jsonl
    from mmc_ct.schema_validation import validate_benchmark_rows_schema
    from mmc_ct.text_side.packaging import package_benchmark_rows

    output = Path(output_path).resolve()
    if output.suffix.lower() != ".jsonl":
        raise ValueError(f"image_benchmark_output_must_be_jsonl:{output_path}")
    if not rows:
        raise ValueError("image_benchmark_package_has_no_new_rows")
    audit_image_benchmark_rows(rows)
    validate_benchmark_rows_schema(rows)
    existing: list[dict[str, Any]] = []
    if output.is_file():
        existing = read_jsonl(output)
        audit_image_benchmark_rows(existing)
        existing = package_benchmark_rows(existing, output, source_root=output.parent)
    new_rows = package_benchmark_rows(rows, output, source_root=source_root)
    packaged = [*existing, *new_rows]
    audit_image_benchmark_rows(packaged)
    validate_benchmark_rows_schema(packaged)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    write_jsonl(temporary, packaged)
    temporary.replace(output)
    return packaged


def structured_claims(value: Any, sample_id: Any, role: str) -> list[StructuredClaim]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"image_benchmark_{role}_claims_missing:{sample_id}")
    try:
        return [StructuredClaim(**item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image_benchmark_{role}_claims_invalid:{sample_id}") from exc


def claim_semantics(claim: StructuredClaim) -> dict[str, Any]:
    value = claim.to_dict()
    value.pop("claim_id", None)
    value.pop("lesion_id", None)
    return value


def match_claims_by_semantics(expected: list[StructuredClaim], available: list[StructuredClaim]) -> list[StructuredClaim]:
    remaining = list(available)
    matches: list[StructuredClaim] = []
    for claim in expected:
        semantic = claim_semantics(claim)
        index = next((idx for idx, candidate in enumerate(remaining) if claim_semantics(candidate) == semantic), None)
        if index is None:
            continue
        matches.append(remaining.pop(index))
    return matches


def claims_preserved(expected: list[StructuredClaim], available: list[StructuredClaim]) -> bool:
    return len(match_claims_by_semantics(expected, available)) == len(expected)


def audit_image_conflict_source(
    source_case: TextCaseInput,
    source_text: TextCaseResult,
    request: ImageGenerationRequest,
    original_asset: dict[str, Any],
) -> None:
    """Bind frozen text A to the exact pre-edit arrays and authoritative volume A."""
    if source_case.case_id != request.case_id or source_text.case_id != request.case_id:
        raise ValueError("image_benchmark_source_case_id_mismatch")
    if source_case.organ.lower() != request.organ.lower() or source_text.organ.lower() != request.organ.lower():
        raise ValueError("image_benchmark_source_organ_mismatch")
    if not np.array_equal(source_case.edited_ct, request.original_ct):
        raise ValueError("image_benchmark_source_ct_is_not_original_image")
    expected_source_organ = request.organ_mask.astype(bool)
    if source_case.source_annotation_mask is not None:
        expected_source_organ |= source_case.source_annotation_mask.astype(bool)
    if not np.array_equal(source_case.organ_mask, expected_source_organ):
        raise ValueError("image_benchmark_source_organ_mask_mismatch")
    if tuple(source_case.spacing_mm) != tuple(request.spacing_mm):
        raise ValueError("image_benchmark_source_spacing_mismatch")
    if source_text.volume_sha256 is not None and source_text.volume_sha256 != original_asset["sha256"]:
        raise ValueError("image_benchmark_source_text_volume_hash_mismatch")
    if not source_text.validation.passed:
        raise ValueError("image_benchmark_source_text_failed_validation")
    recomputed = analyze_text_case(source_case, rewriter=None)
    if not recomputed.validation.passed:
        raise ValueError("image_benchmark_original_image_fact_extraction_failed")
    if recomputed.lesions != source_text.lesions or recomputed.claims != source_text.claims:
        raise ValueError("image_benchmark_source_text_facts_do_not_match_original_image")
    audit_source_result(source_text)


def claim_locations(claims: list[StructuredClaim]) -> list[dict[str, str | None]]:
    return [
        {
            "claim_id": claim.claim_id,
            "lesion_id": claim.lesion_id,
            "organ": claim.organ,
            "laterality": claim.laterality,
            "location": claim.location,
        }
        for claim in claims
        if claim.presence == "present"
    ]


def verify_volume(
    raw_path: str,
    *,
    expected_ct: np.ndarray,
    expected_spacing: tuple[float, float, float],
    role: str,
    expected_affine: np.ndarray | None = None,
) -> dict[str, Any]:
    path = Path(raw_path).resolve()
    if not path.is_file():
        raise ValueError(f"image_benchmark_{role}_volume_not_found:{raw_path}")
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError(f"image_benchmark_{role}_volume_must_be_nifti:{raw_path}")
    nib = __import__("nibabel")
    image = nib.as_closest_canonical(nib.load(str(path)))
    stored = np.asarray(image.dataobj)
    if stored.shape != expected_ct.shape or not np.allclose(stored, expected_ct, rtol=0.0, atol=1e-4, equal_nan=False):
        raise ValueError(f"image_benchmark_{role}_nifti_array_mismatch:{raw_path}")
    spacing = validated_affine_spacing(image)
    if not np.allclose(spacing, expected_spacing, rtol=1e-4, atol=1e-4):
        raise ValueError(f"image_benchmark_{role}_nifti_geometry_mismatch:{raw_path}")
    affine = np.asarray(image.affine, dtype=float)
    if expected_affine is not None and not np.allclose(affine, expected_affine, rtol=0.0, atol=1e-4):
        raise ValueError(f"image_benchmark_{role}_nifti_geometry_mismatch:{raw_path}")
    return {"path": str(path), "sha256": sha256_file(path), "affine": affine}


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(str(contiguous.shape).encode("ascii"))
    hasher.update(contiguous.dtype.str.encode("ascii"))
    hasher.update(contiguous.tobytes(order="C"))
    return hasher.hexdigest()


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
