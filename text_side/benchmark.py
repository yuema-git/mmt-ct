from __future__ import annotations

import hashlib
import copy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .conflicts import mutations_for_claim, validate_mutation_scope
from .reports import render_report, report_rewrite_provenance, rewrite_candidate_report_safely, validate_report
from .schema import ClaimMutation, StructuredClaim, TextCaseResult
from .qwen import default_qwen_rewriter
from .model_input import DEFAULT_RENDER_SPEC


QUESTION = "Does the candidate report conflict with the abdominal CT evidence? If yes, identify the conflicting field and anatomical location."
_DEFAULT_QWEN = object()


@dataclass(frozen=True)
class TextBenchmarkConfig:
    include_clean: bool = True
    include_text_conflicts: bool = True
    include_near_hard_negatives: bool = False
    max_conflicts_per_case: int = 8
    max_near_per_case: int = 1
    mutation_selection_seed: str = "abdomen-text-mutation-v1"

    def __post_init__(self) -> None:
        if self.max_conflicts_per_case < 0 or self.max_near_per_case < 0:
            raise ValueError("benchmark_limits_must_be_non_negative")


def build_text_benchmark(
    results: list[TextCaseResult],
    config: TextBenchmarkConfig | None = None,
    *,
    rewriter: Callable[[str], str] | None | object = _DEFAULT_QWEN,
) -> list[dict[str, Any]]:
    config = config or TextBenchmarkConfig()
    resolved_rewriter = default_qwen_rewriter() if rewriter is _DEFAULT_QWEN else rewriter
    for result in results:
        if result.completeness_audit.get("passed") is not True:
            raise ValueError(f"source_lesion_completeness_not_verified:{result.case_id}")
        if result.validation.passed:
            audit_source_result(result)
    accepted = [result for result in results if result.validation.passed]
    rows: list[dict[str, Any]] = []
    for result in accepted:
        if config.include_clean:
            rows.append(clean_row(result))
        if config.include_text_conflicts:
            candidates = valid_mutation_candidates(result)
            selected = select_balanced_mutations(
                result.case_id,
                candidates,
                limit=config.max_conflicts_per_case,
                seed=config.mutation_selection_seed,
            )
            available_by_type = dict(sorted(Counter(mutation.conflict_type for _, mutation in candidates).items()))
            selected_by_type = dict(sorted(Counter(mutation.conflict_type for _, mutation in selected).items()))
            for index, mutation in selected:
                row = conflict_row(result, index, mutation, rewriter=resolved_rewriter)  # type: ignore[arg-type]
                row["metadata"]["mutation_selection"] = {
                    "strategy": "balanced_type_and_lesion_round_robin",
                    "seed": config.mutation_selection_seed,
                    "available_by_type": available_by_type,
                    "selected_by_type": selected_by_type,
                }
                rows.append(row)
    if config.include_near_hard_negatives:
        rows.extend(near_hard_negative_rows(accepted, config.max_near_per_case, rewriter=resolved_rewriter))  # type: ignore[arg-type]
    audit_text_benchmark_rows(rows)
    return rows


def audit_source_result(result: TextCaseResult) -> None:
    """Do not trust persisted validation flags without rechecking facts and claims."""
    if result.completeness_audit.get("passed") is not True:
        raise ValueError(f"source_lesion_completeness_not_verified:{result.case_id}")
    if not result.completeness_audit.get("source_annotation_mask_sha256"):
        raise ValueError(f"source_annotation_provenance_missing:{result.case_id}")
    if any(not item.get("mask_sha256") or not item.get("provenance") for item in result.evidence_manifest):
        raise ValueError(f"source_lesion_evidence_manifest_invalid:{result.case_id}")
    manifest_by_id = {item.get("evidence_id"): item for item in result.evidence_manifest}
    if len(manifest_by_id) != len(result.evidence_manifest):
        raise ValueError(f"source_lesion_evidence_id_duplicate:{result.case_id}")
    for lesion in result.lesions:
        evidence = manifest_by_id.get(lesion.evidence_id)
        if evidence is None:
            raise ValueError(f"source_lesion_evidence_missing:{result.case_id}:{lesion.lesion_id}")
        if (
            evidence.get("finding") != lesion.finding
            or evidence.get("provenance") != lesion.provenance
            or evidence.get("source_label") != lesion.source_label
        ):
            raise ValueError(f"source_lesion_evidence_fact_mismatch:{result.case_id}:{lesion.lesion_id}")
    source_manifest_voxels = sum(
        int(item.get("voxel_count") or 0)
        for item in result.evidence_manifest
        if item.get("provenance") == "source_annotation"
    )
    if source_manifest_voxels != int(result.completeness_audit.get("source_annotation_voxel_count") or 0):
        raise ValueError(f"source_annotation_voxel_count_mismatch:{result.case_id}")
    if not result.image_array_sha256:
        raise ValueError(f"source_image_array_hash_missing:{result.case_id}")
    if result.volume_path is not None:
        path = Path(result.volume_path).resolve()
        if not path.is_file():
            raise ValueError(f"source_volume_path_not_found:{result.case_id}:{result.volume_path}")
        if not result.volume_sha256 or sha256_file(path) != result.volume_sha256:
            raise ValueError(f"source_volume_hash_mismatch:{result.case_id}:{result.volume_path}")
        if nifti_array_sha256(path) != result.image_array_sha256:
            raise ValueError(f"source_volume_array_hash_mismatch:{result.case_id}:{result.volume_path}")
    lesion_claims_in_result = [claim for claim in result.claims if claim.lesion_id is not None]
    if result.lesions:
        if len(lesion_claims_in_result) != len(result.lesions) or any(claim.presence != "present" for claim in lesion_claims_in_result):
            raise ValueError(f"source_fact_claim_count_mismatch:{result.case_id}")
        claims_by_lesion = {claim.lesion_id: claim for claim in lesion_claims_in_result}
        for lesion in result.lesions:
            claim = claims_by_lesion.get(lesion.lesion_id)
            if claim is None:
                raise ValueError(f"source_lesion_missing_claim:{result.case_id}:{lesion.lesion_id}")
            expected_location = lesion.location.fine if lesion.location.reportable else lesion.location.coarse
            expected_density = lesion.density.category if lesion.density.reportable else None
            expected_texture = lesion.texture.category if lesion.texture.reportable else None
            expected_exophytic = lesion.growth.exophytic if lesion.growth.reportable else None
            expected_laterality = None
            if result.organ.lower() in {"kidney", "renal"} and expected_location:
                expected_laterality = "left" if expected_location.startswith("left_") else "right" if expected_location.startswith("right_") else None
            if (
                claim.organ != result.organ
                or claim.finding != lesion.finding
                or claim.size_mm != lesion.max_diameter_mm
                or claim.location != expected_location
                or claim.laterality != expected_laterality
                or claim.density != expected_density
                or claim.texture != expected_texture
                or claim.exophytic != expected_exophytic
                or claim.count != 1
            ):
                raise ValueError(f"source_fact_claim_value_mismatch:{result.case_id}:{lesion.lesion_id}")
    else:
        if len(result.claims) != 1 or result.claims[0].presence != "absent" or result.claims[0].count != 0:
            raise ValueError(f"source_negative_claim_mismatch:{result.case_id}")
    report_validation = validate_report(result.report, result.claims)
    if not report_validation.passed:
        raise ValueError(f"source_report_claim_mismatch:{result.case_id}")


def audit_text_benchmark_rows(rows: list[dict[str, Any]]) -> None:
    """Reject any generated row whose report, claims, or mutation metadata disagree."""
    sample_ids = [row.get("sample_id") for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate_text_benchmark_sample_id")
    for row in rows:
        subset = row.get("subset")
        if subset not in {"CleanSet", "TextConflictSet", "NearHardNegativeSet"}:
            raise ValueError(f"unsupported_text_subset:{subset}")
        gold = row.get("gold_label") or {}
        if (
            gold.get("exists_conflict") != row.get("conflict_exists")
            or gold.get("conflict_type") != row.get("conflict_type")
            or gold.get("changed_fields") != row.get("changed_fields")
            or gold.get("conflict_locations") != row.get("conflict_locations")
        ):
            raise ValueError(f"gold_label_mismatch:{row.get('sample_id')}")
        generation = row.get("report_generation") or {}
        if (
            (generation.get("source_report") or {}).get("source") != (row.get("metadata") or {}).get("source_facts", {}).get("report_source")
            or (generation.get("candidate_report") or {}).get("source") != (row.get("metadata") or {}).get("report_source")
        ):
            raise ValueError(f"report_generation_provenance_mismatch:{row.get('sample_id')}")
        metadata = row.get("metadata") or {}
        candidate_dicts = metadata.get("candidate_claims") or []
        if not candidate_dicts:
            raise ValueError(f"missing_candidate_claims:{row.get('sample_id')}")
        candidate_claims = [StructuredClaim(**claim) for claim in candidate_dicts]
        report_validation = validate_report(str(row.get("candidate_report", "")), candidate_claims)
        if not report_validation.passed:
            codes = ",".join(issue.code for issue in report_validation.issues)
            raise ValueError(f"candidate_report_claim_mismatch:{row.get('sample_id')}:{codes}")
        source_dicts = (metadata.get("source_facts") or {}).get("claims") or []
        source_facts = metadata.get("source_facts") or {}
        completeness = source_facts.get("completeness_audit") or {}
        if completeness.get("passed") is not True or not completeness.get("source_annotation_mask_sha256"):
            raise ValueError(f"source_lesion_completeness_not_verified:{row.get('sample_id')}")
        if not isinstance(source_facts.get("evidence_manifest"), list):
            raise ValueError(f"source_lesion_evidence_manifest_missing:{row.get('sample_id')}")
        if (
            row.get("volume_path") != source_facts.get("volume_path")
            or row.get("volume_sha256") != source_facts.get("volume_sha256")
            or row.get("image_array_sha256") != source_facts.get("image_array_sha256")
        ):
            raise ValueError(f"row_image_provenance_mismatch:{row.get('sample_id')}")
        if subset == "CleanSet":
            if row.get("conflict_exists") or row.get("changed_fields") or candidate_dicts != source_dicts:
                raise ValueError(f"invalid_clean_row:{row.get('sample_id')}")
        elif subset == "TextConflictSet":
            audit_conflict_row(row, source_dicts, candidate_dicts)
        else:
            audit_near_row(row, source_dicts, candidate_claims)
        if (
            row.get("original_report") != source_facts.get("report")
            or row.get("original_claims") != source_dicts
            or row.get("modified_report") != row.get("candidate_report")
            or row.get("modified_claims") != candidate_dicts
            or row.get("modification") != metadata.get("mutation")
        ):
            raise ValueError(f"text_case_payload_mismatch:{row.get('sample_id')}")
        if subset != "CleanSet":
            source_claims = [StructuredClaim(**claim) for claim in source_dicts]
            if validate_report(str(row.get("candidate_report", "")), source_claims).passed:
                raise ValueError(f"candidate_report_does_not_conflict_with_source_image:{row.get('sample_id')}")


def audit_conflict_row(row: dict[str, Any], source_claims: list[dict[str, Any]], candidate_claims: list[dict[str, Any]]) -> None:
    mutation = (row.get("metadata") or {}).get("mutation") or {}
    original, mutated = mutation.get("original"), mutation.get("mutated")
    changed_fields = row.get("changed_fields") or []
    if not row.get("conflict_exists") or len(changed_fields) != 1 or list(mutation.get("changed_fields") or []) != changed_fields:
        raise ValueError(f"invalid_conflict_label:{row.get('sample_id')}")
    if not original or not mutated or original.get("claim_id") != mutated.get("claim_id"):
        raise ValueError(f"invalid_conflict_mutation:{row.get('sample_id')}")
    if row.get("conflict_type") != mutation.get("conflict_type") or row.get("mutation_operator") != mutation.get("operator"):
        raise ValueError(f"conflict_metadata_mismatch:{row.get('sample_id')}")
    validate_mutation_scope(
        StructuredClaim(**original), StructuredClaim(**mutated),
        str(mutation.get("conflict_type")), changed_fields[0], str(mutation.get("operator")),
    )
    if len(source_claims) != len(candidate_claims):
        raise ValueError(f"conflict_claim_count_changed:{row.get('sample_id')}")
    target_id = mutated["claim_id"]
    source_by_id = {claim["claim_id"]: claim for claim in source_claims}
    candidate_by_id = {claim["claim_id"]: claim for claim in candidate_claims}
    if source_by_id.get(target_id) != original or candidate_by_id.get(target_id) != mutated:
        raise ValueError(f"conflict_target_claim_mismatch:{row.get('sample_id')}")
    if {key: value for key, value in source_by_id.items() if key != target_id} != {key: value for key, value in candidate_by_id.items() if key != target_id}:
        raise ValueError(f"untargeted_claim_changed:{row.get('sample_id')}")


def audit_near_row(row: dict[str, Any], source_claims: list[dict[str, Any]], candidate_claims: list[StructuredClaim]) -> None:
    source_lesions = [StructuredClaim(**claim) for claim in source_claims if claim.get("lesion_id") is not None]
    if not row.get("conflict_exists") or len(source_lesions) != 1 or len(candidate_claims) != 1:
        raise ValueError(f"invalid_near_claim_count:{row.get('sample_id')}")
    if source_lesions[0].organ != candidate_claims[0].organ:
        raise ValueError(f"near_organ_mismatch:{row.get('sample_id')}")
    differences = clinically_distinct_fields(source_lesions[0], candidate_claims[0])
    if len(differences) != 1 or differences != row.get("changed_fields"):
        raise ValueError(f"near_not_single_field:{row.get('sample_id')}:{differences}")


def build_split_text_benchmark(
    results: list[TextCaseResult],
    config: TextBenchmarkConfig | None = None,
    *,
    seed: str = "abdomen-text-v1",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    rewriter: Callable[[str], str] | None | object = _DEFAULT_QWEN,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    resolved_rewriter = default_qwen_rewriter() if rewriter is _DEFAULT_QWEN else rewriter
    assignments = assign_case_splits(results, seed=seed, ratios=ratios)
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        split_rows = build_text_benchmark([result for result in results if assignments[result.case_id] == split], config, rewriter=resolved_rewriter)  # type: ignore[arg-type]
        for row in split_rows:
            row["split"] = split
            row["metadata"]["split_seed"] = seed
        rows.extend(split_rows)
    return rows, assignments


def valid_mutation_candidates(result: TextCaseResult) -> list[tuple[int, ClaimMutation]]:
    candidates: list[tuple[int, ClaimMutation]] = []
    lesion_count = len(lesion_claims(result))
    for index, claim in enumerate(result.claims):
        if claim.lesion_id is None and claim.presence == "present":
            continue
        for mutation in mutations_for_claim(claim):
            if mutation.conflict_type == "count_mismatch" and lesion_count != 1:
                continue
            candidates.append((index, mutation))
    return candidates


def select_balanced_mutations(
    case_id: str,
    candidates: list[tuple[int, ClaimMutation]],
    *,
    limit: int,
    seed: str,
) -> list[tuple[int, ClaimMutation]]:
    """Deterministically balance eligible conflict types and target lesions."""
    if limit <= 0 or not candidates:
        return []
    buckets: dict[str, list[tuple[int, ClaimMutation]]] = {}
    for candidate in candidates:
        buckets.setdefault(candidate[1].conflict_type, []).append(candidate)
    type_order = sorted(buckets, key=lambda value: stable_rank(seed, case_id, "type", value))
    for conflict_type, bucket in buckets.items():
        bucket.sort(key=lambda value: stable_rank(seed, case_id, conflict_type, value[1].original.claim_id, value[1].operator))

    selected: list[tuple[int, ClaimMutation]] = []
    lesion_use: Counter[str] = Counter()
    while len(selected) < limit and any(buckets.values()):
        progressed = False
        for conflict_type in type_order:
            bucket = buckets[conflict_type]
            if not bucket or len(selected) >= limit:
                continue
            best_index = min(
                range(len(bucket)),
                key=lambda index: (
                    lesion_use[bucket[index][1].original.lesion_id or bucket[index][1].original.claim_id],
                    stable_rank(seed, case_id, conflict_type, bucket[index][1].original.claim_id, bucket[index][1].operator),
                ),
            )
            candidate = bucket.pop(best_index)
            selected.append(candidate)
            lesion_use[candidate[1].original.lesion_id or candidate[1].original.claim_id] += 1
            progressed = True
        if not progressed:
            break
    return selected


def stable_rank(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256(":".join(parts).encode("utf-8")).digest()[:8], "big")


def assign_case_splits(results: list[TextCaseResult], *, seed: str, ratios: tuple[float, float, float]) -> dict[str, str]:
    if len(ratios) != 3 or any(value < 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("split ratios must contain three non-negative values summing to 1")
    if len({result.case_id for result in results}) != len(results):
        raise ValueError("duplicate case_id in split input")
    split_names = ("train", "validation", "test")
    target_counts = allocate_split_counts(len(results), ratios)
    remaining = dict(zip(split_names, target_counts))
    assigned_counts: Counter[str] = Counter()
    organ_counts: Counter[tuple[str, str]] = Counter()
    ordered = sorted(results, key=lambda result: stable_rank(seed, result.case_id, result.organ))
    assignments: dict[str, str] = {}
    for result in ordered:
        eligible = [split for split in split_names if remaining[split] > 0]
        split = min(
            eligible,
            key=lambda name: (
                organ_counts[(name, result.organ)] / max(target_counts[split_names.index(name)], 1),
                assigned_counts[name] / max(target_counts[split_names.index(name)], 1),
                stable_rank(seed, result.case_id, result.organ, name),
            ),
        )
        assignments[result.case_id] = split
        remaining[split] -= 1
        assigned_counts[split] += 1
        organ_counts[(split, result.organ)] += 1
    return assignments


def allocate_split_counts(case_count: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    if case_count == 0:
        return (0, 0, 0)
    raw = [case_count * ratio for ratio in ratios]
    counts = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda value: (-(raw[value] - counts[value]), value))[: case_count - sum(counts)]:
        counts[index] += 1
    active = [index for index, ratio in enumerate(ratios) if ratio > 0]
    if case_count >= len(active):
        for index in active:
            if counts[index] > 0:
                continue
            donor = max(active, key=lambda value: (counts[value], ratios[value], -value))
            if counts[donor] <= 1:
                raise ValueError("unable to allocate non-empty requested splits")
            counts[donor] -= 1
            counts[index] += 1
    return tuple(counts)  # type: ignore[return-value]


def clean_row(result: TextCaseResult) -> dict[str, Any]:
    return base_row(
        result, result.report, "CleanSet", "no_conflict", [], "clean_passthrough", False,
        candidate_claims=result.claims, report_source=result.report_source,
        candidate_report_provenance=result.report_provenance,
    )


def conflict_row(
    result: TextCaseResult,
    claim_index: int,
    mutation: ClaimMutation,
    *,
    rewriter: Callable[[str], str] | None,
) -> dict[str, Any]:
    claims = list(result.claims)
    claims[claim_index] = mutation.mutated
    candidate_report = render_report(claims)
    report_source, report_warning = "deterministic_baseline", None
    if rewriter is not None:
        candidate_report, report_source, warning = rewrite_candidate_report_safely(claims, candidate_report, rewriter)
        report_warning = None if warning is None else warning.code
    candidate_provenance = report_rewrite_provenance(rewriter, report_source, warning if rewriter is not None else None)
    validation = validate_report(candidate_report, claims)
    if not validation.passed:
        codes = ",".join(issue.code for issue in validation.issues)
        raise ValueError(f"candidate_report_does_not_match_mutated_claims:{mutation.operator}:{codes}")
    return base_row(
        result,
        candidate_report,
        "TextConflictSet",
        mutation.conflict_type,
        list(mutation.changed_fields),
        mutation.operator,
        True,
        mutation=mutation.to_dict(),
        identity=mutation.mutated.claim_id,
        candidate_claims=claims,
        conflict_claims=[mutation.original],
        report_source=report_source,
        report_warning=report_warning,
        candidate_report_provenance=candidate_provenance,
    )


def near_hard_negative_rows(
    results: list[TextCaseResult],
    limit: int,
    *,
    rewriter: Callable[[str], str] | None,
) -> list[dict[str, Any]]:
    rows = []
    for anchor in results:
        if len(lesion_claims(anchor)) != 1:
            continue
        anchor_claim = primary_claim(anchor)
        candidates = []
        for donor in results:
            if donor.case_id == anchor.case_id or donor.organ != anchor.organ:
                continue
            if len(lesion_claims(donor)) != 1:
                continue
            donor_claim = primary_claim(donor)
            differences = clinically_distinct_fields(anchor_claim, donor_claim)
            if len(differences) == 1:
                candidates.append((donor.case_id, donor, donor_claim, differences))
        for _, donor, donor_claim, differences in sorted(candidates, key=lambda value: value[0])[:limit]:
            candidate_report = render_report([donor_claim])
            report_source, report_warning = "deterministic_baseline", None
            if rewriter is not None:
                candidate_report, report_source, warning = rewrite_candidate_report_safely([donor_claim], candidate_report, rewriter)
                report_warning = None if warning is None else warning.code
            candidate_provenance = report_rewrite_provenance(rewriter, report_source, warning if rewriter is not None else None)
            row = base_row(
                anchor,
                candidate_report,
                "NearHardNegativeSet",
                conflict_for_field(differences[0]),
                differences,
                "same_organ_single_field_donor",
                True,
                identity=donor.case_id,
                candidate_claims=[donor_claim],
                conflict_claims=[anchor_claim],
                report_source=report_source,
                report_warning=report_warning,
                candidate_report_provenance=candidate_provenance,
            )
            row["anchor_case_id"] = anchor.case_id
            row["donor_case_id"] = donor.case_id
            row["metadata"]["donor_claim"] = donor_claim.to_dict()
            rows.append(row)
    return rows


def clinically_distinct_fields(anchor: StructuredClaim, donor: StructuredClaim) -> list[str]:
    if anchor.presence != donor.presence:
        return ["presence"]
    differences = []
    for field in ("finding", "laterality", "density", "texture", "count", "exophytic"):
        if getattr(anchor, field) != getattr(donor, field):
            differences.append(field)
    if comparable_location(anchor.location) != comparable_location(donor.location):
        differences.append("location")
    if anchor.size_mm is not None and donor.size_mm is not None:
        absolute_difference = abs(anchor.size_mm - donor.size_mm)
        relative_ratio = max(anchor.size_mm, donor.size_mm) / max(min(anchor.size_mm, donor.size_mm), 1e-6)
        if absolute_difference >= 5.0 or relative_ratio >= 1.5:
            differences.append("size_mm")
    return differences


def comparable_location(location: str | None) -> str | None:
    if location and location.startswith(("left_", "right_")):
        return location.split("_", 1)[1]
    return location


def primary_claim(result: TextCaseResult) -> StructuredClaim:
    return next((claim for claim in result.claims if claim.lesion_id is not None), result.claims[0])


def lesion_claims(result: TextCaseResult) -> list[StructuredClaim]:
    return [claim for claim in result.claims if claim.lesion_id is not None]


def conflict_for_field(field: str) -> str:
    return {"presence": "existence_mismatch", "finding": "type_mismatch", "location": "location_mismatch", "size_mm": "size_mismatch"}.get(field, f"{field}_mismatch")


def base_row(
    result: TextCaseResult,
    candidate_report: str,
    subset: str,
    conflict_type: str,
    changed_fields: list[str],
    operator: str,
    conflict_exists: bool,
    *,
    mutation: dict[str, Any] | None = None,
    identity: str = "case",
    candidate_claims: list[StructuredClaim] | None = None,
    conflict_claims: list[StructuredClaim] | None = None,
    report_source: str = "deterministic_baseline",
    report_warning: str | None = None,
    candidate_report_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    suffix = f"{subset}_{operator}_{len(changed_fields)}"
    conflict_locations = claim_locations(conflict_claims or []) if conflict_exists else []
    return {
        "sample_id": f"text_{result.case_id}_{identity}_{suffix}",
        "source_case_id": result.case_id,
        "modality": "abdomen_ct",
        "subset": subset,
        "conflict_type": conflict_type,
        "original_report": result.report,
        "modified_report": candidate_report,
        "candidate_report": candidate_report,
        "original_claims": [claim.to_dict() for claim in result.claims],
        "modified_claims": [claim.to_dict() for claim in (candidate_claims or [])],
        "modification": mutation,
        "volume_path": result.volume_path,
        "volume_sha256": result.volume_sha256,
        "render_spec": copy.deepcopy(DEFAULT_RENDER_SPEC),
        "image_array_sha256": result.image_array_sha256,
        "question": QUESTION,
        "report_generation": {
            "source_report": dict(result.report_provenance),
            "candidate_report": dict(candidate_report_provenance or report_rewrite_provenance(None, report_source, None)),
        },
        "conflict_exists": conflict_exists,
        "changed_fields": changed_fields,
        "conflict_locations": conflict_locations,
        "mutation_operator": operator,
        "modified_side": "text" if conflict_exists else "none",
        "gold_label": {
            "exists_conflict": conflict_exists,
            "conflict_type": conflict_type,
            "changed_fields": changed_fields,
            "conflict_locations": conflict_locations,
        },
        "metadata": {
            "source_facts": result.to_dict(),
            "candidate_claims": [claim.to_dict() for claim in (candidate_claims or [])],
            "mutation": mutation,
            "report_source": report_source,
            "report_warning": report_warning,
        },
        "version": result.version,
    }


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
    ]


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def nifti_array_sha256(path: Path) -> str:
    nib = __import__("nibabel")
    array = np.ascontiguousarray(np.asarray(nib.as_closest_canonical(nib.load(str(path))).dataobj, dtype=np.float32))
    hasher = hashlib.sha256()
    hasher.update(str(array.shape).encode("ascii"))
    hasher.update(array.dtype.str.encode("ascii"))
    hasher.update(array.tobytes(order="C"))
    return hasher.hexdigest()
