from __future__ import annotations

import copy
import json
import numpy as np
from dataclasses import replace
import hashlib
from pathlib import Path

from mmc_ct.text_side import LesionEvidence, StructuredClaim, TextBenchmarkConfig, TextCaseInput, analyze_text_case, audit_text_benchmark_rows, build_text_benchmark, generate_text_case, rewrite_report_safely
from mmc_ct.text_side import model_input_from_row, package_benchmark_rows
from mmc_ct.text_side.benchmark import assign_case_splits, clinically_distinct_fields, conflict_row, select_balanced_mutations, valid_mutation_candidates
from mmc_ct.text_side.conflicts import mutations_for_claim
from mmc_ct.text_side.model_input import DEFAULT_RENDER_SPEC
from mmc_ct.text_side.nifti_io import load_text_case_input, result_from_dict
from mmc_ct.text_side.reports import validate_report
from mmc_ct.schema_validation import validate_benchmark_rows_schema


def complete_case_input(
    case_id: str,
    organ: str,
    edited_ct: np.ndarray,
    lesion_mask: np.ndarray,
    organ_mask: np.ndarray,
    **kwargs,
) -> TextCaseInput:
    finding = str(kwargs.get("finding", "nodule"))
    evidence = () if not np.any(lesion_mask) else (
        LesionEvidence("source_complete", lesion_mask, finding, "source_annotation", 1),
    )
    return TextCaseInput(
        case_id,
        organ,
        edited_ct,
        lesion_mask,
        organ_mask,
        **kwargs,
        lesion_evidence=evidence,
        source_annotation_mask=lesion_mask.copy(),
    )


def test_liver_case_reports_segment_relative_density_and_texture() -> None:
    shape = (32, 32, 32)
    edited = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[4:28, 4:28, 4:28] = True
    edited[organ] = 80.0

    lesion = np.zeros(shape, dtype=bool)
    lesion[15:27, 14:26, 15:27] = True
    pattern = np.indices((12, 12, 12)).sum(axis=0) % 2
    edited[15:27, 14:26, 15:27] = np.where(pattern == 0, 35.0, 65.0)

    segment_7 = np.zeros(shape, dtype=bool)
    segment_7[14:28, 12:28, 14:28] = True

    result = analyze_text_case(
        complete_case_input(
            case_id="liver_case",
            organ="liver",
            edited_ct=edited,
            lesion_mask=lesion,
            organ_mask=organ,
            spacing_mm=(1.0, 1.0, 1.0),
            phase="portal_venous",
            liver_segment_masks=complete_liver_segments(organ, segment_7, target=7),
        )
    )

    fact = result.lesions[0]
    assert fact.location.fine == "S7"
    assert fact.location.evidence_level == "C"
    assert fact.density.category == "hypodense"
    assert fact.texture.category == "heterogeneous"
    assert "hepatic segment VII (S7)" in result.report
    assert "hypodense nodule" in result.report
    assert "heterogeneous internal attenuation" in result.report
    assert "tumor" not in result.report.lower()
    assert result.validation.passed


def test_liver_location_falls_back_when_segment_masks_overlap() -> None:
    shape = (40, 40, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[4:36, 4:36, 4:36] = True
    ct[organ] = 80.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[16:22, 16:22, 16:22] = True
    ct[lesion] = 45.0
    target = np.zeros(shape, dtype=bool)
    target[12:28, 12:28, 12:28] = True
    segments = complete_liver_segments(organ, target, target=7)
    segments[8] = segments[8] | segments[7]

    result = analyze_text_case(
        complete_case_input(
            "liver-overlap-qc", "liver", ct, lesion, organ,
            liver_segment_masks=segments,
        )
    )

    assert result.lesions[0].location.qc_passed is False
    assert result.lesions[0].location.fine is None
    assert result.validation.passed


def test_kidney_location_uses_organ_long_axis_and_small_lesion_suppresses_texture() -> None:
    shape = (32, 32, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[3:15, 8:24, 4:34] = True
    ct[organ] = 110.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[6:10, 13:17, 27:31] = True
    ct[lesion] = 70.0

    result = analyze_text_case(
        complete_case_input(
            case_id="left_kidney_upper",
            organ="kidney",
            edited_ct=ct,
            lesion_mask=lesion,
            organ_mask=organ,
            spacing_mm=(1.0, 1.0, 1.0),
            phase="unknown",
        )
    )

    fact = result.lesions[0]
    assert fact.location.fine == "left_upper_pole"
    assert fact.location.evidence_level == "B"
    assert fact.texture.category == "not_reportable"
    assert "upper pole of the left kidney" in result.report
    assert "internal attenuation" not in result.report


def test_pancreas_location_uses_qc_passed_medformer_subregions() -> None:
    shape = (36, 24, 24)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[3:33, 4:20, 4:20] = True
    ct[organ] = 90.0
    regions = {}
    for name, bounds in {"head": (3, 13), "body": (13, 23), "tail": (23, 33)}.items():
        mask = np.zeros(shape, dtype=bool)
        # A small connected prediction margin outside the source organ is allowed
        # and must not be miscounted as overlap between subregions.
        mask[bounds[0]:bounds[1], 3:21, 4:20] = True
        regions[name] = mask
    lesion = np.zeros(shape, dtype=bool)
    lesion[25:30, 9:15, 9:15] = True
    ct[lesion] = 40.0

    result = analyze_text_case(complete_case_input(
        "pancreas-tail",
        "pancreas",
        ct,
        lesion,
        organ,
        pancreas_subregion_masks=regions,
    ))

    location = result.lesions[0].location
    assert location.fine == "pancreas_tail"
    assert location.evidence_level == "C"
    assert location.source == "medformer_pants_pancreas_subregions"
    assert location.qc_passed
    assert "in the pancreatic tail" in result.report
    assert result.validation.passed


def test_pancreas_location_falls_back_when_subregions_overlap() -> None:
    shape = (30, 20, 20)
    ct = np.full(shape, 80.0, dtype=np.float32)
    organ = np.ones(shape, dtype=bool)
    lesion = np.zeros(shape, dtype=bool)
    lesion[20:26, 7:13, 7:13] = True
    regions = {name: np.ones(shape, dtype=bool) for name in ("head", "body", "tail")}

    result = analyze_text_case(complete_case_input(
        "pancreas-overlap-qc",
        "pancreas",
        ct,
        lesion,
        organ,
        pancreas_subregion_masks=regions,
    ))

    location = result.lesions[0].location
    assert location.fine is None
    assert not location.reportable
    assert not location.qc_passed
    assert "in the pancreas" in result.report


def test_bilateral_kidney_lesions_keep_independent_laterality() -> None:
    result = bilateral_kidney_result()

    assert len(result.claims) == 2
    assert all(claim.lesion_id is not None for claim in result.claims)
    assert {claim.laterality for claim in result.claims if claim.lesion_id} == {"left", "right"}
    assert {claim.location for claim in result.claims if claim.lesion_id} == {"left_upper_pole", "right_lower_pole"}
    assert "left kidney" in result.report
    assert "right kidney" in result.report
    assert result.validation.passed


def bilateral_kidney_result():
    return bilateral_kidney_result_with_laterality(None)


def bilateral_kidney_result_with_laterality(laterality: str | None):
    shape = (48, 32, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    kidneys = np.zeros(shape, dtype=bool)
    kidneys[3:15, 8:24, 4:34] = True
    kidneys[33:45, 8:24, 4:34] = True
    ct[kidneys] = 110.0
    lesions = np.zeros(shape, dtype=bool)
    lesions[6:10, 13:17, 27:31] = True
    lesions[36:40, 13:17, 9:13] = True
    ct[lesions] = 70.0

    return analyze_text_case(complete_case_input("bilateral_kidney", "kidney", ct, lesions, kidneys, laterality=laterality))


def test_single_kidney_presence_conflict_does_not_negate_both_kidneys() -> None:
    result = bilateral_kidney_result()
    claim_index, mutation = next(
        candidate
        for candidate in valid_mutation_candidates(result)
        if candidate[1].conflict_type == "existence_mismatch"
        and candidate[1].original.laterality == "left"
    )
    row = conflict_row(result, claim_index, mutation, rewriter=None)

    report = row["candidate_report"]
    mutation = row["metadata"]["mutation"]
    candidate_claims = row["metadata"]["candidate_claims"]
    source_claims = row["metadata"]["source_facts"]["claims"]
    assert row["original_report"] == row["metadata"]["source_facts"]["report"]
    assert row["modified_report"] == report
    assert row["original_claims"] == source_claims
    assert row["modified_claims"] == candidate_claims
    assert row["modification"] == mutation
    assert "upper pole of the left kidney" in report
    assert "right kidney" in report
    assert "No focal abnormal attenuation is identified in the kidney" not in report
    assert "No focal renal lesion." not in report
    assert mutation["mutated"]["laterality"] == mutation["original"]["laterality"]
    assert mutation["mutated"]["location"] == mutation["original"]["location"]
    assert row["modified_side"] == "text"
    assert row["image_array_sha256"]
    assert row["image_array_sha256"] == row["metadata"]["source_facts"]["image_array_sha256"]
    assert row["conflict_locations"] == row["gold_label"]["conflict_locations"]
    assert row["conflict_locations"][0]["location"] == mutation["original"]["location"]
    assert "anatomical location" in row["question"]
    changed_id = mutation["mutated"]["claim_id"]
    assert [claim for claim in candidate_claims if claim["claim_id"] != changed_id] == [
        claim for claim in source_claims if claim["claim_id"] != changed_id
    ]


def test_packaged_text_case_keeps_full_reports_and_exposes_only_model_inputs(tmp_path: Path) -> None:
    shape = (40, 32, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[3:15, 8:24, 4:34] = True
    organ[25:37, 8:24, 4:34] = True
    ct[organ] = 110.0
    lesions = np.zeros(shape, dtype=bool)
    lesions[6:10, 13:17, 27:31] = True
    lesions[28:32, 13:17, 9:13] = True
    ct[lesions] = 70.0
    volume = tmp_path / "case.nii.gz"
    nib = __import__("nibabel")
    nib.save(nib.Nifti1Image(ct, np.eye(4)), volume)
    digest = hashlib.sha256(volume.read_bytes()).hexdigest()
    result = analyze_text_case(
        complete_case_input(
            "packaged_case", "kidney", ct, lesions, organ,
            metadata={"volume_path": str(volume.resolve()), "volume_sha256": digest},
        )
    )
    rows = build_text_benchmark(
        [result],
        TextBenchmarkConfig(include_clean=False, include_near_hard_negatives=False, max_conflicts_per_case=1),
        rewriter=None,
    )
    output = tmp_path / "benchmark" / "benchmark_cases.jsonl"
    packaged = package_benchmark_rows(rows, output)
    row = packaged[0]
    row["render_spec"]["output_size"][0] = 128
    assert DEFAULT_RENDER_SPEC["output_size"] == [512, 512]
    row["render_spec"]["output_size"][0] = 512
    validate_benchmark_rows_schema([row])
    invalid_row = copy.deepcopy(row)
    invalid_row.pop("candidate_report")
    try:
        validate_benchmark_rows_schema([invalid_row])
    except ValueError as exc:
        assert "benchmark_schema_validation_failed" in str(exc)
    else:
        raise AssertionError("text benchmark schema must reject a missing model-visible report")

    assert row["original_report"] == result.report
    assert len(row["original_claims"]) == len(result.claims) == 2
    assert len(row["modified_claims"]) == len(result.claims)
    changed_id = row["modification"]["mutated"]["claim_id"]
    assert [claim for claim in row["modified_claims"] if claim["claim_id"] != changed_id] == [
        claim for claim in row["original_claims"] if claim["claim_id"] != changed_id
    ]
    assert row["volume_path"].startswith("volumes/")
    assert (output.parent / row["volume_path"]).is_file()

    model_input = model_input_from_row(row, output.parent)
    assert set(model_input) == {"image_paths", "candidate_report", "question"}
    assert model_input["candidate_report"] == row["modified_report"]
    assert all(Path(path).is_file() for path in model_input["image_paths"])
    rendered_path = Path(model_input["image_paths"][0])
    Image = __import__("PIL.Image", fromlist=["Image"])
    with Image.open(rendered_path) as rendered_image:
        assert rendered_image.size == (2560, 512)
        assert rendered_image.mode == "L"
    render_metadata = json.loads(rendered_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(render_metadata["slice_indices"]) == 5
    assert render_metadata["canonical_volume_shape"] == list(shape)
    assert render_metadata["png_sha256"] == hashlib.sha256(rendered_path.read_bytes()).hexdigest()
    expected_png = rendered_path.read_bytes()
    rendered_path.write_bytes(b"corrupted-cache")

    repaired_input = model_input_from_row(row, output.parent)

    assert Path(repaired_input["image_paths"][0]).read_bytes() == expected_png


def test_kidney_laterality_uses_full_anatomical_frame_after_roi_crop() -> None:
    shape = (64, 32, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    kidney = np.zeros(shape, dtype=bool)
    kidney[8:22, 8:24, 4:34] = True
    ct[kidney] = 110.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[17:21, 13:17, 16:20] = True
    ct[lesion] = 70.0

    result = analyze_text_case(complete_case_input("cropped_left_kidney", "kidney", ct, lesion, kidney))

    assert result.claims[0].laterality == "left"


def test_qwen_cannot_append_bilateral_normality_to_positive_kidney_report() -> None:
    result = bilateral_kidney_result()
    for sentence in (
        "Both kidneys are unremarkable.",
        "No renal abnormality is seen bilaterally.",
        "The kidneys appear normal.",
        "No focal renal lesion.",
    ):
        rewritten = rewrite_report_safely(result, lambda _prompt, value=sentence: result.report + "\n" + value)
        assert rewritten.report == result.report
        assert any(issue.code == "qwen_rewrite_rejected" for issue in rewritten.validation.issues)


def test_normalized_network_tensor_is_rejected_as_non_hu_input() -> None:
    ct = np.zeros((20, 20, 20), dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[2:18, 2:18, 2:18] = True
    lesion = np.zeros_like(ct, dtype=bool)
    lesion[7:13, 7:13, 7:13] = True

    result = analyze_text_case(
        complete_case_input("normalized", "liver", ct, lesion, organ)
    )

    assert not result.validation.passed
    assert any(issue.code == "normalized_not_hu" for issue in result.validation.issues)
    assert result.lesions == []


def test_exophytic_growth_is_reported_only_when_extra_organ_region_really_changed() -> None:
    shape = (32, 32, 32)
    original = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[4:22, 5:27, 5:27] = True
    original[organ] = 90.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[17:27, 12:22, 12:22] = True
    edited = original.copy()
    edited[lesion] = 55.0

    result = analyze_text_case(
        complete_case_input(
            "exophytic",
            "liver",
            edited,
            lesion,
            organ,
            original_ct=original,
        )
    )

    fact = result.lesions[0]
    assert fact.growth.exophytic
    assert fact.growth.reportable
    assert fact.growth.extra_organ_ratio == 0.5
    assert fact.growth.extra_region_changed_fraction == 1.0
    assert "extending beyond the original organ contour" in result.report


def test_qwen_hallucination_is_rejected_and_deterministic_report_is_kept(monkeypatch) -> None:
    ct = np.full((24, 24, 24), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[3:21, 3:21, 3:21] = True
    ct[organ] = 85.0
    lesion = np.zeros_like(ct, dtype=bool)
    lesion[8:16, 8:16, 8:16] = True
    ct[lesion] = 45.0
    case = complete_case_input("qwen_guard", "liver", ct, lesion, organ)
    result = analyze_text_case(case)

    rewritten = rewrite_report_safely(result, lambda _prompt: "Findings: Malignant liver tumor with metastasis.")

    assert rewritten.report == result.report
    assert rewritten.validation.passed
    assert any(issue.code == "qwen_rewrite_rejected" for issue in rewritten.validation.issues)

    accepted = rewrite_report_safely(result, lambda _prompt: result.report)
    assert accepted.report_source == "qwen_validated"

    failed = rewrite_report_safely(result, lambda _prompt: (_ for _ in ()).throw(RuntimeError("model unavailable")))
    assert failed.report == result.report
    assert failed.report_source == "deterministic_baseline"
    assert any(issue.code == "qwen_rewrite_failed" for issue in failed.validation.issues)

    from mmc_ct.text_side import pipeline as pipeline_module
    monkeypatch.setattr(
        pipeline_module,
        "default_qwen_rewriter",
        lambda: lambda prompt: json.loads(prompt.split("INPUT_JSON=", 1)[1])["baseline_report"],
    )
    generated = generate_text_case(case)
    assert generated.report_source == "qwen_validated"


def test_reportable_location_density_and_texture_have_field_level_conflicts() -> None:
    shape = (32, 32, 32)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[3:29, 3:29, 3:29] = True
    ct[organ] = 90.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[12:24, 12:24, 12:24] = True
    pattern = np.indices((12, 12, 12)).sum(axis=0) % 2
    ct[12:24, 12:24, 12:24] = np.where(pattern == 0, 35.0, 65.0)
    segment = np.zeros(shape, dtype=bool)
    segment[10:28, 10:28, 10:28] = True
    result = analyze_text_case(complete_case_input("field_conflicts", "liver", ct, lesion, organ, liver_segment_masks=complete_liver_segments(organ, segment, target=7)))

    mutations = mutations_for_claim(result.claims[0])
    conflict_types = {mutation.conflict_type for mutation in mutations}

    assert {"location_mismatch", "density_mismatch", "texture_mismatch"} <= conflict_types
    assert all(len(mutation.changed_fields) == 1 for mutation in mutations)


def test_benchmark_contains_clean_text_conflict_and_near_only() -> None:
    left = kidney_result("left_case", left=True)
    right = kidney_result("right_case", left=False)

    rows = build_text_benchmark(
        [left, right],
        TextBenchmarkConfig(include_near_hard_negatives=True, max_conflicts_per_case=3, max_near_per_case=1),
        rewriter=None,
    )
    subsets = {row["subset"] for row in rows}

    assert subsets == {"CleanSet", "TextConflictSet", "NearHardNegativeSet"}
    assert "FarCaseMismatchSet" not in subsets
    assert all(row["conflict_type"] != "cross_case_mismatch" for row in rows)
    near = [row for row in rows if row["subset"] == "NearHardNegativeSet"]
    assert near
    assert all(row["changed_fields"] == ["laterality"] for row in near)
    assert len({row["sample_id"] for row in rows}) == len(rows)


def test_conflict_cap_balances_types_and_lesions_without_order_bias() -> None:
    result = bilateral_kidney_result()
    candidates = valid_mutation_candidates(result)
    selected = select_balanced_mutations(result.case_id, candidates, limit=4, seed="balance-test")
    reversed_selected = select_balanced_mutations(result.case_id, list(reversed(candidates)), limit=4, seed="balance-test")
    def identity(values):
        return [(mutation.conflict_type, mutation.original.claim_id, mutation.operator) for _, mutation in values]

    assert identity(selected) == identity(reversed_selected)
    assert len({mutation.conflict_type for _, mutation in selected}) == 4
    assert len({mutation.original.lesion_id for _, mutation in selected}) == 2

    available_types = {mutation.conflict_type for _, mutation in candidates}
    selected_across_cases = {
        mutation.conflict_type
        for case_index in range(20)
        for _, mutation in select_balanced_mutations(f"case-{case_index}", candidates, limit=4, seed="balance-test")
    }
    assert selected_across_cases == available_types


def test_pancreas_subregions_are_eligible_for_location_conflicts() -> None:
    expected = {
        "pancreas_head": "pancreas_tail",
        "pancreas_body": "pancreas_head",
        "pancreas_tail": "pancreas_head",
        "pancreas_head/body": "pancreas_tail",
        "pancreas_body/tail": "pancreas_head",
    }
    for location, replacement in expected.items():
        claim = StructuredClaim(
            f"claim_{location}", "pancreas", "present", "nodule",
            f"lesion_{location}", location=location, size_mm=10.0, count=1, density="hypodense",
        )
        mutation = next(
            mutation for mutation in mutations_for_claim(claim)
            if mutation.conflict_type == "location_mismatch"
        )
        assert mutation.mutated.location == replacement


def test_near_hard_negative_excludes_multi_lesion_cases() -> None:
    rows = build_text_benchmark(
        [bilateral_kidney_result(), kidney_result("single_right", left=False)],
        TextBenchmarkConfig(include_clean=False, include_text_conflicts=False, include_near_hard_negatives=True, max_near_per_case=1),
        rewriter=None,
    )

    assert rows == []


def test_small_case_split_keeps_all_requested_splits_nonempty_and_deterministic() -> None:
    results = [kidney_result(f"split_case_{index}", left=index % 2 == 0) for index in range(3)]
    assignments = assign_case_splits(results, seed="split-test", ratios=(0.8, 0.1, 0.1))
    reversed_assignments = assign_case_splits(list(reversed(results)), seed="split-test", ratios=(0.8, 0.1, 0.1))

    assert assignments == reversed_assignments
    assert set(assignments.values()) == {"train", "validation", "test"}


def test_every_conflict_report_exactly_matches_its_candidate_claims() -> None:
    rows = build_text_benchmark(
        [bilateral_kidney_result()],
        TextBenchmarkConfig(include_clean=False, include_near_hard_negatives=False, max_conflicts_per_case=100),
        rewriter=None,
    )

    assert rows
    assert all(row["conflict_type"] != "count_mismatch" for row in rows)
    for row in rows:
        claims = [StructuredClaim(**claim) for claim in row["metadata"]["candidate_claims"]]
        assert len(row["changed_fields"]) == 1
        assert validate_report(row["candidate_report"], claims).passed, row["sample_id"]

    corrupted = copy.deepcopy(rows[0])
    corrupted["metadata"]["candidate_claims"][0]["size_mm"] = 999.0
    try:
        audit_text_benchmark_rows([corrupted])
    except ValueError as exc:
        assert "mismatch" in str(exc)
    else:
        raise AssertionError("corrupted candidate claims must be rejected before output")


def test_count_conflict_preserves_lesion_size_and_other_attributes() -> None:
    result = kidney_result("single_count", left=True)
    rows = build_text_benchmark(
        [result],
        TextBenchmarkConfig(include_clean=False, include_near_hard_negatives=False, max_conflicts_per_case=100),
        rewriter=None,
    )
    row = next(row for row in rows if row["mutation_operator"] == "count_swap")
    mutation = row["metadata"]["mutation"]

    assert row["changed_fields"] == ["count"]
    assert mutation["mutated"]["size_mm"] == mutation["original"]["size_mm"]
    assert mutation["mutated"]["location"] == mutation["original"]["location"]
    assert mutation["mutated"]["density"] == mutation["original"]["density"]
    assert f'{mutation["original"]["size_mm"]:.0f} mm' in row["candidate_report"]
    assert "3 hypodense nodules" in row["candidate_report"]

    count_claim = StructuredClaim(**mutation["mutated"])
    misleading = "Findings:\nA 3 mm hypodense nodule is present in the upper pole of the left kidney.\n\nImpression:\nA hypodense renal nodule."
    validation = validate_report(misleading, [count_claim.__class__(**{**count_claim.to_dict(), "size_mm": 3.0})])
    assert not validation.passed
    assert any(issue.code == "count_omitted" for issue in validation.issues)


def test_all_mutation_operators_change_only_their_declared_semantic_scope() -> None:
    claim = StructuredClaim(
        claim_id="rich_kidney_claim",
        lesion_id="lesion_001",
        organ="kidney",
        presence="present",
        finding="nodule",
        laterality="left",
        location="left_upper_pole",
        size_mm=20.0,
        count=1,
        density="hypodense",
        texture="heterogeneous",
        exophytic=False,
        evidence_levels={"presence": "A", "location": "B", "size_mm": "B", "density": "C", "texture": "C"},
    )
    allowed_changes = {
        "existence_mismatch": {"presence", "lesion_id", "size_mm", "count", "density", "texture", "exophytic"},
        "organ_mismatch": {"organ", "laterality", "location"},
        "laterality_mismatch": {"laterality", "location"},
        "location_mismatch": {"location"},
        "size_mismatch": {"size_mm"},
        "count_mismatch": {"count"},
        "type_mismatch": {"finding"},
        "density_mismatch": {"density"},
        "texture_mismatch": {"texture"},
    }

    mutations = mutations_for_claim(claim)

    assert {mutation.conflict_type for mutation in mutations} == set(allowed_changes)
    for mutation in mutations:
        before = mutation.original.to_dict()
        after = mutation.mutated.to_dict()
        actual_changes = {field for field in before if before[field] != after[field]}
        assert actual_changes == allowed_changes[mutation.conflict_type], mutation.operator
        assert mutation.changed_fields == ({
            "existence_mismatch": "presence",
            "organ_mismatch": "organ",
            "laterality_mismatch": "laterality",
            "location_mismatch": "location",
            "size_mismatch": "size_mm",
            "count_mismatch": "count",
            "type_mismatch": "finding",
            "density_mismatch": "density",
            "texture_mismatch": "texture",
        }[mutation.conflict_type],)


def test_benchmark_candidate_reports_use_qwen_by_default_adapter_and_keep_gates() -> None:
    result = kidney_result("qwen_benchmark", left=True)

    def echo_baseline(prompt: str) -> str:
        return json.loads(prompt.split("INPUT_JSON=", 1)[1])["baseline_report"]

    accepted = build_text_benchmark(
        [result],
        TextBenchmarkConfig(include_clean=False, include_near_hard_negatives=False, max_conflicts_per_case=1),
        rewriter=echo_baseline,
    )[0]
    rejected = build_text_benchmark(
        [result],
        TextBenchmarkConfig(include_clean=False, include_near_hard_negatives=False, max_conflicts_per_case=1),
        rewriter=lambda _prompt: "Findings:\nBoth kidneys are unremarkable.\n\nImpression:\nNo focal renal lesion.",
    )[0]

    assert accepted["metadata"]["report_source"] == "qwen_validated"
    assert accepted["metadata"]["report_warning"] is None
    assert accepted["report_generation"]["source_report"]["source"] == "deterministic_baseline"
    assert accepted["report_generation"]["candidate_report"]["source"] == "qwen_validated"
    assert accepted["report_generation"]["candidate_report"]["model"] == "echo_baseline"
    assert rejected["metadata"]["report_source"] == "deterministic_baseline"
    assert rejected["metadata"]["report_warning"] == "qwen_rewrite_rejected"
    assert rejected["report_generation"]["candidate_report"]["warning"] == "qwen_rewrite_rejected"
    audit_text_benchmark_rows([accepted])
    audit_text_benchmark_rows([rejected])


def test_adversarial_reports_cannot_swap_claim_attributes_or_add_facts() -> None:
    left = StructuredClaim("left", "kidney", "present", "nodule", "lesion_left", "left", "left_upper_pole", 10.0, 1, "hypodense")
    right = StructuredClaim("right", "kidney", "present", "nodule", "lesion_right", "right", "right_lower_pole", 20.0, 1, "hyperdense")
    swapped = (
        "Findings:\nA 20 mm hyperdense nodule is present in the upper pole of the left kidney. "
        "A 10 mm hypodense nodule is present in the lower pole of the right kidney.\n\n"
        "Impression:\nBilateral renal nodules."
    )
    wrong_organ = "Findings:\nA 10 mm hypodense pancreatic nodule is present in the pancreas.\n\nImpression:\nPancreatic nodule."
    negated_positive = "Findings:\nA 10 mm hypodense hepatic nodule is not present in the liver.\n\nImpression:\nNo focal hepatic lesion."
    liver_claim = StructuredClaim("liver", "liver", "present", "nodule", "lesion_liver", None, "liver", 10.0, 1, "hypodense")

    assert not validate_report(swapped, [left, right]).passed
    assert not validate_report(wrong_organ, [replace(liver_claim)]).passed
    assert not validate_report(negated_positive, [liver_claim]).passed

    left_absent = replace(left, presence="absent", lesion_id=None, size_mm=None, count=0, density=None)
    mixed = (
        "Findings:\nNo focal abnormal attenuation is identified in the upper pole of the left kidney. "
        "A 20 mm hyperdense nodule is present in the lower pole of the right kidney. "
        "The bilateral renal parenchyma is unremarkable.\n\nImpression:\nRight renal nodule."
    )
    assert not validate_report(mixed, [left_absent, right]).passed

    negative_kidney = StructuredClaim("negative", "kidney", "absent", "focal lesion", None, None, None, None, 0)
    added_adrenal = (
        "Findings:\nNo focal abnormal attenuation is identified in the kidney. A 2 cm adrenal nodule is seen.\n\n"
        "Impression:\nNo focal renal lesion."
    )
    metastases = (
        "Findings:\nA 10 mm hypodense nodule is present in the liver. Metastases are suspected.\n\n"
        "Impression:\n10 mm hypodense hepatic nodule in the liver."
    )
    empty_findings = "Findings:\n\nImpression:\nA 10 mm hypodense hepatic nodule is present in the liver."
    assert not validate_report(added_adrenal, [negative_kidney]).passed
    assert not validate_report(metastases, [liver_claim]).passed
    assert not validate_report(empty_findings, [liver_claim]).passed


def test_report_qc_rejects_incomplete_or_nonclinical_impressions() -> None:
    claim = StructuredClaim(
        "claim_001", "liver", "present", "nodule", "lesion_001",
        location="S7", size_mm=10.0, count=1, density="hypodense",
    )
    findings = "Findings:\nA 10 mm hypodense nodule is present in hepatic segment VII (S7)."
    for impression in ("1", "Incomplete", "Liver findings noted.", "Hepatic nodule"):
        validation = validate_report(f"{findings}\n\nImpression:\n{impression}", [claim])
        assert not validation.passed
    assert validate_report(f"{findings}\n\nImpression:\nHypodense hepatic nodule.", [claim]).passed


def test_one_findings_sentence_cannot_satisfy_two_identical_lesion_claims() -> None:
    first = StructuredClaim("claim_001", "liver", "present", "nodule", "lesion_001", location="S7", size_mm=10.0, count=1, density="hypodense")
    second = replace(first, claim_id="claim_002", lesion_id="lesion_002")
    incomplete = (
        "Findings:\nA 10 mm hypodense nodule is present in hepatic segment VII (S7).\n\n"
        "Impression:\n10 mm hypodense hepatic nodule in hepatic segment VII (S7)."
    )

    validation = validate_report(incomplete, [first, second])

    assert not validation.passed
    assert any(issue.code == "claim_not_grounded" and "claim_002" in issue.message for issue in validation.issues)


def test_extra_same_organ_finding_sentence_is_rejected() -> None:
    claim = StructuredClaim("claim_001", "liver", "present", "nodule", "lesion_001", location="S7", size_mm=10.0, count=1, density="hypodense")
    report = (
        "Findings:\nA 10 mm hypodense nodule is present in hepatic segment VII (S7). "
        "An additional nodule is present in the liver.\n\n"
        "Impression:\n10 mm hypodense hepatic nodule in hepatic segment VII (S7)."
    )

    validation = validate_report(report, [claim])

    assert not validation.passed
    assert any(issue.code == "unsupported_finding_sentence" for issue in validation.issues)


def test_fact_extraction_rejects_wrong_organ_and_ignores_tiny_components() -> None:
    shape = (40, 40, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[4:24, 4:24, 4:24] = True
    ct[organ] = 80.0
    outside = np.zeros(shape, dtype=bool)
    outside[30:34, 30:34, 30:34] = True
    ct[outside] = 45.0

    invalid = analyze_text_case(complete_case_input("outside_liver", "liver", ct, outside, organ))

    assert not invalid.validation.passed
    assert invalid.claims == []
    assert invalid.report == ""
    assert any(issue.code == "lesion_not_connected_to_organ" for issue in invalid.validation.issues)

    lesion = np.zeros(shape, dtype=bool)
    lesion[10:14, 10:14, 10:14] = True
    lesion[20, 20, 20] = True
    ct[lesion] = 45.0
    filtered = analyze_text_case(complete_case_input("tiny_noise", "liver", ct, lesion, organ))

    assert filtered.validation.passed
    assert len(filtered.claims) == 1
    assert any(issue.code == "tiny_lesion_component_ignored" for issue in filtered.validation.issues)


def test_bilateral_geometry_rejects_single_case_laterality_override() -> None:
    result = bilateral_kidney_result_with_laterality("left")

    assert not result.validation.passed
    assert result.claims == []
    assert any(issue.code == "laterality_conflicts_with_geometry" for issue in result.validation.issues)


def test_benchmark_recomputes_mutation_and_source_fact_invariants() -> None:
    result = kidney_result("audit_attack", left=True)
    rows = build_text_benchmark(
        [result],
        TextBenchmarkConfig(include_clean=False, include_near_hard_negatives=False, max_conflicts_per_case=100),
        rewriter=None,
    )
    size_row = next(copy.deepcopy(row) for row in rows if row["conflict_type"] == "size_mismatch")
    size_row["metadata"]["mutation"]["mutated"]["density"] = "hyperdense"
    size_row["metadata"]["candidate_claims"][0]["density"] = "hyperdense"
    size_row["candidate_report"] = size_row["candidate_report"].replace("hypodense", "hyperdense")
    try:
        audit_text_benchmark_rows([size_row])
    except ValueError as exc:
        assert "mutation_scope_violation" in str(exc)
    else:
        raise AssertionError("undeclared second field mutation must be rejected")

    tampered_source = replace(result, lesions=[])
    try:
        build_text_benchmark([tampered_source], rewriter=None)
    except ValueError as exc:
        assert "source_" in str(exc) and "mismatch" in str(exc)
    else:
        raise AssertionError("persisted validation flag must not override fact-claim mismatch")


def test_near_hard_negative_detects_relative_size_and_exophytic_differences() -> None:
    anchor = StructuredClaim("a", "kidney", "present", "nodule", "a", "left", "left_upper_pole", 5.0, 1, "hypodense", None, False)
    donor = replace(anchor, claim_id="b", lesion_id="b", laterality="right", location="right_upper_pole", size_mm=14.0, exophytic=True)

    assert set(clinically_distinct_fields(anchor, donor)) == {"laterality", "size_mm", "exophytic"}


def kidney_result(case_id: str, *, left: bool):
    shape = (40, 32, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    x0 = 3 if left else 25
    organ[x0 : x0 + 12, 8:24, 4:34] = True
    ct[organ] = 110.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[x0 + 3 : x0 + 7, 13:17, 27:31] = True
    ct[lesion] = 70.0
    return analyze_text_case(complete_case_input(case_id, "kidney", ct, lesion, organ))


def complete_liver_segments(organ: np.ndarray, target_mask: np.ndarray, *, target: int) -> dict[int, np.ndarray]:
    target_inside = target_mask & organ
    segments = {index: np.zeros_like(organ, dtype=bool) for index in range(1, 9)}
    segments[target] = target_inside
    fallback = 1 if target != 1 else 2
    available = np.argwhere(organ & ~target_inside)
    reserved = np.zeros_like(organ, dtype=bool)
    cursor = 0
    for index in range(1, 9):
        if index in {target, fallback}:
            continue
        coord = tuple(available[cursor])
        segments[index][coord] = True
        reserved[coord] = True
        cursor += 1
    segments[fallback] = organ & ~target_inside & ~reserved
    return segments


def test_qwen_wrong_couinaud_segment_is_rejected() -> None:
    shape = (24, 24, 24)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[2:22, 2:22, 2:22] = True
    ct[organ] = 85.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[8:16, 8:16, 8:16] = True
    ct[lesion] = 45.0
    target = np.zeros(shape, dtype=bool)
    target[7:17, 7:17, 7:17] = True
    result = analyze_text_case(complete_case_input("wrong_segment", "liver", ct, lesion, organ, liver_segment_masks=complete_liver_segments(organ, target, target=7)))

    wrong = result.report.replace("segment VII (S7)", "segment VIII (S8)")
    rewritten = rewrite_report_safely(result, lambda _prompt: wrong)

    assert rewritten.report == result.report
    assert any(issue.code == "qwen_rewrite_rejected" for issue in rewritten.validation.issues)


def test_couinaud_junction_accepts_both_expected_segments_but_rejects_a_third() -> None:
    claim = kidney_result("placeholder", left=True).claims[0]
    claim = claim.__class__(**{**claim.to_dict(), "organ": "liver", "laterality": None, "location": "S6/S5"})
    valid = "Findings:\nA 4 mm hypodense nodule is present at the S6/S5 segmental junction.\n\nImpression:\n4 mm hypodense hepatic nodule at the S6/S5 segmental junction."

    assert validate_report(valid, [claim]).passed
    assert not validate_report(valid.replace("S6/S5", "S6/S5/S8"), [claim]).passed


def test_distance_transforms_are_limited_to_local_lesion_roi(monkeypatch) -> None:
    shape = (160, 160, 160)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[20:140, 20:140, 20:140] = True
    ct[organ] = 80.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[75:85, 75:85, 75:85] = True
    ct[lesion] = 45.0
    from mmc_ct.text_side import facts as facts_module

    original = facts_module.ndimage.distance_transform_edt
    observed_shapes = []

    def recording_distance_transform(array, *args, **kwargs):
        observed_shapes.append(array.shape)
        return original(array, *args, **kwargs)

    monkeypatch.setattr(facts_module.ndimage, "distance_transform_edt", recording_distance_transform)
    analyze_text_case(complete_case_input("roi", "liver", ct, lesion, organ))

    assert observed_shapes
    assert all(np.prod(value) < np.prod(shape) / 20 for value in observed_shapes)


def test_nifti_entrypoint_preserves_geometry_and_result_round_trip(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (24, 24, 24)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=np.uint8)
    organ[2:22, 2:22, 2:22] = 1
    ct[organ > 0] = 80.0
    lesion = np.zeros(shape, dtype=np.uint8)
    lesion[8:16, 8:16, 8:16] = 1
    ct[lesion > 0] = 45.0
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    paths = {}
    for name, array in (("ct", ct), ("organ", organ), ("lesion", lesion)):
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(array, affine), path)
        paths[name] = str(path)

    case = load_text_case_input(
        case_id="nifti_case",
        organ="liver",
        edited_ct_path=paths["ct"],
        organ_mask_path=paths["organ"],
        source_annotation_path=paths["lesion"],
        source_label_findings={1: "nodule"},
    )
    result = analyze_text_case(case)
    restored = result_from_dict(result.to_dict())

    assert case.spacing_mm == (1.0, 1.0, 2.0)
    assert restored.to_dict() == result.to_dict()


def test_nifti_entrypoint_selects_organ_and_lesion_from_multilabel_map(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (20, 20, 20)
    ct = np.full(shape, -100.0, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.int16)
    labels[2:18, 2:18, 2:18] = 1
    labels[7:13, 7:13, 7:13] = 2
    ct[labels == 1] = 80.0
    ct[labels == 2] = 45.0
    ct_path, label_path = tmp_path / "ct.nii.gz", tmp_path / "labels.nii.gz"
    nib.save(nib.Nifti1Image(ct, np.eye(4)), ct_path)
    nib.save(nib.Nifti1Image(labels, np.eye(4)), label_path)

    case = load_text_case_input(
        case_id="multilabel",
        organ="liver",
        edited_ct_path=str(ct_path),
        organ_mask_path=str(label_path),
        organ_labels=(1,),
        source_annotation_path=str(label_path),
        source_label_findings={2: "nodule"},
    )

    assert int(case.lesion_mask.sum()) == 6**3
    assert int(case.organ_mask.sum()) == 16**3


def test_nifti_kidney_laterality_uses_canonical_ras_world_coordinates(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (64, 32, 40)
    ct = np.full(shape, -100.0, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.int16)
    labels[8:22, 8:24, 4:34] = 1
    labels[14:20, 12:18, 26:32] = 2
    ct[labels > 0] = 110.0
    ct[labels == 2] = 70.0
    affine = np.eye(4)
    affine[0, 3] = -32.0
    ct_path, label_path = tmp_path / "kidney_ct.nii.gz", tmp_path / "kidney_labels.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), ct_path)
    nib.save(nib.Nifti1Image(labels, affine), label_path)

    case = load_text_case_input(
        case_id="ras_left_kidney",
        organ="kidney",
        edited_ct_path=str(ct_path),
        organ_mask_path=str(label_path),
        organ_labels=(1,),
        source_annotation_path=str(label_path),
        source_label_findings={2: "nodule"},
    )
    result = analyze_text_case(case)

    assert result.claims[0].laterality == "left"


def test_complete_nifti_loader_rejects_unmapped_source_lesion_labels(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (24, 24, 24)
    ct = np.full(shape, -100.0, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.int16)
    labels[3:21, 3:21, 3:21] = 1
    labels[8:12, 8:12, 8:12] = 2
    ct[labels == 1] = 80.0
    ct[labels == 2] = 35.0
    generated = np.zeros(shape, dtype=np.uint8)
    generated[15:19, 15:19, 15:19] = 1
    ct_path = tmp_path / "ct.nii.gz"
    labels_path = tmp_path / "labels.nii.gz"
    generated_path = tmp_path / "generated.nii.gz"
    nib.save(nib.Nifti1Image(ct, np.eye(4)), ct_path)
    nib.save(nib.Nifti1Image(labels, np.eye(4)), labels_path)
    nib.save(nib.Nifti1Image(generated, np.eye(4)), generated_path)

    try:
        load_text_case_input(
            case_id="unmapped-source-lesion",
            organ="liver",
            edited_ct_path=str(ct_path),
            organ_mask_path=str(labels_path),
            organ_labels=(1,),
            source_annotation_path=str(labels_path),
            source_label_findings={},
            generated_lesion_mask_path=str(generated_path),
            generated_finding="nodule",
        )
    except ValueError as exc:
        assert "unmapped_source_lesion_labels:[2]" in str(exc)
    else:
        raise AssertionError("formal loading must reject source lesion labels that were not mapped")


def test_complete_nifti_loader_reports_source_and_generated_lesions_with_independent_findings(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (32, 32, 32)
    ct = np.full(shape, -100.0, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.int16)
    labels[3:29, 3:29, 3:29] = 1
    labels[8:14, 8:14, 8:14] = 3
    ct[labels == 1] = 85.0
    ct[labels == 3] = 20.0
    generated = np.zeros(shape, dtype=np.uint8)
    generated[19:25, 19:25, 19:25] = 1
    ct[generated > 0] = 45.0
    ct_path = tmp_path / "ct.nii.gz"
    labels_path = tmp_path / "labels.nii.gz"
    generated_path = tmp_path / "generated.nii.gz"
    nib.save(nib.Nifti1Image(ct, np.eye(4)), ct_path)
    nib.save(nib.Nifti1Image(labels, np.eye(4)), labels_path)
    nib.save(nib.Nifti1Image(generated, np.eye(4)), generated_path)

    case = load_text_case_input(
        case_id="complete-mixed-lesions",
        organ="kidney",
        edited_ct_path=str(ct_path),
        organ_mask_path=str(labels_path),
        organ_labels=(1,),
        source_annotation_path=str(labels_path),
        source_label_findings={3: "cystic lesion"},
        generated_lesion_mask_path=str(generated_path),
        generated_finding="nodule",
    )
    result = analyze_text_case(case)

    assert result.validation.passed
    assert len(result.claims) == 2
    assert {claim.finding for claim in result.claims} == {"cystic lesion", "nodule"}
    assert "cystic lesion" in result.report
    assert "nodule" in result.report


def test_benchmark_rejects_legacy_single_mask_without_source_completeness_evidence() -> None:
    shape = (24, 24, 24)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[3:21, 3:21, 3:21] = True
    ct[organ] = 80.0
    lesion = np.zeros(shape, dtype=bool)
    lesion[9:15, 9:15, 9:15] = True
    ct[lesion] = 40.0
    result = analyze_text_case(TextCaseInput("legacy-incomplete", "liver", ct, lesion, organ))

    try:
        build_text_benchmark([result], rewriter=None)
    except ValueError as exc:
        assert "source_lesion_completeness_not_verified" in str(exc)
    else:
        raise AssertionError("benchmark export must reject caller-authoritative legacy lesion masks")


def test_analysis_rejects_complete_mask_that_differs_from_per_lesion_evidence_union() -> None:
    shape = (24, 24, 24)
    ct = np.full(shape, 80.0, dtype=np.float32)
    organ = np.ones(shape, dtype=bool)
    source = np.zeros(shape, dtype=bool)
    source[5:10, 5:10, 5:10] = True
    incorrect_union = source.copy()
    incorrect_union[15:19, 15:19, 15:19] = True
    case = TextCaseInput(
        "evidence-union-mismatch",
        "liver",
        ct,
        incorrect_union,
        organ,
        lesion_evidence=(LesionEvidence("source", source, "nodule", "source_annotation", 2),),
        source_annotation_mask=source,
    )

    result = analyze_text_case(case)

    assert not result.validation.passed
    assert result.completeness_audit["passed"] is False
    assert any(issue.code == "lesion_evidence_union_mismatch" for issue in result.validation.issues)


def test_analysis_rejects_overlapping_or_duplicate_per_lesion_evidence() -> None:
    shape = (24, 24, 24)
    ct = np.full(shape, 80.0, dtype=np.float32)
    organ = np.ones(shape, dtype=bool)
    source = np.zeros(shape, dtype=bool)
    source[5:11, 5:11, 5:11] = True
    generated = np.zeros(shape, dtype=bool)
    generated[9:15, 9:15, 9:15] = True
    complete = source | generated
    case = TextCaseInput(
        "overlapping-evidence",
        "liver",
        ct,
        complete,
        organ,
        lesion_evidence=(
            LesionEvidence("lesion", source, "nodule", "source_annotation", 2),
            LesionEvidence("lesion", generated, "nodule", "difftumor_generated"),
        ),
        source_annotation_mask=source,
    )

    result = analyze_text_case(case)

    codes = {issue.code for issue in result.validation.issues}
    assert not result.validation.passed
    assert result.completeness_audit["passed"] is False
    assert "duplicate_lesion_evidence_id" in codes
    assert "overlapping_lesion_evidence" in codes


def test_benchmark_rejects_tampered_per_lesion_finding_provenance() -> None:
    result = kidney_result("tampered-evidence", left=True)
    tampered_manifest = copy.deepcopy(result.evidence_manifest)
    tampered_manifest[0]["finding"] = "cystic lesion"
    tampered = replace(result, evidence_manifest=tampered_manifest)

    try:
        build_text_benchmark([tampered], rewriter=None)
    except ValueError as exc:
        assert "source_lesion_evidence_fact_mismatch" in str(exc)
    else:
        raise AssertionError("benchmark export must bind every lesion fact to its evidence finding")
