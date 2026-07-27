from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
import random
import sys
from types import SimpleNamespace
import numpy as np
from pathlib import Path

from mmc_ct.image_side import GenerationConfig, ImageGenerationRequest, ModelInput, ModelOutput, audit_image_benchmark_rows, audit_image_generation_result, build_image_benchmark_rows, generate_best_image, write_image_benchmark_package
from mmc_ct.image_side.adapters import DiffTumorModel
from mmc_ct.image_side.nifti_io import load_request, save_result, validated_output_directory
from mmc_ct.image_side.qc import evaluate_candidate
from mmc_ct.image_side.tissue import suggest_safe_seed
from mmc_ct.io import read_jsonl
from mmc_ct.text_side import LesionEvidence, TextCaseInput, analyze_text_case
from mmc_ct.text_side.model_input import model_input_from_row


def complete_source_case(case_id: str, organ: str, edited_ct: np.ndarray, lesion_mask: np.ndarray, organ_mask: np.ndarray, **kwargs) -> TextCaseInput:
    evidence = () if not np.any(lesion_mask) else (
        LesionEvidence("source_complete", lesion_mask, "nodule", "source_annotation", 1),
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


class RecordingLearnedModel:
    name = "recording_learned_model"

    def __init__(self) -> None:
        self.inputs = []

    def generate(self, model_input):
        self.inputs.append(model_input)
        output = model_input.normalized_ct.copy()
        # Candidate quality rises with the seed: the last candidate has useful
        # contrast and non-uniform learned texture inside the supplied mask.
        amplitude = 0.005 if len(self.inputs) == 1 else 0.05 + 0.02 * len(self.inputs)
        coords = np.indices(output.shape)
        phase = (model_input.seed % 360) * np.pi / 180.0
        texture = 0.5 + 0.18 * np.sin(coords[0] / 4.0 + phase) + 0.14 * np.cos(coords[1] / 5.0) + 0.10 * np.sin(coords[2] / 6.0)
        output[model_input.lesion_condition_mask] -= amplitude * texture[model_input.lesion_condition_mask]
        return ModelOutput(output, {"checkpoint": "learned-test.pt"})


class RecordingDiffTumorModel(RecordingLearnedModel, DiffTumorModel):
    @property
    def name(self) -> str:
        return "difftumor"


def test_one_plan_generates_ranks_and_selects_learned_roi_candidates() -> None:
    shape = (112, 112, 112)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[12:100, 12:100, 12:100] = True
    ct[organ] = 80.0
    model = RecordingLearnedModel()

    result = generate_best_image(
        ImageGenerationRequest("case-1", "liver", ct, organ, (1.0, 1.0, 1.0), (56, 56, 56), 18.0, "portal_venous"),
        model,
        GenerationConfig(candidate_count=4, seed=17, allow_test_model=True),
    )

    assert result.status == "selected"
    assert len(result.candidates) == 4
    assert [candidate.rank for candidate in result.candidates] == [1, 2, 3, 4]
    assert result.selected_candidate_id == result.candidates[0].candidate_id
    assert len(model.inputs) == 4
    assert all(value.normalized_ct.shape == (96, 96, 96) for value in model.inputs)
    assert all(value.lesion_condition_mask.any() for value in model.inputs)
    assert all(np.all(value.lesion_condition_mask <= value.organ_mask) for value in model.inputs)
    assert np.array_equal(result.edited_ct[~result.edit_support_mask], ct[~result.edit_support_mask])
    assert result.full_lesion_mask.any()
    assert result.planned_lesion_mask.any()
    assert np.array_equal(result.full_lesion_mask, result.planned_lesion_mask & result.actual_change_mask)
    assert result.lesion_core_mask.any()
    assert result.actual_change_mask.any()
    assert result.model_provenance["model_name"] == "recording_learned_model"

    result.edited_ct[0, 0, 0] += 10.0
    try:
        audit_image_generation_result(
            ImageGenerationRequest("case-1", "liver", ct, organ, (1.0, 1.0, 1.0), (56, 56, 56), 18.0, "portal_venous"),
            result,
            GenerationConfig(candidate_count=4, seed=17, allow_test_model=True),
        )
    except ValueError as exc:
        assert "ct_changed_outside_edit_support" in str(exc)
    else:
        raise AssertionError("post-generation CT corruption must be rejected")


def test_candidate_count_must_be_between_four_and_eight() -> None:
    for count in (3, 9):
        try:
            GenerationConfig(candidate_count=count)
        except ValueError as exc:
            assert "candidate_count_must_be_between_4_and_8" in str(exc)
        else:
            raise AssertionError("invalid candidate count must be rejected")


def test_production_generation_rejects_non_difftumor_and_test_mode_cannot_spoof_provenance() -> None:
    shape = (104, 104, 104)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    request = ImageGenerationRequest("trusted-model", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0)
    model = RecordingLearnedModel()

    try:
        generate_best_image(request, model, GenerationConfig(candidate_count=4))
    except ValueError as exc:
        assert "production_requires_difftumor_adapter" in str(exc)
    else:
        raise AssertionError("the production interface must reject arbitrary image models")

    result = generate_best_image(
        request,
        model,
        GenerationConfig(candidate_count=4, allow_test_model=True),
    )
    assert result.model_provenance["model_name"] == "recording_learned_model"
    assert result.model_provenance["production_eligible"] is False

    class SpoofingModel(RecordingLearnedModel):
        name = "actual-test-model"

        def generate(self, model_input):
            output = super().generate(model_input)
            return ModelOutput(output.normalized_ct, {**output.provenance, "model_name": "difftumor"})

    spoofed = generate_best_image(
        request, SpoofingModel(), GenerationConfig(candidate_count=4, allow_test_model=True),
    )
    assert spoofed.status == "failed"
    assert spoofed.model_provenance["model_name"] == "actual-test-model"
    assert all("model_generation_error" in candidate.qc.failures for candidate in spoofed.candidates)


def test_non_finite_ct_is_rejected_before_any_model_candidate_runs() -> None:
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    ct[0, 0, 0] = np.nan
    model = RecordingLearnedModel()

    try:
        generate_best_image(
            ImageGenerationRequest("nonfinite", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
            model,
            GenerationConfig(candidate_count=4),
        )
    except ValueError as exc:
        assert "ct_contains_non_finite_values" in str(exc)
    else:
        raise AssertionError("non-finite CT must fail before generation")
    assert model.inputs == []


def test_nonfinite_geometry_nonbinary_mask_invalid_stage_and_unsafe_case_id_are_rejected() -> None:
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    model = RecordingLearnedModel()
    invalid_requests = [
        ImageGenerationRequest("../escape", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
        ImageGenerationRequest("bad-spacing", "liver", ct, organ, (np.nan, 1.0, 1.0), (52, 52, 52), 18.0),
        ImageGenerationRequest("bad-size", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), np.nan),
        ImageGenerationRequest("bad-stage", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0, stage="invalid"),
        ImageGenerationRequest("bad-mask", "liver", ct, organ.astype(np.float32), (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
    ]
    for request in invalid_requests:
        try:
            generate_best_image(request, model, GenerationConfig(candidate_count=4, allow_test_model=True))
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid request was accepted: {request.case_id}")
    assert model.inputs == []

    for kwargs in (
        {"hu_window": (10.0, 10.0)},
        {"hu_window": (250.0, -175.0)},
        {"boundary_sigma_mm": -1.0},
        {"changed_hu_threshold": -1.0},
    ):
        try:
            GenerationConfig(candidate_count=4, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid generation config was accepted: {kwargs}")


def test_no_candidate_is_selected_when_the_learned_model_does_not_edit_the_lesion() -> None:
    class IdentityModel:
        name = "identity_model"

        def generate(self, model_input):
            return ModelOutput(model_input.normalized_ct.copy(), {"checkpoint": "identity.pt"})

    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 70.0
    result = generate_best_image(
        ImageGenerationRequest("failed", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
        IdentityModel(), GenerationConfig(candidate_count=4, allow_test_model=True),
    )

    assert result.status == "failed"
    assert result.selected_candidate_id is None
    assert result.failures == ["no_candidate_passed_qc"]
    assert np.array_equal(result.edited_ct, ct)
    assert all("insufficient_visible_lesion_coverage" in candidate.qc.failures for candidate in result.candidates)


def test_edit_support_is_restricted_to_the_seed_organ_component() -> None:
    shape = (104, 104, 104)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    seed_component = np.zeros(shape, dtype=bool)
    other_component = np.zeros(shape, dtype=bool)
    seed_component[8:52, 8:96, 8:96] = True
    other_component[53:96, 8:96, 8:96] = True
    organ |= seed_component | other_component
    ct[organ] = 80.0
    request = ImageGenerationRequest("two-kidneys", "kidney", ct, organ, (1.0, 1.0, 1.0), (48, 52, 52), 18.0)

    result = generate_best_image(
        request,
        RecordingLearnedModel(),
        GenerationConfig(candidate_count=4, boundary_sigma_mm=3.0, allow_test_model=True),
    )

    assert result.status == "selected"
    assert not np.any(result.edit_support_mask & other_component)
    assert not np.any(result.actual_change_mask & other_component)


def test_qc_rejects_uniform_blobs_and_high_frequency_checkerboard_texture() -> None:
    class UniformBlob:
        name = "uniform-test-model"

        def generate(self, model_input):
            output = model_input.normalized_ct.copy()
            output[model_input.lesion_condition_mask] -= 0.10
            return ModelOutput(output, {"checkpoint": "uniform.pt"})

    class CheckerboardBlob:
        name = "checkerboard-test-model"

        def generate(self, model_input):
            output = model_input.normalized_ct.copy()
            coords = np.indices(output.shape)
            checker = ((coords[0] + coords[1] + coords[2]) % 2) * 2 - 1
            lesion = model_input.lesion_condition_mask
            output[lesion] += (-42.0 + 18.0 * checker[lesion]) / 425.0
            return ModelOutput(output, {"checkpoint": "checkerboard.pt"})

    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    request = ImageGenerationRequest("texture-gate", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0)
    config = GenerationConfig(candidate_count=4, allow_test_model=True)

    uniform = generate_best_image(request, UniformBlob(), config)
    checker = generate_best_image(request, CheckerboardBlob(), config)

    assert uniform.status == "failed"
    assert all("insufficient_internal_texture" in candidate.qc.failures for candidate in uniform.candidates)
    assert checker.status == "failed"
    assert all("high_frequency_texture_artifact" in candidate.qc.failures for candidate in checker.candidates)


def test_generation_rejects_contaminated_source_tissue_before_model_inference() -> None:
    shape = (104, 104, 104)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    ct[46:58, 46:58, 46:52] = -650.0
    ct[46:58, 46:58, 52:58] = 420.0
    model = RecordingLearnedModel()
    request = ImageGenerationRequest(
        "contaminated-seed", "pancreas", ct, organ,
        (1.0, 1.0, 1.0), (52, 52, 52), 18.0,
    )

    try:
        generate_best_image(request, model, GenerationConfig(candidate_count=4, allow_test_model=True))
    except ValueError as exc:
        assert "source_tissue_unsuitable_at_seed" in str(exc)
    else:
        raise AssertionError("generation must reject a vessel/air-contaminated seed before inference")
    assert model.inputs == []


def test_safe_seed_suggestion_skips_the_deepest_contaminated_region() -> None:
    shape = (80, 80, 80)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[5:45, 5:45, 5:45] = True
    organ[44:56, 28:37, 28:37] = True
    organ[55:76, 20:45, 20:45] = True
    ct[organ] = 80.0
    contaminated = np.zeros(shape, dtype=bool)
    contaminated[5:45, 5:45, 5:45] = True
    parity = np.indices(shape).sum(axis=0) % 2 == 0
    ct[contaminated & parity] = -650.0
    ct[contaminated & ~parity] = 420.0

    seed, assessment, depth_mm = suggest_safe_seed(ct, organ, (1.0, 1.0, 1.0), 12.0)

    assert assessment.passed
    assert depth_mm >= 6.0
    assert seed[0] >= 55
    assert ct[seed] == 80.0


def test_qc_rejects_extreme_raw_model_roi_even_when_alpha_hides_the_voxel() -> None:
    class HiddenExtremeModel(RecordingLearnedModel):
        name = "hidden-extreme-test-model"

        def generate(self, model_input):
            output = super().generate(model_input)
            output.normalized_ct[0, 0, 0] = 1_000_000.0
            return output

    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    result = generate_best_image(
        ImageGenerationRequest("raw-hu", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
        HiddenExtremeModel(), GenerationConfig(candidate_count=4, allow_test_model=True),
    )
    assert result.status == "failed"
    assert all("invalid_model_output" in candidate.qc.failures for candidate in result.candidates)
    assert all(float(candidate.generated_roi_hu.max()) <= 250.0 for candidate in result.candidates)


def test_qc_score_does_not_saturate_for_very_strong_but_still_allowed_contrast() -> None:
    class StrongContrastModel:
        name = "strong-contrast-test-model"

        def generate(self, model_input):
            output = model_input.normalized_ct.copy()
            coords = np.indices(output.shape)
            texture_hu = 16.0 * np.sin(coords[0] / 5.0) + 12.0 * np.cos(coords[1] / 6.0) + 8.0 * np.sin(coords[2] / 7.0)
            lesion = model_input.lesion_condition_mask
            output[lesion] -= (135.0 + texture_hu[lesion]) / 425.0
            return ModelOutput(output, {"checkpoint": "strong.pt"})

    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    result = generate_best_image(
        ImageGenerationRequest("score-range", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
        StrongContrastModel(), GenerationConfig(candidate_count=4, allow_test_model=True),
    )
    passing_scores = [candidate.qc.score for candidate in result.candidates if candidate.qc.passed]
    assert passing_scores
    assert max(passing_scores) < 0.90


def test_qc_ranking_prefers_a_smoother_blend_boundary_without_changing_the_lesion() -> None:
    shape = (48, 48, 48)
    original = np.full(shape, 80.0, dtype=np.float32)
    organ = np.ones(shape, dtype=bool)
    lesion = np.zeros(shape, dtype=bool)
    lesion[16:32, 16:32, 16:32] = True
    alpha = np.zeros(shape, dtype=np.float32)
    alpha[14:34, 14:34, 14:34] = 0.5
    alpha[lesion] = 1.0
    coords = np.indices(shape)
    texture = 8.0 * np.sin(coords[0] / 3.0) + 6.0 * np.cos(coords[1] / 4.0)
    smooth = original.copy()
    smooth[lesion] = 25.0 + texture[lesion]
    harsh = smooth.copy()
    transition = (alpha > 0.05) & (alpha < 0.95) & ~lesion
    harsh[transition] = -20.0
    request = ImageGenerationRequest("blend-rank", "liver", original, organ, (1.0, 1.0, 1.0), (24, 24, 24), 16.0)

    smooth_qc = evaluate_candidate(request, original, smooth, lesion, organ, alpha, smooth)
    harsh_qc = evaluate_candidate(request, original, harsh, lesion, organ, alpha, harsh)

    assert smooth_qc.metrics["blend_boundary_change_p95_hu"] == 0.0
    assert harsh_qc.metrics["blend_boundary_change_p95_hu"] == 100.0
    assert smooth_qc.score > harsh_qc.score


def test_partial_model_edit_is_rejected_instead_of_turning_the_plan_mask_into_gold() -> None:
    class HalfEditModel:
        name = "half-edit-test-model"

        def generate(self, model_input):
            output = model_input.normalized_ct.copy()
            coords = np.indices(output.shape)
            lesion_coords = np.argwhere(model_input.lesion_condition_mask)
            cutoff = float(np.median(lesion_coords[:, 0]))
            edited = model_input.lesion_condition_mask & (coords[0] <= cutoff)
            texture = (np.sin(coords[1] / 4.0) + np.cos(coords[2] / 5.0)) * 0.015
            output[edited] -= 0.10 + texture[edited]
            return ModelOutput(output, {"checkpoint": "half.pt"})

    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    result = generate_best_image(
        ImageGenerationRequest("partial", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
        HalfEditModel(),
        GenerationConfig(candidate_count=4, allow_test_model=True),
    )

    assert result.status == "failed"
    assert all("insufficient_visible_lesion_coverage" in candidate.qc.failures for candidate in result.candidates)


def test_failed_model_candidate_is_quarantined_and_remaining_candidates_continue() -> None:
    class PartiallyFailingModel(RecordingLearnedModel):
        name = "partially_failing_model"

        def generate(self, model_input):
            if len(self.inputs) == 0:
                self.inputs.append(model_input)
                raise RuntimeError("synthetic candidate failure")
            if len(self.inputs) == 1:
                self.inputs.append(model_input)
                return ModelOutput(np.zeros((1,), dtype=np.float32), {"checkpoint": "invalid-shape.pt"})
            return super().generate(model_input)

    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    model = PartiallyFailingModel()

    result = generate_best_image(
        ImageGenerationRequest("quarantine", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0),
        model,
        GenerationConfig(candidate_count=6, allow_test_model=True),
    )

    assert len(model.inputs) == 6
    assert len(result.candidates) == 6
    assert result.status == "selected"
    assert any("model_generation_error" in candidate.qc.failures for candidate in result.candidates)
    assert any("invalid_model_output" in candidate.qc.failures for candidate in result.candidates)


def test_result_audit_recomputes_qc_and_candidate_order_instead_of_trusting_stored_flags() -> None:
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    request = ImageGenerationRequest("reaudit", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0)
    config = GenerationConfig(candidate_count=8, allow_test_model=True)

    wrong_order = generate_best_image(request, RecordingLearnedModel(), config)
    passing = [candidate for candidate in wrong_order.candidates if candidate.qc.passed]
    assert len(passing) >= 2
    passing[0].qc.score = 0.01
    passing[1].qc.score = 0.99
    try:
        audit_image_generation_result(request, wrong_order, config)
    except ValueError as exc:
        assert "candidate_qc_mismatch" in str(exc) or "candidate_rank_order_mismatch" in str(exc)
    else:
        raise AssertionError("stored candidate scores must not be trusted")

    stale = generate_best_image(request, RecordingLearnedModel(), config)
    selected = next(candidate for candidate in stale.candidates if candidate.candidate_id == stale.selected_candidate_id)
    original_roi, _ = __import__("mmc_ct.image_side.geometry", fromlist=["extract_roi"]).extract_roi(
        ct, request.seed_voxel, config.roi_shape, fill=config.hu_window[0]
    )
    selected.generated_roi_hu[:] = original_roi
    stale.edited_ct[:] = ct
    stale.actual_change_mask[:] = False
    stale.full_lesion_mask[:] = False
    stale.lesion_core_mask[:] = False
    stale.intra_organ_mask[:] = False
    stale.blend_mask[:] = stale.edit_support_mask
    try:
        audit_image_generation_result(request, stale, config)
    except ValueError as exc:
        assert "candidate_qc_mismatch" in str(exc)
    else:
        raise AssertionError("a selected identity edit with stale QC must be rejected")


def test_difftumor_adapter_requires_code_autoencoder_and_all_six_diffusion_weights(tmp_path: Path) -> None:
    repo = tmp_path / "DiffTumor"
    weights = tmp_path / "weights"
    (repo / "STEP3.SegmentationModel" / "TumorGeneration").mkdir(parents=True)
    (repo / "STEP3.SegmentationModel" / "TumorGeneration" / "utils.py").write_text("", encoding="utf-8")
    (weights / "AutoencoderModel").mkdir(parents=True)
    (weights / "DiffusionModel").mkdir(parents=True)
    (weights / "AutoencoderModel" / "AutoencoderModel.ckpt").write_bytes(b"model")
    for organ in ("liver", "kidney", "pancreas"):
        for stage in ("early", "noearly"):
            (weights / "DiffusionModel" / f"{organ}_{stage}.pt").write_bytes(b"model")
    assets_for_manifest = sorted(path for path in weights.rglob("*") if path.is_file())
    (tmp_path / "SHA256SUMS.current.txt").write_text(
        "\n".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(tmp_path).as_posix()}"
            for path in assets_for_manifest
        )
        + "\n",
        encoding="utf-8",
    )

    assets = DiffTumorModel(repo, weights, device="cpu").validate_assets()

    assert len(assets) == 7
    assert assets["liver_early"].endswith("liver_early.pt")
    (weights / "DiffusionModel" / "liver_early.pt").write_bytes(b"corrupted")
    try:
        DiffTumorModel(repo, weights, device="cpu").validate_assets()
    except ValueError as exc:
        assert "difftumor_asset_checksum_mismatch:liver_early" in str(exc)
    else:
        raise AssertionError("checkpoint bytes must match the reviewed checksum manifest")
    (weights / "DiffusionModel" / "kidney_noearly.pt").unlink()
    try:
        DiffTumorModel(repo, weights, device="cpu").validate_assets()
    except FileNotFoundError as exc:
        assert "kidney_noearly.pt" in str(exc)
    else:
        raise AssertionError("missing checkpoint must fail before inference")


def test_difftumor_adapter_restores_python_numpy_and_torch_rng_state(monkeypatch) -> None:
    class RngProbeDiffTumor(DiffTumorModel):
        def __init__(self):
            super().__init__(Path("unused"), Path("unused"), device="cpu")

        def _generate_locked(self, model_input, torch):
            random.random()
            np.random.random()
            torch.rand(1)
            return ModelOutput(model_input.normalized_ct.copy(), {"checkpoint": "probe.pt"})

    fake_torch = SimpleNamespace(state=77)

    @contextmanager
    def fork_rng(devices=None, enabled=True):
        previous = fake_torch.state
        try:
            yield
        finally:
            fake_torch.state = previous

    fake_torch.random = SimpleNamespace(fork_rng=fork_rng)
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda seed: None)
    fake_torch.manual_seed = lambda seed: setattr(fake_torch, "state", seed)
    fake_torch.rand = lambda size: setattr(fake_torch, "state", fake_torch.state + 1)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    random.seed(1234)
    np.random.seed(1234)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = fake_torch.state
    model_input = ModelInput(
        np.zeros((4, 4, 4), dtype=np.float32), np.ones((4, 4, 4), dtype=bool),
        np.ones((4, 4, 4), dtype=bool), "liver", "early", 9, "portal_venous",
    )

    RngProbeDiffTumor().generate(model_input)

    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0] and np.array_equal(current_numpy[1], numpy_state[1]) and current_numpy[2:] == numpy_state[2:]
    assert fake_torch.state == torch_state


def test_nifti_loader_requires_explicit_multilabel_selection_and_consistent_physical_spacing(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (24, 24, 24)
    ct = np.full(shape, 80.0, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.int16)
    labels[2:12, 2:12, 2:12] = 1
    labels[12:22, 2:12, 2:12] = 2
    ct_path = tmp_path / "ct.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(ct, np.eye(4)), ct_path)
    nib.save(nib.Nifti1Image(labels, np.eye(4)), mask_path)

    try:
        load_request(
            case_id="multilabel", organ="liver", ct_path=str(ct_path), organ_mask_path=str(mask_path),
            seed_voxel=(6, 6, 6), target_diameter_mm=8.0, phase="portal_venous",
        )
    except ValueError as exc:
        assert "multilabel_organ_mask_requires_label" in str(exc)
    else:
        raise AssertionError("multilabel masks must not be silently merged")

    request, _ = load_request(
        case_id="label-one", organ="liver", ct_path=str(ct_path), organ_mask_path=str(mask_path),
        seed_voxel=(6, 6, 6), target_diameter_mm=8.0, phase="portal_venous", organ_label=1,
    )
    assert request.organ_mask.sum() == 1000
    assert not request.organ_mask[labels == 2].any()

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    inconsistent_ct = nib.Nifti1Image(ct, affine)
    inconsistent_mask = nib.Nifti1Image((labels == 1).astype(np.uint8), affine)
    inconsistent_ct.header.set_zooms((1.0, 1.0, 1.0))
    inconsistent_mask.header.set_zooms((1.0, 1.0, 1.0))
    bad_ct_path = tmp_path / "bad_ct.nii.gz"
    bad_mask_path = tmp_path / "bad_mask.nii.gz"
    nib.save(inconsistent_ct, bad_ct_path)
    nib.save(inconsistent_mask, bad_mask_path)
    try:
        load_request(
            case_id="bad-geometry", organ="liver", ct_path=str(bad_ct_path), organ_mask_path=str(bad_mask_path),
            seed_voxel=(6, 6, 6), target_diameter_mm=8.0, phase="portal_venous",
        )
    except ValueError as exc:
        assert "nifti_header_affine_spacing_mismatch" in str(exc)
    else:
        raise AssertionError("physical spacing must agree with the NIfTI affine")


def test_nifti_loader_canonicalizes_arrays_and_transforms_the_seed_voxel(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (10, 12, 14)
    ct = np.zeros(shape, dtype=np.float32)
    organ = np.zeros(shape, dtype=np.uint8)
    organ[1:5, 2:8, 3:10] = 1
    ct[organ.astype(bool)] = 80.0
    affine = np.eye(4)
    affine[0, 0] = -1.0
    affine[0, 3] = shape[0] - 1
    ct_path = tmp_path / "noncanonical_ct.nii.gz"
    mask_path = tmp_path / "noncanonical_mask.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), ct_path)
    nib.save(nib.Nifti1Image(organ, affine), mask_path)

    request, reference = load_request(
        case_id="noncanonical",
        organ="liver",
        ct_path=str(ct_path),
        organ_mask_path=str(mask_path),
        seed_voxel=(2, 4, 5),
        target_diameter_mm=8.0,
        phase="portal_venous",
    )

    assert nib.aff2axcodes(reference.affine) == ("R", "A", "S")
    assert request.seed_voxel == (7, 4, 5)
    assert request.organ_mask[request.seed_voxel]


def test_image_benchmark_pairs_edited_image_b_with_frozen_source_text_a(tmp_path: Path) -> None:
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    request = ImageGenerationRequest("benchmark", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0)
    config = GenerationConfig(candidate_count=4)
    source_case = complete_source_case(
        case_id=request.case_id, organ=request.organ, edited_ct=request.original_ct,
        lesion_mask=np.zeros_like(organ), organ_mask=request.organ_mask,
        spacing_mm=request.spacing_mm, phase=request.phase,
    )
    source_text = analyze_text_case(source_case)
    assert source_text.validation.passed
    assert source_text.claims[0].presence == "absent"
    selected = generate_best_image(request, RecordingDiffTumorModel(), config)
    edited_facts = analyze_text_case(complete_source_case(
        case_id=request.case_id, organ=request.organ, edited_ct=selected.edited_ct,
        lesion_mask=selected.full_lesion_mask, organ_mask=request.organ_mask,
        spacing_mm=request.spacing_mm, original_ct=request.original_ct, phase=request.phase,
    ))
    assert edited_facts.validation.passed
    assert edited_facts.claims[0].presence == "present"
    nib = __import__("nibabel")
    original_path = tmp_path / "original_ct.nii.gz"
    edited_path = tmp_path / "edited_ct.nii.gz"
    nib.save(nib.Nifti1Image(request.original_ct, np.eye(4)), original_path)
    nib.save(nib.Nifti1Image(selected.edited_ct, np.eye(4)), edited_path)

    rows = build_image_benchmark_rows(
        selected, request=request, config=config, source_case=source_case, source_text=source_text,
        original_volume_path=str(original_path), edited_volume_path=str(edited_path), rewriter=None,
    )

    assert len(rows) == 1
    conflict = rows[0]
    assert conflict["subset"] == "ImageConflictSet"
    assert conflict["conflict_exists"] is True
    assert conflict["selected_candidate_id"] == selected.selected_candidate_id
    assert conflict["candidate_report"] == source_text.report
    assert conflict["candidate_claims"] == [claim.to_dict() for claim in source_text.claims]
    assert conflict["original_report"] == source_text.report
    assert conflict["original_claims"] == [claim.to_dict() for claim in source_text.claims]
    assert conflict["edited_image_audit"]["full_case_report"] == edited_facts.report
    assert conflict["edited_image_audit"]["full_case_claims"] == [claim.to_dict() for claim in edited_facts.claims]
    assert conflict["volume_path"] == str(edited_path.resolve())
    assert conflict["edited_volume_path"] == str(edited_path.resolve())
    assert conflict["original_volume_path"] == str(original_path.resolve())
    assert conflict["modified_side"] == "image"
    assert conflict["conflict_type"] == "existence_mismatch"
    assert conflict["changed_fields"] == ["presence"]
    assert conflict["conflict_locations"] == conflict["gold_label"]["conflict_locations"]
    assert conflict["conflict_locations"][0]["lesion_id"] is not None
    assert "anatomical location" in conflict["question"]
    assert conflict["image_mutation"]["target_field"] == "presence"
    assert conflict["image_mutation"]["operator"] == "lesion_insertion"
    assert conflict["image_mutation"]["source_claim_ids"] == []
    assert conflict["image_mutation"]["edited_claim_ids"]
    assert conflict["render_spec"]["selection_policy"] == "private_target_lesion_with_organ_context"
    assert conflict["private_render_plan"]["target_visible_slice_indices"]
    assert conflict["private_render_plan"]["target_mask_sha256"] == conflict["image_mutation"]["edit_mask_sha256"]
    audit_image_benchmark_rows(rows)

    wrong_model_volume = copy.deepcopy(conflict)
    wrong_model_volume["volume_path"] = wrong_model_volume["original_volume_path"]
    wrong_model_volume["volume_sha256"] = wrong_model_volume["original_volume_sha256"]
    try:
        audit_image_benchmark_rows([wrong_model_volume])
    except ValueError as exc:
        assert "model_volume_is_not_edited_volume" in str(exc)
    else:
        raise AssertionError("image benchmark audit must bind model-visible volume to image B")

    package_path = tmp_path / "benchmark" / "image_cases.jsonl"
    packaged = write_image_benchmark_package(rows, package_path)
    assert packaged == read_jsonl(package_path)
    assert packaged[0]["volume_path"] == packaged[0]["edited_volume_path"]
    assert packaged[0]["volume_path"].startswith("volumes/")
    assert packaged[0]["original_volume_path"].startswith("volumes/")
    assert packaged[0]["original_volume_path"] != packaged[0]["edited_volume_path"]
    assert (package_path.parent / packaged[0]["original_volume_path"]).is_file()
    assert (package_path.parent / packaged[0]["edited_volume_path"]).is_file()
    model_input = model_input_from_row(packaged[0], package_path.parent)
    assert set(model_input) == {"image_paths", "candidate_report", "question"}
    assert model_input["candidate_report"] == source_text.report
    wrong_runtime_volume = copy.deepcopy(packaged[0])
    wrong_runtime_volume["volume_path"] = wrong_runtime_volume["original_volume_path"]
    wrong_runtime_volume["volume_sha256"] = wrong_runtime_volume["original_volume_sha256"]
    try:
        model_input_from_row(wrong_runtime_volume, package_path.parent)
    except ValueError as exc:
        assert "image_conflict_volume_is_not_edited_volume" in str(exc)
    else:
        raise AssertionError("runtime adapter must never render image A for an ImageConflictSet row")
    try:
        write_image_benchmark_package(rows, package_path)
    except ValueError as exc:
        assert "duplicate_or_missing_image_benchmark_sample_id" in str(exc)
    else:
        raise AssertionError("incremental image packaging must reject duplicate sample IDs")
    assert read_jsonl(package_path) == packaged

    corrupted = copy.deepcopy(selected)
    corrupted.edited_ct[0, 0, 0] += 50.0
    try:
        build_image_benchmark_rows(
            corrupted, request=request, config=config, source_case=source_case, source_text=source_text,
            original_volume_path=str(original_path), edited_volume_path=str(edited_path), rewriter=None,
        )
    except ValueError as exc:
        assert "ct_changed_outside_edit_support" in str(exc)
    else:
        raise AssertionError("benchmark export must re-audit the image result")

    try:
        build_image_benchmark_rows(
            selected, request=request, config=config, source_case=source_case, source_text=source_text,
            original_volume_path=str(original_path), edited_volume_path=str(tmp_path / "missing.nii.gz"), rewriter=None,
        )
    except ValueError as exc:
        assert "image_benchmark_edited_volume_not_found" in str(exc)
    else:
        raise AssertionError("benchmark export must reject missing image files")

    try:
        build_image_benchmark_rows(
            selected, request=request, config=config, source_case=source_case, source_text=edited_facts,
            original_volume_path=str(original_path), edited_volume_path=str(edited_path), rewriter=None,
        )
    except ValueError as exc:
        assert "image_benchmark_source_text_facts_do_not_match_original_image" in str(exc)
    else:
        raise AssertionError("B+B must not be mislabeled as an image-side conflict")

    spoofed_path = tmp_path / "spoofed_edited_ct.nii.gz"
    nib.save(nib.Nifti1Image(request.original_ct, np.eye(4)), spoofed_path)
    try:
        build_image_benchmark_rows(
            selected, request=request, config=config, source_case=source_case, source_text=source_text,
            original_volume_path=str(original_path), edited_volume_path=str(spoofed_path), rewriter=None,
        )
    except ValueError as exc:
        assert "image_benchmark_edited_nifti_array_mismatch" in str(exc)
    else:
        raise AssertionError("benchmark paths must contain the audited edited CT, not image A")

    noncanonical_edited_path = tmp_path / "noncanonical_edited_ct.nii.gz"
    noncanonical_affine = np.eye(4)
    noncanonical_affine[0, 0] = -1.0
    noncanonical_affine[0, 3] = selected.edited_ct.shape[0] - 1
    nib.save(nib.Nifti1Image(selected.edited_ct[::-1], noncanonical_affine), noncanonical_edited_path)
    equivalent_rows = build_image_benchmark_rows(
        selected, request=request, config=config, source_case=source_case, source_text=source_text,
        original_volume_path=str(original_path), edited_volume_path=str(noncanonical_edited_path), rewriter=None,
    )
    assert len(equivalent_rows) == 1


def test_image_benchmark_audits_b_with_the_full_source_and_generated_lesion_mask(tmp_path: Path) -> None:
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    source_lesion = np.zeros_like(organ)
    source_lesion[20:26, 20:26, 20:26] = True
    ct[source_lesion] = 45.0
    request = ImageGenerationRequest("benchmark-existing", "liver", ct, organ, (1.0, 1.0, 1.0), (60, 60, 60), 18.0)
    config = GenerationConfig(candidate_count=4)
    source_case = complete_source_case(request.case_id, request.organ, ct, source_lesion, organ)
    source_text = analyze_text_case(source_case)
    selected = generate_best_image(request, RecordingDiffTumorModel(), config)
    assert not np.any(source_lesion & selected.full_lesion_mask)
    nib = __import__("nibabel")
    original_path = tmp_path / "original_with_lesion.nii.gz"
    edited_path = tmp_path / "edited_with_two_lesions.nii.gz"
    nib.save(nib.Nifti1Image(request.original_ct, np.eye(4)), original_path)
    nib.save(nib.Nifti1Image(selected.edited_ct, np.eye(4)), edited_path)

    row = build_image_benchmark_rows(
        selected, request=request, config=config, source_case=source_case, source_text=source_text,
        original_volume_path=str(original_path), edited_volume_path=str(edited_path), rewriter=None,
    )[0]

    assert len(source_text.claims) == 1
    assert len(row["edited_image_audit"]["full_case_claims"]) == 2
    assert len(row["edited_image_audit"]["generated_lesion_claims"]) == 1
    assert row["candidate_report"] == source_text.report


def test_noncanonical_source_volume_builds_an_image_benchmark_in_canonical_space(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (104, 104, 104)
    source_ct = np.full(shape, -100.0, dtype=np.float32)
    source_organ = np.zeros(shape, dtype=np.uint8)
    source_organ[8:96, 8:96, 8:96] = 1
    source_ct[source_organ.astype(bool)] = 80.0
    affine = np.eye(4)
    affine[0, 0] = -1.0
    affine[0, 3] = shape[0] - 1
    original_path = tmp_path / "noncanonical_original.nii.gz"
    mask_path = tmp_path / "noncanonical_organ.nii.gz"
    nib.save(nib.Nifti1Image(source_ct, affine), original_path)
    nib.save(nib.Nifti1Image(source_organ, affine), mask_path)
    request, reference = load_request(
        case_id="noncanonical-benchmark",
        organ="liver",
        ct_path=str(original_path),
        organ_mask_path=str(mask_path),
        seed_voxel=(43, 52, 52),
        target_diameter_mm=18.0,
        phase="portal_venous",
    )
    config = GenerationConfig(candidate_count=4)
    selected = generate_best_image(request, RecordingDiffTumorModel(), config)
    edited_path = tmp_path / "canonical_edited.nii.gz"
    nib.save(nib.Nifti1Image(selected.edited_ct, reference.affine, reference.header), edited_path)
    empty_source = np.zeros(shape, dtype=bool)
    source_case = complete_source_case(
        request.case_id,
        request.organ,
        request.original_ct,
        empty_source,
        request.organ_mask,
        metadata={
            "volume_path": str(original_path.resolve()),
            "volume_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
        },
    )
    source_text = analyze_text_case(source_case)

    rows = build_image_benchmark_rows(
        selected,
        request=request,
        config=config,
        source_case=source_case,
        source_text=source_text,
        original_volume_path=str(original_path),
        edited_volume_path=str(edited_path),
        rewriter=None,
    )

    assert len(rows) == 1
    assert rows[0]["private_render_plan"]["target_visible_slice_indices"]


def test_pancreas_image_benchmark_uses_current_head_body_tail_subregions(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    shape = (104, 104, 104)
    ct = np.full(shape, -100.0, dtype=np.float32)
    organ = np.zeros(shape, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    subregions = {}
    for name, start, stop in (("head", 8, 37), ("body", 37, 67), ("tail", 67, 96)):
        mask = np.zeros(shape, dtype=bool)
        mask[start:stop, 8:96, 8:96] = True
        subregions[name] = mask
    request = ImageGenerationRequest(
        "pancreas-current-subregions", "pancreas", ct, organ,
        (1.0, 1.0, 1.0), (80, 52, 52), 18.0,
    )
    config = GenerationConfig(candidate_count=4)
    selected = generate_best_image(request, RecordingDiffTumorModel(), config)
    original_path = tmp_path / "pancreas_original.nii.gz"
    edited_path = tmp_path / "pancreas_edited.nii.gz"
    nib.save(nib.Nifti1Image(request.original_ct, np.eye(4)), original_path)
    nib.save(nib.Nifti1Image(selected.edited_ct, np.eye(4)), edited_path)
    empty_source = np.zeros(shape, dtype=bool)
    source_case = complete_source_case(
        request.case_id,
        request.organ,
        request.original_ct,
        empty_source,
        request.organ_mask,
        pancreas_subregion_masks=subregions,
        metadata={
            "volume_path": str(original_path.resolve()),
            "volume_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
        },
    )
    source_text = analyze_text_case(source_case)

    row = build_image_benchmark_rows(
        selected,
        request=request,
        config=config,
        source_case=source_case,
        source_text=source_text,
        original_volume_path=str(original_path),
        edited_volume_path=str(edited_path),
        rewriter=None,
    )[0]

    assert row["image_mutation"]["location"] == "pancreas_tail"
    assert row["conflict_locations"][0]["location"] == "pancreas_tail"


def test_saved_nifti_result_preserves_ct_masks_affine_and_candidate_audit(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    request = ImageGenerationRequest("nifti_save", "liver", ct, organ, (1.0, 1.0, 2.0), (52, 52, 52), 18.0)
    result = generate_best_image(request, RecordingLearnedModel(), GenerationConfig(candidate_count=4, allow_test_model=True))
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    reference = nib.Nifti1Image(ct, affine)

    config = GenerationConfig(candidate_count=4, allow_test_model=True)
    output_root = tmp_path / "generation_outputs"
    output_dir = output_root / "nifti_save"
    manifest = save_result(output_dir, request, reference, result, config, allowed_output_root=output_root)

    assert manifest.exists()
    edited_image = nib.load(output_dir / "edited_ct.nii.gz")
    assert np.allclose(edited_image.affine, affine)
    assert np.allclose(np.asarray(edited_image.dataobj), result.edited_ct, atol=1e-4)
    for name in (
        "planned_lesion_mask", "full_lesion_mask", "lesion_core_mask", "intra_organ_mask", "extra_organ_mask",
        "blend_mask", "actual_change_mask", "edit_support_mask", "displacement_mask",
    ):
        saved = np.asarray(nib.load(output_dir / f"{name}.nii.gz").dataobj)
        assert set(np.unique(saved)) <= {0, 1}
        assert np.array_equal(saved.astype(bool), getattr(result, name))
    selected_dir = output_dir / "candidates" / result.selected_candidate_id
    assert (selected_dir / "generated_roi_hu.nii.gz").exists()
    assert (selected_dir / "condition_mask_roi.nii.gz").exists()
    assert (selected_dir / "alpha_roi.nii.gz").exists()


def test_save_result_reaudits_and_replaces_stale_candidate_directories(tmp_path: Path) -> None:
    nib = __import__("nibabel")
    ct = np.full((104, 104, 104), -100.0, dtype=np.float32)
    organ = np.zeros_like(ct, dtype=bool)
    organ[8:96, 8:96, 8:96] = True
    ct[organ] = 80.0
    request = ImageGenerationRequest("safe-save", "liver", ct, organ, (1.0, 1.0, 1.0), (52, 52, 52), 18.0)
    reference = nib.Nifti1Image(ct, np.eye(4))
    config8 = GenerationConfig(candidate_count=8, allow_test_model=True)
    first = generate_best_image(request, RecordingLearnedModel(), config8)
    output_root = tmp_path / "generation_outputs"
    output_dir = output_root / "safe-save"
    save_result(output_dir, request, reference, first, config8, allowed_output_root=output_root)
    assert len(list((output_dir / "candidates").iterdir())) == 8

    corrupted = copy.deepcopy(first)
    corrupted.edited_ct[0, 0, 0] += 500.0
    try:
        save_result(output_dir, request, reference, corrupted, config8, allowed_output_root=output_root)
    except ValueError as exc:
        assert "ct_changed_outside_edit_support" in str(exc)
    else:
        raise AssertionError("save_result must re-audit post-generation corruption")

    config4 = GenerationConfig(candidate_count=4, allow_test_model=True)
    second = generate_best_image(request, RecordingLearnedModel(), config4)
    save_result(output_dir, request, reference, second, config4, allowed_output_root=output_root)
    candidate_names = sorted(path.name for path in (output_dir / "candidates").iterdir())
    assert candidate_names == [f"safe-save_candidate_{index:02d}" for index in range(1, 5)]


def test_save_result_rejects_the_allowed_root_and_paths_outside_it(tmp_path: Path) -> None:
    output_root = tmp_path / "generation_outputs"
    assert validated_output_directory(output_root / "case-1", output_root) == (output_root / "case-1").resolve()
    for unsafe in (output_root, tmp_path / "other" / "case-1"):
        try:
            validated_output_directory(unsafe, output_root)
        except ValueError as exc:
            assert "unsafe_output_directory" in str(exc) or "outside_allowed_root" in str(exc)
        else:
            raise AssertionError("generation output must be a strict child of the trusted root")
    try:
        validated_output_directory(tmp_path / "my" / "case-1", tmp_path / "my")
    except ValueError as exc:
        assert "unsafe_allowed_output_root" in str(exc)
    else:
        raise AssertionError("a broad personal directory must not be accepted as a trusted output root")
