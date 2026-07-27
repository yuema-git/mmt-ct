from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal

import numpy as np


Organ = Literal["liver", "kidney", "pancreas"]
TumorStage = Literal["early", "noearly"]


@dataclass(frozen=True)
class ImageGenerationRequest:
    case_id: str
    organ: Organ
    original_ct: np.ndarray
    organ_mask: np.ndarray
    spacing_mm: tuple[float, float, float]
    seed_voxel: tuple[int, int, int]
    target_diameter_mm: float
    phase: str = "unknown"
    stage: TumorStage | None = None


@dataclass(frozen=True)
class GenerationConfig:
    candidate_count: int = 6
    seed: int = 20260716
    roi_shape: tuple[int, int, int] = (96, 96, 96)
    hu_window: tuple[float, float] = (-175.0, 250.0)
    boundary_sigma_mm: float = 0.8
    changed_hu_threshold: float = 2.0
    allow_test_model: bool = False

    def __post_init__(self) -> None:
        if not 4 <= self.candidate_count <= 8:
            raise ValueError("candidate_count_must_be_between_4_and_8")
        if self.roi_shape != (96, 96, 96):
            raise ValueError("difftumor_requires_96_cubic_roi")
        if self.hu_window != (-175.0, 250.0) or not all(math.isfinite(value) for value in self.hu_window):
            raise ValueError("difftumor_requires_fixed_hu_window")
        if not math.isfinite(self.boundary_sigma_mm) or not 0.0 <= self.boundary_sigma_mm <= 3.0:
            raise ValueError("boundary_sigma_mm_out_of_range")
        if not math.isfinite(self.changed_hu_threshold) or not 0.5 <= self.changed_hu_threshold <= 20.0:
            raise ValueError("changed_hu_threshold_out_of_range")
        if not isinstance(self.seed, int):
            raise ValueError("generation_seed_must_be_integer")
        if not isinstance(self.allow_test_model, bool):
            raise ValueError("allow_test_model_must_be_boolean")


@dataclass(frozen=True)
class ModelInput:
    normalized_ct: np.ndarray
    organ_mask: np.ndarray
    lesion_condition_mask: np.ndarray
    organ: Organ
    stage: TumorStage
    seed: int
    phase: str


@dataclass(frozen=True)
class ModelOutput:
    normalized_ct: np.ndarray
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateQC:
    passed: bool
    score: float
    failures: list[str]
    warnings: list[str]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImageCandidate:
    candidate_id: str
    seed: int
    rank: int
    qc: CandidateQC
    generated_roi_hu: np.ndarray
    condition_mask_roi: np.ndarray
    alpha_roi: np.ndarray
    roi_slices: tuple[slice, slice, slice]
    roi_inner_slices: tuple[slice, slice, slice]
    provenance: dict[str, Any]


@dataclass
class ImageGenerationResult:
    case_id: str
    status: Literal["selected", "failed"]
    selected_candidate_id: str | None
    candidates: list[ImageCandidate]
    edited_ct: np.ndarray
    planned_lesion_mask: np.ndarray
    full_lesion_mask: np.ndarray
    lesion_core_mask: np.ndarray
    intra_organ_mask: np.ndarray
    extra_organ_mask: np.ndarray
    blend_mask: np.ndarray
    actual_change_mask: np.ndarray
    edit_support_mask: np.ndarray
    displacement_mask: np.ndarray
    model_provenance: dict[str, Any]
    failures: list[str] = field(default_factory=list)
