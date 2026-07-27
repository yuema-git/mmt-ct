from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np


EvidenceLevel = Literal["A", "B", "C", "D"]
LesionProvenance = Literal["source_annotation", "difftumor_generated", "legacy_caller"]
DensityCategory = Literal["hypodense", "isodense", "hyperdense", "indeterminate", "not_reportable"]
TextureCategory = Literal["homogeneous", "heterogeneous", "indeterminate", "not_reportable"]
ConflictType = Literal[
    "no_conflict",
    "existence_mismatch",
    "organ_mismatch",
    "laterality_mismatch",
    "location_mismatch",
    "size_mismatch",
    "count_mismatch",
    "type_mismatch",
    "density_mismatch",
    "texture_mismatch",
]


@dataclass(frozen=True)
class LesionEvidence:
    evidence_id: str
    mask: np.ndarray
    finding: str
    provenance: LesionProvenance
    source_label: int | None = None


@dataclass(frozen=True)
class TextCaseInput:
    case_id: str
    organ: str
    edited_ct: np.ndarray
    lesion_mask: np.ndarray
    organ_mask: np.ndarray
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    original_ct: np.ndarray | None = None
    phase: str = "unknown"
    laterality: str | None = None
    finding: str = "nodule"
    liver_segment_masks: dict[int, np.ndarray] = field(default_factory=dict)
    pancreas_subregion_masks: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    lesion_evidence: tuple[LesionEvidence, ...] = ()
    source_annotation_mask: np.ndarray | None = None


@dataclass(frozen=True)
class LocationFact:
    coarse: str | None
    fine: str | None
    alternative: str | None
    confidence: float
    evidence_level: EvidenceLevel
    reportable: bool
    source: str
    overlap_by_region: dict[str, float] = field(default_factory=dict)
    qc_passed: bool = True
    model_coverage: float | None = None
    model_leakage: float | None = None
    min_largest_component_fraction: float | None = None


@dataclass(frozen=True)
class DensityFact:
    category: DensityCategory
    lesion_median_hu: float | None
    reference_median_hu: float | None
    delta_hu: float | None
    reference_sigma_hu: float | None
    contrast_score: float | None
    confidence: float
    reportable: bool
    phase: str


@dataclass(frozen=True)
class TextureFact:
    category: TextureCategory
    robust_range_hu: float | None
    reference_range_hu: float | None
    dispersion_ratio: float | None
    entropy: float | None
    neighbor_contrast: float | None
    regional_range_hu: float | None
    confidence: float
    reportable: bool


@dataclass(frozen=True)
class GrowthFact:
    intra_organ_ratio: float
    extra_organ_ratio: float
    exophytic: bool
    extra_region_changed_fraction: float | None
    reportable: bool


@dataclass(frozen=True)
class ChangeFact:
    median_abs_change_hu: float | None
    change_std_hu: float | None
    changed_fraction: float | None
    available: bool


@dataclass(frozen=True)
class LesionFact:
    lesion_id: str
    organ: str
    max_diameter_mm: float
    volume_ml: float
    location: LocationFact
    density: DensityFact
    texture: TextureFact
    growth: GrowthFact
    actual_change: ChangeFact
    finding: str = "nodule"
    provenance: LesionProvenance = "legacy_caller"
    source_label: int | None = None
    evidence_id: str | None = None


@dataclass(frozen=True)
class StructuredClaim:
    claim_id: str
    organ: str
    presence: Literal["present", "absent"]
    finding: str
    lesion_id: str | None = None
    laterality: str | None = None
    location: str | None = None
    size_mm: float | None = None
    count: int | None = None
    density: str | None = None
    texture: str | None = None
    exophytic: bool | None = None
    evidence_levels: dict[str, EvidenceLevel] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClaimMutation:
    original: StructuredClaim
    mutated: StructuredClaim
    conflict_type: ConflictType
    changed_fields: tuple[str, ...]
    operator: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    severity: Literal["warning", "error"]
    message: str


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    issues: list[ValidationIssue] = field(default_factory=list)


@dataclass(frozen=True)
class TextCaseResult:
    case_id: str
    organ: str
    lesions: list[LesionFact]
    claims: list[StructuredClaim]
    report: str
    validation: ValidationResult
    version: str = "text_side_v2.0.0"
    report_source: Literal["deterministic_baseline", "qwen_validated"] = "deterministic_baseline"
    report_provenance: dict[str, Any] = field(default_factory=dict)
    volume_path: str | None = None
    volume_sha256: str | None = None
    image_array_sha256: str = ""
    evidence_manifest: list[dict[str, Any]] = field(default_factory=list)
    completeness_audit: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
