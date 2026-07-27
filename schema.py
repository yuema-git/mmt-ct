from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


VERSION = "abdomen_ct_v1.0.0"

@dataclass
class AbdomenSourceCase:
    case_id: str
    source_dataset: str
    ct_path: str
    seg_path: str
    primary_organ: str
    label_map: dict[int, str]
    image_paths: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["label_map"] = {str(k): v for k, v in self.label_map.items()}
        return row


@dataclass
class LesionEvidence:
    lesion_id: str
    label_value: int
    lesion_type: str
    organ: str
    voxel_count: int
    volume_ml: float
    max_diameter_mm: float
    centroid_voxel: tuple[float, float, float]
    bbox_voxel: tuple[int, int, int, int, int, int]
    laterality: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MaskEvidence:
    case_id: str
    source_dataset: str
    primary_organ: str
    spacing_mm: tuple[float, float, float]
    lesions: list[LesionEvidence] = field(default_factory=list)
    organ_voxel_counts: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_lesion(self) -> bool:
        return bool(self.lesions)

    @property
    def lesion_count(self) -> int:
        return len(self.lesions)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["has_lesion"] = self.has_lesion
        row["lesion_count"] = self.lesion_count
        return row
