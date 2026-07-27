from __future__ import annotations

from .schema import LesionFact, StructuredClaim, TextCaseInput


def claims_from_facts(case: TextCaseInput, lesions: list[LesionFact]) -> list[StructuredClaim]:
    if not lesions:
        return [
            StructuredClaim(
                claim_id="claim_001",
                organ=case.organ,
                presence="absent",
                finding="focal lesion",
                count=0,
                evidence_levels={"presence": "A", "organ": "A"},
            )
        ]
    return [claim_from_lesion(case, lesion, index) for index, lesion in enumerate(lesions, start=1)]


def claim_from_lesion(case: TextCaseInput, lesion: LesionFact, index: int) -> StructuredClaim:
    location = lesion.location.fine if lesion.location.reportable else lesion.location.coarse
    return StructuredClaim(
        claim_id=f"claim_{index:03d}",
        lesion_id=lesion.lesion_id,
        organ=case.organ,
        presence="present",
        finding=lesion.finding,
        laterality=side_from_location(lesion.location.fine) if case.organ.lower() in {"kidney", "renal"} else None,
        location=location,
        size_mm=lesion.max_diameter_mm,
        count=1,
        density=lesion.density.category if lesion.density.reportable else None,
        texture=lesion.texture.category if lesion.texture.reportable else None,
        exophytic=lesion.growth.exophytic if lesion.growth.reportable else None,
        evidence_levels={
            "presence": "A",
            "organ": "A",
            "size_mm": "B",
            "count": "B",
            "location": lesion.location.evidence_level,
            "density": "C",
            "texture": "C",
            "exophytic": "B",
        },
    )


def side_from_location(location: str | None) -> str | None:
    if not location:
        return None
    if location.startswith("left_"):
        return "left"
    if location.startswith("right_"):
        return "right"
    return None
