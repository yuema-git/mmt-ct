from __future__ import annotations

from ..schema import MaskEvidence
from .schema import StructuredClaim


def claims_from_mask_evidence(evidence: MaskEvidence) -> list[StructuredClaim]:
    """Adapt legacy dataset masks into the new structured-claim vocabulary."""
    if not evidence.lesions:
        return [StructuredClaim("claim_001", evidence.primary_organ, "absent", "focal lesion", count=0, evidence_levels={"presence": "A", "organ": "A"})]
    claims = []
    for index, lesion in enumerate(evidence.lesions, start=1):
        finding = "cystic lesion" if "cyst" in lesion.lesion_type.lower() else "nodule"
        claims.append(
            StructuredClaim(
                claim_id=f"claim_{index:03d}",
                organ=evidence.primary_organ,
                presence="present",
                finding=finding,
                lesion_id=lesion.lesion_id,
                laterality=lesion.laterality,
                size_mm=lesion.max_diameter_mm,
                count=1,
                evidence_levels={"presence": "A", "organ": "A", "laterality": "B", "size_mm": "B", "count": "B", "finding": "A"},
            )
        )
    if len(evidence.lesions) > 1:
        claims.append(
            StructuredClaim(
                f"claim_{len(evidence.lesions) + 1:03d}",
                evidence.primary_organ,
                "present",
                claims[0].finding,
                count=len(evidence.lesions),
                evidence_levels={"presence": "A", "organ": "A", "count": "B"},
            )
        )
    return claims
