from __future__ import annotations

from dataclasses import replace

from .schema import ClaimMutation, StructuredClaim


ALLOWED_MUTATION_FIELDS = {
    "existence_mismatch": {"presence", "finding", "lesion_id", "size_mm", "count", "density", "texture", "exophytic"},
    "organ_mismatch": {"organ", "laterality", "location"},
    "laterality_mismatch": {"laterality", "location"},
    "location_mismatch": {"location"},
    "size_mismatch": {"size_mm"},
    "count_mismatch": {"count"},
    "type_mismatch": {"finding"},
    "density_mismatch": {"density"},
    "texture_mismatch": {"texture"},
}
PRIMARY_FIELD_BY_CONFLICT = {
    "existence_mismatch": "presence",
    "organ_mismatch": "organ",
    "laterality_mismatch": "laterality",
    "location_mismatch": "location",
    "size_mismatch": "size_mm",
    "count_mismatch": "count",
    "type_mismatch": "finding",
    "density_mismatch": "density",
    "texture_mismatch": "texture",
}
OPERATORS_BY_CONFLICT = {
    "existence_mismatch": {"present_to_absent", "absent_to_present"},
    "organ_mismatch": {"organ_swap"},
    "laterality_mismatch": {"laterality_swap"},
    "location_mismatch": {"anatomic_region_swap"},
    "size_mismatch": {"size_escalation"},
    "count_mismatch": {"count_swap"},
    "type_mismatch": {"finding_swap"},
    "density_mismatch": {"density_swap"},
    "texture_mismatch": {"texture_swap"},
}


def mutations_for_claim(claim: StructuredClaim) -> list[ClaimMutation]:
    mutations = [presence_mutation(claim), organ_mutation(claim)]
    if claim.presence == "present":
        if claim.laterality in {"left", "right"}:
            mutations.append(laterality_mutation(claim))
        if claim.location:
            location = location_mutation(claim)
            if location is not None:
                mutations.append(location)
        if claim.size_mm is not None:
            mutations.append(size_mutation(claim))
        if claim.count is not None:
            mutations.append(count_mutation(claim))
        if claim.finding in {"nodule", "cystic lesion", "cystic focus"}:
            mutations.append(type_mutation(claim))
        if claim.density in {"hypodense", "isodense", "hyperdense"}:
            mutations.append(density_mutation(claim))
        if claim.texture in {"homogeneous", "heterogeneous"}:
            mutations.append(texture_mutation(claim))
    return mutations


def presence_mutation(claim: StructuredClaim) -> ClaimMutation:
    if claim.presence == "present":
        mutated = replace(claim, presence="absent", lesion_id=None, size_mm=None, count=0, density=None, texture=None, exophytic=None)
        operator = "present_to_absent"
    else:
        mutated = replace(claim, presence="present", finding="nodule", count=1)
        operator = "absent_to_present"
    return make_mutation(claim, mutated, "existence_mismatch", "presence", operator)


def organ_mutation(claim: StructuredClaim) -> ClaimMutation:
    replacement = {"liver": "pancreas", "pancreas": "liver", "kidney": "liver", "renal": "liver"}.get(claim.organ.lower(), "liver")
    mutated = replace(claim, organ=replacement, laterality=None, location=None)
    return make_mutation(claim, mutated, "organ_mismatch", "organ", "organ_swap")


def laterality_mutation(claim: StructuredClaim) -> ClaimMutation:
    new_side = "right" if claim.laterality == "left" else "left"
    location = claim.location
    if location and location.startswith(("left_", "right_")):
        location = new_side + location[location.index("_") :]
    return make_mutation(claim, replace(claim, laterality=new_side, location=location), "laterality_mismatch", "laterality", "laterality_swap")


def location_mutation(claim: StructuredClaim) -> ClaimMutation | None:
    location = claim.location or ""
    if len(location) == 2 and location[0] == "S" and location[1].isdigit():
        current = int(location[1])
        replacement = f"S{1 if current == 8 else current + 1}"
    elif location in {"pancreas_head", "pancreas_body", "pancreas_tail"}:
        replacement = {
            "pancreas_head": "pancreas_tail",
            "pancreas_body": "pancreas_head",
            "pancreas_tail": "pancreas_head",
        }[location]
    elif location.startswith("pancreas_") and "/" in location:
        represented = set(location.removeprefix("pancreas_").split("/"))
        if not represented <= {"head", "body", "tail"}:
            return None
        replacement_region = next((region for region in ("head", "tail", "body") if region not in represented), None)
        if replacement_region is None:
            return None
        replacement = f"pancreas_{replacement_region}"
    elif location.endswith("upper_pole"):
        replacement = location.replace("upper_pole", "lower_pole")
    elif location.endswith("lower_pole"):
        replacement = location.replace("lower_pole", "upper_pole")
    elif location.endswith("middle"):
        replacement = location.replace("middle", "upper_pole")
    else:
        return None
    return make_mutation(claim, replace(claim, location=replacement), "location_mismatch", "location", "anatomic_region_swap")


def size_mutation(claim: StructuredClaim) -> ClaimMutation:
    current = claim.size_mm or 0.0
    replacement = round(max(current * 2.0, current + 20.0), 1)
    return make_mutation(claim, replace(claim, size_mm=replacement), "size_mismatch", "size_mm", "size_escalation")


def count_mutation(claim: StructuredClaim) -> ClaimMutation:
    replacement = 3 if (claim.count or 0) <= 1 else 1
    return make_mutation(claim, replace(claim, count=replacement), "count_mismatch", "count", "count_swap")


def type_mutation(claim: StructuredClaim) -> ClaimMutation:
    replacement = "cystic lesion" if claim.finding == "nodule" else "nodule"
    return make_mutation(claim, replace(claim, finding=replacement), "type_mismatch", "finding", "finding_swap")


def density_mutation(claim: StructuredClaim) -> ClaimMutation:
    replacement = {"hypodense": "hyperdense", "hyperdense": "hypodense", "isodense": "hypodense"}[claim.density or "isodense"]
    return make_mutation(claim, replace(claim, density=replacement), "density_mismatch", "density", "density_swap")


def texture_mutation(claim: StructuredClaim) -> ClaimMutation:
    replacement = "homogeneous" if claim.texture == "heterogeneous" else "heterogeneous"
    return make_mutation(claim, replace(claim, texture=replacement), "texture_mismatch", "texture", "texture_swap")


def make_mutation(original: StructuredClaim, mutated: StructuredClaim, conflict_type: str, field: str, operator: str) -> ClaimMutation:
    validate_mutation_scope(original, mutated, conflict_type, field, operator)
    return ClaimMutation(original, mutated, conflict_type, (field,), operator)  # type: ignore[arg-type]


def validate_mutation_scope(
    original: StructuredClaim,
    mutated: StructuredClaim,
    conflict_type: str,
    field: str,
    operator: str,
) -> None:
    before, after = original.to_dict(), mutated.to_dict()
    actual_changes = {name for name in before if before[name] != after[name]}
    allowed = ALLOWED_MUTATION_FIELDS.get(conflict_type, set())
    if (
        field != PRIMARY_FIELD_BY_CONFLICT.get(conflict_type)
        or operator not in OPERATORS_BY_CONFLICT.get(conflict_type, set())
        or field not in actual_changes
        or not actual_changes <= allowed
    ):
        raise ValueError(f"mutation_scope_violation:{operator}:{sorted(actual_changes)}")
