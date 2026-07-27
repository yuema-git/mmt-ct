from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Callable

from .schema import StructuredClaim, TextCaseResult, ValidationIssue, ValidationResult


FORBIDDEN_UNSUPPORTED_TERMS = (
    "tumor",
    "tumors",
    "mass",
    "masses",
    "malignant",
    "metastasis",
    "metastases",
    "metastatic",
    "invasion",
    "infiltration",
    "cancer",
    "cancers",
    "necrosis",
    "enhancement",
)

ORGAN_TERM_GROUPS = {
    "liver": {"liver", "hepatic"},
    "kidney": {"kidney", "kidneys", "renal"},
    "pancreas": {"pancreas", "pancreatic"},
}
ALL_ORGAN_TERMS = set().union(*ORGAN_TERM_GROUPS.values()) | {
    "adrenal", "adrenals", "splenic", "spleen", "gallbladder", "biliary", "bowel", "colon", "pulmonary", "lung",
}


def render_report(claims: list[StructuredClaim]) -> str:
    findings = " ".join(render_claim(claim) for claim in claims if not is_count_summary(claim))
    impression = " ".join(render_impression(claim) for claim in claims if not is_count_summary(claim))
    return f"Findings:\n{findings}\n\nImpression:\n{impression}"


def render_claim(claim: StructuredClaim) -> str:
    location = location_text(claim)
    if claim.presence == "absent":
        if claim.location or claim.laterality:
            return f"No focal abnormal attenuation is identified {location}."
        return f"No focal abnormal attenuation is identified in the {organ_name(claim.organ)}."
    size = f"{claim.size_mm:.0f} mm " if claim.size_mm is not None else ""
    density = density_text(claim.density)
    additions = []
    if claim.count is not None and claim.count > 1:
        sentence = f"{claim.count} {density}{plural_finding(claim.finding)} are present {location}"
        if claim.size_mm is not None:
            additions.append(f"measuring up to {claim.size_mm:.0f} mm")
    else:
        sentence = f"A {size}{density}{claim.finding} is present {location}"
    if claim.texture == "heterogeneous":
        additions.append("with heterogeneous internal attenuation")
    elif claim.texture == "homogeneous":
        additions.append("with relatively homogeneous internal attenuation")
    if claim.exophytic:
        additions.append("with a component extending beyond the original organ contour")
    if additions:
        sentence += ", " + " and ".join(additions)
    return sentence + "."


def render_impression(claim: StructuredClaim) -> str:
    if claim.presence == "absent":
        if claim.location or claim.laterality:
            return f"No focal {organ_adjective(claim.organ)} lesion {location_text(claim)}."
        return f"No focal {organ_adjective(claim.organ)} lesion."
    size = f"{claim.size_mm:.0f} mm " if claim.size_mm is not None else ""
    density = density_text(claim.density)
    if claim.count is not None and claim.count > 1:
        sentence = f"{claim.count} {density}{organ_adjective(claim.organ)} {plural_finding(claim.finding)} {location_text(claim)}"
        if claim.size_mm is not None:
            sentence += f", measuring up to {claim.size_mm:.0f} mm"
        return sentence + "."
    descriptor = density if size else density.capitalize()
    return f"{size}{descriptor}{organ_adjective(claim.organ)} {claim.finding} {location_text(claim)}."


def location_text(claim: StructuredClaim) -> str:
    if claim.organ.lower() == "liver":
        if claim.location and re.fullmatch(r"S[1-8]", claim.location):
            number = int(claim.location[1:])
            return f"in hepatic segment {roman(number)} ({claim.location})"
        if claim.location and "/" in claim.location:
            return f"at the {claim.location} segmental junction"
        return {
            "left_lobe": "in the left hepatic lobe",
            "right_lobe": "in the right hepatic lobe",
            "caudate_lobe": "in the caudate lobe",
        }.get(claim.location or "", "in the liver")
    if claim.organ.lower() in {"kidney", "renal"}:
        mapping = {
            "left_upper_pole": "in the upper pole of the left kidney",
            "left_middle": "in the interpolar region of the left kidney",
            "left_lower_pole": "in the lower pole of the left kidney",
            "right_upper_pole": "in the upper pole of the right kidney",
            "right_middle": "in the interpolar region of the right kidney",
            "right_lower_pole": "in the lower pole of the right kidney",
        }
        if claim.location in mapping:
            return mapping[claim.location]
        side = f"{claim.laterality} " if claim.laterality else ""
        return f"in the {side}kidney"
    if claim.organ.lower() == "pancreas":
        mapping = {
            "pancreas_head": "in the pancreatic head",
            "pancreas_body": "in the pancreatic body",
            "pancreas_tail": "in the pancreatic tail",
        }
        if claim.location in mapping:
            return mapping[claim.location]
        if claim.location and "/" in claim.location:
            first, second = claim.location.split("/", 1)
            first_name = first.removeprefix("pancreas_")
            second_name = second.removeprefix("pancreas_")
            return f"at the pancreatic {first_name}-{second_name} junction"
        return "in the pancreas"
    return f"in the {organ_name(claim.organ)}"


def validate_report(report: str, claims: list[StructuredClaim]) -> ValidationResult:
    issues: list[ValidationIssue] = []
    lowered = report.lower()
    sections = extract_report_sections(report)
    if sections is None:
        issues.append(ValidationIssue("invalid_report_structure", "error", "Report must contain non-empty Findings and Impression sections."))
        findings_text, impression_text = "", ""
    else:
        findings_text, impression_text = sections
    if re.search(r"<\/?think>|```|input_json\s*=", lowered):
        issues.append(ValidationIssue("model_artifact", "error", "Report contains model reasoning or serialization artifacts."))
    for term in FORBIDDEN_UNSUPPORTED_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            issues.append(ValidationIssue("unsupported_term", "error", f"Report contains unsupported term: {term}."))
    positive = [claim for claim in claims if claim.presence == "present" and not is_count_summary(claim)]
    negative = [claim for claim in claims if claim.presence == "absent"]
    if sections is not None:
        if not re.search(r"[.!?]\s*$", impression_text):
            issues.append(ValidationIssue("incomplete_impression", "error", "Impression must end with a complete sentence."))
        if re.fullmatch(r"[\W\d_]+", impression_text):
            issues.append(ValidationIssue("invalid_impression", "error", "Impression contains no clinical statement."))
        impression_lowered = impression_text.lower()
        impression_has_expected_organ = any(
            re.search(rf"\b{re.escape(term)}\b", impression_lowered)
            for claim in claims
            for term in organ_terms(claim.organ)
        )
        if claims and not impression_has_expected_organ:
            issues.append(ValidationIssue("impression_organ_omitted", "error", "Impression must identify the affected organ."))
        if positive and not re.search(r"\b(?:nodule|nodules|lesion|lesions|focus|foci)\b", impression_lowered):
            issues.append(ValidationIssue("impression_finding_omitted", "error", "Positive Impression must summarize a permitted finding."))
        if negative and not positive and not contains_negative_cue(impression_text):
            issues.append(ValidationIssue("impression_absence_omitted", "error", "Negative Impression must preserve absence."))
    findings_sentences = report_sentences(findings_text)
    all_sentences = report_sentences(findings_text + "\n" + impression_text)
    reportable_claims = [*positive, *negative]
    matched_sentence_indices, unmatched_claim_indices = match_claims_to_findings(reportable_claims, findings_sentences)
    for claim_index in unmatched_claim_indices:
        claim = reportable_claims[claim_index]
        issues.append(ValidationIssue("claim_not_grounded", "error", f"No unique Findings sentence binds all reportable fields for claim {claim.claim_id}."))
    for sentence_index, sentence in enumerate(findings_sentences):
        if sentence_index not in matched_sentence_indices and contains_positive_finding(sentence):
            issues.append(ValidationIssue("unsupported_finding_sentence", "error", f"Positive Findings sentence is not supported by a unique structured claim: {sentence}"))
    for sentence in all_sentences:
        if contains_negative_cue(sentence) and any(term in sentence.lower() for term in ALL_ORGAN_TERMS):
            if not any(sentence_matches_claim(sentence, claim) for claim in negative):
                issues.append(ValidationIssue("unsupported_negative_sentence", "error", f"Negative sentence is not supported by a scoped negative claim: {sentence}"))
    expected_organ_terms = set().union(*(organ_terms(claim.organ) for claim in claims)) if claims else set()
    reported_organ_terms = {term for term in ALL_ORGAN_TERMS if re.search(rf"\b{re.escape(term)}\b", lowered)}
    if not reported_organ_terms <= expected_organ_terms:
        issues.append(ValidationIssue("unsupported_organ", "error", f"Report added unsupported organ term(s): {sorted(reported_organ_terms - expected_organ_terms)}."))
    if positive and not negative and re.search(r"\b(?:no|without|normal|unremarkable|negative for|absence of)\b", lowered):
        issues.append(ValidationIssue("unclaimed_negative", "error", "Report added a negative statement that is absent from the structured claims."))
    if positive and has_broad_negative_contradiction(lowered, {claim.organ.lower() for claim in positive}):
        issues.append(ValidationIssue("contradictory_negative", "error", "Report broadly negates an organ that has a positive structured claim."))
    if positive and not any(term in lowered for term in ("nodule", "lesion", "cystic focus", "cystic lesion")):
        issues.append(ValidationIssue("missing_finding", "error", "Positive report omitted the permitted finding noun."))
    for claim in positive:
        expected = expected_tokens(claim)
        for field, token in expected.items():
            if token.lower() not in lowered:
                issues.append(ValidationIssue(f"{field}_omitted", "error", f"Report omitted reportable {field}: {token}."))
    if negative and "no focal" not in lowered:
        issues.append(ValidationIssue("absence_omitted", "error", "Negative claim was not preserved."))
    for claim in negative:
        if claim.location or claim.laterality:
            scope = location_text(claim)
            if scope.lower() not in lowered:
                issues.append(ValidationIssue("negative_scope_omitted", "error", f"Report omitted negative claim scope: {scope}."))
    scoped_negative = negative and all(claim.location or claim.laterality for claim in negative)
    if scoped_negative and has_broad_negative_contradiction(lowered, {claim.organ.lower() for claim in negative}):
        issues.append(ValidationIssue("negative_scope_expanded", "error", "Report expanded a scoped negative claim to the whole organ."))
    if not positive and " is present " in lowered:
        issues.append(ValidationIssue("unsupported_presence", "error", "Report added a positive finding to a negative case."))
    for category, phrase in (("hypodense", "hypodense"), ("isodense", "isodense"), ("hyperdense", "hyperdense")):
        if phrase in lowered and not any(claim.density == category for claim in positive):
            issues.append(ValidationIssue("unsupported_density", "error", f"Report added unsupported density: {phrase}."))
    expected_segments = {
        segment.upper()
        for claim in positive
        for segment in re.findall(r"\bS[1-8]\b", claim.location or "", flags=re.IGNORECASE)
    }
    reported_segments = {value.upper() for value in re.findall(r"\bS[1-8]\b", report, flags=re.IGNORECASE)}
    if not reported_segments <= expected_segments:
        issues.append(ValidationIssue("unsupported_location", "error", f"Report added unsupported liver segment(s): {sorted(reported_segments - expected_segments)}."))
    scoped_claims = [claim for claim in claims if not is_count_summary(claim)]
    expected_sides = {claim.laterality for claim in scoped_claims if claim.laterality}
    expected_sides.update("left" for claim in scoped_claims if claim.location == "left_lobe")
    expected_sides.update("right" for claim in scoped_claims if claim.location == "right_lobe")
    reported_sides = {side for side in ("left", "right") if re.search(rf"\b{side}\b", lowered)}
    if not reported_sides <= expected_sides:
        issues.append(ValidationIssue("unsupported_laterality", "error", f"Report added unsupported laterality: {sorted(reported_sides - expected_sides)}."))
    expected_sizes = [float(claim.size_mm) for claim in positive if claim.size_mm is not None]
    reported_sizes = measurements_mm(report)
    for expected_size in expected_sizes:
        if not any(abs(reported - expected_size) <= 0.51 for reported in reported_sizes):
            issues.append(ValidationIssue("size_omitted", "error", f"Report omitted reportable size near {expected_size:g} mm."))
    unsupported_sizes = [reported for reported in reported_sizes if not any(abs(reported - expected) <= 0.51 for expected in expected_sizes)]
    if unsupported_sizes:
        issues.append(ValidationIssue("unsupported_size", "error", f"Report added unsupported size(s): {sorted(set(unsupported_sizes))}."))
    expected_counts = {int(claim.count) for claim in positive if claim.count is not None and claim.count > 1}
    reported_counts = {
        int(value)
        for value in re.findall(r"\b(\d+)\s+(?:[a-z-]+\s+){0,3}(?:nodules|lesions|foci)\b", lowered)
    }
    for expected_count in expected_counts:
        if expected_count not in reported_counts:
            issues.append(ValidationIssue("count_omitted", "error", f"Report omitted reportable lesion count: {expected_count}."))
    if not reported_counts <= expected_counts:
        issues.append(ValidationIssue("unsupported_count", "error", f"Report added unsupported lesion count(s): {sorted(reported_counts - expected_counts)}."))
    if "heterogeneous" in lowered and not any(claim.texture == "heterogeneous" for claim in positive):
        issues.append(ValidationIssue("unsupported_texture", "error", "Report added unsupported heterogeneous texture."))
    if "homogeneous" in lowered and "heterogeneous" not in lowered and not any(claim.texture == "homogeneous" for claim in positive):
        issues.append(ValidationIssue("unsupported_texture", "error", "Report added unsupported homogeneous texture."))
    return ValidationResult(not any(issue.severity == "error" for issue in issues), issues)


def extract_report_sections(report: str) -> tuple[str, str] | None:
    match = re.fullmatch(r"\s*findings:[ \t]*(.*?)\s*impression:[ \t]*(.*?)\s*", report, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        return None
    findings, impression = match.group(1).strip(), match.group(2).strip()
    return (findings, impression) if findings and impression else None


def report_sentences(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"(?:\r?\n)+|(?<=[.!?])\s+", text) if value.strip()]


def contains_negative_cue(sentence: str) -> bool:
    return bool(re.search(r"\b(?:no|not|without|absent|normal|unremarkable|negative for|absence of)\b", sentence, flags=re.IGNORECASE))


def contains_positive_finding(sentence: str) -> bool:
    if contains_negative_cue(sentence):
        return False
    return bool(re.search(r"\b(?:nodule|nodules|lesion|lesions|focus|foci)\b|\b(?:is|are) present\b", sentence, flags=re.IGNORECASE))


def match_claims_to_findings(
    claims: list[StructuredClaim],
    sentences: list[str],
) -> tuple[set[int], list[int]]:
    """Maximum one-to-one claim/sentence matching for Findings completeness."""
    compatible = [
        [sentence_index for sentence_index, sentence in enumerate(sentences) if sentence_matches_claim(sentence, claim)]
        for claim in claims
    ]
    sentence_to_claim: dict[int, int] = {}

    def assign(claim_index: int, seen_sentences: set[int]) -> bool:
        for sentence_index in compatible[claim_index]:
            if sentence_index in seen_sentences:
                continue
            seen_sentences.add(sentence_index)
            previous_claim = sentence_to_claim.get(sentence_index)
            if previous_claim is None or assign(previous_claim, seen_sentences):
                sentence_to_claim[sentence_index] = claim_index
                return True
        return False

    unmatched: list[int] = []
    for claim_index in range(len(claims)):
        if not assign(claim_index, set()):
            unmatched.append(claim_index)
    return set(sentence_to_claim), unmatched


def organ_terms(organ: str) -> set[str]:
    normalized = "kidney" if organ.lower() == "renal" else organ.lower()
    return ORGAN_TERM_GROUPS.get(normalized, {normalized})


def measurements_mm(sentence: str) -> list[float]:
    values = [float(value) for value in re.findall(r"\b(\d+(?:\.\d+)?)\s*mm\b", sentence, flags=re.IGNORECASE)]
    values.extend(10.0 * float(value) for value in re.findall(r"\b(\d+(?:\.\d+)?)\s*cm\b", sentence, flags=re.IGNORECASE))
    return values


def sentence_matches_claim(sentence: str, claim: StructuredClaim) -> bool:
    lowered = sentence.lower()
    organ_matched = any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in organ_terms(claim.organ))
    segment_implies_liver = claim.organ.lower() == "liver" and bool(re.search(r"\bs[1-8]\b", lowered))
    if not organ_matched and not segment_implies_liver:
        return False
    scope = location_text(claim).lower() if claim.location or claim.laterality else ""
    if scope and scope not in lowered:
        return False
    if claim.presence == "absent":
        return contains_negative_cue(sentence)
    if contains_negative_cue(sentence):
        return False
    if claim.finding.lower() not in lowered:
        return False
    if claim.size_mm is not None and not any(abs(value - claim.size_mm) <= 0.51 for value in measurements_mm(sentence)):
        return False
    if claim.density in {"hypodense", "isodense", "hyperdense"} and claim.density not in lowered:
        return False
    if claim.texture in {"homogeneous", "heterogeneous"} and claim.texture not in lowered:
        return False
    if claim.count is not None and claim.count > 1:
        if not re.search(rf"\b{claim.count}\s+(?:[a-z-]+\s+){{0,3}}(?:nodules|lesions|foci)\b", lowered):
            return False
    if claim.exophytic and "extending beyond the original organ contour" not in lowered:
        return False
    return True


def has_broad_negative_contradiction(report: str, positive_organs: set[str]) -> bool:
    patterns_by_organ = {
        "kidney": (
            r"\b(?:both\s+)?kidneys?\s+(?:are|appear)\s+(?:normal|unremarkable)\b",
            r"\bno focal (?:renal|kidney) lesions?\s*[.!]",
            r"\bno focal abnormal attenuation is identified in (?:the\s+)?(?:both\s+)?kidneys?\b",
        ),
        "liver": (r"\b(?:the\s+)?liver\s+(?:is|appears)\s+(?:normal|unremarkable)\b", r"\bno focal hepatic lesions?\s*[.!]"),
        "pancreas": (r"\b(?:the\s+)?pancreas\s+(?:is|appears)\s+(?:normal|unremarkable)\b", r"\bno focal pancreatic lesions?\s*[.!]"),
    }
    normalized_organs = {"kidney" if organ == "renal" else organ for organ in positive_organs}
    return any(
        re.search(pattern, report)
        for organ in normalized_organs
        for pattern in patterns_by_organ.get(organ, ())
    )


def expected_tokens(claim: StructuredClaim) -> dict[str, str]:
    tokens: dict[str, str] = {}
    tokens["finding"] = claim.finding
    if claim.location:
        tokens["location"] = claim.location if "/" in claim.location else f"({claim.location})" if claim.location.startswith("S") else location_text(claim)
    if claim.density in {"hypodense", "isodense", "hyperdense"}:
        tokens["density"] = claim.density
    if claim.texture == "heterogeneous":
        tokens["texture"] = "heterogeneous"
    if claim.texture == "homogeneous":
        tokens["texture"] = "homogeneous"
    if claim.exophytic:
        tokens["exophytic"] = "extending beyond the original organ contour"
    return tokens


def build_qwen_prompt(result: TextCaseResult) -> str:
    return build_qwen_prompt_for_claims(result.claims, result.report)


def build_qwen_prompt_for_claims(claims: list[StructuredClaim], baseline_report: str) -> str:
    payload = {"claims": [claim.to_dict() for claim in claims], "baseline_report": baseline_report}
    return (
        "You are an abdominal CT report editor. Rewrite the baseline report in natural English. "
        "Use only fields explicitly present in the structured claims. Do not add tumor, malignancy, metastasis, "
        "invasion, pathology, necrosis, enhancement, diagnosis, or recommendations. Use nodule, lesion, or cystic focus. "
        "Preserve every reportable location, size, density, texture, and count. "
        "In Impression, synthesize a concise clinical summary rather than repeating each Findings sentence. "
        "Finish both sections with complete sentences. Output Findings and Impression only.\n"
        f"INPUT_JSON={json.dumps(payload, ensure_ascii=True, sort_keys=True)}"
    )


def rewrite_report_safely(result: TextCaseResult, rewriter: Callable[[str], str]) -> TextCaseResult:
    candidate, source, warning = rewrite_candidate_report_safely(result.claims, result.report, rewriter)
    provenance = report_rewrite_provenance(rewriter, source, warning)
    if source == "qwen_validated":
        return replace(result, report=candidate, report_source="qwen_validated", report_provenance=provenance)
    if warning is not None:
        return replace(result, validation=ValidationResult(result.validation.passed, [*result.validation.issues, warning]), report_provenance=provenance)
    return replace(result, report_provenance=provenance)


def rewrite_candidate_report_safely(
    claims: list[StructuredClaim],
    baseline_report: str,
    rewriter: Callable[[str], str],
) -> tuple[str, str, ValidationIssue | None]:
    try:
        candidate = rewriter(build_qwen_prompt_for_claims(claims, baseline_report)).strip()
    except Exception as exc:
        warning = ValidationIssue("qwen_rewrite_failed", "warning", f"Qwen rewrite failed ({type(exc).__name__}); baseline report retained.")
        return baseline_report, "deterministic_baseline", warning
    validation = validate_report(candidate, claims)
    if validation.passed:
        return candidate, "qwen_validated", None
    codes = ",".join(issue.code for issue in validation.issues)
    warning = ValidationIssue("qwen_rewrite_rejected", "warning", f"Qwen output failed deterministic fact validation ({codes}); baseline report retained.")
    return baseline_report, "deterministic_baseline", warning


def report_rewrite_provenance(
    rewriter: Callable[[str], str] | None,
    source: str,
    warning: ValidationIssue | None,
) -> dict[str, object]:
    if rewriter is None:
        details: dict[str, object] = {"model": None, "decoding": "deterministic_template"}
    else:
        provider = getattr(rewriter, "provenance", None)
        if callable(provider):
            details = dict(provider())
        else:
            details = {
                "model": getattr(rewriter, "__name__", type(rewriter).__name__),
                "decoding": "caller_defined",
            }
    return {
        "source": source,
        **details,
        "warning": None if warning is None else warning.code,
    }


def density_text(category: str | None) -> str:
    return {"hypodense": "hypodense ", "isodense": "isodense ", "hyperdense": "hyperdense "}.get(category, "")


def organ_name(organ: str) -> str:
    return {"liver": "liver", "kidney": "kidney", "renal": "kidney", "pancreas": "pancreas"}.get(organ.lower(), organ)


def organ_adjective(organ: str) -> str:
    return {"liver": "hepatic", "kidney": "renal", "renal": "renal", "pancreas": "pancreatic"}.get(organ.lower(), organ)


def plural_finding(finding: str) -> str:
    return finding + "s" if not finding.endswith("s") else finding


def is_count_summary(claim: StructuredClaim) -> bool:
    return claim.lesion_id is None and claim.presence == "present" and (claim.count or 0) > 1


def roman(number: int) -> str:
    return {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII"}[number]
