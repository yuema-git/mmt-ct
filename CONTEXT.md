# Abdominal CT Project Context

## Image-side generation

The production image interface is `image_side.generate_best_image`. Runtime adapter identity, not a caller-provided name, makes DiffTumor the only production generator; explicit test adapters are permanently ineligible for benchmark export. Every request supplies an exact boolean organ mask, a seed component, and a 96-cubic ROI condition mask. Before inference, the planned seed neighborhood must pass source-tissue purity gates for DiffTumor-window outliers, air/fat, high-density structures, and implausible HU dispersion. The same assessment is repeated on every candidate condition mask. Generation still produces 4-8 candidates without changing the DiffTumor or mask-construction path; deterministic ranking now also prefers candidates with smoother blend-boundary transitions. `planned_lesion_mask` records intent while `full_lesion_mask` contains only visibly changed lesion voxels. Save and benchmark interfaces re-audit from arrays and configuration rather than trusting stored flags. The deleted `image_editing` package, Pixel2Cancer, and SyntheticTumors must not be restored as fallback paths. See `图像侧项目详细解析.md`.

An image-side conflict always pairs edited image B with the frozen, validated
pre-edit report and claims A. Re-extracted facts B validate the image edit and
are retained only as an audit record; B+B is not exported as a formal benchmark
row, and B facts must never be mutated into text C and mislabeled as an image
conflict. Image-conflict rows therefore mark
`modified_side=image` only as generation provenance. Gold labels expose the
conflict field and structured anatomical location so models are evaluated on
detection and localization, not side arbitration or merely binary classification.

Benchmark packages contain authoritative NIfTI volumes and SHA-256 digests, not
pre-rendered official PNG files. During trusted benchmark construction, image
conflicts receive a private slice plan derived from the target lesion and organ
context; the plan must prove that at least one selected slice intersects the
inserted lesion. The benchmark-owned runtime adapter verifies the volume and
plan, binds every image-conflict model input to `edited_volume_path`, and renders
the fixed `abdomen_ct_render_v2` montage. The privacy boundary is the adapter:
the evaluated model receives only rendered image paths, candidate report, and
question, never the private plan, coordinates, masks, claims, mutation metadata,
conflict locations, or gold.
Image rows use a dedicated `image_mutation` object and are audited before and
after NIfTI packaging. Original and edited volumes must match in affine,
orientation, and physical spacing as well as their audited voxel arrays.

Image generation output is destructive only within an explicitly trusted output
root. `save_result` requires `allowed_output_root`, and the CLI requires
`--output-root` or `MMC_OUTPUT_ROOT`; the case output directory must be a strict
child of that root.

## Text-side glossary

## Text Case

One abdominal CT volume together with aligned organ, complete source-annotation,
generated-lesion, and optional anatomical subregion evidence. Production analysis
must enumerate every non-organ lesion label in the source annotation and keep each
source or generated lesion as independent `LesionEvidence` with its own finding and
provenance. A legacy union lesion mask cannot prove case completeness and is rejected.
The report is rendered only after the evidence union exactly matches the complete
lesion mask and the source-evidence union exactly matches the authoritative source
annotation; the result and benchmark retain this completeness audit.

## Image-Grounded Fact

A structured medical statement whose value and provenance are derived from image evidence rather than generated prose.

## Reportable Fact

An image-grounded fact that passes its measurement, confidence, and quality gates and may therefore appear in a report.

## Evidence Level

- **A**: supplied by a dataset label or controlled generation record.
- **B**: determined by reproducible geometry or arithmetic.
- **C**: inferred by a model or calibrated image measurement and accepted only after quality control.
- **D**: unsupported by the available evidence and prohibited from automatic reporting.

## Baseline Report

The deterministic English report rendered directly from reportable structured claims.

## Qwen Rewrite

The default production natural-language rewrite of every claim-derived report through `text_side.generate_text_case`. It is never a fact source and is accepted only if deterministic validation preserves every reportable fact and adds none. Validation is claim-scoped and one-to-one: organ, polarity, location/laterality, size, count, density, texture, and exophytic status must be bound within one Findings sentence, and one sentence cannot satisfy multiple claims. Extra positive finding sentences are rejected. Failure falls back to the deterministic baseline and records provenance.

## Near Hard Negative

A candidate report from another case with the same organ and exactly one clinically meaningful differing field. Multi-field far-case mismatches are outside this benchmark.

## Conflict Field

The single structured claim field deliberately changed to construct a text conflict.

## Case-level text mutation

Every text sample begins with all reportable claims for one case and one complete
source report. A conflict clones that full claim list, mutates exactly one target
claim's primary semantic field, and renders a complete candidate report while all
untargeted claims remain unchanged. `max_conflicts_per_case` uses deterministic
hash-rotated balancing across eligible conflict types and lesion IDs instead of a
fixed mutation prefix.
