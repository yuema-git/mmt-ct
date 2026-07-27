# Abdomen CT model setup

## Production models

| Asset | Role | Transfer policy |
|---|---|---|
| TotalSegmentator `total` and `liver_segments` weights | Auxiliary organ masks, Couinaud S1-S8, and geometry QC | Download locally, upload with hashes |
| DiffTumor code | Learned mask-conditioned liver/kidney/pancreas generation | Download locally, upload |
| DiffTumor autoencoder and six diffusion checkpoints | Production image generation | Download locally, upload with hashes |
| Qwen3-8B | Claim/report generation and structured text audit | Download on the server from ModelScope |
| Qwen3-VL-8B-Instruct | CT montage/ROI auxiliary visual audit | Download on the server from ModelScope |

Pixel2Cancer and SyntheticTumors are no longer production generators. If DiffTumor is unavailable, fail explicitly; never substitute procedural texture.

The production runtime is isolated at `/data/my/conda-envs/difftumor`. Its minimal Python dependencies are pinned in `requirements-difftumor.txt`. Use the Tsinghua conda/PyPI mirrors for environment construction; do not install DiffTumor dependencies into `mmc-core`, `totalseg`, or `qwen`.

DiffTumor startup validates all seven checkpoint SHA-256 values against
`/data/my/models/abdomen_ct/SHA256SUMS.current.txt`; a missing or mismatched entry
is a hard failure before deserialization.

Generation also requires an explicit trusted output root:

```bash
export MMC_OUTPUT_ROOT=/data/my/mmc/outputs/image_generation
python -m mmc_ct.scripts.generate_difftumor_candidates \
  ... \
  --output-root "$MMC_OUTPUT_ROOT" \
  --output-dir "$MMC_OUTPUT_ROOT/<case-id>"
```

The output directory must be a strict child of the trusted root. Do not use
`/data/my`, `/data/my/mmc`, or the project directory as an output directory.
Custom output-root names must contain an output-specific token such as `outputs`,
`results`, `runs`, or `generation`; alternatively, an administrator can place an
empty `.mmc_generation_output_root` marker in a reviewed custom root.

## Model assets

The retired downloader for Pixel2Cancer and SyntheticTumors has been removed. Keep only the official DiffTumor repository, its autoencoder and six organ/stage checkpoints, and the TotalSegmentator weights. The validated server layout is:

```text
/data/my/models/abdomen_ct/DiffTumor
/data/my/models/abdomen_ct/DiffTumor_weights
/data/my/models/abdomen_ct/TotalSegmentator_home
```

`SHA256SUMS.current.txt` records the current production weights. PyTorch `.pt` files are pickle-based; load only the files obtained from the recorded official sources and never load arbitrary replacements.

## Qwen on the server

```bash
bash mmc_ct/scripts/download_qwen_modelscope_server.sh /data/my/models/qwen
```

Override the model if required:

```bash
QWEN_TEXT_MODEL_ID=Qwen/Qwen3-8B QWEN_VL_MODEL_ID=Qwen/Qwen3-VL-8B-Instruct bash mmc_ct/scripts/download_qwen_modelscope_server.sh /data/my/models/qwen
```

Qwen is the default language adapter for clean and mutated reports, but never a fact source. Every output is checked against structured claims; rejected or failed rewrites fall back to the deterministic baseline. Segmentation-derived structured evidence remains the benchmark gold label.

## Automatic Couinaud evidence

Formal liver text analysis and liver image-benchmark source-report generation
now prepare S1-S8 automatically when a complete precomputed directory is not
supplied. The production defaults are:

```text
MMC_TOTALSEGMENTATOR_EXECUTABLE=/data/my/conda-envs/totalseg/bin/TotalSegmentator
MMC_TOTALSEGMENTATOR_DEVICE=gpu
MMC_TOTALSEG_HOME_DIR=/data/my/models/abdomen_ct/TotalSegmentator_home
```

Use `--liver-segments-dir` to reuse a previously generated, aligned directory.
Automatic output is stored below the requested result directory. A partial
S1-S8 directory is rejected rather than reused. The text pipeline still applies
coverage, leakage, connected-component, and lesion-overlap QC before a segment
name can enter a report.
