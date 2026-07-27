#!/usr/bin/env bash
set -euo pipefail

PROXY_URL="${SERVER_PROXY_URL:-http://127.0.0.1:7893}"
export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL"
export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
export no_proxy="localhost,127.0.0.1,::1,mirrors.tuna.tsinghua.edu.cn,pypi.tuna.tsinghua.edu.cn"
export NO_PROXY="$no_proxy"

ROOT="${1:-/data/my}"
PROJECT_ROOT="${2:-$ROOT/mmc/mmc_ct}"
CONDA_ROOT="$ROOT/miniforge3"
ENV_ROOT="$ROOT/conda-envs"
LOG_ROOT="$ROOT/mmc/logs"
mkdir -p "$ENV_ROOT" "$LOG_ROOT" "$ROOT/.cache/pip"

if [ ! -x "$CONDA_ROOT/bin/conda" ]; then
  installer="$ROOT/Miniconda3-latest-Linux-x86_64.sh"
  curl -L --retry 10 --retry-all-errors -C - \
    -o "$installer" \
    https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash "$installer" -b -p "$CONDA_ROOT"
fi

CONDA="$CONDA_ROOT/bin/conda"
CONDA_FORGE="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_TRUSTED_HOST="pypi.tuna.tsinghua.edu.cn"
"$CONDA" config --system --set auto_activate_base false
"$CONDA" config --system --add envs_dirs "$ENV_ROOT" 2>/dev/null || true

create_env() {
  local name="$1" python_version="$2"
  if [ ! -x "$ENV_ROOT/$name/bin/python" ]; then
    "$CONDA" create -y --override-channels -c "$CONDA_FORGE" \
      -p "$ENV_ROOT/$name" "python=$python_version" pip
  fi
}

create_env mmc-core 3.11
"$ENV_ROOT/mmc-core/bin/python" -m pip install \
  numpy==2.4.6 scipy==1.17.1 nibabel==5.4.2 pillow==12.3.0 pytest==9.1.1 jsonschema==4.25.1

create_env difftumor 3.9
PYTORCH_CHANNEL="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch"
"$CONDA" install -y --override-channels -c "$PYTORCH_CHANNEL" -c "$CONDA_FORGE" \
  -p "$ENV_ROOT/difftumor" \
  pytorch=1.11.0 torchvision=0.12.0 cudatoolkit=11.3 mkl=2024.0
"$ENV_ROOT/difftumor/bin/python" -m pip install \
  -r "$PROJECT_ROOT/requirements-difftumor.txt"

create_env totalseg 3.11
"$ENV_ROOT/totalseg/bin/python" -m pip install TotalSegmentator==2.15.0

create_env qwen 3.11
"$ENV_ROOT/qwen/bin/python" -m pip install \
  torch==2.5.1+cu124 torchvision==0.20.1+cu124 \
  --extra-index-url https://download.pytorch.org/whl/cu124
"$ENV_ROOT/qwen/bin/python" -m pip install \
  modelscope 'transformers==4.57.1' accelerate safetensors qwen-vl-utils pillow \
  numpy scipy nibabel

"$CONDA" clean -a -y
"$ENV_ROOT/mmc-core/bin/python" -m pip cache purge || true

echo "=== ENVIRONMENT SMOKE TESTS ==="
"$ENV_ROOT/mmc-core/bin/python" -c "import numpy, scipy, nibabel, PIL, jsonschema; print('mmc-core OK')"
"$ENV_ROOT/difftumor/bin/python" -c "import torch, monai; print('difftumor OK', torch.__version__, monai.__version__)"
PYTHONPATH="$(dirname "$PROJECT_ROOT")" "$ENV_ROOT/difftumor/bin/python" \
  -m mmc_ct.scripts.validate_difftumor_assets \
  --repo-root "$ROOT/models/abdomen_ct/DiffTumor" \
  --weights-root "$ROOT/models/abdomen_ct/DiffTumor_weights"
TOTALSEG_HOME_DIR="$ROOT/models/abdomen_ct/TotalSegmentator_home" \
  "$ENV_ROOT/totalseg/bin/python" -c "import totalsegmentator; print('totalseg OK')"
"$ENV_ROOT/qwen/bin/python" -c "import modelscope, transformers, accelerate; print('qwen OK', transformers.__version__)"

df -h "$ROOT"
