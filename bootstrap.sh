#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DATA_DIR="${DATA_DIR:-/root/autodl-tmp/ai-generation}"
export HF_HOME="${HF_HOME:-$DATA_DIR/hf}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$DATA_DIR/pip}"
mkdir -p "$DATA_DIR" "$HF_HOME" "$PIP_CACHE_DIR"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3,11), "Python >=3.11 required"'
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON" -m venv --system-site-packages .venv
fi
source .venv/bin/activate
python -m pip --version
# Keep existing Torch when compatible. Do not silently replace it.
SG_LANG_SPEC="${SGLANG_SPEC:-sglang[diffusion] @ git+https://github.com/sgl-project/sglang.git@main#subdirectory=python}"
if ! python -c 'import sglang.multimodal_gen' >/dev/null 2>&1; then
  constraint=()
  if [[ "${ALLOW_TORCH_UPGRADE:-0}" != 1 ]] && python -c 'import torch' >/dev/null 2>&1; then
    python -c 'import torch; print("torch=="+torch.__version__)' > "$DATA_DIR/torch-constraint.txt"
    constraint=(-c "$DATA_DIR/torch-constraint.txt")
  fi
  python -m pip install --pre "${constraint[@]}" --extra-index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu134}" "$SG_LANG_SPEC" || {
    echo "依赖不兼容：请选择兼容的 AutoDL Torch/CUDA 镜像，或确认后设置 ALLOW_TORCH_UPGRADE=1。"; exit 1;
  }
fi
# ModelScope is optional; only install it for the explicit video download path.
if [[ " $* " == *" --source modelscope "* ]]; then
  python -c 'import modelscope' 2>/dev/null || python -m pip install modelscope
fi
python -m pip check || echo '注意：基础镜像可能有额外依赖冲突，请检查上面的信息。'
command -v ffmpeg >/dev/null || { echo '请安装 ffmpeg（apt-get update && apt-get install -y ffmpeg）'; exit 1; }
exec python start.py "$@"
