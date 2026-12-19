#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DATA_DIR="${DATA_DIR:-/root/autodl-tmp/ai-generation}"
export HF_HOME="${HF_HOME:-$DATA_DIR/hf}"
mkdir -p "$DATA_DIR" "$HF_HOME"
# Locate an existing community-image installation before cloning anything.
if [[ -z "${COMFY_DIR:-}" ]]; then
  for candidate in /root/ComfyUI /root/autodl-tmp/ComfyUI /root/autodl-tmp/comfyui /workspace/ComfyUI /opt/ComfyUI "$DATA_DIR/ComfyUI"; do
    if [[ -f "$candidate/main.py" ]]; then export COMFY_DIR="$candidate"; break; fi
  done
fi
if [[ -z "${COMFY_DIR:-}" ]]; then
  export COMFY_DIR="$DATA_DIR/ComfyUI"
  git clone https://github.com/Comfy-Org/ComfyUI.git "$COMFY_DIR"
  NEW=1
else
  NEW=0
fi
[[ -f "$COMFY_DIR/main.py" ]] || { echo "COMFY_DIR 无效: $COMFY_DIR"; exit 1; }
if [[ -z "${COMFY_PYTHON:-}" ]]; then
  for candidate in "$COMFY_DIR/.venv/bin/python" "$COMFY_DIR/venv/bin/python"; do
    if [[ -x "$candidate" ]]; then export COMFY_PYTHON="$candidate"; break; fi
  done
fi
export COMFY_PYTHON="${COMFY_PYTHON:-$(command -v python3)}"
if [[ "$NEW" == 1 ]]; then
  "$COMFY_PYTHON" -m venv --system-site-packages "$DATA_DIR/comfy-venv"
  export COMFY_PYTHON="$DATA_DIR/comfy-venv/bin/python"
  constraint=()
  if [[ "${ALLOW_TORCH_UPGRADE:-0}" != 1 ]] && "$COMFY_PYTHON" -c 'import torch' >/dev/null 2>&1; then
    "$COMFY_PYTHON" -c 'import torch; print("torch=="+torch.__version__)' > "$DATA_DIR/torch-constraint.txt"
    constraint=(-c "$DATA_DIR/torch-constraint.txt")
  fi
  "$COMFY_PYTHON" -m pip install "${constraint[@]}" -r "$COMFY_DIR/requirements.txt" huggingface_hub
fi
# Existing community install is preserved. Update only by explicit request.
if [[ "${UPDATE_COMFYUI:-0}" == 1 && "$NEW" == 0 ]]; then
  git -C "$COMFY_DIR" pull --ff-only
  "$COMFY_PYTHON" -m pip install -r "$COMFY_DIR/requirements.txt"
fi
# Download helper only; no dependency reset in a preinstalled ComfyUI.
"$COMFY_PYTHON" -c 'import huggingface_hub' 2>/dev/null || "$COMFY_PYTHON" -m pip install huggingface_hub
echo "ComfyUI: $COMFY_DIR ; Python: $COMFY_PYTHON"
exec "$COMFY_PYTHON" start.py "$@"
