#!/usr/bin/env bash
# One time, on the rented machine, inside the nary-ocr folder: bash scripts/gpu_setup.sh
set -e
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux) || true
if python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "using the PyTorch of this machine"
  if [ -n "$VIRTUAL_ENV" ] && [ "$(basename "$VIRTUAL_ENV")" != ".venv" ]; then ln -sfn "$VIRTUAL_ENV" .venv   # vast.ai: /venv/main
  else python3 -m venv --system-site-packages .venv; fi
else
  python3 -m venv .venv || (apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv .venv)
fi
source .venv/bin/activate
pip install -q --upgrade pip
python -c "import torch" 2>/dev/null || pip install -q torch
pip install -q pyarrow matplotlib
pip install -q -e ".[train]"
python -c "import cv2" 2>/dev/null || (apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0)
python - <<'PY'
import cv2, lightning, hydra, torch, pyarrow, huggingface_hub
assert torch.cuda.is_available(), "PyTorch sees no GPU on this machine: rent another one"
print("SETUP OK:", torch.__version__, torch.cuda.get_device_name(0))
PY
