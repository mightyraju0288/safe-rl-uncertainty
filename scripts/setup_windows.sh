#!/usr/bin/env bash
# One-time environment setup on native Windows 11 (Git Bash), Python 3.12.
# Mirrors the Linux setup in README.md (which targets Linux/WSL2); the only differences are the venv
# activation path (.venv/Scripts) and the CUDA PyTorch wheel index.
#
# Usage (from the repo root):   bash scripts/setup_windows.sh [cpu|cu124]
set -euo pipefail
TORCH_FLAVOUR="${1:-cu124}"
PY="py -3.12"
[ -d .venv ] || $PY -m venv .venv
VPY=.venv/Scripts/python.exe
$VPY -m pip install --upgrade pip
if [ "$TORCH_FLAVOUR" = "cpu" ]; then
  $VPY -m pip install torch --index-url https://download.pytorch.org/whl/cpu
else
  $VPY -m pip install torch --index-url https://download.pytorch.org/whl/cu124
fi
$VPY -m pip install -r requirements.txt
[ -d third_party/safety-gymnasium ] || git clone --depth 1 https://github.com/PKU-Alignment/safety-gymnasium.git third_party/safety-gymnasium
$VPY scripts/patch_safety_gymnasium.py third_party/safety-gymnasium
$VPY -m pip install --no-deps -e third_party/safety-gymnasium
$VPY -m pip install --no-deps gymnasium==0.28.1 gymnasium-robotics==1.2.2 pettingzoo==1.23.1
$VPY -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
echo "SETUP DONE"
