#!/usr/bin/env bash
# Run from an activated Python 3.12 virtual environment on a Linux CUDA host.
set -euo pipefail
cd "$(dirname "$0")"
revision=69ff11fc4954396d98326656dc85debd2223f637
checkout=third_party/flashinfer
python3 - <<'PY'
import sys
if sys.platform != 'linux' or sys.version_info[:2] != (3, 12):
    raise SystemExit("GPU setup needs Linux and Python 3.12. For offline plots see requirements-cpu.txt.")
PY
for tool in git nvcc c++; do
  command -v "$tool" >/dev/null || { echo "Missing $tool on PATH" >&2; exit 1; }
done
if [[ ! -d "$checkout/.git" ]]; then
  git init -q "$checkout"
  git -C "$checkout" remote add origin https://github.com/flashinfer-ai/flashinfer.git
fi
if ! git -C "$checkout" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$checkout" fetch --depth=1 origin "$revision"
  git -C "$checkout" checkout --detach "$revision"
elif [[ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ]]; then
  echo "Expected FlashInfer $revision in $checkout. Move that checkout aside before setup." >&2
  exit 1
fi
git -C "$checkout" submodule update --init --recursive 3rdparty/cutlass 3rdparty/cccl 3rdparty/spdlog
python3 scripts/patch_flashinfer.py
python3 -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
BUILD_NVEP=0 FLASHINFER_BUILD_NO_PIP=1 python3 -m pip install -r requirements.txt -e "$checkout"
python3 -m pip check
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$PWD}"
python3 - <<'PY'
from pathlib import Path
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device visible. Run inside the GPU allocation.")
import flashinfer
from flashinfer.jit import env
from fronting import batch_decode, our_method, our_triton
header = Path("flashinfer/attention/prefill.cuh")
if not (env.FLASHINFER_INCLUDE_DIR / header).samefile(Path("third_party/flashinfer/include") / header):
    raise SystemExit("FlashInfer is not reading this project's patched source.")
print("FlashInfer",flashinfer.__version__, "Torch",torch.__version__,torch.cuda.get_device_name(0))
PY
echo "Ready. Compile and execute the attention kernels with python3 reproduce.py smoke"
