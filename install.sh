#!/usr/bin/env bash
# One-shot installer for Qwen-Image-2.1 (int8 diffusion + w4a8 text encoder) on a DGX Spark.
#
#   git clone https://github.com/vesatikkanen/qwen-image-2.1-spark.git
#   cd qwen-image-2.1-spark
#   ./install.sh              # base model (int8 + w4a8)
#   ./install.sh --turbo      # also download the Turbo checkpoint (8 steps, ~3x faster)
#
# What it does:
#   1. Checks the machine (aarch64 Linux, Python 3.12, NVIDIA GPU, free disk space).
#   2. Clones ComfyUI at a pinned commit into ./ComfyUI.
#   3. Creates ./.venv and installs PyTorch cu130 + ComfyUI requirements.
#   4. Downloads the three model files into ./data/models with resume + SHA-256 verification.
#      With --turbo (or QWEN_INSTALL_TURBO=1) the Turbo diffusion model is downloaded too.
#
# Safe to re-run: finished steps are skipped. Override locations with QWEN_VENV_DIR,
# QWEN_COMFY_DIR, QWEN_BASE_DIR (see scripts/lib.sh).
set -euo pipefail

# shellcheck source=scripts/lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/lib.sh"

INSTALL_TURBO="${QWEN_INSTALL_TURBO:-0}"
for arg in "$@"; do
  case "$arg" in
    --turbo) INSTALL_TURBO=1 ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) printf 'Unknown argument: %s (supported: --turbo, --help)\n' "$arg" >&2; exit 2 ;;
  esac
done

log()  { printf '\033[1;34m[install]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[install] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[install] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

need_cmd() { command -v "$1" >/dev/null 2>&1 || die "Required command '$1' not found. $2"; }

# ---------------------------------------------------------------------------
# 1. Preflight checks
# ---------------------------------------------------------------------------
log "Checking the machine..."
[[ "$(uname -s)" == "Linux" ]] || die "This installer targets Linux (DGX Spark). Detected: $(uname -s)"
[[ "$(uname -m)" == "aarch64" ]] || warn "Expected aarch64 (DGX Spark GB10), detected $(uname -m). The cu130 wheels exist for x86_64 too, but this repo is tuned for the Spark."

need_cmd git "Install git (sudo apt-get install -y git)."
need_cmd curl "Install curl (sudo apt-get install -y curl)."
need_cmd sha256sum "Install coreutils."

# Triton (pulled in by PyTorch) compiles its CUDA driver helper with the system C compiler
# at runtime. Without gcc the first generation fails inside TextEncodeQwenImage21 with
# "subprocess.CalledProcessError: Command '['/usr/bin/gcc', .../triton/backends/nvidia/driver.c' ...]".
if ! command -v gcc >/dev/null 2>&1; then
  die "gcc not found. Triton (used by PyTorch) compiles a small CUDA helper with gcc at runtime. Install it with: sudo apt-get update && sudo apt-get install -y build-essential python3.12-dev"
fi
if [[ ! -f "/usr/include/python$( "$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' )/Python.h" ]]; then
  warn "Python development headers (Python.h) not found. Triton needs them to compile its CUDA helper. Install with: sudo apt-get install -y python3.12-dev"
fi

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)'; then
    PYTHON_BIN=python3
  else
    die "Python 3.12 is required (ComfyUI recommends 3.12-3.14; the cu130 wheels are verified for 3.12). Install it, e.g. 'sudo apt-get install -y python3.12 python3.12-venv', or set PYTHON_BIN=/path/to/python3.12."
  fi
fi
"$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 12) else 1)' || die "$PYTHON_BIN is too old; Python 3.12+ is required."
"$PYTHON_BIN" -c 'import venv, ensurepip' 2>/dev/null || die "$PYTHON_BIN cannot create virtual environments. On Ubuntu: sudo apt-get install -y python3.12-venv"

if command -v nvidia-smi >/dev/null 2>&1; then
  log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || echo 'nvidia-smi failed')"
else
  warn "nvidia-smi not found. ComfyUI needs the NVIDIA driver with CUDA 13 support; continuing anyway."
fi

# Disk space: models (~14.3 GB) + venv with PyTorch (~8-10 GB) + ComfyUI (~0.5 GB).
MODELS_DIR="$BASE_DIR/models"
mkdir -p "$MODELS_DIR"
AVAIL_KB=$(df -Pk "$REPO_DIR" | awk 'NR==2 {print $4}')
AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))
log "Free disk space at $REPO_DIR: ${AVAIL_GB} GB"
if (( AVAIL_GB < 30 )); then
  warn "Less than 30 GB free. Models need ~14.3 GB and the venv with PyTorch ~8-10 GB. Set QWEN_VENV_DIR / QWEN_BASE_DIR to another disk if needed."
fi

# ---------------------------------------------------------------------------
# 2. ComfyUI at the pinned commit
# ---------------------------------------------------------------------------
if [[ -f "$COMFY_DIR/main.py" ]]; then
  log "ComfyUI already present at $COMFY_DIR (skipping clone)."
else
  log "Cloning ComfyUI into $COMFY_DIR ..."
  git clone --filter=blob:none "$COMFY_REPO" "$COMFY_DIR"
  git -C "$COMFY_DIR" checkout --detach "$COMFY_COMMIT"
fi
if git -C "$COMFY_DIR" rev-parse --git-dir >/dev/null 2>&1; then
  CURRENT_COMMIT="$(git -C "$COMFY_DIR" rev-parse HEAD)"
  if [[ "$CURRENT_COMMIT" != "$COMFY_COMMIT" ]]; then
    warn "ComfyUI is at $CURRENT_COMMIT, expected $COMFY_COMMIT. Run 'git -C \"$COMFY_DIR\" checkout $COMFY_COMMIT' if you hit missing-node errors."
  fi
fi

# ---------------------------------------------------------------------------
# 3. Python virtual environment + PyTorch cu130 + ComfyUI requirements
# ---------------------------------------------------------------------------
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  log "Creating virtual environment in $VENV_DIR ..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
VENV_PY="$VENV_DIR/bin/python"

if "$VENV_PY" -c "import torch, torchvision; assert torch.__version__ == '$TORCH_VERSION+cu130', torch.__version__; assert torchvision.__version__ == '$TORCHVISION_VERSION+cu130', torchvision.__version__" >/dev/null 2>&1; then
  log "PyTorch $TORCH_VERSION+cu130 already installed (skipping)."
else
  log "Installing PyTorch $TORCH_VERSION+cu130 + torchvision $TORCHVISION_VERSION+cu130. This downloads several GB..."
  "$VENV_PY" -m pip install --upgrade pip
  # --extra-index-url (not --index-url) so pure-Python dependencies still come from PyPI.
  # The "+cu130" local version pins the CUDA 13 build from the PyTorch index.
  "$VENV_PY" -m pip install --extra-index-url "$TORCH_INDEX_URL" \
    "torch==$TORCH_VERSION+cu130" "torchvision==$TORCHVISION_VERSION+cu130"
fi

REQ_STAMP="$VENV_DIR/.comfyui-requirements.sha256"
REQ_HASH="$(sha256sum "$COMFY_DIR/requirements.txt" | awk '{print $1}')"
if [[ -f "$REQ_STAMP" && "$(cat "$REQ_STAMP")" == "$REQ_HASH" ]]; then
  log "ComfyUI requirements already installed (skipping)."
else
  log "Installing ComfyUI requirements ..."
  # torch/torchvision are already satisfied by the cu130 build above.
  "$VENV_PY" -m pip install -r "$COMFY_DIR/requirements.txt"
  echo "$REQ_HASH" > "$REQ_STAMP"
fi

log "Verifying CUDA is visible to PyTorch ..."
"$VENV_PY" - <<'PY' || die "PyTorch cannot see the GPU. Check the NVIDIA driver (CUDA 13 capable) and that you are on the DGX Spark."
import torch
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
else:
    raise SystemExit(1)
PY

log "Verifying that Triton can compile its CUDA driver helper (needs gcc + Python.h) ..."
if ! "$VENV_PY" - <<'PY'
import torch, triton
from triton.backends.nvidia.driver import CudaUtils
CudaUtils()
print("triton", triton.__version__, "driver helper compiled OK")
PY
then
  die "Triton could not compile its CUDA helper. Install the C toolchain and Python headers: sudo apt-get update && sudo apt-get install -y build-essential python3.12-dev"
fi

# ---------------------------------------------------------------------------
# 4. Model files (resume + SHA-256 verification)
# ---------------------------------------------------------------------------
sha256_of() { sha256sum "$1" | awk '{print $1}'; }

download_model() {
  local rel_path="$1" expected_sha="$2" expected_size="$3"
  local dest="$MODELS_DIR/$rel_path"
  local url="$HF_BASE_URL/$MODEL_REPO/resolve/main/$rel_path"
  mkdir -p "$(dirname "$dest")"

  if [[ -f "$dest" ]]; then
    local size
    size=$(stat -c %s "$dest")
    if [[ "$size" == "$expected_size" ]] && [[ "$(sha256_of "$dest")" == "$expected_sha" ]]; then
      log "Model $rel_path already downloaded and verified (skipping)."
      return 0
    fi
    if [[ "$size" -gt "$expected_size" ]]; then
      warn "$rel_path has unexpected size $size; re-downloading."
      rm -f "$dest"
    fi
  fi

  log "Downloading $rel_path ($(( expected_size / 1024 / 1024 )) MB) ..."
  # -C - resumes a partial download; --retry survives flaky links.
  curl -fL --retry 5 --retry-delay 5 -C - -o "$dest" "$url" || {
    warn "Download of $rel_path failed. Re-run ./install.sh to resume."
    return 1
  }

  local size
  size=$(stat -c %s "$dest")
  if [[ "$size" != "$expected_size" ]]; then
    warn "$rel_path size mismatch (got $size, expected $expected_size). Re-run ./install.sh to resume."
    return 1
  fi
  log "Verifying SHA-256 of $rel_path ..."
  local actual
  actual="$(sha256_of "$dest")"
  if [[ "$actual" != "$expected_sha" ]]; then
    warn "$rel_path checksum mismatch (got $actual). Deleting the corrupt file; re-run ./install.sh."
    rm -f "$dest"
    return 1
  fi
  log "OK: $rel_path"
}

FAILED=0
for entry in "${MODEL_FILES[@]}"; do
  IFS='|' read -r rel_path sha size <<< "$entry"
  download_model "$rel_path" "$sha" "$size" || FAILED=1
done
if [[ "$INSTALL_TURBO" == "1" ]]; then
  log "Turbo checkpoint requested: downloading the optional Turbo diffusion model."
  for entry in "${TURBO_MODEL_FILES[@]}"; do
    IFS='|' read -r rel_path sha size <<< "$entry"
    download_model "$rel_path" "$sha" "$size" || FAILED=1
  done
fi
if (( FAILED )); then
  die "Some model downloads did not finish. Re-run ./install.sh (finished files are skipped, partial files resume)."
fi

# ComfyUI creates these on first start; pre-create so permissions are obvious.
mkdir -p "$BASE_DIR/input" "$BASE_DIR/output" "$BASE_DIR/temp" "$BASE_DIR/user" "$BASE_DIR/custom_nodes"

log "Installation complete."
log "Start the server with:  ./start.sh"
log "Then test it with:      python3 scripts/test_generate.py --url http://127.0.0.1:8188"
if [[ "$INSTALL_TURBO" != "1" ]]; then
  log "Optional: ./install.sh --turbo downloads the 8-step Turbo checkpoint (~7.3 GB) for ~3x faster generation."
fi
