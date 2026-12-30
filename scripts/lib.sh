#!/usr/bin/env bash
# Shared settings for install.sh and start.sh. Source this file; do not execute it.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Everything lives inside the repo checkout by default. Override with env vars to move
# the (large) venv / ComfyUI / model directories to another disk.
VENV_DIR="${QWEN_VENV_DIR:-$REPO_DIR/.venv}"
COMFY_DIR="${QWEN_COMFY_DIR:-$REPO_DIR/ComfyUI}"
BASE_DIR="${QWEN_BASE_DIR:-$REPO_DIR/data}"

# Pinned ComfyUI commit (v0.50.0-18, 2026-12-28): first version with Qwen-Image-2.1 nodes.
COMFY_REPO="https://github.com/comfyanonymous/ComfyUI.git"
COMFY_COMMIT="cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733"

# PyTorch cu130 wheels (aarch64 for DGX Spark GB10). ComfyUI requires CUDA 13+ on 20-series and newer.
TORCH_VERSION="2.14.1"
TORCHVISION_VERSION="0.29.1"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"

# Model source: https://huggingface.co/Comfy-Org/Qwen-Image-2.1
HF_BASE_URL="${HF_BASE_URL:-https://huggingface.co}"
MODEL_REPO="Comfy-Org/Qwen-Image-2.1"

# "<path inside models/>|<sha256>|<size in bytes>"
MODEL_FILES=(
  "diffusion_models/qwen_image_2.1_int8_convrot.safetensors|cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d|7256783064"
  "text_encoders/qwen3vl_8b_w4a8.safetensors|7754425e55e7bea2bfde4dde59a4cc236cb44e5ee9c215ea66ef8d47012824eb|6312105364"
  "vae/qwen_image_2.1_vae_bf16.safetensors|bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9|675509688"
)

# Optional Turbo checkpoint (8-step distilled variant, same text encoder and VAE).
# Downloaded only when QWEN_INSTALL_TURBO=1 (or ./install.sh --turbo).
TURBO_MODEL_FILES=(
  "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors|8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c|7256787829"
)
