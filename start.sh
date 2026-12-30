#!/usr/bin/env bash
# Start ComfyUI with Qwen-Image-2.1 on the DGX Spark.
#
#   ./start.sh                 # listen on 0.0.0.0:8188 (reachable from the LAN / MCP server)
#   QWEN_LISTEN=127.0.0.1 ./start.sh   # localhost only
#   QWEN_PORT=8188 ./start.sh
#   QWEN_EXTRA_ARGS="--cache-ram 6 12" ./start.sh
#
# Runs in the foreground (Ctrl+C stops it). For a background service see the systemd
# example in README.md.
set -euo pipefail

# shellcheck source=scripts/lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/lib.sh"

log()  { printf '\033[1;34m[start]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[start] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[start] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

VENV_PY="$VENV_DIR/bin/python"
[[ -x "$VENV_PY" ]] || die "Virtual environment not found at $VENV_DIR. Run ./install.sh first."
[[ -f "$COMFY_DIR/main.py" ]] || die "ComfyUI not found at $COMFY_DIR. Run ./install.sh first."

# Warn (do not fail) when a model file is missing: ComfyUI would start but every job would fail.
for entry in "${MODEL_FILES[@]}"; do
  IFS='|' read -r rel_path _sha _size <<< "$entry"
  [[ -f "$BASE_DIR/models/$rel_path" ]] || warn "Missing model file: $BASE_DIR/models/$rel_path (run ./install.sh)."
done
# The Turbo checkpoint is optional; mention it only when present.
for entry in "${TURBO_MODEL_FILES[@]}"; do
  IFS='|' read -r rel_path _sha _size <<< "$entry"
  if [[ -f "$BASE_DIR/models/$rel_path" ]]; then
    log "Turbo checkpoint found: $rel_path (turbo=true / --turbo available)."
  fi
done

LISTEN="${QWEN_LISTEN:-0.0.0.0}"
PORT="${QWEN_PORT:-8188}"

mkdir -p "$BASE_DIR/input" "$BASE_DIR/output" "$BASE_DIR/temp" "$BASE_DIR/user" "$BASE_DIR/custom_nodes"

ARGS=(
  "$COMFY_DIR/main.py"
  --base-directory "$BASE_DIR"
  --listen "$LISTEN"
  --port "$PORT"
  --disable-auto-launch
  # This deployment only needs the built-in Qwen-Image-2.1 nodes; no custom nodes or
  # paid cloud API nodes are loaded.
  --disable-all-custom-nodes
  --disable-partner-nodes
)

# Extra flags from the environment, e.g. QWEN_EXTRA_ARGS="--cache-ram 6 12 --vram-headroom 1".
if [[ -n "${QWEN_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=(${QWEN_EXTRA_ARGS})
fi

log "Starting ComfyUI (Qwen-Image-2.1 int8 + w4a8)"
log "  ComfyUI : $COMFY_DIR"
log "  Data    : $BASE_DIR  (models, input, output)"
log "  Listen  : $LISTEN:$PORT"
if [[ "$LISTEN" == "0.0.0.0" ]]; then
  for ip in $(hostname -I 2>/dev/null || true); do
    [[ "$ip" == *:* ]] && continue
    log "  URL     : http://$ip:$PORT  (API + web UI)"
  done
  log "  Note    : ComfyUI has no authentication. Keep port $PORT on a trusted LAN or firewall it."
fi
log "Press Ctrl+C to stop."

cd "$COMFY_DIR"
exec "$VENV_PY" "${ARGS[@]}"
