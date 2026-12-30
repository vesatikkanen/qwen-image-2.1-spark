# Qwen-Image-2.1 on a DGX Spark (int8 + w4a8)

Self-hosted photorealistic image generation and instruction-based image editing with
[Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) running in ComfyUI on a single
NVIDIA DGX Spark (GB10, 128 GB unified memory), plus a **remote Streamable-HTTP MCP server** so
VS Code, GitHub Copilot (app / CLI / Chat) on any number of computers can generate and edit images
without installing anything locally.

```
┌──────────────────────────────┐        HTTP + Bearer token        ┌─────────────────────────────────────┐
│  VS Code / Copilot app / CLI │ ────────────────────────────────▶ │  Ubuntu + Docker host (LLM gateway) │
│  (Windows, Mac, other hosts) │        http://gateway:8765/mcp    │  qwen-image-mcp container           │
└──────────────────────────────┘                                   └──────────────────┬──────────────────┘
                                                                                      │ ComfyUI HTTP API
                                                                                      ▼
                                                                   ┌─────────────────────────────────────┐
                                                                   │  qspark04 (192.168.2.104):8188      │
                                                                   │  ComfyUI + Qwen-Image-2.1           │
                                                                   │  int8 diffusion + w4a8 text encoder │
                                                                   └─────────────────────────────────────┘
```

## Why one Spark is enough

| Component | File | Size |
|---|---|---|
| Diffusion model (int8, convrot) | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` | 7.26 GB |
| Text encoder (w4a8) | `text_encoders/qwen3vl_8b_w4a8.safetensors` | 6.31 GB |
| VAE (bf16) | `vae/qwen_image_2.1_vae_bf16.safetensors` | 0.68 GB |
| **Total weights** | | **~14.25 GB** |

- ComfyUI does **not** split one model across machines; multi-GPU is only for the same host. So the
  model runs on **one** Spark — `qspark04` (192.168.2.104), which has ~23 GB free.
- 14.25 GB of weights + activations/KV cache for the 8B text encoder + VAE decode fits in the 23 GB
  budget. ComfyUI's DynamicVRAM (comfy-aimdo) streams weights on demand and evicts what is not
  needed, so the text encoder and diffusion model do not have to be resident at the same time.
- The DGX Spark GB10 is an integrated GPU with unified memory, so ComfyUI automatically disables
  pinned memory there and uses the same pool for "VRAM" and RAM.
- If you later want more headroom or faster 2K generation, run a second ComfyUI on another Spark
  and add a second MCP server entry — but start with one.

## Repository layout

```
install.sh                 one-shot installer for the Spark (ComfyUI + venv + PyTorch cu130 + models)
start.sh                   starts ComfyUI with the right flags
scripts/lib.sh             shared paths, pinned ComfyUI commit, model list with SHA-256
scripts/test_generate.py   stdlib-only smoke test (text-to-image and edit) against ComfyUI
mcp/workflows.py           ComfyUI API-format graphs (txt2img + edit), mirrors the official templates
mcp/comfy_client.py        async ComfyUI HTTP client
mcp/server.py              Streamable-HTTP MCP server (bearer auth, /health, 4 tools)
mcp/requirements.txt       mcp==2.4.1
Dockerfile                 image for the Ubuntu Docker host
docker-compose.yml         runs the MCP server next to your LLM gateway
.env.example               copy to .env and set COMFYUI_URL + MCP_AUTH_TOKEN
examples/copilot.mcp.json  native Copilot MCP config (VS Code Copilot, Copilot app, Copilot CLI)
examples/vscode.mcp.json   editor-managed .vscode/mcp.json variant with a prompted token
deploy/install-service.sh  installs/starts/removes the systemd service on the Spark
deploy/qwen-image-comfyui.service.example   reference systemd unit (what install-service.sh writes)
```

## 1. Install on qspark04

Requirements: DGX Spark (aarch64 Linux, NVIDIA GB10, CUDA 13 capable driver), Python 3.12 with
`venv` and development headers (`python3.12-dev`), a C compiler (`gcc` / `build-essential`, needed
by Triton at runtime), `git`, `curl`, ~30 GB free disk (models ~14.3 GB + venv with PyTorch ~8–10 GB).
On a fresh Ubuntu: `sudo apt-get update && sudo apt-get install -y git curl build-essential python3.12 python3.12-venv python3.12-dev`.

```bash
ssh <you>@qspark04
git clone https://github.com/vesatikkanen/qwen-image-2.1-spark.git
cd qwen-image-2.1-spark
./install.sh
```

`install.sh` is idempotent and resumable:

1. Checks OS/arch, Python 3.12, `nvidia-smi`, free disk.
2. Clones ComfyUI at the pinned commit `cf82f2ac` (v0.50.0-18, first version with the
   `TextEncodeQwenImage21` / `QwenImage21Cache` nodes) into `./ComfyUI`.
3. Creates `./.venv`, installs `torch==2.14.1+cu130` + `torchvision==0.29.1+cu130` from the PyTorch
   cu130 index (aarch64 wheels), then `ComfyUI/requirements.txt`, then verifies `torch.cuda.is_available()`.
4. Downloads the three model files into `./data/models/...` with `curl -C -` (resume) and verifies
   size + SHA-256. Re-running skips finished files and resumes partial ones.

### Optional: Turbo checkpoint (8 steps, ~3× faster)

The Turbo variant is a drop-in replacement for the diffusion model file only — the text encoder
and VAE stay the same. It is distilled for a fixed 8-step sigma schedule, so it is roughly 3×
faster than the base model at slightly lower fidelity (good for drafts and multi-reference edits).

```bash
./install.sh --turbo        # or: QWEN_INSTALL_TURBO=1 ./install.sh
```

This downloads `diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` (~7.26 GB, SHA-256
verified) next to the base model. Both models can stay installed; the base model remains the
default and Turbo is selected per request (`turbo=true` on the MCP tools, `--turbo` on
`test_generate.py`). `get_status` reports `models_ready.turbo_unet` and `turbo.enabled`.

Everything lives inside the repo checkout. To put the big directories elsewhere, set
`QWEN_VENV_DIR`, `QWEN_COMFY_DIR`, `QWEN_BASE_DIR` before running `./install.sh` and `./start.sh`.

## 2. Run ComfyUI on qspark04 as a service

Install it as a systemd service so it runs in the background, survives logout and reboot, and
restarts on failure. Run this as your normal user (not root); the script calls `sudo` itself:

```bash
cd ~/qwen-image-2.1-spark
./deploy/install-service.sh
```

The script writes `/etc/systemd/system/qwen-image-comfyui.service` (running as you, from this
checkout, via `./start.sh`), enables it at boot, starts it, and waits until
`http://127.0.0.1:8188/api/system_stats` answers. If a manual `./start.sh` is still holding port
8188, stop it with Ctrl+C first. Re-running the script is safe (it rewrites the unit and restarts).

Day-to-day commands:

```bash
systemctl status qwen-image-comfyui          # state + last log lines
journalctl -u qwen-image-comfyui -f          # follow logs
sudo systemctl restart qwen-image-comfyui    # restart (e.g. after changing flags)
sudo systemctl stop qwen-image-comfyui       # stop
sudo systemctl disable --now qwen-image-comfyui   # stop and do not start at boot
./deploy/install-service.sh --uninstall      # remove the unit
```

To change flags, edit the unit (`sudo systemctl edit --full qwen-image-comfyui`), uncomment or add
`Environment=QWEN_EXTRA_ARGS=...`, then `sudo systemctl daemon-reload && sudo systemctl restart qwen-image-comfyui`.

### Running in the foreground instead (for debugging)

```bash
./start.sh
```

Both `start.sh` and the service run `ComfyUI/main.py` with:

```
--base-directory ./data --listen 0.0.0.0 --port 8188
--disable-auto-launch --disable-all-custom-nodes --disable-partner-nodes
```

- Models, input, output and temp live under `./data` (`data/models`, `data/input`, `data/output`).
- Only built-in nodes are loaded; no custom nodes and no paid cloud API nodes.
- `QWEN_LISTEN=127.0.0.1 ./start.sh` restricts to localhost, `QWEN_PORT=...` changes the port,
  `QWEN_EXTRA_ARGS="--cache-ram 6 12 --vram-headroom 1"` passes extra ComfyUI flags.
- ComfyUI has **no authentication**. Keep port 8188 on the trusted LAN or firewall it so only the
  Ubuntu Docker host can reach it.
- `deploy/qwen-image-comfyui.service.example` is the reference unit if you prefer to install it by hand.

Web UI (optional, for browsing outputs and experimenting with workflows):
`http://192.168.2.104:8188`.

## 3. Test it

From the Spark itself (or any machine that can reach it):

```bash
python3 scripts/test_generate.py --status
python3 scripts/test_generate.py
python3 scripts/test_generate.py --url http://192.168.2.104:8188 \
    --prompt "a red fox in fresh snow, photorealistic, golden hour" \
    --width 1344 --height 768 --steps 40 --seed 42
python3 scripts/test_generate.py --edit photo.png --prompt "Make <image1> look like a watercolor painting"
python3 scripts/test_generate.py --edit room.png --edit sofa.png \
    --prompt "Place the sofa from <image2> into the room in <image1>, photorealistic"
python3 scripts/test_generate.py --turbo                       # 8-step Turbo checkpoint
python3 scripts/test_generate.py --turbo --edit photo.png --prompt "Make <image1> a watercolor painting"
```

The script uses only the Python standard library and the graph builders in `mcp/workflows.py`.
It prints queue state, timing and the seed, and saves the PNG to `./qwen-test-output/`.

Notes on the model (from the official ComfyUI templates):

- Defaults: 1024×1024, 25 steps, cfg 1.0, sampler `euler`, scheduler `simple`. The official
  pipeline uses 40–50 steps with `euler`; 2048×2048 is native 2K but much slower.
- Width/height should be multiples of 32.
- `negative_prompt` only has an effect when `cfg > 1.0`.
- Transparent PNG: wrap the prompt as
  `This is an RGBA format image with transparency. <description>. The image has an alpha channel and a transparent background.`
- Edit mode: up to 16 reference images (official template exposes 10), refer to them as `<image1>`,
  `<image2>`, …; image 1 is the edit target and defines the output canvas. `resolution` is a total
  pixel budget (1024 default, 0 keeps original sizes).
- Measured on qspark04 (DGX Spark GB10, int8 + w4a8): about 20–26 s per 1024×1024 image at
  25 steps, including the first run after start. Larger sizes (2048×2048) and more steps take
  proportionally longer.
- Turbo (`--turbo` / `turbo=true`): 8 steps with the fixed sigma schedule
  `1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0` (euler, cfg 1.0).
  `--steps` and `--scheduler` are ignored in Turbo mode. The official Turbo templates use the
  `qwen3vl_8b_int8_convrot` text encoder; the w4a8 encoder used here is compatible (same model,
  different quantization) and is what the base setup already has installed.
- Edit jobs are much heavier than text-to-image: measured on qspark04, 1 reference at resolution
  1024 took 112–306 s, 2 references 263 s, and 5 references at resolution 1536 took 937 s
  (~15.6 min). Prefer resolution 1024 and 1–3 references, or Turbo for drafts.

## 4. Remote MCP server on the Ubuntu Docker host

The MCP server is a plain HTTP service (Streamable HTTP transport, stateless). It runs next to your
LLM gateway and talks to ComfyUI on qspark04. Clients only need a URL and a bearer token — no local
process, no Node/Python on the client machines.

```bash
# on the Ubuntu Docker host
git clone https://github.com/vesatikkanen/qwen-image-2.1-spark.git
cd qwen-image-2.1-spark
cp .env.example .env
# edit .env: COMFYUI_URL=http://192.168.2.104:8188 and MCP_AUTH_TOKEN=$(openssl rand -hex 32)
docker compose up -d --build
docker compose logs -f
curl http://127.0.0.1:8765/health
```

- Published port: `MCP_PUBLISH_PORT` (default 8765) → container 8765. Endpoint: `http://<host>:8765/mcp`.
- Generated images are saved to `./data/images` on the host (mounted as `/data/images` in the
  container) together with a `.json` sidecar containing prompt, seed, sampler and timing.
- Reference images for `edit_image` can be passed as base64 / `data:image/...;base64,...` (works
  from any client) or as absolute paths inside `/data/images` (i.e. `./data/images` on the host).
- `MCP_ALLOWED_HOSTS=gateway.lan:8765,192.168.2.50:8765` optionally enables DNS-rebinding
  protection for the Host header.
- Put the endpoint behind HTTPS (reverse proxy) if it ever leaves the LAN; the bearer token is sent
  in clear text over plain HTTP.

### MCP tools

| Tool | Purpose |
|---|---|
| `generate_image` | Text-to-image. Returns the PNG inline plus JSON (seed, prompt_id, saved path, timing). `turbo=true` uses the 8-step Turbo checkpoint. |
| `edit_image` | Instruction-based edit / multi-reference composition from 1–16 images. `turbo=true` uses the 8-step Turbo checkpoint. |
| `get_status` | ComfyUI reachability, versions, RAM/VRAM, queue length, installed models, Turbo availability. |
| `cancel_job` | Interrupt the running job (or a specific `prompt_id`). |

Turbo is selected per call with `turbo=true`; it requires the Turbo checkpoint on the Spark
(`./install.sh --turbo`). `QWEN_TURBO_UNET_NAME` on the MCP container overrides the file name;
set it to an empty string to disable the option.

If the client disconnects or cancels the request (e.g. Stop in Copilot), the server interrupts the
ComfyUI job so the GPU is not left busy.

## 5. Connect VS Code and GitHub Copilot

The same HTTP entry works in VS Code (Copilot Chat agent mode), the GitHub Copilot app and the
Copilot CLI. Pick one of the two formats below.

### A. Native Copilot config (recommended, portable across hosts)

Workspace file `.mcp.json` in the project root, or user-level `~/.copilot/mcp-config.json`
(`$COPILOT_HOME/mcp-config.json`). See `examples/copilot.mcp.json`:

```json
{
  "mcpServers": {
    "qwen-image": {
      "type": "http",
      "url": "http://gateway.lan:8765/mcp",
      "headers": {
        "Authorization": "Bearer ${QWEN_IMAGE_MCP_TOKEN}"
      },
      "tools": ["*"]
    }
  }
}
```

Set the environment variable `QWEN_IMAGE_MCP_TOKEN` to the `MCP_AUTH_TOKEN` value on each computer
(user environment variable on Windows, `export` in your shell profile on macOS/Linux). The token is
never written into the config file. Replace `gateway.lan:8765` with the real host/IP of the Ubuntu
Docker host.

### B. Editor-managed `.vscode/mcp.json` (token prompt, no env var)

See `examples/vscode.mcp.json`:

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "qwen-image-token",
      "description": "Bearer token for the Qwen-Image MCP server",
      "password": true
    }
  ],
  "servers": {
    "qwen-image": {
      "type": "http",
      "url": "http://gateway.lan:8765/mcp",
      "headers": {
        "Authorization": "Bearer ${input:qwen-image-token}"
      }
    }
  }
}
```

VS Code asks for the token once and stores it in its secret storage. Note that this format uses
`servers` (not `mcpServers`) and is specific to the VS Code editor; the native format in A is what
the Copilot app/CLI read.

### Verify

1. Reload VS Code (or restart the Copilot app).
2. Open Chat → Agent mode → tools icon: `qwen-image` should list `generate_image`, `edit_image`,
   `get_status`, `cancel_job`.
3. Ask: *"Use qwen-image get_status"* → should report `reachable: true` and `models_ready` all true.
4. Ask: *"Generate a photorealistic image of a red fox in snow with qwen-image and save it"* → the
   PNG is returned inline to the model and saved on the Docker host under `data/images/`.

## Tuning and troubleshooting

- **`Execution failed in TextEncodeQwenImage21: subprocess.CalledProcessError: Command '['/usr/bin/gcc', .../triton/backends/nvidia/driver.c' ...]`**:
  Triton (a PyTorch dependency) compiles a small CUDA helper with the system C compiler on first
  use. Install the toolchain and Python headers, then restart ComfyUI:
  `sudo apt-get update && sudo apt-get install -y build-essential python3.12-dev`.
  Check with `.venv/bin/python -c "from triton.backends.nvidia.driver import CudaUtils; CudaUtils()"`.
- **Out of memory / very slow**: pass `QWEN_EXTRA_ARGS="--cache-ram 4 8 --vram-headroom 1"` to
  `start.sh` (lower RAM cache thresholds, keep 1 GB extra free). `--cache-none` reduces memory
  further at the cost of re-running nodes.
- **`models_ready` false in `get_status`**: a model file is missing or has a different name; check
  `data/models/{diffusion_models,text_encoders,vae}` or set `QWEN_UNET_NAME` / `QWEN_CLIP_NAME` /
  `QWEN_VAE_NAME` on the MCP container.
- **`ComfyUI at ... is not reachable`**: ComfyUI is not running on qspark04, is bound to
  127.0.0.1, or port 8188 is blocked between the Docker host and the Spark.
- **401 from the MCP server**: the `Authorization: Bearer` header does not match `MCP_AUTH_TOKEN`.
- **ComfyUI logs**: `journalctl -u qwen-image-comfyui -f` (service) or run `./start.sh` in the foreground.
- **ComfyUI API paths**: the client uses the `/api/...` prefixed routes (the unprefixed ones are
  deprecated upstream).

## What was verified and what was not

Verified while building this repo (on a Windows dev machine, without a GPU):

- The API-format graphs from `mcp/workflows.py` pass `execution.validate_prompt` of ComfyUI at the
  pinned commit (txt2img, txt2img with negative prompt/cfg, edit with 1 and 2 references, and the
  expected validation error for a missing reference image).
- The MCP server was exercised end-to-end over Streamable HTTP against a fake ComfyUI: bearer auth
  (401 without/with wrong token), `/health`, `get_status`, `generate_image`, `edit_image` (data URI
  and file path), validation errors, ComfyUI execution errors, timeouts, `cancel_job` and
  client-side cancellation.
- `scripts/test_generate.py` was run against the same fake ComfyUI (status, txt2img, edit, error,
  timeout, unreachable, argument validation).
- `install.sh` / `start.sh` pass `bash -n`; `start.sh` argument construction was dry-run with a fake
  venv. The Docker image was not built here (no Docker on the dev machine).

Not verified on real hardware: actual generation speed and memory behaviour on the DGX Spark, the
PyTorch cu130 aarch64 install on the Spark, and the Docker build. The wheel names, model file sizes
and SHA-256 hashes were checked against the PyTorch index and Hugging Face API.
