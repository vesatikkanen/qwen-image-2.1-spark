#!/usr/bin/env python3
"""Smoke-test Qwen-Image-2.1 on a running ComfyUI (stdlib only, no pip installs needed).

Examples (run on the Spark, or anywhere that can reach ComfyUI):

    python3 scripts/test_generate.py                          # 1024x1024 photorealistic test image
    python3 scripts/test_generate.py --url http://192.168.2.104:8188
    python3 scripts/test_generate.py --prompt "a red fox in snow" --width 1344 --height 768 --steps 40 --seed 42
    python3 scripts/test_generate.py --edit photo.png --prompt "Make <image1> look like a watercolor painting"
    python3 scripts/test_generate.py --edit base.png --edit product.png \
        --prompt "Place the product from <image2> on the table in <image1>, photorealistic"
    python3 scripts/test_generate.py --turbo                  # 8-step Turbo checkpoint (~3x faster)
    python3 scripts/test_generate.py --turbo --edit photo.png --prompt "Make <image1> a watercolor painting"
    python3 scripts/test_generate.py --status                 # only check reachability + installed models

The generated PNG is saved to ./qwen-test-output/ (override with --output-dir).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "mcp"))

from workflows import (  # noqa: E402
    DEFAULT_CLIP,
    DEFAULT_UNET,
    DEFAULT_VAE,
    SAMPLERS,
    SCHEDULERS,
    TURBO_SIGMAS,
    TURBO_STEPS,
    TURBO_UNET,
    build_edit,
    build_txt2img,
)

DEFAULT_PROMPT = (
    "A photorealistic close-up portrait of an elderly fisherman with weathered skin and a grey beard, "
    "standing on a wooden pier at golden hour, shallow depth of field, 85mm lens, natural skin texture, "
    "soft warm rim light, highly detailed"
)


class ComfyError(Exception):
    pass


def _request(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None, method: str | None = None, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise ComfyError(f"{req.get_method()} {url} -> HTTP {exc.code}: {_format_error(body)}") from exc
    except urllib.error.URLError as exc:
        raise ComfyError(f"Cannot reach {url}: {exc.reason}") from exc


def _format_error(body: str) -> str:
    try:
        payload = json.loads(body)
    except ValueError:
        return body[:800]
    parts: list[str] = []
    error = payload.get("error")
    if isinstance(error, dict):
        parts.append(f"{error.get('message') or error.get('type')}: {error.get('details')}")
    elif error:
        parts.append(str(error))
    for node_id, info in (payload.get("node_errors") or {}).items():
        for err in info.get("errors", []) or []:
            parts.append(f"node {node_id} ({info.get('class_type')}): {err.get('message')} - {err.get('details')}")
    return "; ".join(parts) or body[:800]


def _get_json(url: str) -> dict:
    return json.loads(_request(url))


def _post_json(url: str, payload: dict) -> dict:
    return json.loads(_request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}))


def upload_image(base_url: str, path: Path) -> str:
    """Upload a reference image to ComfyUI's input folder; returns the name for LoadImage."""
    boundary = f"----qwen-test-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    parts: list[bytes] = []
    for name, value in (("overwrite", "true"), ("type", "input")):
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{path.name}\"\r\n"
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        + path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    raw = _request(
        f"{base_url}/api/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    result = json.loads(raw)
    subfolder = result.get("subfolder") or ""
    return f"{subfolder}/{result['name']}" if subfolder else result["name"]


def print_status(base_url: str) -> int:
    try:
        stats = _get_json(f"{base_url}/api/system_stats")
    except ComfyError as exc:
        print(f"ComfyUI is NOT reachable at {base_url}: {exc}")
        return 1
    system = stats.get("system", {})
    print(f"ComfyUI {system.get('comfyui_version')} at {base_url}")
    print(f"  python {system.get('python_version')}, pytorch {system.get('pytorch_version')}")
    ram_total = system.get("ram_total", 0) / 1024**3
    ram_free = system.get("ram_free", 0) / 1024**3
    print(f"  RAM: {ram_free:.1f} GB free of {ram_total:.1f} GB")
    for dev in stats.get("devices", []):
        print(f"  device: {dev.get('name')} ({dev.get('type')}) VRAM {dev.get('vram_free', 0) / 1024**3:.1f} GB free of {dev.get('vram_total', 0) / 1024**3:.1f} GB")
    ok = True
    for folder, expected, required in (
        ("diffusion_models", DEFAULT_UNET, True),
        ("diffusion_models", TURBO_UNET, False),
        ("text_encoders", DEFAULT_CLIP, True),
        ("vae", DEFAULT_VAE, True),
    ):
        try:
            models = _get_json(f"{base_url}/api/models/{folder}")
        except ComfyError as exc:
            print(f"  {folder}: could not list ({exc})")
            ok = False
            continue
        present = expected in models
        ok = ok and (present or not required)
        label = "OK" if present else ("MISSING" if required else "not installed (optional, enables turbo=true)")
        print(f"  {folder}/{expected}: {label}")
        if not present and required and models:
            print(f"      found instead: {', '.join(models)}")
    try:
        queue = _get_json(f"{base_url}/api/queue")
        print(f"  queue: {len(queue.get('queue_running', []))} running, {len(queue.get('queue_pending', []))} pending")
    except ComfyError:
        pass
    return 0 if ok else 2


def wait_for_result(base_url: str, prompt_id: str, timeout: float) -> dict:
    start = time.monotonic()
    last_state = None
    missing = 0
    while True:
        history = _get_json(f"{base_url}/api/history/{prompt_id}")
        entry = history.get(prompt_id)
        if entry is not None:
            status = entry.get("status") or {}
            if status.get("status_str") == "success":
                return entry
            for event, data in status.get("messages") or []:
                if event == "execution_error" and isinstance(data, dict):
                    raise ComfyError(
                        f"Execution failed in {data.get('node_type') or data.get('node_id')}: "
                        f"{data.get('exception_type')}: {(data.get('exception_message') or '').strip()}"
                    )
                if event == "execution_interrupted":
                    raise ComfyError("Execution was interrupted")
            raise ComfyError(f"Execution ended with status {status.get('status_str')!r}")

        queue = _get_json(f"{base_url}/api/queue")
        running = any(isinstance(i, (list, tuple)) and len(i) > 1 and i[1] == prompt_id for i in queue.get("queue_running", []) or [])
        pending = [i for i in queue.get("queue_pending", []) or [] if isinstance(i, (list, tuple)) and len(i) > 1 and i[1] == prompt_id]
        if running:
            state = "running"
            missing = 0
        elif pending:
            state = f"pending (position {queue['queue_pending'].index(pending[0]) + 1})"
            missing = 0
        else:
            state = "unknown"
            missing += 1
            if missing >= 3:
                raise ComfyError(f"Prompt {prompt_id} disappeared from the queue (did ComfyUI restart?)")
        if state != last_state:
            print(f"  [{time.monotonic() - start:6.1f}s] {state}", flush=True)
            last_state = state
        if time.monotonic() - start > timeout:
            raise ComfyError(f"Timed out after {timeout:.0f}s; prompt {prompt_id} is still {state}. It keeps running in ComfyUI.")
        time.sleep(1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or edit an image with Qwen-Image-2.1 on ComfyUI.")
    parser.add_argument("--url", default=os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188"), help="ComfyUI base URL (default: env COMFYUI_URL or http://127.0.0.1:8188)")
    parser.add_argument("--status", action="store_true", help="Only print ComfyUI status and installed models, then exit")
    parser.add_argument("--prompt", default=None, help="Prompt (text-to-image) or editing instruction (with --edit)")
    parser.add_argument("--negative-prompt", default="", help="Negative prompt (only effective when --cfg > 1)")
    parser.add_argument("--width", type=int, default=1024, help="Output width, multiple of 32 (default 1024)")
    parser.add_argument("--height", type=int, default=1024, help="Output height, multiple of 32 (default 1024)")
    parser.add_argument("--steps", type=int, default=25, help="Sampling steps (default 25; official pipeline uses 40-50)")
    parser.add_argument("--cfg", type=float, default=1.0, help="CFG (default 1.0, keep for the official path)")
    parser.add_argument("--seed", type=int, default=None, help="Seed (default: random)")
    parser.add_argument("--sampler", default="euler", choices=SAMPLERS, help="Sampler (default euler)")
    parser.add_argument("--scheduler", default="simple", choices=SCHEDULERS, help="Scheduler (default simple)")
    parser.add_argument("--turbo", action="store_true", help=f"Use the Turbo checkpoint ({TURBO_UNET}): {TURBO_STEPS} steps with a fixed sigma schedule (~3x faster). --steps/--scheduler are ignored.")
    parser.add_argument("--edit", action="append", default=[], metavar="IMAGE", help="Reference image for edit mode (repeatable, up to 16). The first is the edit target.")
    parser.add_argument("--resolution", type=int, default=1024, help="Edit mode: total pixel budget for references (default 1024; 0 keeps original sizes)")
    parser.add_argument("--timeout", type=float, default=1800.0, help="Seconds to wait for the result (default 1800)")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "qwen-test-output"), help="Where to save the PNG (default ./qwen-test-output)")
    parser.add_argument("--prefix", default=None, help="Filename prefix inside ComfyUI's output folder")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    if args.status:
        return print_status(base_url)

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(0, 2**63)
    edit_mode = bool(args.edit)
    turbo = args.turbo
    unet_name = TURBO_UNET if turbo else DEFAULT_UNET
    steps = TURBO_STEPS if turbo else args.steps
    scheduler = "manual sigmas" if turbo else args.scheduler
    model_label = "Turbo" if turbo else "base"

    if edit_mode:
        prompt = args.prompt or "Make <image1> look like a cinematic film still, photorealistic, natural lighting"
        if not 1 <= len(args.edit) <= 16:
            parser.error("--edit can be given 1 to 16 times")
        if not (args.resolution == 0 or (32 <= args.resolution <= 4096 and args.resolution % 32 == 0)):
            parser.error("--resolution must be 0 or a multiple of 32 between 32 and 4096")
        names = []
        for item in args.edit:
            path = Path(item).expanduser().resolve()
            if not path.is_file():
                parser.error(f"Reference image not found: {item}")
            names.append(upload_image(base_url, path))
        graph = build_edit(
            prompt=prompt, image_names=names, negative_prompt=args.negative_prompt, resolution=args.resolution,
            steps=steps, cfg=args.cfg, seed=seed, sampler=args.sampler, scheduler=scheduler,
            filename_prefix=args.prefix or ("qwen_test_turbo_edit" if turbo else "qwen_test_edit"),
            unet_name=unet_name, turbo=turbo, sigmas=TURBO_SIGMAS,
        )
        print(f"Edit mode ({model_label}): {len(names)} reference image(s), resolution budget {args.resolution}, seed {seed}")
    else:
        prompt = args.prompt or DEFAULT_PROMPT
        if not (256 <= args.width <= 2048 and args.width % 32 == 0 and 256 <= args.height <= 2048 and args.height % 32 == 0):
            parser.error("--width/--height must be multiples of 32 between 256 and 2048")
        graph = build_txt2img(
            prompt=prompt, negative_prompt=args.negative_prompt, width=args.width, height=args.height,
            steps=steps, cfg=args.cfg, seed=seed, sampler=args.sampler, scheduler=scheduler,
            filename_prefix=args.prefix or ("qwen_test_turbo" if turbo else "qwen_test"),
            unet_name=unet_name, turbo=turbo, sigmas=TURBO_SIGMAS,
        )
        print(f"Text-to-image ({model_label}): {args.width}x{args.height}, {steps} steps, cfg {args.cfg}, {args.sampler}/{scheduler}, seed {seed}")

    print(f"Prompt: {prompt[:160]}{'...' if len(prompt) > 160 else ''}")
    print(f"Submitting to {base_url} ...")
    started = time.monotonic()
    try:
        queued = _post_json(f"{base_url}/api/prompt", {"prompt": graph, "client_id": f"qwen-test-{uuid.uuid4().hex[:8]}"})
        prompt_id = queued["prompt_id"]
        print(f"  queued as {prompt_id}")
        entry = wait_for_result(base_url, prompt_id, args.timeout)
        images = ((entry.get("outputs") or {}).get("9") or {}).get("images") or []
        if not images:
            raise ComfyError("ComfyUI finished but produced no images")
        image = images[0]
        query = urllib.parse.urlencode({"filename": image["filename"], "subfolder": image.get("subfolder", ""), "type": image.get("type", "output")})
        png = _request(f"{base_url}/api/view?{query}")
    except ComfyError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    elapsed = time.monotonic() - started
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / Path(image["filename"]).name
    out_path.write_bytes(png)
    print(f"Done in {elapsed:.1f}s -> {out_path} ({len(png) / 1024:.0f} KB)")
    print(f"Seed: {seed}  (re-run with --seed {seed} to reproduce)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
