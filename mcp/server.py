"""Remote Streamable-HTTP MCP server for Qwen-Image-2.1 running in ComfyUI on a DGX Spark.

Run it on a machine that can reach ComfyUI (e.g. the Ubuntu Docker host that also runs the
LLM gateway) and point VS Code / GitHub Copilot at ``http://<host>:<port>/mcp`` with an
``Authorization: Bearer <token>`` header. No local stdio process is needed on the clients.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hashlib
import hmac
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, AsyncIterator

import uvicorn
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from comfy_client import (
    ComfyClient,
    ComfyError,
    ComfyJobError,
    ComfyTimeout,
    ComfyUnavailable,
    OutputImage,
)
from workflows import (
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

log = logging.getLogger("qwen-image-mcp")

MAX_SEED = 0xFFFFFFFFFFFFFFFF
DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(?P<data>.+)$", re.DOTALL)
BASE64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    comfyui_url: str
    unet_name: str
    clip_name: str
    vae_name: str
    default_width: int
    default_height: int
    default_steps: int
    default_cfg: float
    default_sampler: str
    default_scheduler: str
    max_wait_seconds: float
    save_dir: Path | None
    image_roots: tuple[Path, ...]
    max_upload_mb: float
    turbo_unet_name: str
    turbo_sigmas: str

    @property
    def turbo_enabled(self) -> bool:
        return bool(self.turbo_unet_name)

    @classmethod
    def from_env(cls) -> "Settings":
        save_dir = os.environ.get("QWEN_SAVE_DIR", "").strip()
        roots = [Path(p).expanduser() for p in os.environ.get("QWEN_IMAGE_ROOTS", "").split(os.pathsep) if p.strip()]
        if save_dir and Path(save_dir).expanduser() not in roots:
            roots.append(Path(save_dir).expanduser())
        # QWEN_TURBO_UNET_NAME: Turbo checkpoint file. Defaults to the official Turbo int8 file;
        # set it to an empty string to disable the turbo option entirely.
        turbo_unet = os.environ.get("QWEN_TURBO_UNET_NAME", TURBO_UNET).strip()
        return cls(
            comfyui_url=os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").strip(),
            unet_name=os.environ.get("QWEN_UNET_NAME", DEFAULT_UNET).strip(),
            clip_name=os.environ.get("QWEN_CLIP_NAME", DEFAULT_CLIP).strip(),
            vae_name=os.environ.get("QWEN_VAE_NAME", DEFAULT_VAE).strip(),
            default_width=_env_int("QWEN_DEFAULT_WIDTH", 1024),
            default_height=_env_int("QWEN_DEFAULT_HEIGHT", 1024),
            default_steps=_env_int("QWEN_DEFAULT_STEPS", 25),
            default_cfg=_env_float("QWEN_DEFAULT_CFG", 1.0),
            default_sampler=os.environ.get("QWEN_DEFAULT_SAMPLER", "euler").strip(),
            default_scheduler=os.environ.get("QWEN_DEFAULT_SCHEDULER", "simple").strip(),
            max_wait_seconds=_env_float("QWEN_MAX_WAIT_SECONDS", 1800.0),
            save_dir=Path(save_dir).expanduser() if save_dir else None,
            image_roots=tuple(roots),
            max_upload_mb=_env_float("QWEN_MAX_UPLOAD_MB", 25.0),
            turbo_unet_name=turbo_unet,
            turbo_sigmas=os.environ.get("QWEN_TURBO_SIGMAS", TURBO_SIGMAS).strip() or TURBO_SIGMAS,
        )


@dataclass
class AppState:
    settings: Settings
    client: ComfyClient


@contextlib.asynccontextmanager
async def lifespan(_server: MCPServer) -> AsyncIterator[AppState]:
    settings = Settings.from_env()
    client = ComfyClient(settings.comfyui_url)
    log.info("Qwen-Image MCP server ready; ComfyUI at %s", settings.comfyui_url)
    try:
        yield AppState(settings=settings, client=client)
    finally:
        await client.aclose()


INSTRUCTIONS = """\
Image generation and editing with Qwen-Image-2.1 (int8 diffusion model + w4a8 text encoder) running in ComfyUI on a DGX Spark.

Tools:
- generate_image: text-to-image. Returns the PNG inline (and saves it on the server when QWEN_SAVE_DIR is configured). Pass turbo=true for the faster 8-step Turbo checkpoint.
- edit_image: instruction-based editing / multi-reference composition from 1-16 reference images. Mention them in the prompt as <image1>, <image2>, ...; image 1 is the edit target and defines the output canvas. Pass turbo=true for the faster 8-step Turbo checkpoint.
- get_status: checks that ComfyUI is reachable, lists loaded models and queue length.
- cancel_job: interrupts the running job (or a specific prompt_id).

Notes:
- A 1024x1024 image at 25 steps takes roughly 20-30 seconds on one DGX Spark (measured on qspark04); larger sizes and more steps take proportionally longer. Calls block until the image is ready, so use a generous timeout and do not start parallel generations (ComfyUI runs one prompt at a time).
- Defaults follow the official ComfyUI template: 1024x1024, 25 steps, cfg 1.0, sampler euler, scheduler simple. Keep cfg at 1.0 unless you also use a negative prompt. Use multiples of 32 for width/height; 2048x2048 is supported natively but much slower.
- turbo=true switches to the Qwen-Image-2.1 Turbo checkpoint: 8 steps with a fixed sigma schedule (euler), roughly 3x faster, slightly lower fidelity. It is available only when get_status reports models_ready.turbo_unet=true. With turbo=true the steps and scheduler arguments are ignored; keep cfg 1.0 and sampler euler.
- Multi-reference edits on the base model are slow: 1 reference takes about 2-5 minutes, 5 references at resolution 1536 about 15 minutes. Prefer resolution 1024 and 1-3 references, or turbo=true for drafts.
- For a transparent PNG, wrap the prompt as: "This is an RGBA format image with transparency. <description>. The image has an alpha channel and a transparent background."
- Always report the seed and the saved file path from the tool result so the user can reproduce or find the image.
"""

server = MCPServer(
    name="qwen-image-2.1",
    instructions=INSTRUCTIONS,
    lifespan=lifespan,
    log_level="WARNING",
)

_GEN_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)


def _state(ctx: Context) -> AppState:
    return ctx.request_context.lifespan_context


def _validate_sampling(sampler: str, scheduler: str | None, steps: int, cfg: float, width: int | None = None, height: int | None = None) -> None:
    if sampler not in SAMPLERS:
        raise ToolError(f"Unknown sampler {sampler!r}. Valid values: {', '.join(SAMPLERS)}")
    if scheduler is not None and scheduler not in SCHEDULERS:
        raise ToolError(f"Unknown scheduler {scheduler!r}. Valid values: {', '.join(SCHEDULERS)}")
    if not 1 <= steps <= 200:
        raise ToolError("steps must be between 1 and 200")
    if not 0.0 <= cfg <= 30.0:
        raise ToolError("cfg must be between 0 and 30 (keep 1.0 for the official Qwen-Image 2.1 path)")
    for label, value in (("width", width), ("height", height)):
        if value is not None and not (256 <= value <= 2048 and value % 32 == 0):
            raise ToolError(f"{label} must be a multiple of 32 between 256 and 2048 (got {value})")


def _require_turbo(settings: Settings) -> None:
    if not settings.turbo_enabled:
        raise ToolError("turbo=true was requested but the Turbo model is disabled on this server (QWEN_TURBO_UNET_NAME is empty). Use turbo=false.")
    if settings.turbo_unet_name == settings.unet_name:
        raise ToolError("turbo=true was requested but QWEN_TURBO_UNET_NAME points at the base model. Set it to the Turbo checkpoint file.")


def _resolve_seed(seed: int | None) -> int:
    if seed is None:
        return random.SystemRandom().randrange(0, 2**63)
    if not 0 <= seed <= MAX_SEED:
        raise ToolError(f"seed must be between 0 and {MAX_SEED}")
    return seed


def _sniff_image_ext(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:2] == b"BM":
        return "bmp"
    return None


def _load_reference_bytes(spec: str, settings: Settings) -> bytes:
    """Resolve one reference image spec: a file path on the MCP host or base64 / data URI."""
    spec = spec.strip()
    if not spec:
        raise ToolError("Empty image reference")
    max_bytes = int(settings.max_upload_mb * 1024 * 1024)

    match = DATA_URI_RE.match(spec)
    if match or (len(spec) > 256 and BASE64_RE.match(spec)):
        encoded = match.group("data") if match else spec
        try:
            data = base64.b64decode("".join(encoded.split()), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ToolError(f"Invalid base64 image data: {exc}") from exc
    else:
        path = Path(spec).expanduser()
        if not path.is_absolute():
            raise ToolError(f"Image path must be absolute: {spec}")
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ToolError(f"Reference image not found on the MCP server: {spec}") from exc
        if settings.image_roots:
            allowed = [root.resolve() for root in settings.image_roots]
            if not any(resolved == root or root in resolved.parents for root in allowed):
                raise ToolError(
                    f"Reference image {spec} is outside the allowed directories: "
                    + ", ".join(str(root) for root in allowed)
                )
        if not resolved.is_file():
            raise ToolError(f"Reference image is not a file: {spec}")
        data = resolved.read_bytes()

    if len(data) > max_bytes:
        raise ToolError(f"Reference image is {len(data) / 1024 / 1024:.1f} MB; the limit is {settings.max_upload_mb:.0f} MB")
    if _sniff_image_ext(data) is None:
        raise ToolError("Reference image is not a PNG, JPEG, WebP, GIF or BMP file")
    return data


async def _upload_reference(client: ComfyClient, data: bytes, settings: Settings) -> str:
    ext = _sniff_image_ext(data) or "png"
    digest = hashlib.sha256(data).hexdigest()[:16]
    return await client.upload_image(data, f"mcp_ref_{digest}.{ext}", overwrite=True)


def _save_output(settings: Settings, png: bytes, meta: dict[str, Any]) -> str | None:
    if settings.save_dir is None:
        return None
    try:
        settings.save_dir.mkdir(parents=True, exist_ok=True)
        target = settings.save_dir / Path(meta["filename"]).name
        target.write_bytes(png)
        sidecar = target.with_suffix(target.suffix + ".json")
        sidecar.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(target)
    except OSError as exc:
        log.warning("Could not save image to %s: %s", settings.save_dir, exc)
        return None


async def _run_job(
    ctx: Context,
    graph: dict[str, Any],
    *,
    meta: dict[str, Any],
    timeout_seconds: float | None,
) -> list[Any]:
    state = _state(ctx)
    settings, client = state.settings, state.client
    timeout = settings.max_wait_seconds if timeout_seconds is None else float(timeout_seconds)
    if not 1.0 <= timeout <= 7200.0:
        raise ToolError("timeout_seconds must be between 1 and 7200")

    started = time.monotonic()
    try:
        prompt_id = await client.queue_prompt(graph)
    except ComfyUnavailable as exc:
        raise ToolError(f"{exc}. Is ComfyUI running on the Spark and reachable from this server?") from exc
    except ComfyError as exc:
        raise ToolError(str(exc)) from exc

    await ctx.report_progress(0, 100, "queued in ComfyUI")

    async def on_progress(stage: str, message: str) -> None:
        if stage == "running":
            await ctx.report_progress(50, 100, "sampling")
        elif stage.startswith("pending"):
            await ctx.report_progress(5, 100, message)
        elif stage == "done":
            await ctx.report_progress(100, 100, "finished")

    try:
        entry = await client.wait_for_prompt(
            prompt_id,
            timeout=timeout,
            on_progress=on_progress,
        )
    except asyncio.CancelledError:
        # The MCP client disconnected or sent notifications/cancelled (e.g. the user pressed
        # Stop in Copilot). Do not leave the GPU busy: interrupt the ComfyUI job in the
        # background. The task is shielded because this scope is already cancelled.
        interrupt_task = asyncio.ensure_future(client.interrupt(prompt_id))
        with contextlib.suppress(BaseException):
            await asyncio.shield(interrupt_task)
        raise
    except ComfyTimeout as exc:
        raise ToolError(
            f"Timed out after {timeout:.0f}s: prompt {prompt_id} is still {exc.state} in ComfyUI. "
            "It keeps running on the Spark; check get_status or the ComfyUI output folder later."
        ) from exc
    except ComfyJobError as exc:
        raise ToolError(f"{exc} (prompt_id {prompt_id})") from exc
    except ComfyUnavailable as exc:
        raise ToolError(f"Lost connection to ComfyUI while waiting for prompt {prompt_id}: {exc}") from exc

    images = client.output_images(entry)
    if not images:
        raise ToolError(f"ComfyUI finished prompt {prompt_id} but produced no images")

    first: OutputImage = images[0]
    try:
        png = await client.view_image(first)
    except ComfyError as exc:
        raise ToolError(f"Image {first.filename} was generated but could not be downloaded: {exc}") from exc

    elapsed = round(time.monotonic() - started, 1)
    result_meta = {
        **meta,
        "prompt_id": prompt_id,
        "filename": first.filename,
        "subfolder": first.subfolder,
        "elapsed_seconds": elapsed,
    }
    saved_path = _save_output(settings, png, result_meta)
    if saved_path:
        result_meta["saved_path"] = saved_path
    result_meta["size_bytes"] = len(png)

    summary = json.dumps(result_meta, ensure_ascii=False)
    return [Image(data=png, format="png"), f"Image generated in {elapsed}s. {summary}"]


@server.tool(
    title="Generate image (Qwen-Image 2.1)",
    description=(
        "Generate a photorealistic or illustrative image from a text prompt with Qwen-Image-2.1. "
        "Returns the PNG inline plus a JSON summary (seed, prompt_id, saved path). "
        "Blocks until the image is ready (typically 20-30 s for 1024x1024 at 25 steps on a DGX Spark). "
        "Set turbo=true to use the Turbo checkpoint instead: 8 steps with a fixed sigma schedule, roughly 3x faster, slightly lower fidelity. "
        "Turbo is only available when the Turbo model file is installed on the server (see get_status)."
    ),
    annotations=_GEN_ANNOTATIONS,
    structured_output=False,
)
async def generate_image(
    ctx: Context,
    prompt: Annotated[str, Field(description="Detailed description of the image to generate. English works best.")],
    negative_prompt: Annotated[str, Field(description="What to avoid. Only has an effect when cfg > 1.0.")] = "",
    width: Annotated[int | None, Field(description="Output width in pixels, multiple of 32 (256-2048). Defaults to the server's QWEN_DEFAULT_WIDTH (1024, the 1 MP size); 2048 is native 2K.")] = None,
    height: Annotated[int | None, Field(description="Output height in pixels, multiple of 32 (256-2048). Defaults to the server's QWEN_DEFAULT_HEIGHT (1024).")] = None,
    steps: Annotated[int | None, Field(description="Sampling steps. Defaults to QWEN_DEFAULT_STEPS (25, the template default); the official pipeline uses 40-50 with euler. Ignored when turbo=true (Turbo uses a fixed 8-step schedule).")] = None,
    cfg: Annotated[float | None, Field(description="Classifier-free guidance. Defaults to QWEN_DEFAULT_CFG (1.0). Keep 1.0 for the official Qwen-Image 2.1 path; raise only when using a negative prompt.")] = None,
    seed: Annotated[int | None, Field(description="Random seed for reproducibility. Omit for a random seed (the used seed is returned).")] = None,
    sampler: Annotated[str | None, Field(description="Sampler name, e.g. euler (default), dpmpp_2m, res_multistep. With turbo=true keep euler (the official Turbo sampler).")] = None,
    scheduler: Annotated[str | None, Field(description="KSampler scheduler name: simple (default), karras, beta, sgm_uniform, ... Ignored when turbo=true (Turbo uses a fixed sigma schedule).")] = None,
    turbo: Annotated[bool, Field(description="Use the Qwen-Image-2.1 Turbo checkpoint (8 steps, fixed sigma schedule, ~3x faster, slightly lower fidelity). Requires the Turbo model file on the server.")] = False,
    filename_prefix: Annotated[str, Field(description="Prefix for the file saved in ComfyUI's output folder. May contain a subfolder like 'copilot/portrait'.")] = "qwen_image_2_1",
    timeout_seconds: Annotated[float | None, Field(description="How long to wait for the result. Defaults to the server's QWEN_MAX_WAIT_SECONDS (1800).")] = None,
) -> list:
    """Generate an image from a text prompt with Qwen-Image-2.1 (text-to-image)."""
    settings = _state(ctx).settings
    width = settings.default_width if width is None else width
    height = settings.default_height if height is None else height
    steps = settings.default_steps if steps is None else steps
    cfg = settings.default_cfg if cfg is None else cfg
    sampler = settings.default_sampler if sampler is None else sampler
    scheduler = settings.default_scheduler if scheduler is None else scheduler
    if turbo:
        _require_turbo(settings)
        steps = TURBO_STEPS
        scheduler = "manual sigmas"
    # Turbo ignores the scheduler (fixed sigma schedule), so only validate it for the base model.
    _validate_sampling(sampler, None if turbo else scheduler, steps, cfg, width, height)
    if not prompt.strip():
        raise ToolError("prompt must not be empty")
    used_seed = _resolve_seed(seed)
    unet_name = settings.turbo_unet_name if turbo else settings.unet_name
    graph = build_txt2img(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=used_seed,
        sampler=sampler,
        scheduler=scheduler,
        filename_prefix=filename_prefix,
        unet_name=unet_name,
        clip_name=settings.clip_name,
        vae_name=settings.vae_name,
        turbo=turbo,
        sigmas=settings.turbo_sigmas,
    )
    meta = {
        "mode": "txt2img",
        "model": "turbo" if turbo else "base",
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": used_seed,
        "sampler": sampler,
        "scheduler": scheduler,
        "models": {"unet": unet_name, "clip": settings.clip_name, "vae": settings.vae_name},
    }
    if turbo:
        meta["sigmas"] = settings.turbo_sigmas
    return await _run_job(ctx, graph, meta=meta, timeout_seconds=timeout_seconds)


@server.tool(
    title="Edit image (Qwen-Image 2.1)",
    description=(
        "Edit or compose images with Qwen-Image-2.1 from 1-16 reference images and an instruction prompt. "
        "Refer to the images in the prompt as <image1>, <image2>, ...; image 1 is the edit target and defines the output canvas. "
        "Each entry of 'images' is either an absolute file path on the MCP server (inside QWEN_IMAGE_ROOTS) or a base64 / data:image/...;base64 URI. "
        "Returns the PNG inline plus a JSON summary. "
        "Multi-reference edits are slow on the base model (1 ref ~2-5 min, 5 refs at resolution 1536 ~15 min); keep resolution at 1024 and references to 1-3, or set turbo=true for the 8-step Turbo checkpoint (~3x faster, slightly lower fidelity)."
    ),
    annotations=_GEN_ANNOTATIONS,
    structured_output=False,
)
async def edit_image(
    ctx: Context,
    prompt: Annotated[str, Field(description="Editing instruction. Mention reference images as <image1>, <image2>, ... e.g. 'Replace the shirt in <image1> with the one from <image2>'.")],
    images: Annotated[list[str], Field(description="1-16 reference images: absolute paths on the MCP server or base64/data-URI strings. The first image is the edit target.")],
    negative_prompt: Annotated[str, Field(description="What to avoid. Only has an effect when cfg > 1.0.")] = "",
    resolution: Annotated[int, Field(description="Total pixel budget the reference images are resized to (multiple of 32, 0-4096). 1024 is the official default; 0 keeps each reference at its own size. Values above 1024 with several references are very slow.")] = 1024,
    steps: Annotated[int | None, Field(description="Sampling steps. Defaults to QWEN_DEFAULT_STEPS (25, the template default). Ignored when turbo=true (Turbo uses a fixed 8-step schedule).")] = None,
    cfg: Annotated[float | None, Field(description="Classifier-free guidance. Defaults to QWEN_DEFAULT_CFG (1.0). Keep 1.0 for the official path.")] = None,
    seed: Annotated[int | None, Field(description="Random seed for reproducibility. Omit for a random seed.")] = None,
    sampler: Annotated[str | None, Field(description="Sampler name, e.g. euler (default). With turbo=true keep euler (the official Turbo sampler).")] = None,
    scheduler: Annotated[str | None, Field(description="KSampler scheduler name: simple (default), karras, ... Ignored when turbo=true (Turbo uses a fixed sigma schedule).")] = None,
    turbo: Annotated[bool, Field(description="Use the Qwen-Image-2.1 Turbo checkpoint (8 steps, fixed sigma schedule, ~3x faster, slightly lower fidelity). Requires the Turbo model file on the server.")] = False,
    filename_prefix: Annotated[str, Field(description="Prefix for the file saved in ComfyUI's output folder.")] = "qwen_image_2_1_edit",
    timeout_seconds: Annotated[float | None, Field(description="How long to wait for the result. Defaults to the server's QWEN_MAX_WAIT_SECONDS (1800).")] = None,
) -> list:
    """Edit or compose images from reference images with Qwen-Image-2.1."""
    state = _state(ctx)
    settings, client = state.settings, state.client
    steps = settings.default_steps if steps is None else steps
    cfg = settings.default_cfg if cfg is None else cfg
    sampler = settings.default_sampler if sampler is None else sampler
    scheduler = settings.default_scheduler if scheduler is None else scheduler
    if turbo:
        _require_turbo(settings)
        steps = TURBO_STEPS
        scheduler = "manual sigmas"
    # Turbo ignores the scheduler (fixed sigma schedule), so only validate it for the base model.
    _validate_sampling(sampler, None if turbo else scheduler, steps, cfg)
    if not prompt.strip():
        raise ToolError("prompt must not be empty")
    if not 1 <= len(images) <= 16:
        raise ToolError("images must contain between 1 and 16 entries")
    if not (resolution == 0 or (32 <= resolution <= 4096 and resolution % 32 == 0)):
        raise ToolError("resolution must be 0 or a multiple of 32 between 32 and 4096")
    used_seed = _resolve_seed(seed)

    uploaded: list[str] = []
    for index, spec in enumerate(images, start=1):
        data = _load_reference_bytes(spec, settings)
        try:
            uploaded.append(await _upload_reference(client, data, settings))
        except ComfyUnavailable as exc:
            raise ToolError(f"{exc}. Is ComfyUI running on the Spark and reachable from this server?") from exc
        except ComfyError as exc:
            raise ToolError(f"Uploading reference image {index} failed: {exc}") from exc

    unet_name = settings.turbo_unet_name if turbo else settings.unet_name
    graph = build_edit(
        prompt=prompt,
        image_names=uploaded,
        negative_prompt=negative_prompt,
        resolution=resolution,
        steps=steps,
        cfg=cfg,
        seed=used_seed,
        sampler=sampler,
        scheduler=scheduler,
        filename_prefix=filename_prefix,
        unet_name=unet_name,
        clip_name=settings.clip_name,
        vae_name=settings.vae_name,
        turbo=turbo,
        sigmas=settings.turbo_sigmas,
    )
    meta = {
        "mode": "edit",
        "model": "turbo" if turbo else "base",
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "reference_images": uploaded,
        "resolution": resolution,
        "steps": steps,
        "cfg": cfg,
        "seed": used_seed,
        "sampler": sampler,
        "scheduler": scheduler,
        "models": {"unet": unet_name, "clip": settings.clip_name, "vae": settings.vae_name},
    }
    if turbo:
        meta["sigmas"] = settings.turbo_sigmas
    return await _run_job(ctx, graph, meta=meta, timeout_seconds=timeout_seconds)


@server.tool(
    title="Qwen-Image server status",
    description="Check whether ComfyUI is reachable, which models are installed, GPU memory and queue length.",
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
)
async def get_status(ctx: Context) -> str:
    """Report ComfyUI reachability, installed models, device memory and queue state."""
    state = _state(ctx)
    settings, client = state.settings, state.client
    status: dict[str, Any] = {
        "comfyui_url": settings.comfyui_url,
        "reachable": False,
        "expected_models": {"unet": settings.unet_name, "clip": settings.clip_name, "vae": settings.vae_name},
        "turbo": {
            "enabled": settings.turbo_enabled,
            "unet": settings.turbo_unet_name or None,
            "steps": TURBO_STEPS if settings.turbo_enabled else None,
            "sigmas": settings.turbo_sigmas if settings.turbo_enabled else None,
        },
        "defaults": {
            "width": settings.default_width,
            "height": settings.default_height,
            "steps": settings.default_steps,
            "cfg": settings.default_cfg,
            "sampler": settings.default_sampler,
            "scheduler": settings.default_scheduler,
        },
        "save_dir": str(settings.save_dir) if settings.save_dir else None,
    }
    try:
        stats = await client.system_stats()
        queue = await client.get_queue()
        models = {
            "diffusion_models": await client.list_models("diffusion_models"),
            "text_encoders": await client.list_models("text_encoders"),
            "vae": await client.list_models("vae"),
        }
    except ComfyError as exc:
        status["error"] = str(exc)
        return json.dumps(status, indent=2)

    system = stats.get("system", {})
    devices = stats.get("devices", [])
    status.update(
        {
            "reachable": True,
            "comfyui_version": system.get("comfyui_version"),
            "pytorch_version": system.get("pytorch_version"),
            "python_version": system.get("python_version"),
            "ram_total_gb": round(system.get("ram_total", 0) / 1024**3, 1),
            "ram_free_gb": round(system.get("ram_free", 0) / 1024**3, 1),
            "devices": [
                {
                    "name": d.get("name"),
                    "type": d.get("type"),
                    "vram_total_gb": round(d.get("vram_total", 0) / 1024**3, 1),
                    "vram_free_gb": round(d.get("vram_free", 0) / 1024**3, 1),
                }
                for d in devices
            ],
            "queue_running": len(queue.get("queue_running", []) or []),
            "queue_pending": len(queue.get("queue_pending", []) or []),
            "installed_models": models,
            "models_ready": {
                "unet": settings.unet_name in models["diffusion_models"],
                "clip": settings.clip_name in models["text_encoders"],
                "vae": settings.vae_name in models["vae"],
                "turbo_unet": bool(settings.turbo_enabled and settings.turbo_unet_name in models["diffusion_models"]),
            },
        }
    )
    return json.dumps(status, indent=2)


@server.tool(
    title="Cancel Qwen-Image job",
    description="Interrupt the currently running ComfyUI job, or a specific prompt_id. Pending jobs are not removed.",
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False),
)
async def cancel_job(ctx: Context, prompt_id: Annotated[str | None, Field(description="prompt_id returned by generate_image/edit_image. Omit to interrupt whatever is running.")] = None) -> str:
    """Interrupt the running generation."""
    client = _state(ctx).client
    try:
        await client.interrupt(prompt_id)
    except ComfyError as exc:
        raise ToolError(str(exc)) from exc
    return json.dumps({"interrupted": prompt_id or "current"})

@server.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    return JSONResponse({"status": "ok", "service": "qwen-image-2.1-mcp"})


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Require `Authorization: Bearer <token>` on everything except /health."""

    def __init__(self, app: Any, token: str):
        super().__init__(app)
        self._token = token.encode("utf-8")

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        if request.url.path == "/health":
            return await call_next(request)
        header = request.headers.get("authorization", "")
        scheme, _, credentials = header.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(credentials.strip().encode("utf-8"), self._token):
            return JSONResponse(
                {"error": "unauthorized", "detail": "Send Authorization: Bearer <MCP_AUTH_TOKEN>"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)


def build_app() -> Any:
    host = os.environ.get("MCP_HOST", "0.0.0.0").strip() or "0.0.0.0"
    path = os.environ.get("MCP_PATH", "/mcp").strip() or "/mcp"
    token = os.environ.get("MCP_AUTH_TOKEN", "").strip()
    allow_no_auth = os.environ.get("MCP_ALLOW_NO_AUTH", "").strip().lower() in ("1", "true", "yes")

    transport_security = None
    allowed_hosts = [h.strip() for h in os.environ.get("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    if allowed_hosts:
        from mcp.server.transport_security import TransportSecuritySettings

        transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=[f"https://{h}" for h in allowed_hosts] + [f"http://{h}" for h in allowed_hosts],
        )

    app = server.streamable_http_app(
        streamable_http_path=path,
        stateless_http=True,
        host=host,
        transport_security=transport_security,
    )
    if token:
        app.add_middleware(BearerAuthMiddleware, token=token)
    elif not allow_no_auth:
        raise SystemExit(
            "MCP_AUTH_TOKEN is not set. Set it to a long random secret (e.g. `openssl rand -hex 32`), "
            "or set MCP_ALLOW_NO_AUTH=1 if the server is only reachable from localhost."
        )
    else:
        log.warning("MCP_AUTH_TOKEN is not set and MCP_ALLOW_NO_AUTH is enabled: the server is unauthenticated")
    return app


def main() -> None:
    logging.basicConfig(level=os.environ.get("MCP_LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.environ.get("MCP_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = _env_int("MCP_PORT", 8765)
    app = build_app()
    uvicorn.run(app, host=host, port=port, log_level=os.environ.get("UVICORN_LOG_LEVEL", "info"))


if __name__ == "__main__":
    main()
