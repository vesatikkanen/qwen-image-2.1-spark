"""ComfyUI API-format workflow builders for Qwen-Image-2.1 (int8 diffusion + w4a8 text encoder).

The graphs mirror the official ComfyUI templates
(``templates/image_qwen_image_2_1_t2i.json`` and ``templates/image_qwen_image_2_1_image_edit.json``)
but are expressed in the flat API format accepted by ``POST /prompt``.

This module is dependency-free on purpose: both the MCP server and the stdlib-only
``scripts/test_generate.py`` import it.
"""

from __future__ import annotations

from typing import Any, Sequence

DEFAULT_UNET = "qwen_image_2.1_int8_convrot.safetensors"
DEFAULT_CLIP = "qwen3vl_8b_w4a8.safetensors"
DEFAULT_VAE = "qwen_image_2.1_vae_bf16.safetensors"

# KSampler.SAMPLERS / KSampler.SCHEDULERS as registered by ComfyUI cf82f2ac (v0.50.0-18).
SAMPLERS = (
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp", "heun", "heunpp2",
    "exp_heun_2_x0", "exp_heun_2_x0_sde", "dpm_2", "dpm_2_ancestral", "lms", "ab3", "dpm_fast",
    "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu",
    "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm", "ipndm_v",
    "deis", "cfgpp_ud10_ab", "res_multistep", "res_multistep_cfg_pp", "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp", "gradient_estimation", "gradient_estimation_cfg_pp", "er_sde",
    "seeds_2", "seeds_3", "sa_solver", "sa_solver_pece", "ddim", "uni_pc", "uni_pc_bh2",
)
SCHEDULERS = (
    "simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal",
    "linear_quadratic", "kl_optimal",
)


def _loaders(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    cache_device: str,
    cache_dtype: str,
) -> dict[str, dict[str, Any]]:
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "QwenImage21Cache",
            "inputs": {"model": ["1", 0], "device": cache_device, "dtype": cache_dtype},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
    }


def _sampler(
    *,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    positive: list[Any],
    negative: list[Any],
    latent: list[Any],
) -> dict[str, Any]:
    return {
        "class_type": "KSampler",
        "inputs": {
            "model": ["2", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "positive": positive,
            "negative": negative,
            "latent_image": latent,
            "denoise": 1.0,
        },
    }


def _tail(filename_prefix: str) -> dict[str, dict[str, Any]]:
    return {
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["4", 0]}},
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix},
        },
    }


def build_txt2img(
    *,
    prompt: str,
    negative_prompt: str = "",
    width: int = 1024,
    height: int = 1024,
    steps: int = 25,
    cfg: float = 1.0,
    seed: int = 0,
    sampler: str = "euler",
    scheduler: str = "simple",
    filename_prefix: str = "qwen_image_2_1",
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    cache_device: str = "auto",
    cache_dtype: str = "default",
) -> dict[str, dict[str, Any]]:
    """Text-to-image graph. Output size comes from EmptyLatentImage (multiples of 32 recommended)."""
    graph: dict[str, dict[str, Any]] = _loaders(
        unet_name=unet_name, clip_name=clip_name, vae_name=vae_name,
        cache_device=cache_device, cache_dtype=cache_dtype,
    )
    graph["5"] = {
        "class_type": "TextEncodeQwenImage21",
        "inputs": {
            "clip": ["3", 0],
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "resolution": 1024,
        },
    }
    graph["6"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    graph["7"] = _sampler(
        seed=seed, steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler,
        positive=["5", 0], negative=["5", 1], latent=["6", 0],
    )
    graph.update(_tail(filename_prefix))
    return graph


def build_edit(
    *,
    prompt: str,
    image_names: Sequence[str],
    negative_prompt: str = "",
    resolution: int = 1024,
    steps: int = 25,
    cfg: float = 1.0,
    seed: int = 0,
    sampler: str = "euler",
    scheduler: str = "simple",
    filename_prefix: str = "qwen_image_2_1_edit",
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    cache_device: str = "auto",
    cache_dtype: str = "default",
) -> dict[str, dict[str, Any]]:
    """Image edit / multi-reference graph.

    ``image_names`` are filenames already present in ComfyUI's input directory (see
    ``POST /upload/image``). The first image is the edit target and defines the output
    canvas; refer to the images in ``prompt`` as ``<image1>``, ``<image2>``, ...
    ``resolution`` is a total pixel budget (0 keeps each reference at its own size).
    """
    if not image_names:
        raise ValueError("build_edit requires at least one reference image")
    if len(image_names) > 16:
        raise ValueError("TextEncodeQwenImage21 accepts at most 16 reference images")

    graph: dict[str, dict[str, Any]] = _loaders(
        unet_name=unet_name, clip_name=clip_name, vae_name=vae_name,
        cache_device=cache_device, cache_dtype=cache_dtype,
    )
    encode_inputs: dict[str, Any] = {
        "clip": ["3", 0],
        "vae": ["4", 0],
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "resolution": resolution,
    }
    for index, name in enumerate(image_names, start=1):
        node_id = str(9 + index)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        encode_inputs[f"images.image_{index}"] = [node_id, 0]
    graph["5"] = {"class_type": "TextEncodeQwenImage21", "inputs": encode_inputs}
    # Output slot 2 of TextEncodeQwenImage21 is an empty latent sized to the first reference image.
    graph["7"] = _sampler(
        seed=seed, steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler,
        positive=["5", 0], negative=["5", 1], latent=["5", 2],
    )
    graph.update(_tail(filename_prefix))
    return graph
