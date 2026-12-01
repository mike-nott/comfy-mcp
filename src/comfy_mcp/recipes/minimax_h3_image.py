"""MiniMax H3 Image graphs: text-to-image and editing with up to four reference pictures.

Based on the MiniMaxH3ImageConditioning workflow (H3 Image, 6 steps, cfg 1). The output node is
`SaveImageWebsocket`, so PNGs stream back over the client's socket instead of being written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass

from .qwen21 import ASPECTS, canvas  # same 32-pixel canvas rules and presets

KEY = "minimax_h3_image"
NAME = "MiniMax H3 Image"
MEDIA = "image"
SAVE_NODE = "9"
MAX_REFERENCES = 4

__all__ = ["ASPECTS", "canvas"]

GUIDANCE = (
    "MiniMax H3 Image prompt guidance.\n\n"
    "Text to image: describe the subject, setting, lighting, style and medium in plain sentences. The model is "
    "tuned for about 2048x2048 of area; 1024x1024 is faster for drafts. There is no negative prompt.\n\n"
    "Editing: images[0] is the picture being edited; refer to it in the instruction as <Picture 1>, and to "
    "further references as <Picture 2> ... <Picture 4>. Start with the operation (\"Change the jacket in "
    "<Picture 1> to red\", \"Put the person from <Picture 2> into <Picture 1>\") and say what must stay the same. "
    "The canvas follows <Picture 1> unless width/height are given. More than one reference is supported but "
    "less tested than a single one."
)


@dataclass
class Options:
    """Per-server settings for MiniMax H3 Image."""

    diffusion_model: str = "minimax_h3_image_pruned_int8_convrot.safetensors"
    text_encoder: str = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    vae: str = "minimax_h3_image_vae_fp16.safetensors"
    steps: int = 6
    cfg: float = 1.0
    sampler: str = "euler"
    scheduler: str = "simple"
    max_pixels: int = 4_194_304


@dataclass(frozen=True)
class Reference:
    token: str  # e.g. "mcp-ab12.png [temp]"
    width: int
    height: int


def required_files(opts: Options) -> dict[tuple[str, str], list[str]]:
    return {("UNETLoader", "unet_name"): [opts.diffusion_model], ("CLIPLoader", "clip_name"): [opts.text_encoder], ("VAELoader", "vae_name"): [opts.vae]}


def all_required_nodes(opts: Options) -> tuple[str, ...]:
    return ("MiniMaxH3ImageConditioning", "ConditioningZeroOut", "SaveImageWebsocket")


def _base(opts: Options, prompt: str, width: int, height: int, seed: int, steps: int, cfg: float, count: int) -> dict:
    def node(kind: str, **inputs):
        return {"class_type": kind, "inputs": inputs}

    graph = {
        "1": node("UNETLoader", unet_name=opts.diffusion_model, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=opts.text_encoder, type="minimax", device="default"),
        "3": node("VAELoader", vae_name=opts.vae),
        "5": node("MiniMaxH3ImageConditioning", clip=["2", 0], prompt=prompt, width=width, height=height),
        "6": node("ConditioningZeroOut", conditioning=["5", 0]),
        "7": node(
            "KSampler",
            model=["1", 0],
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler_name=opts.sampler,
            scheduler=opts.scheduler,
            positive=["5", 0],
            negative=["6", 0],
            latent_image=["5", 1],
            denoise=1.0,
        ),
        "8": node("VAEDecode", samples=["7", 0], vae=["3", 0]),
        SAVE_NODE: node("SaveImageWebsocket", images=["8", 0]),
    }
    if count > 1:
        graph["4"] = node("RepeatLatentBatch", samples=["5", 1], amount=count)
        graph["7"]["inputs"]["latent_image"] = ["4", 0]
    return graph


def text_graph(opts: Options, *, prompt: str, negative: str, width: int, height: int, seed: int, steps: int, cfg: float, count: int) -> dict:
    """`negative` is accepted for a uniform interface and ignored: H3 Image zeroes the negative conditioning."""
    return _base(opts, prompt, width, height, seed, steps, cfg, count)


def edit_graph(
    opts: Options, *, instruction: str, negative: str, references: list[Reference], width: int, height: int, seed: int, steps: int, cfg: float, count: int
) -> dict:
    if not 1 <= len(references) <= MAX_REFERENCES:
        raise ValueError(f"edit_image needs 1 to {MAX_REFERENCES} reference images for {NAME}")
    graph = _base(opts, instruction, width, height, seed, steps, cfg, count)
    graph["5"]["inputs"]["vae"] = ["3", 0]
    for i, ref in enumerate(references):
        load = str(20 + i)
        graph[load] = {"class_type": "LoadImage", "inputs": {"image": ref.token}}
        graph["5"]["inputs"][f"images.image_{i + 1}"] = [load, 0]
    return graph
