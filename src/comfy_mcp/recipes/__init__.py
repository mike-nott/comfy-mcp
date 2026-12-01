"""Hard-coded ComfyUI API-format graphs, one module per model, in one registry.

Every recipe module declares KEY, NAME, MEDIA ("image" | "video"; "audio" later), an `Options`
dataclass (its per-server settings: file names plus tuning, loaded from `[servers.<id>.models.<KEY>]`),
`required_files(opts)`, `all_required_nodes(opts)`, `GUIDANCE` and its graph functions:
image recipes `canvas()`, `text_graph()`, `edit_graph()`, `SAVE_NODE`, `MAX_REFERENCES`, `Reference`;
video recipes `graph()`, `frames()`, `canvas()`, `MODES`, `VIDEO_NODE`, `POSTER_NODE`, `PATCH_NODES`.
Adding a model is a new module plus one line in MODELS; tools and config need no changes.
"""

from types import ModuleType

from . import minimax_h3, minimax_h3_image, qwen21

MODELS: dict[str, ModuleType] = {module.KEY: module for module in (minimax_h3_image, qwen21, minimax_h3)}
IMAGE_MODELS: dict[str, ModuleType] = {k: m for k, m in MODELS.items() if m.MEDIA == "image"}
VIDEO_MODELS: dict[str, ModuleType] = {k: m for k, m in MODELS.items() if m.MEDIA == "video"}


def model(key: str, media: str | None = None) -> ModuleType:
    found = MODELS.get(key)
    if found is None or (media and found.MEDIA != media):
        pool = [k for k, m in MODELS.items() if not media or m.MEDIA == media]
        raise ValueError(f"Unknown {media or ''} model '{key}'. Available: {', '.join(pool)}".replace("  ", " "))
    return found


def image_model(key: str) -> ModuleType:
    return model(key, "image")


def video_model(key: str) -> ModuleType:
    return model(key, "video")
