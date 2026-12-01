import io
from dataclasses import fields

import pytest
from PIL import Image

from comfy_mcp import comfy as comfy_mod
from comfy_mcp.recipes import MODELS


def png_bytes(w=64, h=48, colour=(10, 120, 200)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def fake_comfy(monkeypatch):
    """Stand-in ComfyUI on every URL except those listed in `down`: every loader lists every default
    file name, every node exists, renders return fixed bytes. Records the graphs submitted per URL."""
    state = {"down": set(), "graphs": [], "uploads": []}
    names = set()
    for module in MODELS.values():
        defaults = module.Options()
        names |= {getattr(defaults, f.name) for f in fields(defaults) if isinstance(getattr(defaults, f.name), str)}

    async def loader_choices(self, node, field):
        return sorted(names)

    async def object_info(self, node):
        return {"input": {"required": {}}}

    async def probe(self, timeout=4.0):
        return None if self.base_url in state["down"] else {"system": {"comfyui_version": "0.46.0"}}

    async def status(self):
        return {"comfyui_version": "0.46.0", "queue_running": 0, "queue_pending": 0, "running_prompt_ids": [], "pending_prompt_ids": []}

    async def upload_temp(self, data, suffix=".png", mime="image/png"):
        state["uploads"].append((self.base_url, len(data)))
        return f"mcp-upload{len(state['uploads'])}{suffix} [temp]"

    async def scrub_temp(self, token, subfolder=""):
        state.setdefault("scrubbed", []).append((self.base_url, token))

    async def free_models(self):
        state.setdefault("freed", []).append(self.base_url)

    async def run(self, graph, *, save_node, expected, on_progress=None, on_submitted=None, history_node=None):
        state["graphs"].append((self.base_url, graph))
        if history_node:
            return comfy_mod.RunResult(images=[png_bytes(32, 18)], files=[("mcp-x_00001-audio.mp4", b"\x00\x00\x00\x18ftypmp42" + b"v" * 1000)])
        return [png_bytes(colour=(i * 40, 90, 160)) for i in range(expected)]

    for name, fn in {
        "loader_choices": loader_choices, "object_info": object_info, "probe": probe, "upload_temp": upload_temp,
        "scrub_temp": scrub_temp, "free_models": free_models, "run": run, "status": status,
    }.items():
        monkeypatch.setattr(comfy_mod.ComfyClient, name, fn)
    return state
