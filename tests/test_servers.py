import json
import os
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from comfy_mcp.comfy import ComfyClient
from comfy_mcp.config import ServerConfig, Settings
from comfy_mcp.images import resolve_output_dir
from comfy_mcp.recipes import minimax_h3, minimax_h3_image, qwen21
from comfy_mcp.server import build_server

from conftest import png_bytes

MAC = "http://127.0.0.1:8188"
AI2 = "http://192.0.2.11:8188"


def _settings(tmp_path):
    mac = ServerConfig(
        id="laptop", name="Laptop", url=MAC, temp_dir=tmp_path / "temp", free_after=("image", "video"),
        models={
            "minimax_h3_image": minimax_h3_image.Options(),
            "minimax_h3": minimax_h3.Options(turbo="fused", sigma_shift_video=12.0, sigma_shift_audio=3.0, first_block_cache=False,
                                             sol_attn=False, sage_patch=False, draft_upscale=False, draft_width=832, draft_height=480,
                                             final_steps=4, draft_steps=4),
        },
    )
    ai2 = ServerConfig(id="gpu-box", name="GPU box", url=AI2, free_after=("video",), default_image_model="qwen21",
                       models={"qwen21": qwen21.Options(), "minimax_h3": minimax_h3.Options()})
    return Settings(servers={"laptop": mac, "gpu-box": ai2}, default_server="laptop", output_dir=tmp_path / "out", max_wait=30)


def _text(result):
    return "\n".join(b.text for b in result.content if b.type == "text")


def _json(result):
    return json.loads(_text(result))


async def test_default_server_and_h3_image(tmp_path, fake_comfy):
    mcp = build_server(_settings(tmp_path))
    result = await mcp.call_tool("generate_image", {"prompt": "a fox", "seed": 3})
    text = _text(result)
    assert not result.is_error, text
    assert text.splitlines()[0].startswith("MiniMax H3 Image · 1 image") and "· on Laptop" in text and "6 steps" in text
    url, graph = fake_comfy["graphs"][-1]
    assert url == MAC and graph["5"]["class_type"] == "MiniMaxH3ImageConditioning"
    assert fake_comfy["freed"] == [MAC]  # the laptop unloads after images too
    assert (tmp_path / "out").is_dir() and len(list((tmp_path / "out").glob("*.png"))) == 1


async def test_use_server_switches_and_reports_down(tmp_path, fake_comfy):
    mcp = build_server(_settings(tmp_path))
    fake_comfy["down"].add(AI2)
    down = _json(await mcp.call_tool("use_server", {"server": "GPU box"}))
    assert down["switched"] is False and down["current_server"] == "Laptop"
    assert "GPU box (http://192.0.2.11:8188) is not reachable; still using Laptop" in down["message"]
    with pytest.raises(ToolError, match="Unknown server 'nope'"):
        await mcp.call_tool("use_server", {"server": "nope"})

    fake_comfy["down"].clear()
    up = _json(await mcp.call_tool("use_server", {"server": "gpu box"}))
    assert up["switched"] is True and up["current_server"] == "GPU box" and up["default_image_model"] == "qwen21"
    result = await mcp.call_tool("generate_image", {"prompt": "x", "seed": 4})
    assert "Qwen Image 2.1" in _text(result) and "· on GPU box" in _text(result)
    assert fake_comfy["graphs"][-1][0] == AI2
    assert MAC not in fake_comfy.get("freed", [])  # the GPU box only unloads after video
    with pytest.raises(ToolError, match="not configured on GPU box"):
        await mcp.call_tool("generate_image", {"prompt": "x", "model": "minimax_h3_image"})

    status = _json(await mcp.call_tool("server_status", {}))
    assert status["current_server"] == "GPU box"
    names = {s["name"]: s for s in status["servers"]}
    assert names["GPU box"]["current"] and names["Laptop"]["default"] and names["Laptop"]["reachable"]


async def test_job_stays_on_its_server_after_switch(tmp_path, fake_comfy):
    settings = _settings(tmp_path)
    mcp = build_server(settings)
    pending = _json(await mcp.call_tool("generate_video", {"prompt": "fox", "seed": 9, "draft": True}))
    assert pending["server"] == "Laptop"
    await mcp.call_tool("use_server", {"server": "gpu-box"})
    done = await mcp.call_tool("wait_for_job", {"job_id": pending["job_id"], "timeout": 30})
    text = _text(done)
    assert not done.is_error, text and "· on Laptop" in text
    url, graph = [g for g in fake_comfy["graphs"] if g[0] == MAC][-1]
    assert graph["6"]["inputs"]["width"] == 832 and "20" not in graph and graph["29"]["class_type"] == "MiniMaxH3SigmaShift"
    assert len(list((tmp_path / "out").glob("*.mp4"))) == 1


async def test_list_models_per_server(tmp_path, fake_comfy):
    mcp = build_server(_settings(tmp_path))
    report = _json(await mcp.call_tool("list_models", {}))
    assert report["server"] == "Laptop" and set(report["image_models"]) == {"minimax_h3_image"}
    assert report["image_models"]["minimax_h3_image"]["ready"] and report["image_models"]["minimax_h3_image"]["max_references"] == 4
    assert "fused turbo" in report["video_models"]["minimax_h3"]["accel"]
    fake_comfy["down"].add(MAC)
    assert _json(await mcp.call_tool("list_models", {}))["reachable"] is False


async def test_edit_four_references_h3_image(tmp_path, fake_comfy):
    mcp = build_server(_settings(tmp_path))
    refs = []
    for i in range(5):
        path = tmp_path / f"r{i}.png"
        path.write_bytes(png_bytes(320, 240))
        refs.append(str(path))
    result = await mcp.call_tool("edit_image", {"instruction": "Combine <Picture 1> and <Picture 2>", "images": refs[:4], "seed": 1})
    assert not result.is_error, _text(result)
    graph = fake_comfy["graphs"][-1][1]
    assert [graph["5"]["inputs"][f"images.image_{i}"] for i in range(1, 5)] == [["20", 0], ["21", 0], ["22", 0], ["23", 0]]
    assert graph["5"]["inputs"]["width"] == 320 and graph["5"]["inputs"]["height"] == 256  # first reference, snapped to 32
    assert len(fake_comfy["scrubbed"]) == 4  # every uploaded reference removed afterwards
    with pytest.raises(ToolError, match="at most 4"):
        await mcp.call_tool("edit_image", {"instruction": "x", "images": refs})


def test_local_temp_deletion_is_confined(tmp_path):
    temp = tmp_path / "temp"
    temp.mkdir()
    outside = tmp_path / "keep.png"
    outside.write_bytes(b"x")
    for name in ("mcp-abc_00001-audio.mp4", "mcp-abc_00001.mp4", "mcp-abc_00001.png", "mcp-upload1.png", "other.png"):
        (temp / name).write_bytes(b"x")
    client = ComfyClient(MAC, local_temp_dir=temp)
    import asyncio

    asyncio.run(client.scrub_temp("mcp-upload1.png [temp]"))
    asyncio.run(client.scrub_temp("../keep.png"))  # traversal attempt: ignored
    assert not (temp / "mcp-upload1.png").exists() and outside.exists()
    assert client.sweep_local_temp("mcp-abc") == 3
    assert sorted(p.name for p in temp.iterdir()) == ["other.png"]
    assert client.sweep_local_temp("") == 0
    asyncio.run(client.aclose())


def test_output_dir_resolution(tmp_path, monkeypatch):
    project = tmp_path / "Work" / "comfy"
    project.mkdir(parents=True)
    fallback = tmp_path / "Pictures" / "ComfyUI"
    assert resolve_output_dir(None, fallback, cwd=project) == project.resolve()
    assert resolve_output_dir(None, fallback, cwd=Path.home()) == fallback
    assert resolve_output_dir(None, fallback, cwd=Path("/")) == fallback
    assert resolve_output_dir(tmp_path / "fixed", fallback, cwd=project) == tmp_path / "fixed"
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o500)
    try:
        assert resolve_output_dir(None, fallback, cwd=locked) == fallback
    finally:
        os.chmod(locked, 0o700)


async def test_remote_only_instance_with_default_down(tmp_path, fake_comfy):
    """A box with no ComfyUI of its own: only remote servers, save_policy "never", default offline."""
    settings = _settings(tmp_path)
    remote = settings.servers["gpu-box"]
    settings = Settings(servers={"gpu-box": remote}, default_server="gpu-box", save_policy="never", max_wait=30)
    mcp = build_server(settings)
    fake_comfy["down"].add(AI2)
    status = _json(await mcp.call_tool("server_status", {}))
    assert status["current_server"] == "GPU box" and status["servers"][0]["reachable"] is False
    assert status["save_folder"].startswith("none")
    with pytest.raises(ToolError, match="GPU box .* is not reachable"):
        await mcp.call_tool("generate_image", {"prompt": "x"})
