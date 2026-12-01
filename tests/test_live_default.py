"""Live checks against the configured default server (your real ~/.config/comfy-mcp/config.toml).

Run with: COMFY_MCP_LIVE=1 uv run pytest tests/test_live_default.py -s -k <name>
Each test starts comfy-mcp over stdio from a scratch "project" folder, so results must land there.
When the default server is local (temp_dir set), it also checks ComfyUI's temp and output folders hold
no media afterwards and that ComfyUI's history is empty.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from PIL import Image

from comfy_mcp.config import load

pytestmark = pytest.mark.skipif(not os.environ.get("COMFY_MCP_LIVE"), reason="set COMFY_MCP_LIVE=1 to run against your default ComfyUI server")

MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov", ".wav", ".flac", ".mp3"}


@asynccontextmanager
async def session(project: Path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {k: v for k, v in os.environ.items() if k != "COMFY_MCP_OUTPUT_DIR"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "comfy_mcp.cli"], env=env, cwd=str(project))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            yield client


def _text(result) -> str:
    return "\n".join(block.text for block in result.content if block.type == "text")


def _images(result):
    return [block for block in result.content if block.type == "image"]


def _saved(text: str) -> list[Path]:
    return [Path(line.split("saved: ", 1)[1]) for line in text.splitlines() if line.startswith("saved: ")]


def _leftover_media(folder: Path | None) -> list[str]:
    if not folder or not folder.is_dir():
        return []
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA)


def _assert_clean():
    cfg = load(env={}).server()
    history = httpx.get(cfg.url + "/history", timeout=10).json()
    assert history == {}, f"ComfyUI history not empty: {list(history)[:3]}"
    if cfg.local:
        assert _leftover_media(cfg.temp_dir) == [], f"media left in {cfg.temp_dir}"
        output = cfg.temp_dir.parent / "output"
        assert _leftover_media(output) == [], f"media left in {output}"


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


async def test_servers_and_switching(project):
    async with session(project) as client:
        status = json.loads(_text(await client.call_tool("server_status", {})))
        print("\n" + json.dumps({k: status[k] for k in ("current_server", "save_folder")}, indent=2))
        for server in status["servers"]:
            print(f"  {server['name']}: reachable={server['reachable']} default={server['default']} version={server['comfyui_version']}")
        default = next(s for s in status["servers"] if s["default"])
        assert status["current_server"] == default["name"] and default["reachable"]
        assert Path(status["save_folder"]).resolve() == project.resolve()
        for other in (s for s in status["servers"] if not s["default"]):
            reply = json.loads(_text(await client.call_tool("use_server", {"server": other["name"]})))
            print(f"  use_server({other['name']}): {reply.get('message') or reply['current_server']}")
            if not other["reachable"]:
                assert reply["switched"] is False and reply["current_server"] == default["name"] and "not reachable" in reply["message"]
            else:
                assert reply["switched"] is True
                await client.call_tool("use_server", {"server": default["name"]})


async def test_image_generate_and_edit(project):
    async with session(project) as client:
        result = await client.call_tool("generate_image", {"prompt": "a red teapot on a wooden table by a window, soft morning light, photo", "seed": 2201})
        text = _text(result)
        print("\n" + text)
        assert not result.is_error, text
        first = _saved(text)
        assert len(first) == 1 and first[0].parent.resolve() == project.resolve() and first[0].exists()
        with Image.open(first[0]) as img:
            assert img.format == "PNG" and img.size == (1024, 1024)
        assert len(_images(result)) == 1
        _assert_clean()

        one = await client.call_tool("edit_image", {"instruction": "Change the teapot in <Picture 1> to a blue ceramic teapot; keep everything else the same", "images": [str(first[0])], "seed": 2202})
        text = _text(one)
        print("\n" + text)
        assert not one.is_error, text
        assert len(_saved(text)) == 1 and _saved(text)[0].parent.resolve() == project.resolve()
        _assert_clean()

        second = project / "cup.png"
        Image.new("RGB", (768, 768), (240, 200, 40)).save(second)
        two = await client.call_tool(
            "edit_image",
            {"instruction": "Put a yellow cup coloured like <Picture 2> next to the teapot in <Picture 1>", "images": [str(first[0]), str(second)], "seed": 2203},
        )
        text = _text(two)
        print("\n" + text)
        assert not two.is_error, text
        assert len(_saved(text)) == 1
        _assert_clean()


async def test_video_draft(project):
    async with session(project) as client:
        started = await client.call_tool("generate_video", {"prompt": "A red fox trots across a snowy meadow at dawn, gentle camera pan, soft wind sound", "seconds": 5, "draft": True, "seed": 2204})
        text = _text(started)
        assert not started.is_error, text
        pending = json.loads(text)
        done = await client.call_tool("wait_for_job", {"job_id": pending["job_id"], "timeout": 1500})
        text = _text(done)
        print("\n" + text)
        assert not done.is_error, text
        saved = _saved(text)
        assert len(saved) == 1 and saved[0].suffix == ".mp4" and saved[0].parent.resolve() == project.resolve()
        assert saved[0].read_bytes()[4:8] == b"ftyp" and len(_images(done)) == 1
        opts = load(env={}).server().options("minimax_h3")
        if not opts.draft_upscale:
            assert f"{opts.draft_width}×{opts.draft_height}" in text.splitlines()[0]
        _assert_clean()
