from pathlib import Path

import pytest

from comfy_mcp import config
from comfy_mcp.recipes import minimax_h3, minimax_h3_image, qwen21

THREE = """
default_server = "laptop"
fallback_output_dir = "/tmp/fallback"

[servers.laptop]
name = "Laptop"
url = "http://127.0.0.1:8188/"
temp_dir = "~/ComfyUI/temp"
free_after = ["image", "video"]
default_image_model = "minimax_h3_image"
default_video_model = "minimax_h3"
[servers.laptop.models.minimax_h3_image]
[servers.laptop.models.minimax_h3]
diffusion_model = "fused.safetensors"
turbo = "fused"
sigma_shift_video = 12
sol_attn = false
final_steps = 4

[servers.gpu-box]
name = "GPU box"
url = "http://192.0.2.11:8188"
default_image_model = "qwen21"
[servers.gpu-box.models.qwen21]
steps = 20
[servers.gpu-box.models.minimax_h3]
[servers.gpu-box.models.minimax_h3.accel]
fbc_threshold = 0.1
"""


def _write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_no_file_gives_one_local_server(tmp_path, monkeypatch):
    monkeypatch.setenv(config.ENV_CONFIG, str(tmp_path / "missing.toml"))
    s = config.load(env={})
    assert list(s.servers) == ["local"] and s.default_server == "local"
    local = s.server()
    assert local.url == "http://127.0.0.1:8188" and not local.local
    assert set(local.models) == {"minimax_h3_image", "qwen21", "minimax_h3"}
    assert local.default_image_model == "minimax_h3_image" and local.default_video_model == "minimax_h3"
    assert s.output_dir is None and s.fallback_output_dir == Path("~/Pictures/ComfyUI").expanduser()


def test_three_server_layout(tmp_path):
    s = config.load(_write(tmp_path, THREE), env={})
    assert list(s.servers) == ["laptop", "gpu-box"] and s.default_server == "laptop"
    mac = s.server()
    assert mac.name == "Laptop" and mac.url == "http://127.0.0.1:8188" and mac.local
    assert mac.temp_dir == Path("~/ComfyUI/temp").expanduser() and mac.free_after == ("image", "video")
    assert set(mac.models) == {"minimax_h3_image", "minimax_h3"}
    h3 = mac.options("minimax_h3")
    assert isinstance(h3, minimax_h3.Options) and h3.turbo == "fused" and h3.sigma_shift_video == 12.0 and h3.sol_attn is False
    assert h3.final_steps == 4 and h3.audio_vae == minimax_h3.Options().audio_vae  # unspecified keys keep defaults
    assert isinstance(mac.options("minimax_h3_image"), minimax_h3_image.Options)
    ai2 = s.server("GPU box")
    assert ai2.id == "gpu-box" and not ai2.local and ai2.free_after == ("video",)
    assert ai2.options("qwen21").steps == 20 and isinstance(ai2.options("qwen21"), qwen21.Options)
    assert ai2.options("minimax_h3").fbc_threshold == 0.1  # nested accel table flattened
    with pytest.raises(ValueError, match="not configured on GPU box"):
        ai2.options("minimax_h3_image")
    assert s.fallback_output_dir == Path("/tmp/fallback")


def test_server_lookup_by_name_or_id(tmp_path):
    s = config.load(_write(tmp_path, THREE), env={})
    for ref in ("gpu-box", "GPU box", "gpu box", "GPUBOX"):
        assert s.server(ref).id == "gpu-box"
    assert s.server("laptop").id == "laptop"
    with pytest.raises(ValueError, match="Unknown server 'nope'.*Laptop \\(laptop\\)"):
        s.server("nope")


def test_errors_are_specific(tmp_path):
    with pytest.raises(ValueError, match="Unknown setting\\(s\\) for qwen21 under \\[servers.a\\]: stepz"):
        config.load(_write(tmp_path, '[servers.a]\nurl="http://x:1"\n[servers.a.models.qwen21]\nstepz = 3\n'), env={})
    with pytest.raises(ValueError, match="Unknown model 'sdxl'"):
        config.load(_write(tmp_path, '[servers.a]\nurl="http://x:1"\n[servers.a.models.sdxl]\n'), env={})
    with pytest.raises(ValueError, match="needs a url"):
        config.load(_write(tmp_path, "[servers.a]\nname='A'\n"), env={})
    with pytest.raises(ValueError, match="default_server 'b'"):
        config.load(_write(tmp_path, 'default_server="b"\n[servers.a]\nurl="http://x:1"\n'), env={})
    with pytest.raises(ValueError, match="default_image_model 'qwen21' of server a"):
        config.load(_write(tmp_path, '[servers.a]\nurl="http://x:1"\ndefault_image_model="qwen21"\n[servers.a.models.minimax_h3_image]\n'), env={})


def test_legacy_single_server_file(tmp_path):
    legacy = (
        'comfyui_url = "http://192.0.2.14:8188"\noutput_dir = "/tmp/out"\ndefault_steps = 18\nfree_models_after = ["video"]\n'
        '[qwen21]\nvae = "custom_vae.safetensors"\n[minimax_h3]\nturbo_lora = "t.safetensors"\n[minimax_h3.accel]\nsol_attn = false\n'
        '[http]\nport = 9000\ntoken = "abc"\n'
    )
    s = config.load(_write(tmp_path, legacy), env={})
    assert list(s.servers) == ["default"]
    d = s.server()
    assert d.url == "http://192.0.2.14:8188" and d.default_image_model == "qwen21"
    assert d.options("qwen21").vae == "custom_vae.safetensors" and d.options("qwen21").steps == 18
    assert d.options("minimax_h3").turbo_lora == "t.safetensors" and d.options("minimax_h3").sol_attn is False
    assert s.output_dir == Path("/tmp/out") and s.http.port == 9000 and s.http.token == "abc"


def test_env_overrides(tmp_path):
    s = config.load(
        _write(tmp_path, THREE),
        env={"COMFYUI_URL": "http://other:1/", "COMFY_MCP_HTTP_TOKEN": "envtoken", "COMFY_MCP_MAX_WAIT": "25", "COMFY_MCP_OUTPUT_DIR": "/tmp/o", "COMFY_MCP_SAVE_POLICY": "never"},
    )
    assert s.server().url == "http://other:1" and s.server("gpu-box").url == "http://192.0.2.11:8188"
    assert s.http.token == "envtoken" and s.max_wait == 25.0 and s.output_dir == Path("/tmp/o") and s.save_policy == "never"
    with pytest.raises(ValueError):
        config.load(_write(tmp_path, 'save_policy = "sometimes"\n'), env={})


def test_explicit_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        config.load(tmp_path / "nope.toml")


def test_write_example_round_trips(tmp_path):
    path = tmp_path / "c.toml"
    config.write_example(path)
    s = config.load(path, env={})
    assert s.server().local and s.server().default_image_model == "minimax_h3_image"
    with pytest.raises(FileExistsError):
        config.write_example(path)
    config.write_example(path, force=True)
