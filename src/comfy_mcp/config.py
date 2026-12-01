"""Settings: defaults < TOML file < environment variables.

A config names one or more ComfyUI servers. Each server owns its URL, its cleanup mode, which jobs
unload models afterwards, its default models, and per-model settings (`[servers.<id>.models.<key>]`,
loaded into that recipe's `Options` dataclass). Sessions start on `default_server`.

The single-server format of 0.2.x (`comfyui_url` plus top-level `[qwen21]` / `[minimax_h3]`) still
loads, as one server called "default". Nothing here is ever written except by the explicit `init` command.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .recipes import MODELS

DEFAULT_PATH = Path("~/.config/comfy-mcp/config.toml").expanduser()
ENV_CONFIG = "COMFY_MCP_CONFIG"
FALLBACK_OUTPUT_DIR = Path("~/Pictures/ComfyUI")

EXAMPLE = """\
# comfy-mcp configuration. See config.example.toml in the repository for every option.

# Server each session starts on. Switch during a session with the use_server tool.
default_server = "local"

# Results are saved in the working folder of the app that started comfy-mcp (Claude Code, OMP...).
# When that is your home folder or the disk root (desktop apps), they go here instead.
fallback_output_dir = "~/Pictures/ComfyUI"

[servers.local]
name = "Local"
url = "http://127.0.0.1:8188"
# ComfyUI's temp folder on this machine: comfy-mcp deletes the files it caused there after each job.
# Leave unset for a remote server (files are blanked over HTTP instead).
temp_dir = "~/ComfyUI/temp"
free_after = ["image", "video"]
default_image_model = "minimax_h3_image"
default_video_model = "minimax_h3"

[servers.local.models.minimax_h3_image]
[servers.local.models.minimax_h3]

# A remote server:
# [servers.gpu-box]
# name = "GPU box"
# url = "http://192.0.2.10:8188"
# free_after = ["video"]
# default_image_model = "qwen21"
# [servers.gpu-box.models.qwen21]
# [servers.gpu-box.models.minimax_h3]

# Streamable HTTP mode (`comfy-mcp --http`). Token is required. Env override: COMFY_MCP_HTTP_TOKEN
[http]
host = "127.0.0.1"
port = 8765
token = ""
"""


@dataclass
class HttpSettings:
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""


@dataclass
class ServerConfig:
    id: str
    name: str
    url: str
    temp_dir: Path | None = None  # set => ComfyUI runs on this machine; temp files are deleted, not blanked
    free_after: tuple[str, ...] = ("video",)
    default_image_model: str | None = None
    default_video_model: str | None = None
    models: dict[str, Any] = field(default_factory=dict)  # model key -> recipe Options

    def __post_init__(self) -> None:
        self.url = self.url.rstrip("/")
        if self.temp_dir is not None:
            self.temp_dir = Path(self.temp_dir).expanduser()
        for media in ("image", "video"):
            attr = f"default_{media}_model"
            if getattr(self, attr) is None:
                setattr(self, attr, next((k for k in self.models if MODELS[k].MEDIA == media), None))

    @property
    def local(self) -> bool:
        return self.temp_dir is not None

    def options(self, key: str):
        try:
            return self.models[key]
        except KeyError as error:
            offered = ", ".join(self.models) or "none"
            raise ValueError(f"Model '{key}' is not configured on {self.name}. Configured there: {offered}") from error


@dataclass
class Settings:
    servers: dict[str, ServerConfig] = field(default_factory=dict)
    default_server: str = "local"
    output_dir: Path | None = None  # fixed override; None = working folder with fallback
    fallback_output_dir: Path = FALLBACK_OUTPUT_DIR
    preview_px: int = 512
    max_wait: float = 120.0
    job_ttl: float = 1800.0
    save_policy: str = "default"
    max_video_seconds: float = 15.0
    http_mode: bool = False
    http: HttpSettings = field(default_factory=HttpSettings)
    debug: bool = False
    source: Path | None = None

    def __post_init__(self) -> None:
        if not self.servers:
            self.servers = {"local": default_local_server()}
            self.default_server = "local"
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir).expanduser()
        self.fallback_output_dir = Path(self.fallback_output_dir).expanduser()

    def server(self, ref: str | None = None) -> ServerConfig:
        """Find a server by id or display name, case-insensitively; None = the default server."""
        if ref is None:
            return self.servers[self.default_server]
        wanted = _norm(ref)
        for cfg in self.servers.values():
            if wanted in (_norm(cfg.id), _norm(cfg.name)):
                return cfg
        names = ", ".join(f"{cfg.name} ({cfg.id})" for cfg in self.servers.values())
        raise ValueError(f"Unknown server '{ref}'. Configured servers: {names}")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def default_local_server() -> ServerConfig:
    return ServerConfig(
        id="local",
        name="Local",
        url="http://127.0.0.1:8188",
        models={key: module.Options() for key, module in MODELS.items()},
        default_image_model="minimax_h3_image",
        default_video_model="minimax_h3",
    )


def _cast(default: Any, value: Any) -> Any:
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return str(value)


def load_options(key: str, data: dict | None, where: str = "") -> Any:
    """Build a recipe's Options from a TOML table. A nested `accel` table is flattened (0.2.x layout).
    Unknown keys are rejected so typos do not silently fall back to defaults."""
    if key not in MODELS:
        raise ValueError(f"Unknown model '{key}'{where}. Known models: {', '.join(MODELS)}")
    cls = MODELS[key].Options
    data = dict(data or {})
    data.update(data.pop("accel", {}) or {})
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"Unknown setting(s) for {key}{where}: {', '.join(unknown)}")
    defaults = cls()
    return cls(**{name: _cast(getattr(defaults, name), value) for name, value in data.items()})


def _server_from_table(server_id: str, table: dict) -> ServerConfig:
    where = f" under [servers.{server_id}]"
    if "url" not in table:
        raise ValueError(f"[servers.{server_id}] needs a url")
    models_table = table.get("models") or {}
    models = {key: load_options(key, value, where) for key, value in models_table.items()} or {
        key: module.Options() for key, module in MODELS.items()
    }
    return ServerConfig(
        id=server_id,
        name=str(table.get("name", server_id)),
        url=str(table["url"]),
        temp_dir=Path(str(table["temp_dir"])) if table.get("temp_dir") else None,
        free_after=tuple(str(x) for x in table.get("free_after", ["video"])),
        default_image_model=table.get("default_image_model"),
        default_video_model=table.get("default_video_model"),
        models=models,
    )


def _legacy_server(data: dict) -> ServerConfig:
    """The 0.2.x single-server layout as one server called "default"."""
    qwen = dict(data.get("qwen21", {}) or {})
    for old, new in (("default_steps", "steps"), ("default_cfg", "cfg"), ("max_pixels", "max_pixels")):
        if old in data:
            qwen.setdefault(new, data[old])
    models = {"qwen21": load_options("qwen21", qwen), "minimax_h3": load_options("minimax_h3", data.get("minimax_h3"))}
    return ServerConfig(
        id="default",
        name="Default",
        url=str(data.get("comfyui_url", "http://127.0.0.1:8188")),
        free_after=tuple(str(x) for x in data.get("free_models_after", ["video"])),
        default_image_model=str(data.get("default_image_model", "qwen21")),
        default_video_model=str(data.get("default_video_model", "minimax_h3")),
        models=models,
    )


def resolve_path(explicit: str | Path | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get(ENV_CONFIG):
        return Path(os.environ[ENV_CONFIG]).expanduser()
    return DEFAULT_PATH


def load(explicit: str | Path | None = None, *, debug: bool = False, env: dict[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    path = resolve_path(explicit)
    data: dict = {}
    if path.is_file():
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    elif explicit:
        raise FileNotFoundError(f"Config file not found: {path}")

    if data.get("servers"):
        servers = {server_id: _server_from_table(server_id, table) for server_id, table in data["servers"].items()}
        default_server = str(data.get("default_server", next(iter(servers))))
    elif data:
        servers = {"default": _legacy_server(data)}
        default_server = "default"
    else:
        servers, default_server = {}, "local"

    http_data = data.get("http", {}) or {}
    settings = Settings(
        servers=servers,
        default_server=default_server,
        output_dir=Path(str(data["output_dir"])) if data.get("output_dir") else None,
        fallback_output_dir=Path(str(data.get("fallback_output_dir", FALLBACK_OUTPUT_DIR))),
        preview_px=int(data.get("preview_px", Settings.preview_px)),
        max_wait=float(data.get("max_wait", Settings.max_wait)),
        job_ttl=float(data.get("job_ttl", Settings.job_ttl)),
        save_policy=str(data.get("save_policy", Settings.save_policy)),
        max_video_seconds=float(data.get("max_video_seconds", Settings.max_video_seconds)),
        http=HttpSettings(
            host=str(http_data.get("host", HttpSettings.host)),
            port=int(http_data.get("port", HttpSettings.port)),
            token=str(http_data.get("token", HttpSettings.token)),
        ),
        debug=debug,
        source=path if path.is_file() else None,
    )
    if settings.default_server not in settings.servers:
        raise ValueError(f"default_server '{settings.default_server}' is not one of the configured servers: {', '.join(settings.servers)}")
    for cfg in settings.servers.values():
        for media in ("image", "video"):
            key = getattr(cfg, f"default_{media}_model")
            if key and key not in cfg.models:
                raise ValueError(f"default_{media}_model '{key}' of server {cfg.id} has no [servers.{cfg.id}.models.{key}] section")
    if env.get("COMFYUI_URL"):
        settings.server().url = env["COMFYUI_URL"].rstrip("/")
    if env.get("COMFY_MCP_OUTPUT_DIR"):
        settings.output_dir = Path(env["COMFY_MCP_OUTPUT_DIR"]).expanduser()
    if env.get("COMFY_MCP_HTTP_TOKEN"):
        settings.http.token = env["COMFY_MCP_HTTP_TOKEN"]
    if env.get("COMFY_MCP_SAVE_POLICY"):
        settings.save_policy = env["COMFY_MCP_SAVE_POLICY"]
    if settings.save_policy not in ("default", "never", "always"):
        raise ValueError(f"save_policy must be 'default', 'never' or 'always', not {settings.save_policy!r}")
    if env.get("COMFY_MCP_MAX_WAIT"):
        settings.max_wait = float(env["COMFY_MCP_MAX_WAIT"])
    return settings


def write_example(path: Path | None = None, *, force: bool = False) -> Path:
    path = path or DEFAULT_PATH
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass --force to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(EXAMPLE)
    return path
