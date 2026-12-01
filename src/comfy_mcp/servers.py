"""Configured ComfyUI servers at runtime: one client per server, and which server each session uses.

Sessions start on the default server. `use_server` changes it for that session only; nothing persists.
Over stdio there is exactly one session. Over HTTP each MCP session keeps its own choice.
"""

from __future__ import annotations

import weakref
from typing import Any

from .comfy import ComfyClient
from .config import ServerConfig, Settings


class ServerRuntime:
    def __init__(self, cfg: ServerConfig, debug: bool) -> None:
        self.cfg = cfg
        self.debug = debug
        self.ready_until: dict[str, float] = {}
        self._client: ComfyClient | None = None

    @property
    def client(self) -> ComfyClient:
        if self._client is None:
            self._client = ComfyClient(self.cfg.url, debug=self.debug, local_temp_dir=self.cfg.temp_dir)
        return self._client


class ServerPool:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.runtimes = {server_id: ServerRuntime(cfg, settings.debug) for server_id, cfg in settings.servers.items()}
        self._active: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
        self._fallback_active: str | None = None  # sessions that cannot be weak-referenced

    @property
    def default(self) -> ServerRuntime:
        return self.runtimes[self.settings.default_server]

    def find(self, ref: str) -> ServerRuntime:
        return self.runtimes[self.settings.server(ref).id]

    def get(self, server_id: str) -> ServerRuntime:
        return self.runtimes[server_id]

    def active(self, session: Any) -> ServerRuntime:
        server_id = self._fallback_active
        if session is not None:
            try:
                server_id = self._active.get(session)
            except TypeError:
                pass
        return self.runtimes[server_id] if server_id in self.runtimes else self.default

    def set_active(self, session: Any, runtime: ServerRuntime) -> None:
        if session is None:
            self._fallback_active = runtime.cfg.id
            return
        try:
            self._active[session] = runtime.cfg.id
        except TypeError:
            self._fallback_active = runtime.cfg.id
