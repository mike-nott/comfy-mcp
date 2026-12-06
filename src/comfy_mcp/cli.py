"""`comfy-mcp` entry point."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import DEFAULT_PATH, load, write_example


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="comfy-mcp", description="MCP server for private one-shot media generation on your own ComfyUI.")
    parser.add_argument("--config", help=f"settings file (default: $COMFY_MCP_CONFIG or {DEFAULT_PATH})")
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP with a bearer token instead of stdio")
    parser.add_argument("--debug", action="store_true", help="terse diagnostics on stderr (never a file)")
    parser.add_argument("--version", action="version", version=f"comfy-mcp {__version__}")
    sub = parser.add_subparsers(dest="command")
    init = sub.add_parser("init", help="write a commented example config file")
    init.add_argument("--path", help=f"where to write it (default {DEFAULT_PATH})")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    sub.add_parser("check", help="list the configured servers and whether each is reachable, then exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        from pathlib import Path

        try:
            path = write_example(Path(args.path).expanduser() if args.path else None, force=args.force)
        except FileExistsError as error:
            print(error, file=sys.stderr)
            return 1
        print(f"Wrote {path}")
        return 0

    try:
        settings = load(args.config, debug=args.debug)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.command == "check":
        import asyncio

        from .comfy import ComfyClient
        from .images import resolve_output_dir

        print(f"config: {settings.source or '(defaults)'}")
        if settings.save_policy == "never":
            print('save folder: none (save_policy is "never": results are handed out as download links)')
        else:
            print(f"save folder (from here): {resolve_output_dir(settings.output_dir, settings.fallback_output_dir)}")

        async def probe() -> int:
            reachable_default = False
            for cfg in settings.servers.values():
                client = ComfyClient(cfg.url, debug=args.debug, local_temp_dir=cfg.temp_dir)
                try:
                    stats = await client.probe()
                finally:
                    await client.aclose()
                default = " (default)" if cfg.id == settings.default_server else ""
                state = f"up, ComfyUI {stats.get('system', {}).get('comfyui_version')}" if stats else "not reachable"
                where = f"local, temp {cfg.temp_dir}" if cfg.local else "remote"
                print(f"- {cfg.name} [{cfg.id}]{default}: {cfg.url} ({where}) - {state}")
                print(f"    models: {', '.join(cfg.models)}; image default {cfg.default_image_model}, video default {cfg.default_video_model}")
                if cfg.id == settings.default_server:
                    reachable_default = stats is not None
            return 0 if reachable_default else 2

        return asyncio.run(probe())

    from .server import build_server

    settings.http_mode = bool(args.http)
    mcp = build_server(settings)
    if args.http:
        from .http import serve

        serve(mcp, settings)
    else:
        mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
