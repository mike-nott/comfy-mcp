"""MCP surface: tools, one prompt and one resource, built around a settings object."""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import logging
import secrets
import time
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image

from . import __version__
from .comfy import ComfyError
from .config import Settings
from .downloads import URI_PREFIX, DownloadStore
from .images import dimensions, load_audio_input, load_input, output_name, preview_jpeg, resolve_output_dir, save_bytes, save_png
from .jobs import Job, JobRegistry
from .recipes import IMAGE_MODELS, MODELS, VIDEO_MODELS, model as find_model
from .servers import ServerPool, ServerRuntime

INSTRUCTIONS = (
    "Private media generation on self-hosted ComfyUI servers. Each session starts on the default server; "
    "server_status lists the configured servers and use_server switches this session to another one. "
    "list_models shows the models the current server offers. generate_image makes new images from text; "
    "edit_image changes or combines existing images given as file paths or base64. An image call blocks until "
    "the image is ready; if the server is busy it may return a job_id instead: poll it with wait_for_job or fetch_result. "
    "Results include a small preview and the path of the saved full-size file. generate_video (5-15 s clips with sound) "
    "takes minutes and always returns a job_id immediately: call wait_for_job(job_id, timeout=600) or check job_status. "
    "Nothing is left on the ComfyUI server and this MCP keeps no logs."
)

MAX_SEED = 2**53 - 1

EXPECTED_ERRORS = (ComfyError, ValueError, KeyError, FileNotFoundError, OSError)


def friendly(func):
    """Turn anticipated failures into ToolError so the model sees the message, not a traceback."""

    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except ToolError:
            raise
        except EXPECTED_ERRORS as error:
            message = error.args[0] if error.args else error.__class__.__name__
            raise ToolError(str(message)) from error

    return wrapper


def _clamp_sampling(steps: int, cfg: float, count: int) -> None:
    if not 1 <= steps <= 60:
        raise ValueError("steps must be between 1 and 60")
    if not 0.0 <= cfg <= 20.0:
        raise ValueError("cfg must be between 0 and 20")
    if not 1 <= count <= 4:
        raise ValueError("count must be between 1 and 4")


def _ext(name: str) -> str:
    return "." + name.rsplit(".", 1)[1].lower() if "." in name else ".bin"


def _seed(seed: int | None) -> int:
    if seed is None:
        return secrets.randbelow(MAX_SEED)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}")
    return seed


def _session(ctx: Context | None) -> Any:
    try:
        return ctx.session if ctx is not None else None
    except Exception:  # noqa: BLE001 - no live session (direct calls in tests)
        return None


def build_server(settings: Settings) -> MCPServer:
    pool = ServerPool(settings)
    registry = JobRegistry(settings.job_ttl)
    downloads = DownloadStore(settings.job_ttl)
    mcp = MCPServer(
        "comfy",
        title="ComfyUI",
        version=__version__,
        instructions=INSTRUCTIONS,
        log_level="DEBUG" if settings.debug else "ERROR",
    )
    # --debug must not turn into a frame-by-frame dump of the ComfyUI websocket (which carries prompt text).
    for noisy in ("websockets", "websockets.client", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    def current(ctx: Context | None) -> ServerRuntime:
        return pool.active(_session(ctx))

    # ---- readiness --------------------------------------------------------

    async def missing_for(rt: ServerRuntime, key: str) -> tuple[list[str], list[str]]:
        """(missing files, missing nodes) for a model on a server, against what ComfyUI lists right now."""
        recipe, opts = MODELS[key], rt.cfg.options(key)
        wanted = recipe.required_files(opts)
        listed = await asyncio.gather(*(rt.client.loader_choices(node, field) for node, field in wanted))
        missing = [f"{name} (not listed by {node})" for ((node, _), names), have in zip(wanted.items(), listed) for name in names if name not in have]
        nodes = recipe.all_required_nodes(opts)
        present = await asyncio.gather(*(rt.client.object_info(name) for name in nodes))
        return missing, [name for name, info in zip(nodes, present) if not info]

    async def ensure_ready(rt: ServerRuntime, key: str) -> None:
        """Fail early with a readable message if the server is down or the configured files or required
        nodes are missing. Cached for 60 s per server and model."""
        if time.monotonic() < rt.ready_until.get(key, 0.0):
            return
        if await rt.client.probe() is None:
            raise ComfyError(f"{rt.cfg.name} ({rt.cfg.url}) is not reachable. Start its ComfyUI or switch with use_server.")
        files, nodes = await missing_for(rt, key)
        name = MODELS[key].NAME
        if files:
            raise ComfyError(
                f"{rt.cfg.name} does not have the configured {name} file(s): {'; '.join(files)}. "
                f"Call list_models to see what is installed and fix [servers.{rt.cfg.id}.models.{key}] in the comfy-mcp config."
            )
        if nodes:
            hint = " Install the ComfyUI-VideoHelperSuite custom node pack." if "VHS_VideoCombine" in nodes else ""
            raise ComfyError(
                f"{rt.cfg.name} is missing node(s) needed for {name}: {', '.join(nodes)}.{hint} "
                f"Turn optional acceleration off under [servers.{rt.cfg.id}.models.{key}] if those packs are not installed there."
            )
        rt.ready_until[key] = time.monotonic() + 60.0

    async def adapt_to_schema(rt: ServerRuntime, graph: dict, node_ids: tuple[str, ...]) -> list[str]:
        """Drop inputs an optional patch node does not declare (packs differ in option names) so a
        config mismatch degrades to defaults instead of a ComfyUI validation error. Returns notes."""
        notes = []
        for node_id in node_ids:
            node = graph.get(node_id)
            if not node:
                continue
            info = await rt.client.object_info(node["class_type"])
            declared = set(info.get("input", {}).get("required", {})) | set(info.get("input", {}).get("optional", {}))
            if not declared:
                continue
            for name in list(node["inputs"]):
                if name not in declared and name != "model":
                    notes.append(f"{node['class_type']} ignores '{name}' (not in its schema)")
                    del node["inputs"][name]
        return notes

    def resolve(rt: ServerRuntime, model: str | None, media: str):
        key = (model or getattr(rt.cfg, f"default_{media}_model") or "").strip().lower()
        if not key:
            raise ValueError(f"{rt.cfg.name} has no {media} model configured.")
        recipe = find_model(key, media)
        return key, recipe, rt.cfg.options(key)

    # ---- job plumbing -----------------------------------------------------

    def start_job(
        rt: ServerRuntime,
        kind: str,
        params: dict[str, Any],
        graph: dict,
        expected: int,
        save_node: str,
        temp_tokens: list[str] | None = None,
        media: str = "image",
        history_node: str | None = None,
        sweep_prefix: str | None = None,
    ) -> Job:
        client = rt.client
        params["server"] = rt.cfg.name

        async def runner(job: Job):
            job.started = time.monotonic()
            try:
                return await _run(job)
            finally:
                for token in temp_tokens or []:
                    await client.scrub_temp(token)
                if sweep_prefix:
                    client.sweep_local_temp(sweep_prefix)
                if media in rt.cfg.free_after and not registry.active_except(job):
                    job.message = "unloading models"
                    await client.free_models()

        async def _run(job: Job):

            async def on_submitted(prompt_id: str) -> None:
                job.prompt_id = prompt_id
                job.cancel_hook = lambda: client.cancel(prompt_id)

            def on_progress(stage: str, data: dict[str, Any]) -> None:
                if stage == "queued":
                    position = data.get("position")
                    if position:
                        job.state, job.position = "queued", position
                        job.message = f"queued, {position} job(s) ahead"
                    else:
                        job.state, job.position, job.message = "running", 0, "running"
                elif stage == "running":
                    job.state, job.position, job.message = "running", 0, "running"
                elif stage == "progress":
                    job.state = "running"
                    job.progress = (int(data.get("value", 0)), int(data.get("max", 0)))
                    job.message = f"step {job.progress[0]}/{job.progress[1]}"
                elif stage == "image":
                    job.message = f"received image {data.get('index')}/{data.get('of')}"
                elif stage == "fetching":
                    job.message = "encoding finished, fetching the file"

            return await client.run(
                graph, save_node=save_node, expected=expected, on_progress=on_progress, on_submitted=on_submitted, history_node=history_node
            )

        return registry.create(kind, params, runner, media=media, server_id=rt.cfg.id, server_name=rt.cfg.name)

    async def report(ctx: Context, job: Job) -> None:
        try:
            if job.progress and job.state == "running":
                await ctx.report_progress(job.progress[0], job.progress[1], job.message)
            else:
                await ctx.report_progress(0, None, job.message)
        except Exception:  # noqa: BLE001 - progress is best effort
            pass

    async def await_job(ctx: Context, job: Job, timeout: float) -> bool:
        """Wait up to `timeout` seconds, relaying progress. True when the job has finished."""
        deadline = time.monotonic() + timeout
        last_message = None
        while job.task and not job.task.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            done, _ = await asyncio.wait({job.task}, timeout=min(1.0, remaining))
            if done:
                break
            if job.message != last_message:
                last_message = job.message
                await report(ctx, job)
        return True

    def save_dir():
        return resolve_output_dir(settings.output_dir, settings.fallback_output_dir)

    def save_folder_note() -> str:
        """What server_status reports as the save folder; nothing is ever saved under save_policy "never"."""
        if settings.save_policy == "never":
            return "none (save_policy is \"never\": results are handed out as download links)"
        return str(save_dir())

    def delivery(save: bool) -> str:
        """How full-size results leave: "file" (saved in the working or fallback folder), "handle" (download handle) or "base64"."""
        if settings.save_policy == "always":
            return "file"
        if settings.save_policy == "never":
            return "handle"
        if save:
            return "file"
        return "handle" if settings.http_mode else "base64"

    def handle_lines(job: Job) -> list[str]:
        lines = []
        for handle in job.handles or []:
            state = downloads.status(handle)
            if state == "ready":
                lines.append(f"download: {URI_PREFIX}{handle}")
            else:
                lines.append(f"note: file {handle.rsplit('.', 1)[-1]} already {'downloaded' if state == 'delivered' else 'expired'}")
        return lines

    def finished_content(job: Job, save: bool) -> list[Any]:
        """Build the result for a finished job. Safe to call more than once: a job that was already
        delivered (for example by a call whose client timed out) returns the same paths or handles."""
        if job.state == "error":
            raise ComfyError(job.error or "generation failed")
        if job.state == "cancelled":
            raise ComfyError("the job was cancelled")
        if job.media == "video":
            return finished_video(job, save)
        if job.previews is None:
            if not job.results:
                raise ComfyError("the job finished without images" if job.finished else f"the job is still {job.state}")
            job.previews = [preview_jpeg(png, settings.preview_px) for png in job.results]
            job.dims = dimensions(job.results[0])
        params = job.params
        count = len(job.previews)
        width, height = job.dims
        run_time = (job.finished or time.monotonic()) - (job.started or job.created)
        head = (
            f"{params['model']} · {count} image{'s' if count > 1 else ''} · {width}×{height} · seed {params['seed']}"
            f" · {params['steps']} steps · cfg {params['cfg']} · {run_time:.1f} s · on {params.get('server', '?')}"
        )
        lines = [head]
        mode = delivery(save)
        if job.handles is not None and mode != "handle":
            mode = "handle"  # bytes were already handed off as downloads
        if mode == "handle":
            if job.handles is None:
                job.handles = [
                    downloads.issue(png, output_name(params["seed"], i, count), "image/png") for i, png in enumerate(job.results)
                ]
                job.results = None  # full-size bytes now live only in the download store
            lines += handle_lines(job)
        elif mode == "file":
            if job.saved is None:
                job.saved = [str(save_png(png, save_dir(), params["seed"], i, count)) for i, png in enumerate(job.results)]
            lines += [f"saved: {path}" for path in job.saved]
        else:
            lines += [f"image {i + 1} png_base64: {base64.b64encode(png).decode()}" for i, png in enumerate(job.results or [])]
        content: list[Any] = ["\n".join(lines)]
        content += [Image(data=jpeg, format="jpeg") for jpeg in job.previews]
        return content

    def finished_video(job: Job, save: bool) -> list[Any]:
        if not job.files and not job.saved and not job.handles:
            raise ComfyError("the job finished without a video" if job.finished else f"the job is still {job.state}")
        params = job.params
        run_time = (job.finished or time.monotonic()) - (job.started or job.created)
        head = (
            f"{params['model']} · {params['mode']} · {params['width']}×{params['height']} · {params['seconds']} s · seed {params['seed']}"
            f" · {params['steps']} steps{' (draft)' if params.get('draft') else ''} · {run_time:.1f} s · on {params.get('server', '?')}"
        )
        if params.get("accel"):
            head += " · accel: " + ", ".join(params["accel"])
        lines = [head]
        lines += [f"note: {note}" for note in params.get("notes", [])]
        mode = delivery(save)
        if job.handles is not None:
            mode = "handle"
        elif job.saved is not None and mode != "file":
            mode = "file"  # bytes already on disk
        if mode == "handle":
            if job.handles is None:
                count = len(job.files)
                job.handles = [
                    downloads.issue(data, output_name(params["seed"], i, count, ext=_ext(name)), "video/mp4" if _ext(name) == ".mp4" else "application/octet-stream")
                    for i, (name, data) in enumerate(job.files)
                ]
                job.files = None
            lines += handle_lines(job)
        elif mode == "file":
            if job.saved is None:
                job.saved = [str(save_bytes(data, save_dir(), params["seed"], i, len(job.files), _ext(name))) for i, (name, data) in enumerate(job.files)]
                job.files = None  # bytes are on disk now; keep the paths and the poster
            lines += [f"saved: {path}" for path in job.saved]
        else:
            lines += [f"video {i + 1} {_ext(name).lstrip('.')}_base64: {base64.b64encode(data).decode()}" for i, (name, data) in enumerate(job.files or [])]
        content: list[Any] = ["\n".join(lines)]
        if job.poster:
            content.append(Image(data=preview_jpeg(job.poster, settings.preview_px), format="jpeg"))
        return content

    def pending_content(job: Job) -> str:
        data = job.public()
        data["next"] = "call wait_for_job(job_id) to block until done, or job_status(job_id) to peek; fetch_result(job_id) returns the images"
        return json.dumps(data, indent=2)

    # ---- tools ------------------------------------------------------------

    @mcp.tool(structured_output=False)
    @friendly
    async def generate_image(
        ctx: Context,
        prompt: str,
        model: str | None = None,
        negative: str = "",
        width: int | None = None,
        height: int | None = None,
        aspect: str | None = None,
        seed: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        count: int = 1,
        save: bool = True,
    ) -> list[Any]:
        """Generate new image(s) from a text prompt on the current server.

        model: omit for the current server's default image model (list_models shows what it offers,
        e.g. "minimax_h3_image" or "qwen21").
        Canvas: give width and height (multiples of 32, default 1024×1024) or an aspect preset:
        square, landscape (1344×768), portrait (768×1344), wide (1536×640), tall (640×1536).
        seed: omit for random; the seed used is always returned so a result can be reproduced.
        steps / cfg: omit for the model's defaults. count 1-4 images in one run.
        save=true writes full-size PNGs to the working folder (or the configured fallback folder) and
        returns their paths plus a small preview of each.
        Blocks until done. If it returns JSON with a job_id, the server was busy: use wait_for_job(job_id).
        """
        rt = current(ctx)
        key, recipe, opts = resolve(rt, model, "image")
        steps = steps or opts.steps
        cfg = opts.cfg if cfg is None else cfg
        _clamp_sampling(steps, cfg, count)
        if not prompt.strip():
            raise ValueError("prompt is required")
        w, h = recipe.canvas(width, height, aspect=aspect, max_pixels=opts.max_pixels)
        await ensure_ready(rt, key)
        chosen = _seed(seed)
        graph = recipe.text_graph(opts, prompt=prompt, negative=negative, width=w, height=h, seed=chosen, steps=steps, cfg=cfg, count=count)
        params = {"model": recipe.NAME, "model_key": key, "seed": chosen, "width": w, "height": h, "steps": steps, "cfg": cfg, "count": count}
        job = start_job(rt, "generate", params, graph, count, recipe.SAVE_NODE)
        if await await_job(ctx, job, settings.max_wait):
            return finished_content(job, save)
        return [pending_content(job)]

    @mcp.tool(structured_output=False)
    @friendly
    async def edit_image(
        ctx: Context,
        instruction: str = "",
        images: list[str] | None = None,
        prompt: str = "",
        reference_images: list[str] | None = None,
        model: str | None = None,
        negative: str = "",
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        count: int = 1,
        save: bool = True,
    ) -> list[Any]:
        """Edit one image, or compose a new image from 2-4 reference images, on the current server.

        model: omit for the current server's default image model.
        (`prompt` and `reference_images` are accepted as aliases for `instruction` and `images`.)
        images: 1-4 local file paths (or data:/base64 strings). ORDER MATTERS: the first image is the
        picture being edited and sets the output canvas (unless width/height are given).
        MiniMax H3 Image: refer to the references as <Picture 1> ... <Picture 4> in the instruction.
        Qwen Image 2.1: use <image1>, <image2>; for placing a subject into a scene put the subject first.
        Start the instruction with the operation ("Change the jacket in <Picture 1> to red") and say what
        must stay the same. Other parameters and the return value match generate_image.
        """
        rt = current(ctx)
        instruction = instruction or prompt
        images = images or reference_images or []
        key, recipe, opts = resolve(rt, model, "image")
        steps = steps or opts.steps
        cfg = opts.cfg if cfg is None else cfg
        _clamp_sampling(steps, cfg, count)
        if not instruction.strip():
            raise ValueError("instruction is required")
        if not images:
            raise ValueError("at least one reference image is required")
        if len(images) > recipe.MAX_REFERENCES:
            raise ValueError(f"at most {recipe.MAX_REFERENCES} reference images for {recipe.NAME}")
        await ensure_ready(rt, key)
        loaded = [await asyncio.to_thread(load_input, item) for item in images]
        first_w, first_h = loaded[0][1], loaded[0][2]
        w, h = recipe.canvas(width, height, aspect=None, max_pixels=opts.max_pixels, fallback=(first_w, first_h))
        references = []
        tokens: list[str] = []
        try:
            for png, rw, rh in loaded:
                token = await rt.client.upload_temp(png)
                tokens.append(token)
                references.append(recipe.Reference(token, rw, rh))
        except Exception:
            for token in tokens:
                await rt.client.scrub_temp(token)
            raise
        chosen = _seed(seed)
        graph = recipe.edit_graph(
            opts, instruction=instruction, negative=negative, references=references, width=w, height=h, seed=chosen, steps=steps, cfg=cfg, count=count
        )
        params = {"model": recipe.NAME, "model_key": key, "seed": chosen, "width": w, "height": h, "steps": steps, "cfg": cfg, "count": count, "references": len(references)}
        job = start_job(rt, "edit", params, graph, count, recipe.SAVE_NODE, temp_tokens=tokens)
        if await await_job(ctx, job, settings.max_wait):
            return finished_content(job, save)
        return [pending_content(job)]

    @mcp.tool(structured_output=False)
    @friendly
    async def generate_video(
        ctx: Context,
        prompt: str,
        model: str | None = None,
        mode: str = "t2v",
        images: list[str] | None = None,
        audio: str | None = None,
        seconds: float = 5.0,
        orientation: str = "landscape",
        draft: bool = False,
        seed: int | None = None,
        steps: int | None = None,
        save: bool = True,
        wait: float = 0.0,
    ) -> list[Any]:
        """Generate a short video clip with sound on the current server. ASYNC: returns a job_id
        immediately; then call wait_for_job(job_id, timeout=600) or job_status(job_id).

        mode: "t2v" text only; "i2v" images=[first frame] or [first, last]; "r2v" images=1-3 references
        of a subject/style (not a starting frame); "refav" references plus audio=<clip path> to follow.
        seconds: 5-15, snapped to the model's frame grid (the effective length is returned).
        orientation: "landscape" (1280×704) or "portrait" (704×1280).
        draft=true: a faster preview rendered at a smaller canvas (how much faster depends on the
        server); reuse the seed for the final. steps: override the server's step count.
        save=true writes the MP4 to the working folder; the result carries the path and a first-frame
        preview. wait>0 blocks up to that many seconds before returning the job_id.
        """
        rt = current(ctx)
        if not prompt.strip():
            raise ValueError("prompt is required")
        if not 1 <= seconds <= settings.max_video_seconds:
            raise ValueError(f"seconds must be between 1 and {settings.max_video_seconds:g}")
        if steps is not None and not 1 <= steps <= 60:
            raise ValueError("steps must be between 1 and 60")
        key, recipe, opts = resolve(rt, model, "video")
        mode = mode.strip().lower()
        await ensure_ready(rt, key)
        temp_tokens: list[str] = []
        try:
            references = []
            for item in images or []:
                png, w, h = await asyncio.to_thread(load_input, item)
                token = await rt.client.upload_temp(png)
                temp_tokens.append(token)
                references.append(recipe.Reference(token, w, h))
            audio_token = None
            if audio:
                data, suffix = await asyncio.to_thread(load_audio_input, audio)
                audio_token = await rt.client.upload_temp(data, suffix, "application/octet-stream")
                temp_tokens.append(audio_token)
            chosen = _seed(seed)
            graph, frame_count = recipe.graph(
                opts, prompt=prompt, mode=mode, images=references, audio_token=audio_token,
                seconds=seconds, orientation=orientation, draft=draft, seed=chosen, steps=steps, accel=opts,
            )
        except Exception:
            for token in temp_tokens:
                await rt.client.scrub_temp(token)
            raise
        notes = await adapt_to_schema(rt, graph, recipe.PATCH_NODES)
        width, height = recipe.output_canvas(opts, orientation, draft)
        params = {
            "model": recipe.NAME, "model_key": key, "mode": mode, "seed": chosen, "width": width, "height": height,
            "seconds": recipe.seconds_for(frame_count), "frames": frame_count, "steps": graph["10"]["inputs"]["steps"],
            "draft": draft, "references": len(references), "audio": bool(audio_token),
            "accel": recipe.accel_summary(opts, draft), "notes": notes,
        }
        prefix = graph[recipe.VIDEO_NODE]["inputs"]["filename_prefix"]
        job = start_job(
            rt, "video", params, graph, 1, recipe.POSTER_NODE, temp_tokens=temp_tokens, media="video",
            history_node=recipe.VIDEO_NODE, sweep_prefix=prefix,
        )
        if wait > 0 and await await_job(ctx, job, wait):
            return finished_content(job, save)
        return [pending_content(job)]

    @mcp.tool()
    @friendly
    async def use_server(ctx: Context, server: str) -> dict[str, Any]:
        """Switch this session to another configured ComfyUI server, by name or id (see server_status).
        The switch lasts for this session only; new sessions start on the default server. If the server
        does not answer, nothing changes and the reply says so."""
        target = pool.find(server)
        here = current(ctx)
        stats = await target.client.probe()
        if stats is None:
            return {
                "switched": False,
                "message": f"{target.cfg.name} ({target.cfg.url}) is not reachable; still using {here.cfg.name}.",
                "current_server": here.cfg.name,
            }
        pool.set_active(_session(ctx), target)
        return {
            "switched": True,
            "current_server": target.cfg.name,
            "url": target.cfg.url,
            "comfyui_version": stats.get("system", {}).get("comfyui_version"),
            "models": {key: MODELS[key].NAME for key in target.cfg.models},
            "default_image_model": target.cfg.default_image_model,
            "default_video_model": target.cfg.default_video_model,
        }

    @mcp.tool()
    @friendly
    async def server_status(ctx: Context) -> dict[str, Any]:
        """All configured ComfyUI servers (reachable or not, which one this session uses), plus the current
        server's version, memory, queue (this MCP always queues behind other people's jobs), our active
        jobs and the folder results are saved to."""
        here = current(ctx)
        probes = await asyncio.gather(*(rt.client.probe() for rt in pool.runtimes.values()))
        servers = []
        for rt, stats in zip(pool.runtimes.values(), probes):
            servers.append(
                {
                    "name": rt.cfg.name,
                    "id": rt.cfg.id,
                    "url": rt.cfg.url,
                    "current": rt is here,
                    "default": rt.cfg.id == settings.default_server,
                    "reachable": stats is not None,
                    "comfyui_version": (stats or {}).get("system", {}).get("comfyui_version"),
                    "models": list(rt.cfg.models),
                }
            )
        result: dict[str, Any] = {"current_server": here.cfg.name, "servers": servers, "save_folder": save_folder_note()}
        if any(s["current"] and s["reachable"] for s in servers):
            status = await here.client.status()
            ours = {job.prompt_id for job in registry.active() if job.prompt_id}
            running = status.pop("running_prompt_ids", [])
            pending = status.pop("pending_prompt_ids", [])
            status["foreign_job_running"] = any(pid not in ours for pid in running)
            status["foreign_jobs_pending"] = sum(1 for pid in pending if pid not in ours)
            result["current"] = status
        else:
            result["current"] = {"reachable": False, "message": f"{here.cfg.name} ({here.cfg.url}) is not reachable"}
        result["our_active_jobs"] = [job.public() for job in registry.active()]
        return result

    async def models_report(rt: ServerRuntime) -> dict[str, Any]:
        if await rt.client.probe() is None:
            return {"server": rt.cfg.name, "reachable": False, "message": f"{rt.cfg.name} ({rt.cfg.url}) is not reachable"}
        report: dict[str, Any] = {"server": rt.cfg.name, "reachable": True, "image_models": {}, "video_models": {}}
        for key in rt.cfg.models:
            recipe, opts = MODELS[key], rt.cfg.options(key)
            files, nodes = await missing_for(rt, key)
            entry: dict[str, Any] = {
                "name": recipe.NAME,
                "default": key == getattr(rt.cfg, f"default_{recipe.MEDIA}_model"),
                "ready": not files and not nodes,
                "missing_files": files,
                "missing_nodes": nodes,
            }
            if recipe.MEDIA == "image":
                entry["supports"] = ["generate_image", "edit_image"]
                entry["max_references"] = recipe.MAX_REFERENCES
            else:
                entry["supports"] = ["generate_video"]
                entry["modes"] = list(recipe.MODES)
                entry["accel"] = sorted(set(recipe.accel_summary(opts, False) + recipe.accel_summary(opts, True)))
            report[f"{recipe.MEDIA}_models"][key] = entry
        unets, clips, vaes, loras = await asyncio.gather(
            rt.client.loader_choices("UNETLoader", "unet_name"),
            rt.client.loader_choices("CLIPLoader", "clip_name"),
            rt.client.loader_choices("VAELoader", "vae_name"),
            rt.client.loader_choices("LoraLoader", "lora_name"),
        )
        report["installed"] = {"diffusion_models": unets, "text_encoders": clips, "vaes": vaes, "loras": loras}
        report["other_servers"] = [other.cfg.name for other in pool.runtimes.values() if other is not rt]
        return report

    @mcp.tool()
    @friendly
    async def list_models(ctx: Context) -> dict[str, Any]:
        """The image and video models the current server offers (keys for the `model` parameter), with
        their readiness and anything missing, plus every file ComfyUI there lists."""
        return await models_report(current(ctx))

    @mcp.tool()
    @friendly
    async def job_status(job_id: str) -> dict[str, Any]:
        """Peek at a job returned by generate_image/edit_image/generate_video without waiting."""
        return registry.get(job_id).public()

    @mcp.tool(structured_output=False)
    @friendly
    async def wait_for_job(ctx: Context, job_id: str, timeout: float = 120.0, save: bool = True) -> list[Any]:
        """Block up to `timeout` seconds for a job to finish. Returns the result (preview + saved path)
        when done, or the job status JSON if still running. Video jobs take minutes: use timeout=600."""
        job = registry.get(job_id)
        if await await_job(ctx, job, timeout):
            return finished_content(job, save)
        return [pending_content(job)]

    @mcp.tool(structured_output=False)
    @friendly
    async def fetch_result(job_id: str, save: bool = True) -> list[Any]:
        """Return the result of a finished job (preview + saved path). Works again for a job that was already
        delivered, returning the same paths. Fails if the job is not done yet."""
        job = registry.get(job_id)
        if job.state in ("queued", "running"):
            raise ComfyError(f"job {job_id} is still {job.state}: {job.message}")
        return finished_content(job, save)

    @mcp.tool()
    @friendly
    async def cancel_job(job_id: str) -> dict[str, Any]:
        """Cancel one of this MCP's own jobs: removes it from its server's queue or interrupts it if running."""
        job = await registry.cancel(job_id)
        return job.public()

    # ---- prompts + resource ----------------------------------------------

    def guidance(media: str, model: str | None) -> str:
        if model:
            return find_model(model.strip().lower(), media).GUIDANCE
        pool_models = IMAGE_MODELS if media == "image" else VIDEO_MODELS
        return "\n\n".join(recipe.GUIDANCE for recipe in pool_models.values())

    @mcp.prompt(name="image_prompt_guidance", description="How to write prompts and edit instructions for the image models")
    def image_prompt_guidance(model: str | None = None) -> str:
        return guidance("image", model)

    @mcp.prompt(name="video_prompt_guidance", description="How to write prompts for the video models")
    def video_prompt_guidance(model: str | None = None) -> str:
        return guidance("video", model)

    @mcp.resource("comfyui://models", name="models", description="Live model inventory of the default ComfyUI server", mime_type="application/json")
    async def models_resource() -> str:
        return json.dumps(await models_report(pool.default), indent=2)

    mcp.comfy_downloads = downloads  # served by http.py at GET /dl/<handle>
    return mcp
