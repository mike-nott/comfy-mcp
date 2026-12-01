# Architecture

comfy-mcp is a thin MCP server in front of one or more ComfyUI servers you already run. It knows a handful of hard-coded graphs, exposes them as tools with plain parameters, routes each session to its current server, and takes care not to leave anything behind on the ComfyUI host.

## Modules

| Module | Role |
|---|---|
| `cli.py` | Entry point. `comfy-mcp` (stdio), `comfy-mcp --http`, `comfy-mcp init`, `comfy-mcp check`. |
| `config.py` | Settings: defaults < TOML file < environment. Named servers (`ServerConfig`), each with its URL, cleanup mode, `free_after`, default models and per-model `Options`; loads the 0.2.x single-server layout as one server. Never writes except in `init`. |
| `servers.py` | One `ComfyClient` and readiness cache per server, and the current server of each MCP session (default at start, changed by `use_server`, never persisted). |
| `server.py` | Builds the `MCPServer`: tools, the `image_prompt_guidance` prompt, the `comfyui://models` resource. |
| `comfy.py` | ComfyUI client: HTTP calls, quick reachability probe, websocket result streaming, temp uploads, temp removal (delete when the server is local, blank over HTTP when remote), history deletion, model unloading. |
| `recipes/__init__.py` | One registry of models keyed by the `model` parameter (`MODELS`), with `IMAGE_MODELS` / `VIDEO_MODELS` views by media type. |
| `recipes/minimax_h3_image.py` | MiniMax H3 Image graphs (text-to-image, edit with up to 4 references), options, prompt guidance. |
| `recipes/qwen21.py` | Qwen Image 2.1 graphs (text-to-image, reference edit/compose), canvas rules, options, prompt guidance. |
| `recipes/minimax_h3.py` | MiniMax H3 video graphs (t2v, i2v, r2v, refav), per-server profile (turbo LoRA, fused or none; sigma shift; acceleration chain; draft canvas), frame grid, prompt guidance. |
| `images.py` | Input decoding (path, `data:` URL, base64), JPEG previews, output folder resolution (working folder, fallback, override), naming and saving. |
| `jobs.py` | In-memory job registry for calls that outlast `max_wait`; each job records the server it runs on. |
| `downloads.py` | In-memory store for full-size results handed out as download handles; nothing on disk. |
| `http.py` | Streamable HTTP transport and the `/dl/` download route, both behind a static bearer token. |

## One call, end to end

1. The tool takes the session's current server, resolves `model` (default: that server's default for the media type) to a recipe module and that server's `Options` for it, and checks once a minute that the server answers and lists the recipe's `required_files` and `all_required_nodes`. It validates parameters and resolves the canvas (multiples of 32, capped by the model's `max_pixels`). A seed is chosen if none was given.
2. For `edit_image`, each reference is decoded locally, re-encoded as PNG without metadata, and uploaded to ComfyUI with `type=temp` under a random name. The graph refers to it as `name [temp]`.
3. A fresh `client_id` is generated and a websocket is opened to `/ws?clientId=…` **before** the prompt is submitted, so every message and binary frame for this prompt is routed to us.
4. `POST /prompt` submits the graph. The output node is `SaveImageWebsocket`, which emits each finished image as a binary frame (8-byte header: event type, image format, then PNG bytes) instead of writing a file.
5. The websocket loop relays `status`/`progress` events as MCP progress notifications, reports the queue position while waiting behind other jobs, and collects PNG frames while the save node is executing. Sampler previews arrive on the same channel as JPEG and are ignored.
6. When the prompt finishes, `POST /history {"delete": [prompt_id]}` removes it from ComfyUI's in-memory history, and each temp reference is removed: deleted from disk when the server has a `temp_dir` (ComfyUI on this machine; only paths inside that folder are ever touched), otherwise overwritten with a 1×1 blank PNG over HTTP (ComfyUI has no delete endpoint; the blanks disappear on its next restart). If the server's `free_after` lists the job's media, `POST /free` unloads its models unless another of our jobs is still running there.
7. Full-size PNGs are written to the working folder of the app that started comfy-mcp (or `fallback_output_dir` when that is `~` or `/`, or a fixed `output_dir`), or, under `save_policy = "never"` (and for `save=false` in HTTP mode), moved into an in-memory download store and returned as `download: comfy://result/<handle>` lines that the client fetches with its bearer token from `GET /dl/<handle>` (`downloads.py`, served by `http.py`). The tool result is one text block (paths or handles, seed, size, timing) followed by one JPEG preview per image.

If the call outlasts `max_wait`, the job keeps running in the background and the tool returns JSON with a `job_id`. `wait_for_job`, `job_status`, `fetch_result` and `cancel_job` operate on that registry. Results live in memory until fetched or until `job_ttl` expires.

## Video

`generate_video` follows the same steps with two differences. It never blocks by default (renders take minutes), so the caller gets a `job_id` at once. And ComfyUI has no websocket save node for video, so the graph ends in VideoHelperSuite's `VHS_VideoCombine` with `save_output=false`: the MP4 (with the model's audio muxed in) lands in ComfyUI's temp folder, which is inside the container and cleared on restart. When the websocket reports the prompt finished, the client reads the file's name from `/history/{prompt_id}`, downloads it through `/view`, then overwrites every file VideoHelperSuite left (the reported MP4, the video-only intermediate and the first-frame PNG) with a 1×1 blank, and deletes the history entry. A parallel `ImageFromBatch` → `SaveImageWebsocket` branch streams the first frame as the preview so the client needs no video decoder. On a local server the client also sweeps every temp file starting with the job's VideoHelperSuite prefix, so nothing remains even after a failure half-way. After the MP4 is saved locally its bytes are dropped from memory; the saved path and poster stay for the job's TTL so a second delivery works. A job always runs, and is fetched, on the server it started on, even if the session switches server in the meantime.

## Queueing

The server never interrupts or reorders anything. `server_status` reports how many prompts are running or pending and whether any of them belong to another client. Our own prompt's position in `queue_pending` is surfaced in progress messages and in the job status.

## Transports

- **stdio** is the default and what CLI hosts (Claude Code, Codex and others) expect. Nothing is written to stdout except protocol messages; `--debug` prints terse diagnostics to stderr.
- **Streamable HTTP** wraps the SDK's Starlette app in a bearer-token check. Sessions are stateful so clients that track `Mcp-Session-Id` work. DNS-rebinding protection is disabled because the server is meant to be bound to a LAN address behind the token.

## Servers

Each `[servers.<id>]` table becomes a `ServerConfig`; `ServerPool` holds one lazily created client per server. Every MCP session (one over stdio, one per client over HTTP) starts on `default_server`. `use_server` probes the target's `/system_stats` with a short timeout and switches only if it answers; otherwise it reports that the server is down and the session stays where it was. There is no automatic fallback and nothing is persisted.

## Adding a model

Tools are grouped by media type, not by model, so the tool list stays short for small calling models. A model is a module under `recipes/` with `KEY`, `NAME`, `MEDIA`, an `Options` dataclass (file names and tuning, loaded from `[servers.<id>.models.<KEY>]`), `required_files(opts)`, `all_required_nodes(opts)` and `GUIDANCE`. Image models add `canvas`, `text_graph`, `edit_graph`, `SAVE_NODE`, `MAX_REFERENCES` and `Reference` (see `minimax_h3_image.py`); register the module in `MODELS`. It then appears in `list_models` on every server that lists it, and is selectable through the `model` parameter with no tool or config-loader changes.

Video and audio are different media, so they get their own tools (`generate_video`, later `generate_music`). A video recipe also exposes `MODES`, `VIDEO_NODE`, `POSTER_NODE`, `PATCH_NODES`, `frames()`, `canvas()` and `graph()`; the tool checks the required nodes against `/object_info` before submitting so a missing node pack produces a plain message.
