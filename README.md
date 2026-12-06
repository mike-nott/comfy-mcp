# comfy-mcp

An MCP server that turns your own [ComfyUI](https://github.com/comfyanonymous/ComfyUI) machines into private, one-shot media generation for any MCP host. Ask Claude Code, OMP, Codex, the Claude or ChatGPT desktop apps, or a browser chat UI for an image or a short video, and get back a preview plus the full-size file in your working folder, with nothing left behind on the server.

- **Several servers, one tool set.** Configure every ComfyUI you have (a laptop, a GPU box, a second GPU box) with its own models and settings. Each session starts on your default server; say "use the GPU box" and the `use_server` tool switches that session. If a server is down you're told, and nothing changes.
- **Plain parameters, no node graphs:** `generate_image`, `edit_image` (one picture or up to four references), `generate_video` (text, first/last frame, references, references + audio, with sound), plus `server_status`, `list_models`, `use_server` and job tools for long renders.
- **Model-agnostic.** Every generation tool takes a `model` key. Each model is a small self-contained recipe; each server says which models it offers and with which files. Bundled: **MiniMax H3 Image** (`minimax_h3_image`), **Qwen Image 2.1** (`qwen21`) and **MiniMax H3** video with sound (`minimax_h3`).
- **Private by construction.** Images stream back over the websocket and are never written on the server. Video and reference uploads pass through ComfyUI's temp folder and are removed as soon as the job ends: deleted outright when ComfyUI runs on the same machine, overwritten with a blank when it runs elsewhere. History entries are deleted; this server keeps no logs, cache or transcripts.
- **Polite on shared machines.** Always queues behind other people's ComfyUI jobs and reports its position; can unload models after each job so a co-resident LLM gets its memory back.
- stdio for local hosts; optional Streamable HTTP with a bearer token for browser chat UIs, with private download links for full-size files.

## Requirements

- One or more ComfyUI servers, version 0.36 or later, reachable over HTTP, each with the files for the models you configure on it. `list_models` tells you what is ready and what is missing.
  - **MiniMax H3 Image:** the H3 Image diffusion model, the Qwen3-VL 32B H3 text encoder and the H3 Image VAE, and a ComfyUI recent enough to have the `MiniMaxH3ImageConditioning` node.
  - **Qwen Image 2.1:** the diffusion model, its Qwen3-VL 8B text encoder and the 2.1 VAE (Comfy-Org's INT8 names are the defaults).
  - **MiniMax H3 video:** the fl2va and ref2va diffusion models (or a fused turbo checkpoint), the Qwen3-VL 32B H3 encoder, the video and audio VAEs, and the [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) node pack. Its Video Combine node is the only common node that writes a video to ComfyUI's temp folder instead of its output folder, which is what lets comfy-mcp leave nothing behind.
  - The `SaveImageWebsocket` node that ships with ComfyUI (`custom_nodes/websocket_image_save.py`).
- [uv](https://docs.astral.sh/uv/) on the machine that runs comfy-mcp. Python 3.12+ is fetched automatically.

## Install

```bash
uv tool install git+https://github.com/mike-nott/comfy-mcp
comfy-mcp init      # writes ~/.config/comfy-mcp/config.toml with one local server to edit
comfy-mcp check     # lists your servers and whether each one answers
```

Upgrade with `uv tool upgrade comfy-mcp`. Every release bumps the version, which is what makes that command fetch the new code.

## Configure servers and models

`~/.config/comfy-mcp/config.toml` (or `--config PATH`, or `$COMFY_MCP_CONFIG`). A complete, commented example with every option is in [`config.example.toml`](config.example.toml). The shape:

```toml
default_server = "laptop"                    # every session starts here
fallback_output_dir = "~/Pictures/ComfyUI"   # see "Where files are saved"

[servers.laptop]                             # a ComfyUI on this machine
name = "Laptop"
url = "http://127.0.0.1:8188"
temp_dir = "~/ComfyUI/temp"                  # local: comfy-mcp deletes its temp files here
free_after = ["image", "video"]              # unload ComfyUI's models after these jobs
default_image_model = "minimax_h3_image"
default_video_model = "minimax_h3"
[servers.laptop.models.minimax_h3_image]     # empty table = default file names and settings
[servers.laptop.models.minimax_h3]
turbo = "fused"                              # this server has a fused turbo checkpoint
diffusion_model = "your_fused_h3_checkpoint.safetensors"
sigma_shift_video = 12.0
final_steps = 4
sol_attn = false                             # CUDA-only acceleration packs are not installed here
sage_patch = false
first_block_cache = false

[servers.gpu-box]                            # a remote NVIDIA server
name = "GPU box"
url = "http://192.0.2.10:8188"               # no temp_dir: temp files are blanked over HTTP
free_after = ["video"]
default_image_model = "qwen21"
[servers.gpu-box.models.qwen21]
[servers.gpu-box.models.minimax_h3]          # defaults: base models, turbo LoRA drafts, Sage + Sol-Attn + FirstBlockCache
```

- A server offers only the models listed under it. Any model key left out of a model's table keeps its default; an unknown key is an error, so typos are caught.
- `name` is what you say to switch ("use the GPU box"); the table name (`gpu-box`) works too. Matching ignores case, spaces and punctuation.
- Configs from 0.2.x (a single `comfyui_url` with top-level `[qwen21]` / `[minimax_h3]` tables) still load, as one server called "Default".
- Environment overrides: `COMFYUI_URL` (the default server's URL), `COMFY_MCP_OUTPUT_DIR`, `COMFY_MCP_SAVE_POLICY`, `COMFY_MCP_MAX_WAIT`, `COMFY_MCP_HTTP_TOKEN`.
- comfy-mcp does not need a ComfyUI on its own machine. A config can list only remote servers, and the default can be one that is often switched off: comfy-mcp still starts, `server_status` shows the server as not reachable, and generation calls say so until it is back or the session switches.

## Reaching ComfyUI on another machine

ComfyUI listens on `127.0.0.1` only unless told otherwise, so a ComfyUI that comfy-mcp reaches over the network needs three things on its own machine:

1. **Listen on the network.** Start ComfyUI with `--listen 0.0.0.0` (or `--listen <its LAN address>`); the port stays 8188 unless you pass `--port`. With the Windows portable build, add `--listen 0.0.0.0` to the line in `run_nvidia_gpu.bat`; with ComfyUI Desktop, set the listen address in its server settings.
2. **Open the port in the firewall**, ideally only to your local network:
   - Windows (PowerShell as administrator): `New-NetFirewallRule -DisplayName "ComfyUI" -Direction Inbound -Protocol TCP -LocalPort 8188 -Action Allow -Profile Private`
   - Linux with ufw: `sudo ufw allow from 192.168.0.0/16 to any port 8188 proto tcp` (use your own network's range)
3. **ComfyUI inside WSL2:** WSL's default NAT networking hides the port from other machines. Either switch WSL to mirrored networking (`networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig`, then `wsl --shutdown`) and allow the port through the Hyper-V firewall (`New-NetFirewallHyperVRule -Name ComfyUI -DisplayName "ComfyUI" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8188`), or forward the port from Windows with `netsh interface portproxy add v4tov4 listenport=8188 listenaddress=0.0.0.0 connectport=8188 connectaddress=<WSL address>` (the WSL address can change when WSL restarts).

Check from the machine that runs comfy-mcp with `curl http://<comfyui-host>:8188/system_stats` or `comfy-mcp check`.

ComfyUI has no login of its own: anyone who can reach the port can run jobs, upload files and read its output folder. Open it to a trusted home or office network only, never forward it from the internet, and narrow the firewall rule to the machines that run comfy-mcp if you can.

## Add to a host

**Claude Code**

```bash
claude mcp add --scope user comfy-mcp -- comfy-mcp
```

**OMP** (`~/.omp/agent/mcp.json`), and any other stdio host such as Cursor or LM Studio:

```json
{ "mcpServers": { "comfy-mcp": { "command": "comfy-mcp", "args": [], "timeout": 180000 } } }
```

**Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.comfy-mcp]
command = "comfy-mcp"
```

**Desktop apps** that support local (stdio) MCP servers, such as the Claude desktop app: add comfy-mcp with the command `comfy-mcp` in the app's MCP settings. Desktop apps have no project folder, so results go to `fallback_output_dir`. For apps that only accept remote MCP servers, use HTTP mode below.

**Streamable HTTP clients** (browser chat UIs such as [Local Chat](https://github.com/mike-nott/local-chat)): point the client at `http://<host>:8765/mcp` with `Authorization: Bearer <token>`. To try it in a terminal:

```bash
COMFY_MCP_HTTP_TOKEN=$(openssl rand -hex 24) comfy-mcp --http   # or set [http] token in the config
```

To keep it running, see [Run in HTTP mode as a service](#run-in-http-mode-as-a-service). Over HTTP each MCP session has its own current server, starting on the default.

## Switching servers

| You say | What happens |
|---|---|
| "which ComfyUI servers are there?" | `server_status` lists every configured server, whether it answers, which one this session uses and which is the default. |
| "use the GPU box" | `use_server` checks the server answers, switches this session to it and lists the models it offers. |
| "use the GPU box" while it is off | Nothing changes: "GPU box (http://…) is not reachable; still using Laptop". |
| a new session | Starts on `default_server` again. Switches are never remembered. |

A job always finishes on the server it started on, even if the session switches in the meantime; `wait_for_job` and `fetch_result` follow it there. Every result says which server rendered it (`· on Laptop`).

For client authors: a client that wants its own server picker can read `servers[]` (`id`, `name`, `current`, `default`, `reachable`) from `server_status` and call `use_server({"server": id})` for its MCP session. A failed switch returns `"switched": false` and leaves `current` where it was.

## Where files are saved

Full-size results are saved in the **working folder** of the app that started comfy-mcp, so in Claude Code or OMP they land in the project you are working in. When that folder is your home folder or the disk root, which is what the desktop apps use, or isn't writable, they go to `fallback_output_dir` (`~/Pictures/ComfyUI` by default). Set `output_dir` to send everything to one fixed folder instead. `server_status` shows where the current session saves. File names are `<date>-<time>-<seed>.png` or `.mp4`.

`save=false` on a call returns the full file as base64 in the text instead of writing it. `save_policy` makes either choice permanent for a whole instance: `"always"` writes every result, `"never"` never writes anything and hands out download links instead (below).

### Delivering files to a browser user (HTTP mode)

When comfy-mcp runs on a server for a browser chat UI, the working folder is on the wrong machine. Set `save_policy = "never"` on that instance: nothing is written to disk, and each full-size file comes back as a line of its own:

```
download: comfy://result/<handle>.png
```

The client's backend fetches it with the same bearer token as `/mcp`:

```
GET http://<host>:8765/dl/<handle>.png
Authorization: Bearer <token>
```

The file streams from memory with the right `Content-Type`, `Content-Disposition: attachment; filename="<date>-<time>-<seed>.<ext>"` and `Cache-Control: no-store`. A handle stays fetchable until 60 s after its first complete download (a retry window) or until `job_ttl`, whichever comes first; `HEAD` and aborted transfers do not use it up. Fetching the same job again returns the same handle, or a note that it was already downloaded, plus the preview. Clients should strip `download:` lines before passing results to the model. In HTTP mode `save=false` also returns handles instead of base64.

## Run in HTTP mode as a service

For a browser chat UI, or any client that only speaks Streamable HTTP, run comfy-mcp as a background service. Each machine that runs such a client runs its own instance, with its own config and token, and the client talks to the instance on its own machine. A machine without a GPU or ComfyUI can run one too, with only remote servers in its config (see [Reaching ComfyUI on another machine](#reaching-comfyui-on-another-machine)).

The steps below work as written on Linux (systemd) and macOS (launchd).

**1. Install uv and comfy-mcp**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # skip if uv is installed; puts it in ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"                 # or open a new shell
uv tool install git+https://github.com/mike-nott/comfy-mcp
```

**2. Write the HTTP instance's config and token**

The service gets a config file of its own, so any stdio comfy-mcp on the same machine (Claude Code, OMP) keeps saving files to your working folder as before. Replace the servers with yours (`192.0.2.x` are placeholders); the model tables are explained in [Configure servers and models](#configure-servers-and-models).

```bash
mkdir -p ~/.config/comfy-mcp
TOKEN=$(openssl rand -hex 24)
cat > ~/.config/comfy-mcp/http.toml <<EOF
default_server = "gpu-box"
save_policy = "never"      # nothing written to disk; clients fetch full-size files with download links

[servers.gpu-box]
name = "GPU box"
url = "http://192.0.2.10:8188"
free_after = ["video"]
default_image_model = "qwen21"
default_video_model = "minimax_h3"
[servers.gpu-box.models.qwen21]
[servers.gpu-box.models.minimax_h3]

[servers.second-gpu]
name = "Second GPU"
url = "http://192.0.2.11:8188"
free_after = ["video"]
default_image_model = "qwen21"
[servers.second-gpu.models.qwen21]

[http]
host = "127.0.0.1"         # clients on this machine only; 0.0.0.0 accepts other machines
port = 8765
token = "$TOKEN"
EOF
chmod 600 ~/.config/comfy-mcp/http.toml
echo "$TOKEN"              # the client asks for this once
comfy-mcp --config ~/.config/comfy-mcp/http.toml check
```

`check` lists each server and whether it answers. It exits with status 2 while the default server is off, which is fine: the service starts anyway and reports the server as not reachable until it is back. If ComfyUI also runs on this machine, add it as a server with `temp_dir` set, like the laptop in the configuration example.

**3a. Start at boot on Linux (systemd)**

```bash
sudo tee /etc/systemd/system/comfy-mcp.service >/dev/null <<EOF
[Unit]
Description=comfy-mcp (MCP over HTTP)
Wants=network-online.target
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$HOME
ExecStart=$HOME/.local/bin/comfy-mcp --config $HOME/.config/comfy-mcp/http.toml --http
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now comfy-mcp
systemctl status comfy-mcp --no-pager
```

Diagnostics: `journalctl -u comfy-mcp`. Only warnings are logged; add `--debug` to `ExecStart` for terse diagnostics.

**3b. Start at login on macOS (launchd)**

```bash
cat > ~/Library/LaunchAgents/local.comfy-mcp-http.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.comfy-mcp-http</string>
  <key>ProgramArguments</key><array>
    <string>$HOME/.local/bin/comfy-mcp</string>
    <string>--config</string><string>$HOME/.config/comfy-mcp/http.toml</string>
    <string>--http</string>
  </array>
  <key>WorkingDirectory</key><string>$HOME</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/comfy-mcp-http.log</string>
</dict></plist>
EOF
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.comfy-mcp-http.plist
```

A LaunchAgent starts when you log in; with automatic login enabled that is at boot.

**4. Check it and connect the client**

```bash
curl -i http://127.0.0.1:8765/mcp     # 401 with "WWW-Authenticate: Bearer": running and asking for the token
```

Point the client at `http://127.0.0.1:8765/mcp` with `Authorization: Bearer <token>` (the token printed in step 2). Full-size files arrive as download links: see [Delivering files to a browser user](#delivering-files-to-a-browser-user-http-mode).

**Upgrading:** `uv tool upgrade comfy-mcp`, then `sudo systemctl restart comfy-mcp` (Linux) or `launchctl kickstart -k gui/$(id -u)/local.comfy-mcp-http` (macOS).

## Models

| Key | Model | Tools | Notes |
|---|---|---|---|
| `minimax_h3_image` | MiniMax H3 Image | `generate_image`, `edit_image` | 6 steps, tuned for about 2048×2048 of area; edits with up to 4 references (`<Picture 1>`…`<Picture 4>`; more than one is less tested). |
| `qwen21` | Qwen Image 2.1 | `generate_image`, `edit_image` | 25 steps; up to 4 references (`<image1>`, `<image2>`…). |
| `minimax_h3` | MiniMax H3 video with sound | `generate_video` | Async. Per-server profile: base models with a turbo LoRA for drafts, or a fused turbo checkpoint; optional CUDA acceleration. Needs VideoHelperSuite. |

Adding a model is one recipe module plus its tables in the config; the tools do not change. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Speed

Video is compute-bound in the sampler, so per-server settings decide most of the speed:

- **CUDA servers** with the acceleration node packs: `sage_patch` (node-scoped SageAttention via KJNodes), `sol_attn` (sparse attention via the [Sol-Attn](https://github.com/Saganaki22/ComfyUI-sol-attn) pack, in strict mode so a silent fallback fails loudly) and `first_block_cache` (cross-step caching via [FirstBlockCache](https://github.com/duckyshell/ComfyUI-MiniMaxH3-FirstBlockCache), finals only) are on by default. Drafts use the turbo LoRA at a smaller canvas and are upscaled with a small SPAN model. Measured on a GB10 (5 s clip, 1280×704, 20 steps): 887 s plain, 683 s with the cache, 496 s adding Sol-Attn, 479 s adding Sage; a draft in 197 s.
- **Apple Silicon:** turn the CUDA-only switches off. An attention/INT8 kernel pack such as ComfyUI-AppleSilicon-Optimized accelerates automatically with no extra nodes. With a fused turbo checkpoint (`turbo = "fused"`, 4 steps, `sigma_shift_video = 12`), a 5 s clip took about 2.5 minutes at 832×480 and about 8.5 minutes at 1280×704 on an M5 Max; an H3 Image still about 6 s warm at 1024×1024.
- `draft=true` on `generate_video` renders at `draft_width`×`draft_height`; `steps` overrides the server's step count. Node class names (`fbc_node`, `sol_node`, …) are configurable, and an option a node does not declare is dropped with a note rather than failing the render.

## Host timeouts

Images block until done; video never blocks: `generate_video` returns a `job_id` and `wait_for_job` waits in chunks your host allows. Every MCP host also applies its own timeout to a tool call; if it is shorter than a render the host reports an unknown outcome even though the job completes and the file is saved. Either raise the host's timeout (OMP: `"timeout": 180000` in the server entry) or set `COMFY_MCP_MAX_WAIT` below it in the entry's `env`, so the call returns a `job_id` in time. Nothing is lost either way: `fetch_result` returns an already-delivered job again, and `server_status` lists active jobs.

## Tools

| Tool | What it does |
|---|---|
| `generate_image(prompt, model?, negative?, width?, height?, aspect?, seed?, steps?, cfg?, count?, save?)` | Text to image on the current server. `aspect`: `square`, `landscape`, `portrait`, `wide`, `tall`. `steps`/`cfg` default to the model's settings. |
| `edit_image(instruction, images[], model?, negative?, width?, height?, seed?, steps?, cfg?, count?, save?)` | Edit one picture or compose from up to four. `images` are local paths or base64; the first is the picture being edited and sets the canvas. |
| `generate_video(prompt, model?, mode?, images[]?, audio?, seconds?, orientation?, draft?, seed?, steps?, save?, wait?)` | 5–15 s clip with sound. `mode`: `t2v`, `i2v` (first frame, optional last), `r2v` (1–3 references), `refav` (references + audio). Returns a `job_id`; finish with `wait_for_job(job_id, timeout=600)`. |
| `use_server(server)` | Switch this session to another configured server, if it answers. |
| `server_status()` | Every server (reachable, current, default, version, models), the current server's queue and memory, our active jobs, and the save folder. |
| `list_models()` | The current server's models with readiness and anything missing, plus every file its ComfyUI lists. |
| `job_status(job_id)`, `wait_for_job(job_id, timeout?)`, `fetch_result(job_id)`, `cancel_job(job_id)` | For jobs that outlast `max_wait`, and for all video. |

Every result has a text part (saved paths or download handles, seed, size, timing, server) so text-only clients work, followed by a JPEG preview of each image or of the video's first frame. The `image_prompt_guidance` and `video_prompt_guidance` prompts (optionally per `model`) and the `comfyui://models` resource are also exposed.

## Privacy notes

What this server does:

- Output images travel over the websocket (`SaveImageWebsocket`): no `SaveImage`, nothing in ComfyUI's `output/`.
- Video is written by VideoHelperSuite to ComfyUI's `temp/` folder (never `output/`), fetched once, then removed. Reference images and audio are uploaded to `temp/` under random names (never `input/`) and removed when the job ends, success or failure. On a server with `temp_dir` set (ComfyUI on the same machine) "removed" means deleted, including every file VideoHelperSuite left, and comfy-mcp only ever deletes inside that folder. On a remote server ComfyUI offers no delete call, so each file is overwritten with a 1×1 blank; the blanks vanish when ComfyUI restarts.
- Video files carry no embedded prompt metadata.
- `POST /history {"delete": [prompt_id]}` runs as soon as each prompt finishes.
- With `free_after`, ComfyUI unloads its models after the listed job kinds, so a co-resident LLM gets its memory back.
- With `save_policy = "never"`, full-size results never touch disk on the machine running comfy-mcp: they are held in memory and handed out once through authenticated download links, then dropped.
- No log file, no cache, no persisted job list or server choice. `--debug` prints terse diagnostics to stderr only.

What it cannot control: ComfyUI's own console log records that a prompt ran and how long it took (not its text), and live sampler previews are sent to this client only and discarded.

## Development

```bash
uv sync
uv run pytest                                  # unit tests, no ComfyUI needed
COMFY_MCP_LIVE=1 uv run pytest tests/test_live_default.py -s   # real renders on your default server
COMFY_MCP_LIVE_CUDA=1 COMFYUI_URL=http://<cuda-host>:8188 uv run pytest tests/test_live.py -s   # Qwen + accelerated H3 on a CUDA server
uv run mcp dev src/comfy_mcp/dev.py            # MCP Inspector
```

## Roadmap

MiniMax Music 3 (`generate_music`) through the same job tools; further image, video and audio models as new recipes on the existing tools.

## License

MIT
