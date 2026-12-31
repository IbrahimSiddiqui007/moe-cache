# Coding agents (Hermes Agent, OpenCode, Claude Code, Codex CLI, Pi, OpenClaw, Aider, Qwen Code) on njae

Both agents talk to any OpenAI-compatible server, and llama-server is one. `--agent` sets the launcher up for them, and `connect` writes their config.

```bash
bin/moe-cache-server MODEL.gguf --agent            # context 65536, tool calls, stable model name, warm sessions
python3 bin/moe_cache.py connect opencode --write  # or: connect hermes --write   (add --url http://127.0.0.1:PORT for another port)
```

## Connecting Hermes Agent and OpenCode

Start the server in agent mode (or let on-demand start it when an agent asks), then point the agent at it. One command writes the agent's config; the old config is kept as `.bak`.

```bash
python3 bin/moe_cache.py on-demand /path/to/model.gguf --install-autostart   # loads the model on the first request, unloads it when idle
# or by hand: bin/moe-cache-server /path/to/model.gguf --agent                # context 65536, tool calls, API key, warm sessions
```

### Hermes Agent

| Step | What to do |
|---|---|
| Install | Hermes Agent CLI, or Hermes Desktop on Windows (hermes-agent.nousresearch.com). Windows: add `%LOCALAPPDATA%\hermes\bin` to PATH so `connect` finds `hermes` |
| Connect | `python3 bin/moe_cache.py connect hermes --write` (or the control page's **Connect Hermes** button): provider `custom`, URL, model name, context 65536 and the API key go into Hermes' `config.yaml`. Hermes Desktop reads the same file |
| Use | `hermes chat` (CLI), `hermes dashboard` (web UI), or Hermes Desktop: Settings > Model shows the njae model |
| Measured | Windows desktop, Flash-Next IQ2_XS (68 GB, bigger than RAM), a recorded Hermes bug-fix session: about half the time with njae as with stock llama.cpp, first token about three times sooner (2026-10-27, kit of that day, no benchmark record; numbers: [RESULTS section 60](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-windows-desktop.md) and the [older card page](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/benchmark-card-older.html)) |

### OpenCode

| Step | What to do |
|---|---|
| Install | OpenCode CLI, or OpenCode Desktop (opencode.ai/download) |
| Connect | `python3 bin/moe_cache.py connect opencode --write` (or **Connect OpenCode** on the control page): adds a `njae` provider to `opencode.json` (or `opencode.jsonc`) and selects it; OpenCode Desktop reads the same folder |
| Use | `opencode`, `opencode web`, or OpenCode Desktop; pick `moe-cache/<model>` in the model list |
| Measured | same PC and model, a recorded OpenCode bug-fix session: less than half the time with njae as with stock llama.cpp, first token about three times sooner (same day and kit, no benchmark record; numbers: [RESULTS section 60](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-windows-desktop.md) and the [older card page](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/benchmark-card-older.html)) |

### Other agents

`connect` also writes the config for **Claude Code, Codex CLI, Pi, OpenClaw, Aider and Qwen Code**: `python3 bin/moe_cache.py connect NAME --write` (without `--write` it only prints the settings; the first backup of your config is kept as `.bak`). Checked against the real programs with a small model on 2026-11-03: Codex CLI, Pi, OpenClaw, Aider, OpenCode and Claude Code completed a turn (Claude Code with its settings exported in the shell); Qwen Code read its config but the 1.7B test model returned an empty answer, so it is not proven yet; Hermes was checked on 2026-10-29. Details: [docs/guides/agents.md](agents.md).

**Check it works:** `python3 bin/moe_cache.py connect NAME --check` sends one prompt and one tool call the way that agent does and prints pass/fail per step with the likely fix (wrong key, model name, window too big, tool calls off).

Keep each agent's own context limit below the server's, and set things up before a session: details, desktop apps and on-demand in [docs/guides/agents.md](agents.md).

## More agents: Codex CLI, Pi, OpenClaw, Aider, Qwen Code

**Start an agent without any config file:** `njae launch claude|opencode|codex [--url URL] [-- agent arguments]` starts the agent against the running server and puts the API key only in that agent's environment: Claude Code gets the `ANTHROPIC_*` variables, OpenCode its provider entry in `OPENCODE_CONFIG_CONTENT`, Codex `-c` overrides plus the key in `NJAE_API_KEY` (named by `env_key`). Nothing is written to `.claude/settings.local.json`, `opencode.json` or `config.toml`, and the key is not on the agent's own command line for Claude Code and OpenCode (Codex gets only the variable's name there). Not hidden: `launch ... --api-key KEY` puts it on the launcher's own command line (prefer `LLAMA_API_KEY`), and the agent's child tools (shell commands it runs) inherit the environment, so they can read it; `tests/launch_agent_test.py` scans the home folder and working folder for the key (with fake agents). Checked against the real agents on the laptop 2026-11-24, config acceptance only, no model request: OpenCode's `opencode models njae` lists the model given in `OPENCODE_CONFIG_CONTENT`; `codex exec` with the `-c` overrides starts with provider `njae` and the model (in a temporary `CODEX_HOME`). Claude Code takes the exported variables as already shown in the table below. On Windows the agent is started by the full path `which` finds, so npm `.cmd` shims should work (only a fake shim path is unit-tested; not yet run on Windows; arguments given after `--` go through cmd.exe quoting). `launch --agent` no longer runs `connect claude --write`.

`python3 bin/moe_cache.py connect NAME` prints what it would write; `--write` merges it (`--url` for another port, `--config PATH` for another file). Common rules: the first backup is kept as `.bak` and never replaced (a later connect that finds a changed file also keeps it as `.bak.1`, `.bak.2`, the last five), `connect NAME --undo` puts the first backup back (the file as it was is kept as `.undone`; no server needed), `connect NAME --remove` disconnects the agent: it takes out the njae entries connect wrote and puts back the default model or login type the first `.bak` recorded (later edits and your other settings stay; a Claude Code `ANTHROPIC_BASE_URL` that connect did not write is left alone; `$schema` (OpenCode) and the `.gitignore` line (Claude) stay; the file as it was is kept as `.removed`, `.removed.1` ..., Claude's in the cache folder; Hermes: copy its `.bak` back), `connect claude --write` adds `.claude/settings.local.json` to `.gitignore` of a git project, the file is private (mode 0600, it holds the API key), the key is the stable one from `njae key`, the window the agent is told is the server's context minus 12.5 % headroom (65536 becomes 57344, see "Keep the agent's own context limit below the server's"), every model the endpoint lists is added (on-demand with several models), and a file that is not the expected format is refused and left untouched. The default URL is the on-demand listener's port when `on-demand` has a model. The formats come from each agent's own documentation (links in the table); run against the real agents on 2026-11-03 (table "Checked with the real agents" below) and, for the file handling, by `tests/connect_agents_test.py` (fake configs: missing file, existing provider, malformed file).

| Agent | `connect` writes | Where | Undo | Notes |
|---|---|---|---|---|
| Codex CLI | `model`, `model_provider = "njae"`, `model_context_window` and `web_search = "disabled"` at the top of the file, and a `[model_providers.moe-cache]` table (`base_url`, `wire_api = "responses"`, `experimental_bearer_token`) between `# >>> njae` / `# <<< njae` lines | `~/.codex/config.toml` (`$CODEX_HOME`) | delete the two marked blocks; top-level keys you had are kept as `#moe-cache-off# model = ...` lines (remove the prefix), or copy `config.toml.bak` back | Codex only speaks the Responses API; llama-server answers `/v1/responses`. `web_search` is switched off because that tool is not a function tool and llama-server rejects it (reported on Codex with llama.cpp; ours is untested). A project `.codex/config.toml` cannot override the provider. A top-level `profile` in your file wins over these keys (connect warns) |
| Pi | provider `njae` in `models.json` (`baseUrl`, `api: "openai-completions"`, `apiKey`, models with `contextWindow`, `maxTokens`) and `defaultProvider` / `defaultModel` in `settings.json` | `~/.pi/agent/` (`$PI_CODING_AGENT_DIR`) | restore the two `.bak` files, or delete the `njae` provider and the two default keys | docs: [models](https://pi.dev/docs/latest/models-configuration), [settings](https://pi.dev/docs/latest/settings), [configuration](https://pi.dev/docs/latest/configuration). The Windows folder is not stated in the docs: `connect` uses `%USERPROFILE%\.pi\agent`, give `--config` if yours differs |
| OpenClaw | `models.providers.moe-cache` (`baseUrl`, `apiKey`, `api: "openai-completions"`, models with `contextWindow`, `maxTokens`) and `agents.defaults.model.primary = "moe-cache/NAME"` | `~/.openclaw/openclaw.json` | restore `.bak`, or delete the provider and the primary | docs: [custom providers](https://docs.openclaw.ai/gateway/config-tools/custom-providers), [models](https://docs.openclaw.ai/concepts/models). OpenClaw's file is JSON5: `connect` merges only a plain-JSON file (the usual case when OpenClaw wrote it) and refuses one with comments, because rewriting would drop them; then paste the printed block. Restart the gateway after writing |
| Aider | its own two files: `.aider.moe-cache.conf.yml` (`openai-api-base`, `openai-api-key`, `model: openai/NAME`, `model-metadata-file`) and `.aider.moe-cache.model.metadata.json` (`max_input_tokens` = the window) | your home folder (next to `--config`'s file) | delete both files | run `aider --config ~/.aider.moe-cache.conf.yml`: Aider's YAML cannot be merged here without a YAML library, so your own `.aider.conf.yml` is never touched (and `--config` loads only this file). Docs: [OpenAI-compatible](https://aider.chat/docs/llms/openai-compat.html), [config file](https://aider.chat/docs/config/aider_conf.html), [model metadata](https://aider.chat/docs/config/adv-model-settings.html). Aider does not use tool calls |
| Qwen Code | `env.NJAE_API_KEY`, entries in `modelProviders.openai` (`envKey`, `baseUrl`, `generationConfig.contextWindowSize`), `security.auth.selectedType = "openai"`, `model.name` | `~/.qwen/settings.json` | restore `.bak`, or delete the entries whose `envKey` is `NJAE_API_KEY` | docs: [settings](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/settings/), [model providers](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/). Your own `modelProviders.openai` entries are kept |

### Checked with the real agents

Linux laptop, 2026-11-03, llama.cpp 23b0202a1 (ggml 0.26) with the plugin (`--always-plugin` for Granite), `bin/moe-cache-server --agent`. Every agent ran with a temporary HOME (and `CODEX_HOME`, `PI_CODING_AGENT_DIR`, `OPENCLAW_HOME`, `CLAUDE_CONFIG_DIR`, `XDG_*`), `connect NAME --url ... --write`, then one headless turn on a tiny git repo: "Read hello.py and fix the typo in the greeting, then say done". Two models: **Granite 3.1 1B A400M** (MoE, the CI file; it writes tool calls as plain text `<tool_call>[...]`, which llama-server does not turn into structured calls, so no agent could use tools with it) and **Qwen3 1.7B Q4_K_M** (`--reasoning off`, `--ctx 24576`; its tool calls come back structured). A 1-2B model often fumbles the task itself; "turn completes" and "tool calls" say whether the config and the protocol work.

| Agent | Version | Config written | Turn completes | Tool calls | Notes | Date |
|---|---|---|---|---|---|---|
| Codex CLI | 0.166.0 | yes (`config.toml`, second `--write` merged, `.bak` kept) | yes, via `/v1/responses` | yes (a `read` command ran; the model then misused the escalation field and did not fix the file) | warning "Model metadata for `granite` not found" is harmless. Run it with `-s workspace-write`; Codex needs a stored key or `experimental_bearer_token` (written) | 2026-11-03 |
| Pi | 1.5.0 | yes (`models.json`, `settings.json`) | yes | yes, `read` and `edit`: fixed the typo with Qwen3 | npm package `@earendil-works/pi-coding-agent`; headless: `pi -p -t read,edit "..."`. With Granite the call text appeared as the answer | 2026-11-03 |
| OpenClaw | 2026.10.10 | yes (`openclaw.json`) | yes (`agent --local`) | yes (`read` and `edit` called; ended with the file fixed) | the agent's own prompt is about 19k tokens: with a 21.5k window (`--ctx 24576`) it compacts every turn; use the default 64k. Not tried: the gateway and chat channels | 2026-11-03 |
| Aider | 0.86.2 | yes (two files, `--config`) | yes | no tool calls by design (edit blocks) | fixed the typo with Qwen3 (`--message`, `hello.py` on the command line). Installed with `uv venv --python 3.12` + `uv pip install aider-chat` (the system Python here is 3.14, not tried) | 2026-11-03 |
| Qwen Code | 0.26.6 | yes (`~/.qwen/settings.json`) | no: Qwen3 1.7B answered with an end-of-text token to the 13.7k-token prompt ("Model stream ended with empty response text"); Granite answered but off-topic | not reached | request reaches the server and the config is accepted; the agent's prompt alone is about 13.7k tokens (needs a window of 32k or more), so a 1-2B model is too small. Needs a bigger model to judge | 2026-11-03 |
| OpenCode | 1.19.5 | yes (`opencode.json`) | yes | yes: `read`, `grep`, `edit`, fixed the typo with Qwen3 | no `--auto` needed in `opencode run` for edits here | 2026-11-03 |
| Claude Code | 2.1.317 | yes (`.claude/settings.local.json`), but see notes | yes with the `ANTHROPIC_*` lines exported in the shell | yes: fixed the typo with Qwen3 (`/v1/messages`) | **in this version with a fresh config folder, `claude -p` did not use `ANTHROPIC_BASE_URL` from `settings.local.json` (nor from the user `settings.json`): it went to Anthropic ("Not logged in", then 401 "Invalid bearer token"); `ANTHROPIC_MODEL` from the same file was used. Exporting the lines (what `connect claude` prints) works.** Also: "doesn't recognize the model, assumes a 200k window" (set the window as Claude Code's model-config page says) | 2026-11-03 |
| Hermes Agent | not run again | | | | checked on 2026-10-27 (section above), not installed for this round | |

Endpoint findings (llama.cpp 23b0202a1): `/v1/models`, `/v1/chat/completions`, `/v1/responses` (text, function tools, streaming) and `/v1/messages` all answer 200 with the key; a `web_search` tool in `/v1/responses` was **accepted** here, not rejected as the Codex note above says (reported on another build), so `web_search = "disabled"` may be unnecessary on this pin; left in. The launcher's planner raised `TypeError ... NoneType` on a dense (non-MoE) model and carried on (all experts on the CPU); a 64k context for Qwen3 1.7B did not fit 8 GB of VRAM (KV 7 GB), `--ctx` fixes it. `connect` run with a HOME that has no stored key used to say "no llama-server answers"; it now says the server answers 401 and wants its key.

Not covered yet: Oh My Pi (its `~/.omp/agent/models.yml` is YAML, only third-party guides found), Crush (its docs describe a `crushrc` script format and a deprecated JSON one), Continue, Goose, Cline/Roo/Kilo. The control page has no buttons for these agents (follow-up: add them next to OpenCode and Hermes).

**Claude Code** (it speaks Anthropic's API; llama-server answers `/v1/messages` and `/v1/messages/count_tokens`, checked on llama.cpp b11966 on the Windows PC with a small model, 2026-10-29: 200 with `x-api-key` and with a Bearer token): `python3 bin/moe_cache.py connect claude` prints the `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL` lines for bash and PowerShell and writes nothing; `connect claude --write` merges them into the `env` of **this folder's** `.claude/settings.local.json` only (first backup kept as `.bak`, file private), so Claude Code started elsewhere is not redirected. Claude Code's own system prompt is long: use `--agent` (64k) or more. `connect claude` also sets `CLAUDE_CODE_ATTRIBUTION_HEADER=0`: without it a block that changes per request sits at the start of Claude Code's system prompt, and llama-server has to read the whole prompt again each turn. Untested: how well a given local model follows Claude Code's tool use, and how much this saves on our runs.

| What `--agent` does | Why |
|---|---|
| a log line about the prompt cache | `njae: prompt cache: up to 2048 MiB of host RAM keeps finished conversations for reuse (--cache-ram); ... slots, 8 checkpoints per slot`. Two agents on one server reuse a shared prompt only while this cache holds it; below 16 GB of server memory it is off (the RAM is worth more to the expert cache). The control page lists the line under "What the launcher decided". Change it with `-- --cache-ram MiB` |
| context 65536 (unless `--ctx`) | agents send 5-20k tokens of tools and instructions before the conversation starts; Hermes Agent refuses less than 64,000 |
| `--jinja` | tool calls use the model's own chat template (already the default in current llama.cpp) |
| `--alias NAME` (the file name) | the name agents see in `/v1/models`; pass `-- --alias other` to choose it |
| at most 8 context checkpoints per slot, 1 GiB kept free for them and for restored conversations | models with recurrent layers (Qwen3-Next, Qwen3.5/3.6) keep a copy of that state per checkpoint in RAM (about 60 MiB each on Qwen3.6-35B), outside the expert cache |
| warm sessions (`--no-warm` turns them off) | every idle conversation of 2k+ tokens is saved to disk (with its checkpoints) once it has been idle for 20 s + 20 s per GB of the file; a conversation that grew by less than a quarter (and less than 4,096 tokens) since its last save waits 3 min + 30 s per GB (at most 10 min), because a save rewrites the whole file and llama-server answers nothing while it writes; one file per slot; the two longest are restored at the next start, so each agent finds its own |
| prints the base URL and both config blocks once the server is ready | |
| an API key (made for you) | `--agent` always sets one: a stable random key kept in `~/.cache/moe-cache/api.key` (mode 0600; Windows: your profile), created on first use and given to llama-server through the environment, never on its command line. Why: agent mode saves conversations to disk and llama-server answers any web page's request on 127.0.0.1 by default, so a page in your browser could erase or read them. `python3 bin/moe_cache.py key` prints it; `connect hermes\|opencode --write` finds it by itself (it uses the stored key when the server answers 401) and writes it into the agent's config. Your own `--api-key KEY` (or `LLAMA_API_KEY`) replaces it |
| (Windows + AMD GPU with a driver older than 32.0.32015.7029 + Flash-Next only) `--ctx-checkpoints 0` instead of 8 | saving a checkpoint crashes AMD's older Windows Vulkan driver (32.0.32015.7029 does not); the cost is that edited history is processed again instead of resuming from a checkpoint; Qwen3.6 keeps its checkpoints. Not yet measured with an agent on Windows |

## Which model

| Use | Recommended file | Measured (16 GB GPU + 32 GB RAM PC, plugin) |
|---|---|---|
| general agent use (Hermes, OpenCode) | Qwen3.8-Flash-Next GSQ-RCO **IQ3_XXS** (75.8 GB), the default (0.3.2 to 0.3.6, and again since v0.3.8) | 193/202 tasks (the most), reads best for coding; top-1 agreement with IQ3_S 76.5 % against 73.3 % for Q2_0 (measured 2026-11-05, record pending); slower than Q2_0 at long context |
| the faster file | Qwen3.8-Flash-Next GSQ-RCO **Q2_0** (66.4 GB), the default in v0.3.7 only (decided 2026-11-05; IQ3_XXS is the default again since v0.3.8) | 191/202 tasks; speed figures follow in a later release |
| coding agents | ISTA GSQ-RCO **Coder IQ1_M** (58.4 GB, 256 of 512 experts) | 189/202 tasks; session times follow in a later release; general knowledge not checked beyond the task set |

No quality difference between these files is proven on the 202-task set (all p > 0.05). The agent-session numbers further down that say
IQ2_XS were measured on IQ2_XS (superseded by Q2_0). If a smaller model is enough: Qwen3.6-35B (20 GB, fits in 32 GB RAM) runs in agent mode (MTP is off by default since 2026-12-28, a wrong-output guard; `--mtp` turns it on) on the same PC; speed figures follow in a later release.

## Without starting a server by hand (on-demand)

The listener accepts up to 64 live connections and 32 requests in flight (each limit here has a variable that changes it or turns it off: `NJAE_OD_*` in [the configuration reference](../reference/configuration.md)). Concurrent requests share a 512 MiB body budget, including requests waiting for a cold model. A busy listener returns HTTP 503 when a request cannot reserve space or a request slot. Retry after earlier requests finish. Connections beyond the live connection limit are closed. Idle client socket operations time out after 60 seconds.

With one model, request bodies pass through without JSON parsing by default. Routing among multiple models and adding prompt progress require JSON parsing. Those POST bodies are limited to 32 MiB to bound temporary allocations. An oversized body receives HTTP 413.

Hermes Agent and OpenCode only know a URL; they cannot start a server. `on-demand` gives them an endpoint that is always there and starts the model
when an agent asks for it:

```bash
python3 bin/moe_cache.py on-demand MODEL.gguf --ram 20      # remembers the model and its options, then listens on 127.0.0.1:8080
python3 bin/moe_cache.py connect opencode --write            # and/or: connect hermes --write  (the model does not start for this)
python3 bin/moe_cache.py on-demand --install-autostart        # optional: start the listener at every login
```

| What happens | Details |
|---|---|
| the listener | a small standard-library process (about 35 MB of RAM) on the agent port (`--port`, default 8080). It checks the API key (the stable key of `njae key`) and allows cross-origin requests only from local pages, as agent mode does. `/health`, `/v1/models` and `/props` are answered without starting the model, so agents and `connect` can look at the endpoint for free |
| first request | starts `njae server MODEL --agent` with the remembered options on a private port, waits until it is ready (the request waits too; up to `--start-timeout`, 900 s) and passes everything through, streaming (SSE) included |
| idle release (N3) | after `--idle-release` minutes (default 5, `0` = off) without a request the plugin gives the expert cache's RAM back and the server keeps running: on Windows the experts' file pages move to the standby list (PC, Flash-Next IQ2_XS: available RAM 6.8 -> 25 GB, the next request 4.4 s instead of 3.9 s, against 34 s for a restart); on Linux the experts are evicted and read again when used. The next request sets everything up again by itself |
| idle stop | after `--idle` minutes (default 15) without a request the server is stopped and its RAM is free; a long streamed answer counts as busy. The next request starts it again (warm sessions bring the conversations back) |
| the choice | `on-demand MODEL [launcher options] [-- llama-server args]` checks the options with a dry run and keeps them in `~/.cache/moe-cache/on-demand.json` (also `LLAMA_SERVER` and `NJAE_LIB` from your shell, since autostart has none); `on-demand` alone uses it. Any `server` option works except `--port`/`--agent` (on-demand sets them) |
| log | one line per start and stop on the listener's output (journal on Linux); the launcher's and llama-server's output go to `~/.cache/moe-cache/on-demand.log` |
| `--status`, `--stop` | what is remembered, whether the listener and the model run; stop the listener (and the model) |
| a crash | a model server that dies is noticed; the next request starts it again |
| two models (one local OpenAI-compatible server) | `on-demand MODEL2.gguf [options] --add` adds another model; the first stays the default. `/v1/models` lists all of them, and the request's `"model"` picks one: one model runs at a time, so a request for the other waits until the running one has finished its requests, stops it and starts the one asked for (Granite on the laptop: about 2 s; a big model takes its load time, its pages are often still in the file cache). A name it does not know goes to the running model, else the default (llama-server ignores the field too). `--remove NAME` forgets an added model; `on-demand MODEL` alone replaces the whole choice. `connect opencode --write` puts every listed model into OpenCode's model picker |

**Start at login** (`--install-autostart`, undo with `--remove-autostart`, which also stops the listener):

| | What it installs | Notes |
|---|---|---|
| Linux | a systemd user unit `~/.config/systemd/user/moe-cache-on-demand.service`, enabled and started (`systemctl --user enable --now`) | log: `journalctl --user -u moe-cache-on-demand`; no root. It runs while you are logged in |
| Windows | a shortcut `njae on-demand.lnk` in your Startup folder (`shell:startup`) that runs `pythonw.exe bin\moe_cache.py on-demand`, started right away too | no admin rights, no console window; the model server also runs without a window |

**A server that is always on (Linux, systemd user unit).** The on-demand listener above loads the model on the first request. For a server that stays loaded, let the launcher fill in the unit: `njae-server /path/MODEL.gguf --agent --print-systemd > ~/.config/systemd/user/moe-cache-server.service` (absolute paths of the launcher, model and llama-server; `MemoryMax` from `--ram`, else the launcher's memory cap; the API key is never written into it). Or copy [njae-server.service](../reference/moe-cache-server.service) and edit the `ExecStart` line and the memory limits yourself. Then `systemctl --user daemon-reload && systemctl --user enable --now njae-server`. Log: `journalctl --user -u njae-server`. It starts at login; `loginctl enable-linger $USER` starts it at boot. njae reads the smaller of `MemoryMax` and `MemoryHigh` when `--ram` is not given. We wrote the file from the launcher's code and the on-demand unit; we have not run it as a long-lived service.

Run `on-demand MODEL ...` (or `--port` / `--idle` / `--idle-release`) again to change the choice; restart the listener to use it (`--stop`, then
`systemctl --user start moe-cache-on-demand` or log in again; without autostart, run `on-demand`).

**Pointing the agents at it.** `connect hermes|opencode --write` uses the on-demand port when on-demand has a model (no `--url` needed). OpenCode CLI and
OpenCode Desktop read the same `opencode.json`. In **Hermes Desktop** you can also set it by hand: Settings -> Model -> Main model, provider **custom**
(OpenAI-compatible), URL `http://127.0.0.1:8080/v1`, API key from `python3 bin/moe_cache.py key`, model name as `connect hermes` prints it (the file name
without `.gguf`), context 65536. The Hermes CLI and Desktop share one config, so `connect hermes --write` covers both.

The control page's Start button starts a server on its own port; do not give it the on-demand port while the listener runs.

**Checked on the Linux laptop (2026-10-27)** with the real Hermes Agent 0.22.5 and OpenCode 1.19.4 (isolated config folders, API key on) against the listener: first request starts the model, SSE streaming passes through, OpenCode ran `bash` and `read` tool calls on Qwen3.6, idle stop after the set minutes, the next request (Hermes) started it again, no key / wrong key / raw key without `Bearer` give 401, `x-api-key` and `Authorization: Bearer KEY` work, another site's origin gets no CORS header. One bug found and fixed: Hermes asks `/api/v1/models`, `/api/tags`, `/v1/props` and `/version` once to tell LM Studio, Ollama and llama.cpp apart; these started the model on a probe. The idle listener now answers them with llama-server's own 404. Not tried: the Desktop apps (no Windows here).

## PC checklist: Hermes Desktop and OpenCode Desktop with on-demand (Windows)

Use PowerShell. `LS` is your llama-server folder, `MODEL` your .gguf. Each step says what you should see; if not, stop and note it.

| # | Do | You should see |
|---|---|---|
| 1 | `python bin\moe_cache.py on-demand MODEL --llama-server LS\llama-server.exe --ram 20` | "remembered ... " and a line with port 8080 and idle stop 15 min. If it says "refused these options", fix the path it names |
| 2 | `python bin\moe_cache.py on-demand --install-autostart` | "started it now too"; `on-demand --status` says listener running, model idle. Task Manager: no llama-server |
| 3 | `python bin\moe_cache.py key` | your API key (keep this window for steps 5 and 8) |
| 4 | Add `%LOCALAPPDATA%\hermes\bin` to PATH if `hermes` is not found, then `python bin\moe_cache.py connect hermes --write` and `python bin\moe_cache.py connect opencode --write` | two lines "now uses ... at http://127.0.0.1:8080/v1"; llama-server still not running |
| 5 | **Hermes Desktop**: open it, Settings -> Model -> Main model. Check provider `custom`, URL `http://127.0.0.1:8080/v1`, model = the file name without `.gguf`, context 65536. If empty, type them in and paste the key from step 3 | the values from `connect` are shown. Opening Settings must not start llama-server (note it if it does) |
| 6 | Hermes Desktop: new chat, send "Use your terminal to list the files in this folder." | the answer arrives after the load time (first request waits); llama-server appears in Task Manager without a console window; the reply streams |
| 7 | Send a second message | answers quickly (the conversation is reused, only new tokens are processed) |
| 8 | **OpenCode Desktop**: open it, open a project folder, check the model picker lists `moe-cache/NAME`. If not: Settings -> Providers -> add OpenAI-compatible, base URL `http://127.0.0.1:8080/v1`, key from step 3, model NAME. Note which file got the config: `%USERPROFILE%\.config\opencode\opencode.jsonc` if it exists, else `opencode.json` | `moe-cache/NAME` is selected |
| 9 | OpenCode Desktop: send "Run ls and read a file, tell me what it says." | a bash and a read tool call run, then the answer |
| 10 | Close both apps, wait the idle time (15 min; use `--idle 2` in step 1 for a quick test) | llama-server gone from Task Manager, RAM back; `%USERPROFILE%\.cache\moe-cache\on-demand-listener.log` has a "stopped" line |
| 11 | Open one app again, send a message | the model starts again, the old conversation is picked up (warm session) |
| 12 | Sign out and in, send a message | the listener is back at login (Startup shortcut), the model starts again |
| 13 | `python bin\moe_cache.py on-demand --remove-autostart` | shortcut gone, listener and model stopped |

If a step fails, send: `python bin\moe_cache.py on-demand --status`, the last 30 lines of `on-demand-listener.log` and `on-demand.log` (both in `%USERPROFILE%\.cache\moe-cache\`), and the text of the app's error.

## T8: Hermes Desktop and OpenCode Desktop through the control page (Windows, click-through)

Both desktop apps are already installed on the test PC (Hermes Desktop; OpenCode Desktop 2.1.4 in `%LOCALAPPDATA%\Programs\@opencodedesktop`). This path needs no on-demand listener: the control page starts the server and writes both configs. Use a small model first (Qwen3.6, 20 GB). Each step says what you should see; if not, stop and note it.

| # | Do | You should see |
|---|---|---|
| 1 | Double-click `bin\moe-cache-ui.bat` (the console prints `plugin: ...dll`, `llama-server: ...`, and the page opens) | the control page; the header shows RAM and the GPU |
| 2 | Pick the model, turn **Agent mode** on, context 65536, press **Start** | status goes to ready; Why list has no warning in red; the key line says "the launcher's agent key" |
| 3 | Agents tab: **Connect OpenCode**, then **Connect Hermes** | each says "written": OpenCode with the file path (`%USERPROFILE%\.config\opencode\opencode.json`, or `opencode.jsonc` if OpenCode Desktop made one), Hermes "now uses NAME at http://127.0.0.1:PORT/v1 (context 65536)" and a line `before: provider ..., model ...; old config kept as ...config.yaml.bak`. Your own Hermes setup (OpenRouter etc.) is in `%LOCALAPPDATA%\hermes\config.yaml.bak`: copy it back over `config.yaml` to undo |
| 4 | **Hermes Desktop**: open it, Settings -> Model -> Main model | provider `custom`, URL `http://127.0.0.1:PORT/v1`, model = the file name without `.gguf`, context 65536. If it asks at first run, choose "Local / custom endpoint" and type those values (key: **Copy key** on the page) |
| 5 | Hermes Desktop: new chat: "Use your terminal to list the files in this folder." | the answer streams, a terminal tool call runs; the page's Status tab shows prompt tokens and decode tok/s; first turn is the slow one |
| 6 | Hermes Desktop: a second message | much quicker: only the new tokens are processed |
| 7 | **OpenCode Desktop**: open it, open a project folder, open the model picker | `moe-cache/NAME` is listed and selected. If it is not: Settings -> Providers -> add OpenAI-compatible, base URL `http://127.0.0.1:PORT/v1`, key from **Copy key**, model NAME |
| 8 | OpenCode Desktop: "Run ls and read a file, tell me what it says." | a bash and a read tool call, then the answer |
| 9 | Control page, Agents tab | the two conversations appear as saved sessions after they have been idle for a while (warm sessions) |
| 10 | Press **Stop** on the page, then **Start** again, send one more message in either app | the old conversation is picked up (restored at start) |
| 11 | Close the apps; the page's **Stop** ends the server | llama-server is gone from Task Manager |

Harmless: after each Hermes chat the Log tab shows one `unauthorized: Invalid API Key` (HTTP 401) line, because Hermes asks `GET /v1/models` once without the key (seen on the Linux laptop; Hermes' `model_metadata_llamacpp.py`). The chat itself works.

If a step fails, send the page's Log tab (or `ui.log` of the console) and the text of the app's error.

## Using the agents with a GUI

Both agents come with a graphical front end. The steps are the same everywhere: start the server in agent mode, write the agent's config, open the GUI.

```bash
bin/moe-cache-server MODEL.gguf --agent                # Windows: python bin\moe_cache.py server MODEL.gguf --agent --llama-server C:\llama\llama-server.exe
python3 bin/moe_cache.py connect hermes --write        # and/or: connect opencode --write   (Windows: python bin\moe_cache.py connect ...)
```

| | Linux | Windows (signed desktop apps) |
|---|---|---|
| Hermes Agent | `hermes dashboard`: web UI at http://127.0.0.1:9119 (`--port`, `--host`, `--no-open`, `--stop`, `--status`). `hermes desktop` builds and starts the native (Electron) app | Hermes Desktop: `Hermes-Setup.exe` from hermes-agent.nousresearch.com, a Tauri setup app that has to be run by hand. Installs to `%LOCALAPPDATA%\hermes`, the CLI is `%LOCALAPPDATA%\hermes\bin\hermes.exe` |
| OpenCode | `opencode web`: starts the server and opens the browser UI (`--port`, `--hostname`, default 127.0.0.1) | OpenCode Desktop: opencode.ai/download, the `windows-x64` NSIS installer, per-user install in `%LOCALAPPDATA%\Programs\opencodedesktop`; needs Edge WebView2 |

The Linux commands were checked against `hermes --help` and `opencode --help` (2026-10-26); they were not started against a njae server for this page.

**Checked on the Linux laptop with a running agent-mode server (2026-10-29, Hermes Agent 0.22.5, OpenCode 1.19.4, Qwen3.6-35B-A3B, 64k):** `connect hermes --write` and `connect opencode --write` wrote correct configs (OpenCode: into the existing `opencode.jsonc`, old file kept as `.bak`). Both CLIs fixed a bug in a small git repo over two turns (run tests, edit, commit): `hermes chat -Q -t terminal,file,todo -q "..."` (then `-c` for the next turn) and `opencode run --auto "..." < /dev/null` (then `-c`). Flash-Next IQ3_XXS at 64k also fixed it with Hermes (cold first turn 5.8k tokens). Hermes sends one `GET /v1/models` without the API key after each chat; the server logs "unauthorized: Invalid API Key" for it. That comes from Hermes and is harmless. The web UIs (`hermes dashboard`, `opencode web`) were not started.

**How each is pointed at njae** (read from `connect()` in `bin/moe_cache.py`):

| Agent | What `connect ... --write` does | Windows | Do the GUIs read it? |
|---|---|---|---|
| Hermes | runs `hermes config set` for `model.provider=custom`, `model.base_url`, `model.default`, `model.context_length`, `model.api_key`. It looks for `hermes` on `PATH` and fails if it is not there. Before the first change it copies `config.yaml` to `config.yaml.bak` and prints the model you had (a config that already points at a local server is not copied over the backup) | The Hermes Desktop installer puts the CLI in `%LOCALAPPDATA%\hermes\bin`: add that directory to `PATH` (or run the command from it) so `connect` finds it. `hermes config set` writes the dotted `model.*` keys (the key too) to `%LOCALAPPDATA%\hermes\config.yaml`: on Windows Hermes' home is `%LOCALAPPDATA%\hermes` (`HERMES_HOME` overrides it), not `%USERPROFILE%\.hermes` (hermes_constants.py; read 2026-10-27) | Yes (source and docs, 2026-10-27; not yet tried on the PC): Hermes Desktop (apps/desktop, Electron) runs the same Python backend on the same `HERMES_HOME`, so it reads that `config.yaml`. Its model picker in the chat box is remembered per device and does not change the default; the default is Settings → Model → Main model, which is the same `config.yaml` entry |
| OpenCode | merges a `njae` provider into `opencode.json` and sets `model` to `moe-cache/NAME`; the old file is kept as `.bak`. Default file: `$XDG_CONFIG_HOME/opencode/opencode.json`, else `~/.config/opencode/opencode.json`; `--config PATH` writes another one | `%USERPROFILE%\.config\opencode\opencode.json` (the launcher does not use `%APPDATA%`). OpenCode Desktop reads it too: its server runs inside the app on the same global folder (it only moves its state folder). OpenCode merges `config.json`, `opencode.json`, then `opencode.jsonc` (later wins) and creates `opencode.jsonc` on first run, so `connect` writes into `opencode.jsonc` when that is plain JSON, and warns when a `.jsonc` with comments sets its own `model`. `OPENCODE_CONFIG` (a file merged after these) is reported too | Yes for `opencode web` and the Desktop app (same server code, same global folder; source read 2026-10-27, not yet tried on the PC) |

If a GUI does not show the model, add the provider by hand in its settings: type OpenAI-compatible, base URL `http://127.0.0.1:8080/v1` (your `--port`), model name = the file name, context 65536, API key `none` (or your `--api-key`). `connect` without `--write` prints these values. Keep the server on `127.0.0.1`. In agent mode the key is in the config that `connect --write` wrote (or print it with `python3 bin/moe_cache.py key`); llama-server's own web page asks for it once.

## Check it works

```bash
python3 bin/moe_cache.py connect codex --check            # after (or without) --write; add --json for scripts; exit code 0 = works, 1 = something failed
python3 bin/moe_cache.py connect opencode --write --check # write the config, then check it
python3 bin/moe_cache.py connect claude --go              # the one-click form: the same as --write --check (claude, codex, opencode and the others)
```

`--check` reads the agent's own config file (URL, key, model, window; if there is none yet it checks what `--write` would write), then talks to the server the way that agent does and prints one row per step:

| Step | What is tested |
|---|---|
| config | the file has the njae entry with a URL |
| models | `GET /v1/models` answers with that key and lists the model |
| chat | one short streamed request returns text: OpenAI chat completions (Hermes, OpenCode, Pi, OpenClaw, Aider, Qwen Code), `/v1/responses` (Codex CLI), `/v1/messages` (Claude Code) |
| tool call | one request with a `read_file` tool returns a well-formed call; the tool result is sent back and the model answers (Aider sends no tools: skipped, text only is checked) |
| system messages | Claude Code only: a system message in the middle of a conversation is accepted (some chat templates refuse it) |
| messages api | Claude Code only: the answers have the shape the Anthropic SDK reads. Checked on the answers of the chat and tool-call steps (no extra model call): the `event:` lines match the data types, `message_start` first and `message_stop` last, every block started, filled and stopped, one `message_delta` with the `stop_reason` and `usage.output_tokens`, `tool_use` blocks end with `stop_reason` `tool_use` and a JSON object as input. Then one small plain request (`type` message, content blocks, `stop_reason`, `usage`), `/v1/messages/count_tokens` (a missing endpoint is a note, not a failure) and an error answer for an empty request (`error.message`; a body without `"type": "error"` is a note). Tested against a fake server, not yet against a real llama-server |
| window | the window in the agent's config is at or below the server's context (`/props`); Hermes needs 64000 and Claude Code a server context of 64000 or more |

The last line says what to do about the first failure: wrong key (rerun `connect NAME --write`), model name that the server does not list, window bigger than the server's, a server not in agent mode (`--agent` adds `--jinja`, which tool calls need), a missing endpoint (older llama.cpp), or no server (`server MODEL.gguf --agent`, or `on-demand`). It never starts or stops a server and writes nothing itself. `--timeout SEC` (default 180) is how long each model reply may take; the first request to a cold large model can be slow.

## Keep the agent's own context limit below the server's

`connect --write` (and the control page's Connect buttons) write the server's context as the agent's window: 65536 by default, or your `--ctx`. When the agent believes it has the whole window, it keeps adding tool results until llama-server refuses the request ("context too large"), and the reply itself also has to fit. Leave 10-25 % of headroom, so the agent's own summarising or compaction starts first:

| Agent | What to do | Example for the default 65536 |
|---|---|---|
| OpenCode | lower `limit.context` (and set `limit.output`) of the `njae` model in `opencode.json` | `"limit": {"context": 56000, "output": 8192}` |
| Hermes | it needs `model.context_length` of at least 64,000, so keep 65536 there and give the server more room | start the server with `--ctx 81920` (Flash-Next KV is about 27.5 KB per token: about 0.4 GiB more than at 65536), run `connect hermes --write` (it copies the server's 81920), then `hermes config set model.context_length 65536` |

A bigger server window costs KV memory and some speed at depth. Not measured by us: the advice follows from how the limits work.

## What makes agents fast or slow

An agent's first turn is the expensive one. llama-server keeps each conversation in its own slot (4 slots sharing the context), so later turns only
process the new tokens. It also keeps a checkpoint at the start of the last user message, which is where the agent's fixed preamble ends, so a *new*
session on the same server reuses the preamble too. Measured on the laptop (RTX 4060 8 GB, Qwen3.6-35B-A3B Q4_K_M under a 16 GB memory limit, plugin
with a 9 GiB cache, OpenCode 1.19.4, task "fix the bug in calc.py"):

| Request | New prompt tokens | Prompt time |
|---|---|---|
| session 1, turn 1 (OpenCode's tools and instructions) | 7,438 | speed figures follow in a later release |
| session 1, turns 2-3 | 79 / 20 | speed figures follow in a later release |
| session 2 (same server), turn 1 | 29 | speed figures follow in a later release |
| after a server restart, warm session restored (0.2 s), turn 1 | 1,028 | speed figures follow in a later release |
| Hermes Agent (file tools only), turn 1 / turn 2 | 3,687 / 76 | speed figures follow in a later release |
| whole session: OpenCode 1 / OpenCode 2 / after restart / Hermes | | speed figures follow in a later release |

With Flash-Next (64 GB, 23 GB limit) the cold first turn is 7,461 tokens; after a restart with the warm session the whole OpenCode
session is shorter (times follow in a later release). Details: [RESULTS_OLD_LAPTOP.md, results 51-52](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-old-laptop.md). Saved conversations live in `~/.cache/moe-cache/slots/agent/`, one file per
model, context and slot.

OpenCode's title request runs in parallel in its own slot and does not disturb the main conversation.

### Keep the reuse working

The reuse above only works while the start of the prompt stays byte for byte the same. What breaks it, and what to do:

| Breaks the reuse | Do instead |
|---|---|
| adding or removing a tool or an MCP server in the middle of a session (the tool list sits at the start of the prompt) | set up tools before the session; a change means one slow turn while the whole prompt is read again |
| more conversations than slots (agent + title request + sub-agents + a second agent) | `--agent` gives 4 slots; with two agents and sub-agents raise them (`-- -np 6`) or run one agent at a time |
| an editor's autocomplete on the same server (many tiny requests) | give autocomplete its own small model or server |
| the agent's window larger than the server's | keep the agent's limit below the server's (section above); `connect opencode` writes it, and for windows of 64k+ a 30-minute reply timeout (OpenCode's default is 5 minutes, a 63k first turn took 289 s) |

**Long first turns and client time limits.** A 63k-token first turn takes minutes, and a client that gives up sooner re-sends the whole prompt from zero. Per agent:

| Agent | Limit | What to do |
|---|---|---|
| Hermes | waits 1800 s (30 min) per request by default (`HERMES_API_TIMEOUT`, or `request_timeout_seconds` in its config; read from Hermes 0.22.5's code), so `connect hermes` needs no change | nothing, unless you lowered it |
| OpenCode | `connect opencode` writes a 30-minute `headerTimeout` for windows of 64k+ (its default is 5 minutes) | nothing |
| Cline | its docs (docs.cline.bot: OpenAI Compatible, Config, Networking and Proxies pages, read 2026-11-24 through a subagent digest) name no request-timeout setting, default or unit; the OpenAI Compatible panel lists Base URL, API Key, Model, Max Output Tokens, Context Window and prices only. Other pages (per-provider) were not read; a third-party guide mentions a 30 s "Request Timeout" in the settings for some providers, which we did not check | nothing documented: if a first turn times out, look for a request-timeout field in the settings UI of your version |
| Continue | `config.yaml` has `models[].requestOptions.timeout`, "Timeout for each request to the language model" (docs.continue.dev/reference, 2026-11-24, subagent digest); the page states neither unit nor default (`autocompleteOptions.modelTimeout` is documented in milliseconds, a different key) | set `requestOptions.timeout` above your longest first-turn time; the unit is unverified, so check what a small value does before relying on it |
| other clients (Aider and similar) | not checked by us | set the client's request timeout above your longest first-turn time; the server log line `prompt eval time = ... ms` shows how long it took |
| any client, through the on-demand endpoint | `NJAE_PROMPT_PROGRESS=1` (set where `njae on-demand` runs; default off) adds `"return_progress": true` to streaming requests, so llama-server sends a small event after every batch of a long prompt (an empty delta and a `prompt_progress` object) and the client's read timeout keeps being reset. Clients that choke on an event without text should leave it off; it has not been tried with Cline or Continue. A client talking to llama-server directly can send `return_progress` itself | `NJAE_PROMPT_PROGRESS=1` |

## Measuring it yourself: replay a recorded agent session (tools/agent_bench.py)

Decode tok/s says little about agents; what they wait for is the time to the first token of each turn and the whole task. `tools/agent_bench.py`
(Python standard library only, Linux and Windows) records an agent session through a small proxy and replays it against any server, with the same
request bodies, the same overlap of parallel requests and the same pauses between turns. Two recordings come with it (`tests/agent_sessions/`: OpenCode
and Hermes Agent fixing a bug in a small two-file project, 5 and 7 requests, first prompts of 7,455 and 3,717 tokens).

```bash
python3 tools/agent_bench.py replay tests/agent_sessions/opencode_stats.json --url http://127.0.0.1:8080 --json oc.json   # per turn: TTFT, prompt tokens processed / reused, decode tok/s
python3 tools/agent_bench.py table oc.json other.json                                                                       # results side by side
python3 tools/agent_bench.py record --upstream http://127.0.0.1:8080 --port 8199 --out mine.json   # then point the agent at http://127.0.0.1:8199/v1; Ctrl+C ends
```

In the summary, `pauses_s` is the scheduled total of the pauses, the recorded ones times `--gap-scale` (not a measured time), from cc5a55b6 on; `pauses_recorded_s` is the recording's own total. Results made before that commit at another gap scale are not comparable by this figure. `idle_s` is measured: the time with no request in flight, and `late_count` / `late_s` say how many requests started more than 50 ms after they were due, and by how much in all (0 when the replay kept the recorded schedule).

The replay generates greedily and stops at the recorded number of tokens, so stock llama-server and njae (exact) produce the same tokens and the
same prompt reuse. Follow-up turns re-send the agent's original assistant message, which the server processes again if the model now writes something
else (a few hundred tokens per turn). Recording replaces the home folder, user and host names. Agent-mode servers want the per-user API key: the replay sends `LLAMA_API_KEY`, or the launcher's stored key when the server asks for one (`--api-key` to give another). Start the server fresh for a cold first turn (with
`--agent`, also give it an empty `--slot-save-path` after `--`, or it restores the last warm session). Measured on the laptop, stock vs njae:
[RESULTS_OLD_LAPTOP.md, result 57](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-old-laptop.md).

## Agent notes

| Agent | Notes |
|---|---|
| OpenCode | `opencode run "..."` waits on an open stdin: give it `< /dev/null` in scripts. Config: `~/.config/opencode/opencode.json` or `opencode.json` in the project; `connect opencode --write --config PATH` writes either (the old file is kept as `.bak`) |
| Hermes Agent | config `~/.hermes/config.yaml` (Windows: `%LOCALAPPDATA%\hermes\config.yaml`), model block `provider: custom`, `base_url`, `default`, `context_length`, `api_key`; `connect hermes --write` sets them through `hermes config set` |
