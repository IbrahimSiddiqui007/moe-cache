# Install moe-cache, run it and measure it, in detail (Windows and Linux)

## One line to install, one command to start

Nothing here needs administrator rights or root. No telemetry: the installers talk to github.com only, to download the release. Run them again to update, or let the installed copy do it:

| Command | What it does |
|---|---|
| `moe-cache update --check` | says whether a newer moe-cache or llama.cpp is out; downloads nothing |
| `moe-cache update --apply` | asks, then downloads the newest stable release's installer, checks its build attestation with `gh` (when `gh` is installed and working; without it the update goes on and says what was not checked: the installer script against SHA256SUMS when the release lists it (v0.4.0 and later), then the package against SHA256SUMS; neither finds a release that someone with access changed. For unattended `--yes` runs add `--require-attestation` or `MOE_CACHE_REQUIRE_ATTESTATION=1`, which refuses instead; a failed attestation always stops), and runs it; the installer checks the package's sha256 (and attestation) and puts the old install back if anything fails. Only for a copy the installer put there; `--tag vX.Y.Z` picks another release (an older one than the running copy is refused unless you add `--allow-downgrade`), `--dry-run` shows the plan, `--yes` skips the question |
| after the update | it runs the new command's `--version` and imports the launcher modules from the new folder (no model needed); if that fails it goes back to the old version by itself |
| roll back by hand | Linux: `update --apply` keeps the old version in `versions/`; `ln -sfn versions/<old folder> <prefix>/current` makes it current again (the command is printed). Windows: the old kit stays as `kit.prev` in the install folder (`%LOCALAPPDATA%\moe-cache`); close moe-cache, rename `kit` to `kit.failed` and `kit.prev` to `kit` |

**Windows (PowerShell):**

```powershell
irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1 | iex
```

Prefer to read it first? Download, read, run:

```powershell
irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1 -OutFile install.ps1
notepad install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

It needs Python 3.8 or newer (`winget install Python.Python.3.12`, or python.org; it never installs Python itself and says so if it is missing). It downloads the Windows zip of the release (the official llama.cpp is inside), **checks it against `SHA256SUMS-windows` and refuses if it does not match**, unpacks to `%LOCALAPPDATA%\moe-cache\kit`, writes the command `%LOCALAPPDATA%\moe-cache\bin\moe-cache.cmd` and adds that `bin` folder to **your user PATH** (never the machine PATH). Open a new terminal, then:

```powershell
moe-cache launch
```

A new install into another folder (`-Root DIR`; on Linux `--prefix DIR`) keeps its own settings, API key and chats in `DIR\cache\moe-cache` (`DIR/cache/moe-cache`) and does not share them with other kits; an install made before this keeps using your user cache. Two kits with their own caches still share one autostart entry (Startup link / systemd unit) and one default port: turn on-demand autostart on in only one of them.

Undo (removes exactly what it added: the kit folder, the command, the PATH entry if it added it; your models and settings stay): `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Uninstall`, or without the file `& ([scriptblock]::Create((irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1))) -Uninstall`. Other flags: `-DryRun` (print the plan), `-Version X.Y.Z`, `-Root DIR`, `-NoPath`, `-Force`.

**Linux (x86-64):** download first, then run, so you can read it in between:

```bash
curl -fsSL https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Downloaded on its own, `install.sh` installs the release: it fetches the `-ggml0.26` tarball (official llama.cpp inside), checks it against `SHA256SUMS` (**refuses on a mismatch**), unpacks it to `~/.local/share/moe-cache` and writes the command `~/.local/bin/moe-cache`. No apt, no compiler, no root. Only if the Vulkan runtime is missing it offers `sudo apt install libvulkan1 mesa-vulkan-drivers` (asks first; `--no-apt` never offers). Then `moe-cache launch`. Undo: `sh install.sh --uninstall` (removes the versions folder, `current`, the command; models and `~/.cache/moe-cache` stay). Options: `--dry-run`, `--prefix DIR`, `--bin-dir DIR`; `--build` builds llama.cpp and the plugin from source as before (needs cmake and g++; this is what a checkout of the repository does by itself).

**Asking a coding agent to do it for you?** Give it [AI_SETUP.md](ai-setup.md): numbered steps with the exact commands, what to expect, and the rules (it asks before downloading a model or editing an agent's config).

Releases are normal (not pre-release) releases, so the `releases/latest/` addresses above always give the newest one. To install a specific version, put it in the address instead: `https://github.com/IbrahimSiddiqui007/moe-cache/releases/download/vX.Y.Z/install.ps1` (or `install.sh`), `vX.Y.Z` being a number from the [Releases page](https://github.com/IbrahimSiddiqui007/moe-cache/releases); the installer you download this way installs exactly that release.

## Terminal guide: `moe-cache launch`

`moe-cache launch` (in a checkout: `python3 bin/moe_cache.py launch`) walks you from "installed" to "a server is running", in five steps. It reuses `pick`, `check`, `server`, `on-demand` and `connect`; it changes nothing and downloads nothing without your yes. Press Enter at any question to take the suggestion; Ctrl+C leaves.

| Step | What it shows | What you answer, and what it does |
|---|---|---|
| 1. This PC | RAM (and how much the server may use), the graphics card and its memory, free disk, the `llama-server` it will use (the one that came with moe-cache, when it is) | nothing. If no `llama-server` is found it stops and says how to point to one |
| What for | | **1** plain chat in the browser, **2** a coding agent (server starts in agent mode, 64k context), **3** long documents. Sets the context size and the suggestion |
| 2. Models | two or three models that fit this PC, from `pick`: size, whether they are already on the PC, the speed **only if it was measured on a PC like this one** (otherwise "not measured"), why | the number of the model (Enter = the first). Your own `.gguf` file: `--model FILE` |
| 3. Getting the model | if it is not on the PC: the exact download command (`hf download ...`), the size and the folder | `y` runs that command (needs the `hf` tool: `pip install -U huggingface_hub`); anything else prints it and stops, you run it yourself. Disk too small: it says so and stops |
| 4. Starting | | **1** the server in this window (Ctrl+C stops it), **2** on-demand: a small listener that loads the model on the first request and lets go of the memory when idle, **3** only print the commands. It waits until the model answers |
| 5. Coding agents | the agents found on this PC (`hermes`, `opencode`, `claude`) | in agent mode (answer 2 at "What for"): `y` per agent runs `connect NAME --write` (the old config is kept as `.bak`; Claude Code gets no file: start it with `moe-cache launch claude`, the key goes only into its environment). In plain chat it connects nothing: it names the agents found and the command to start in agent mode, `moe-cache launch --agent`. With `--dry-run` or "only print the commands" it prints the `connect` command it would offer |

A short session (typed answers after each question; `[...]` is trimmed output):

```text
1/5  This PC
     RAM:           32.0 GB (the server may use up to 28.0 GB; ...)
     graphics card: Test GPU, 8.0 GiB of its own memory
     llama-server:  .../llama/llama-server (the one that came with moe-cache, build b13565)
     What will you use it for?  1) plain chat ...  2) a coding agent ...  3) long documents
     choose 1-3 [1]: 2
2/5  Models for this PC
  1) Alpha 35B  (22.0 GB)   <- suggested
     on this PC: no (download 22.0 GB from https://huggingface.co/...)
     speed: measured by the maintainer on a similar PC; yours will differ
  2) Beta 20B  (12.0 GB)
     on this PC: yes (...)
     speed: not measured on a PC like this one
     which one? [1-3, Enter = 1]: 2
4/5  Starting it
     choose 1-3 [1]: 1
     ready: http://127.0.0.1:8080
5/5  Coding agents
     found: opencode, claude
     connect opencode to this server (edits its config; the old one is kept as .bak)? [y/N]: y
Running at http://127.0.0.1:8080. Ctrl+C stops it.
```

**For scripts** (no questions): `moe-cache launch --yes --model D:\models\x.gguf` starts that file for chat; `--use agents` or `--agent` starts agent mode; `--agent opencode` also connects OpenCode once the server answers (bare `--agent` connects every agent found); `--start on-demand|no` chooses what step 4 does; `--port N`; `--dry-run` shows the steps and commands and starts nothing. `--yes` alone never downloads and never edits an agent's config: a download needs `--download`, an agent connection needs `--agent`. With `--yes` and no `--model` it takes the first suggested model that is already on the PC.

---

The README has the short path; this page keeps every option.

## Get started

**Windows 11?** Go to the [Windows quick start](#windows-quick-start-experimental) below (7 steps, [docs/guides/windows.md](windows.md) has the details). **Linux?** Read on.

**You need:** a `llama-server` from llama.cpp's official downloads (the Windows `.zip` and the Linux `llama-bNNNNN-bin-ubuntu-*.tar.gz` files are built with the shared ggml libraries moe-cache needs; we tested the Windows ones, not the Linux ones) or your own build with `-DBUILD_SHARED_LIBS=ON`; Python 3.8 or newer (3.11 or newer only for `connect codex --write`); and a MoE model as a `.gguf` file (step 2 below). A GPU is optional. Tested llama.cpp: b12969 (the build in the kit since v0.3.9.2: Windows and the Linux `-ggml0.26` file), b12651 (the v0.3.9 kit build) and b12207 (an earlier kit build, ggml 0.29.0, backend API 3); older llama.cpp builds and backend API 2 (ggml 0.25) are not tested any more (since 2026-11-26), each Linux API needs its own plugin build, see [docs/guides/quickstart.md](quickstart.md). Other versions may work; `check` tells you.
Ollama user? The models in `ollama list` are plain GGUF files: the path is on the line starting with `FROM` in `ollama show NAME --modelfile`.

### 1. Install (pick one)

| | Best if | What you do |
|---|---|---|
| **A. Prebuilt** (2 minutes) | you already have a `llama-server` built with shared ggml libraries (see above) | download the file for your system from [Releases](https://github.com/IbrahimSiddiqui007/moe-cache/releases) (table below), then `tar xzf` it and `cd` into the folder. Releases built by CI can be verified: `gh attestation verify FILE.tar.gz -R IbrahimSiddiqui007/moe-cache` |
| **B. One script** (10 to 20 minutes) | fresh Ubuntu / Debian, nothing installed | `git clone https://github.com/IbrahimSiddiqui007/moe-cache && cd moe-cache && ./install.sh` (add `--vulkan` for AMD / Intel / NVIDIA through Vulkan). It builds the matching llama.cpp and the plugin and prints the next commands. We have not tried it on Ubuntu yet (only on Arch with `--no-apt`); on Debian 12 `--vulkan` fails because its `glslc` is too old for the flash-attention shaders (they use cooperative matrices), so there use a newer Vulkan SDK or a newer release than Debian 12: please report problems, and prefer A with the official llama.cpp download if it fits you. |
| **C. From source** | you want to build it yourself | `git clone ... && cd moe-cache && ./build.sh` (needs g++; finds `libggml-base.so` next to your llama-server, or set `GGML_LIB_DIR`) |

Which file to download (`vX.Y.Z` stands for the newest version on the Releases page; replace it with that number):

| Your system | File on the Releases page |
|---|---|
| Windows 11 | `moe-cache-vX.Y.Z-windows-x64.zip` |
| Linux, llama.cpp from commit `23b0202a1` or newer (ggml 0.26 and up, including today's ggml 0.29) | `moe-cache-vX.Y.Z-ggml0.26-linux-x86_64.tar.gz`: **includes llama.cpp b13565 (from v0.4.0; b12969 in v0.3.9.2 to v0.3.10.x, b12651 in v0.3.9; Vulkan + CPU build, with moe-cache's patch set: 0097 (Windows only), 0108 (AVX-512 CPUs) and 0111 on by default, the hand-over patches turned on by the launcher where their check holds, the error-path fixes 0093 and 0106 without a switch, the other patches off unless switched on) in its `llama/` folder**, so there is nothing else to download |
| Linux, older llama.cpp (ggml 0.24 / 0.25, up to commit `7fe450e19`, e.g. Arch `llama.cpp-cuda`) | `moe-cache-vX.Y.Z-linux-x86_64.tar.gz` (no llama.cpp inside: it needs your own build of that era) |

Not sure? Run `check` (step 3): it says which file fits.

**Linux, the `-ggml0.26` file:** the launcher, `check`, the picker and the control page find the bundled `llama/llama-server` by themselves (llama.cpp's MIT licence and a note are next to it; since v0.3.8 it is llama.cpp (b13565 from v0.4.0; b12969 in v0.3.9.2 to v0.3.10.x; b12651 in v0.3.9; b12207 before) built by this project's CI from the official source plus the patch set in `patches/llama.cpp` (0097 (Windows only), 0108 (AVX-512 CPUs) and 0111 on by default, the hand-over patches turned on by the launcher where their check holds, the error-path fixes 0093 and 0106 without a switch, the other patches off unless switched on), with the tarball's sha256 and a build attestation; the official unpatched build still works: put it on the `PATH` or name it in `LLAMA_SERVER`). A `llama-server` of your own wins when it is named in `LLAMA_SERVER`, or when it is on the `PATH` and a plugin that ships with the kit supports it (a `PATH` llama-server of an older ggml, such as a distro's, gives way to the bundled one, and the start-up line says so), and among the default folders the newest build wins: use that for a CUDA or ROCm card (the bundled build is the Vulkan + CPU one: AMD, Intel and NVIDIA through Vulkan; it needs `sudo apt install libvulkan1 mesa-vulkan-drivers` on Ubuntu / Debian). `./install.sh` in that folder builds nothing and needs no compiler; `./install.sh --own-llama` builds llama.cpp as before.

**Windows (experimental)**: steps below and in [docs/guides/windows.md](windows.md).
**Windows may warn: "unknown publisher".** The kit's DLLs and `.bat` files are not code-signed (a certificate costs money every year; the code is
open source and the zip is built by GitHub Actions from the tagged commit), so Windows treats the downloaded zip as untrusted. Before you
extract it: right-click the zip > **Properties** > tick **Unblock** > **OK**. If SmartScreen still says "Windows protected your PC", click
**More info** > **Run anyway**. To check that your zip is the one CI built, compare its SHA256 with `SHA256SUMS-windows` on the release page:
`Get-FileHash moe-cache-vX-windows-x64.zip` in PowerShell (or `gh attestation verify moe-cache-vX-windows-x64.zip -R IbrahimSiddiqui007/moe-cache`).

### 2. Get a model (once)

Models are single `.gguf` files from Hugging Face, 20-120 GB each. **Not sure which one?** `python3 bin/moe_cache.py pick` (Windows: `python bin\moe_cache.py pick`) reads your RAM, graphics card and free disk, names one model and prints the download command; it never downloads by itself. That command starts with `hf`: install it once with `pip install -U huggingface_hub`. You need free disk space of the file size plus about 10 GB. Keep the file on an SSD, for example in `D:\models`. Any MoE GGUF you already have works too (Ollama's models are plain GGUF files, see above).

### 3. Check your setup (changes nothing)

| System | Command |
|---|---|
| Linux | `bin/moe-cache-check /path/to/model.gguf --llama-server /path/to/llama-server` |
| Windows | `python bin\moe_cache.py check D:\models\model.gguf --llama-server C:\llama\llama-server.exe` |

Every line says OK, WARN or FAIL and what to do about it (it also times a short read test on the model's drive and warns when the drive is too slow). Add `--run` to also start llama-server with the plugin for one short request (about a
minute): "cache runs: yes" means the cache really computed on your machine. **Run this first, on Windows too.** `check` and `doctor` are the same command; it checks the GPU, RAM, the model's drive and llama-server, and ends with a table of your GPU, driver, RAM, disk and llama-server and a list of what to fix.
If the GPU also drives your screen and answers slow down sharply, the card is too full: add `--gpu-margin 2` to the server command (GiB of VRAM left free; default about 0.5).
**Using the PC while a model runs?** By default moe-cache takes almost everything (RAM up to total minus 4 GiB or 12.5 %, whichever is more, the GPU, all cores), so the desktop can stutter. Tick **Leave room for me** on the control page, or add `--leave-room`: the server then keeps 8 GiB or 25 % of the RAM (whichever is more), 2 GB of GPU memory and 2 CPU cores free and runs at a lower priority; smoother PC, slower model (`MOE_CACHE_LEAVE_ROOM=1` makes it the default). A desktop with a CPU that has its own graphics (most Ryzen 7000/9000, Intel non-F): plug the monitor into the **motherboard**, so the graphics card holds no desktop memory at all.

### 4. Run your model

Not sure which model fits your machine? `python3 bin/moe_cache.py pick` recommends one (see **Which model for my machine?** below); `pick --apply` makes it the default for `moe-cache-server` without a file name.

```bash
bin/moe-cache-server /path/to/model.gguf --ram 12 --llama-server /path/to/llama-server --open
```
`--ram 12` tells the launcher to size the cache and the GPU/CPU plan for 12 GB (a sizing hint, not a limit; the hard cap is `--max-ram`); leave it out to use what is free. The launcher plans the GPU/CPU split from your free VRAM, starts `llama-server` with the plugin and opens the chat page (the same address, `http://localhost:8080`, is an OpenAI-compatible API for editors, Open WebUI and scripts).

**The first start is slow.** The server is ready after about 20 seconds; the first answer to a long prompt can take minutes on a model bigger than your RAM (a cold first turn of 7,461 tokens on our laptop, [docs/guides/agents.md](agents.md); a 63k-token prompt on our Windows PC, RESULTS 64). The chat page shows progress. Later turns are much faster because the conversation is kept.

**Speed options that change the answers a little (all off by default; the launcher suggests `--fast` when it would help):**

| Option | What it does | Cost |
|---|---|---|
| `--fast` | faster only in a laptop test with memory far below the model; no win on the PC | output no longer identical to stock |
| `--fast=2` | a stronger level for memory far below the model size (Flash-Next at 12 GB: faster than `--fast`) | same answers in different words |
| `--fast=kv` | only the q8_0 KV cache (half the KV memory; at ctx 262144 the freed memory bought more GPU layers on our test PC, RESULTS 72, an older plan; speed figures follow in a later release) | on the quality gate's 512-token windows inside a 4k-8k context, mean KL 0.0045-0.015 against f16 (laptop and our test PC): Flash-Next Q2_0 passed (KL 0.0079, top-1 96.7 %, 190/202 tasks = stock); Flash-Next IQ3_XXS **failed** the strict gate (KL 0.014-0.015, top-1 94.1-94.8 %, under the 95 % limit; one run) and passed only our same-meaning check (10 of 10 document questions at 55k kept their meaning); a later 8k run passed thinly (Flash-Next IQ3_XXS, llama.cpp b12651, KL 0.011, top-1 95.5 %, one run, machine not recorded). Longer contexts: Flash-Next KL 0.009 at 32k and 0.011 at 60k (one probe; machine and quant not recorded); on one laptop model (Qwen3-30B-A3B Q4_K_M) the KL at 8k and 32k was about the same as the KL from halving `-ub` with the f16 KV cache (32k chat 0.0049 against 0.0053; documents up to 0.0006 above it; one run each, a forecast); nothing measured at 64k or above; opt-in since 2026-12-03 (it was the default from 128k context); users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next; the launcher still picks it itself when f16 cannot fit the GPU at all |
| `--long-prompt` (default from 32k to 128k context; `--no-long-prompt` turns it off) | the long-prompt mode (default since v0.3.8): a prompt chunk of 4096 tokens (`-ub 4096`) with the f16 KV cache since 2026-12-03 (before it also used q8_0), only when the memory plan of your card leaves room for it (else nothing changes). **With f16, speed was measured for one model only and quality is not measured**; answers may be slower. For agents and documents; the page has it as **Long-prompt mode** | a bigger batch can change the rounding of a few tokens; `--exact` and `--stock` keep it off; your own `--ub` or `--fast` win |
| `--fast=fewer` | `--fast` plus two fewer experts per token on the CPU-held layers | failed the gate on the PC at 64k (KL 0.0637 over 0.060, no speed win; 2026-11-09 screen, one run); the 4k run (KL 0.034, 192/202 tasks) is not the shipped scope |

**Easiest: the control page**: `bin/moe-cache-server --ui` (Windows: double-click `moe-cache.bat` in the kit folder) opens http://127.0.0.1:8070, a three-pane
chat app: left your chats and models (each with the planner's verdict: fits in RAM, needs the cache or fits on the GPU, and why in one sentence),
centre the chat with a speed chip per answer, right live tok/s, cache hit rate, SSD reads, RAM and VRAM, plus a settings drawer (RAM/VRAM budget,
context, mode, MTP). "Quick benchmark" runs a short fixed request and, in one click, the same on stock llama-server for comparison. See [docs/guides/gui.md](gui.md).

**Coding agents (Hermes Agent, OpenCode).** They only talk to an OpenAI-compatible address; moe-cache provides it. Easiest, a local OpenAI-compatible server: a small
listener that loads the model on the first request and unloads it when idle (`--install-autostart` starts it at every login):
```bash
python3 bin/moe_cache.py on-demand /path/to/model.gguf --llama-server /path/to/llama-server --install-autostart
python3 bin/moe_cache.py connect hermes --write      # and/or: connect opencode --write (writes URL, model, 65k context, API key); connect claude prints the lines for Claude Code
```
**Agent context limit.** Keep the agent's own context limit below the server's window (65536 by default); the reason and the numbers are in [docs/guides/agents.md](agents.md#keep-the-agents-own-context-limit-below-the-servers).

Several models: `on-demand /path/to/model2.gguf --add` adds one; the request's `"model"` picks it, one is loaded at a time (`connect opencode` lists them all).
Or start a server yourself with `bin/moe-cache-server /path/to/model.gguf --agent` and run the same `connect` line. Measured on a Windows desktop
(RESULTS 60, recorded sessions replayed, cold, stock vs moe-cache): Flash-Next (68 GB on 32 GB RAM) OpenCode session 175 -> 73 s, Hermes 164 -> 82 s,
two agents at once 335 -> 145 s. Details and the Desktop-app steps: [docs/guides/agents.md](agents.md).

### Windows quick start (experimental)

| Step | What to do |
|---|---|
| 1. llama.cpp | **Included in the kit from v0.3.3** (folder `llama\`: llama.cpp b13565 Vulkan (from v0.4.0; b12969 in v0.3.9.2 to v0.3.10.x, b12651 in v0.3.9), our build plus moe-cache's patch set (0097 (Windows only), 0108 (AVX-512 CPUs) and 0111 on by default, the hand-over patches turned on by the launcher where their check holds, the error-path fixes 0093 and 0106 without a switch, the other patches off unless switched on); older kits carry the unmodified official build). With an older kit: download the **Vulkan** zip, the file whose name ends in `-bin-win-vulkan-x64.zip`, from [github.com/ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases) and unpack it to `C:\llama`. Use it for AMD, Intel and NVIDIA cards; the CUDA zip is untested with moe-cache, skip the HIP and SYCL zips. The kit's build is b13565 (CI only, its PC kit test is pending); earlier kits had b12969, b12651 and b12207; newer builds should work and `check` (step 5) tells you if not |
| 2. Python | Python 3.8 or newer from python.org (tick "Add python.exe to PATH"). If typing `python` opens the Microsoft Store instead, use `py` in its place |
| 3. The kit | Download `moe-cache-vX.Y.Z-windows-x64.zip` (take the newest version) from this project's [releases](https://github.com/IbrahimSiddiqui007/moe-cache/releases) and unzip it, e.g. to `C:\moe-cache` |
| 4. A model | Not sure which? `python bin\moe_cache.py pick` names one and prints the download command (see **2. Get a model** above; `pip install -U huggingface_hub` first). Keep the file on an SSD, e.g. `D:\models`, with the file size plus 10 GB free |
| 5. Check | In a command prompt in the kit folder: `python bin\moe_cache.py check D:\models\model.gguf` (finds the kit's `llama\llama-server.exe`, or `C:\llama\llama-server.exe`, by itself; `--version` prints the version). Every line says OK, WARN or FAIL and what to do |
| 6. Run | Double-click `moe-cache.bat`: the control page opens; pick a model and press Start. The first start is slow, see "The first start is slow" above. `moe-cache.bat --shortcut` adds it to the Start menu. Or in a command prompt: `python bin\moe_cache.py server D:\models\model.gguf --llama-server C:\llama\llama-server.exe --open` |
| 7. Agents | Add `--agent`, then `python bin\moe_cache.py connect opencode --write` (or `hermes`); the page also has Connect buttons |

Keep the Windows page file at "system managed" (or 14 GB or more): the cache costs no commit (it keeps experts in read-only views of the model file), but Windows counts the GPU's memory against RAM + page file. Details and known limits: [docs/guides/windows.md](windows.md).

### 5. Optional: prove it is correct and measure it on your machine

Linux (from the tarball or a checkout; the Windows kit has `tools\windows_test.ps1` instead, see docs/guides/windows.md):

```bash
tests/identity.sh /path/to/model.gguf --llama-server /path/to/llama-server      # PASS = the same tokens as stock llama.cpp
```

More detail, troubleshooting and the Vulkan build: [docs/guides/quickstart.md](quickstart.md).

## Benchmark it on your own model and your own use case

**Quick, on Windows or Linux:** `python bin/moe_cache.py bench-report MODEL.gguf` runs stock llama.cpp and moe-cache (stock, moe-cache, moe-cache, stock)
on a model bigger than your RAM and writes a report to paste into a [Benchmark report issue](https://github.com/IbrahimSiddiqui007/moe-cache/issues/new?template=benchmark_report.yml).
It only measures, and the report holds no prompts, answers or names. Recipe: [docs/guides/share-your-numbers.md](share-your-numbers.md). Reports from other machines are very welcome.

The older stand-alone benchmark repository ([moe-cache-benchmark](https://github.com/IbrahimSiddiqui007/moe-cache-benchmark)) is no longer maintained: use `bench-report` above or **Share my numbers** on the control page.
Clone it next to this folder (or set `MOE_CACHE_DIR` for the benchmark tool) and it finds the plugin and the planner by itself.
