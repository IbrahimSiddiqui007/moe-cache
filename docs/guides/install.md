# Install moe-cache and run it (Windows 11 and Linux)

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

A kit with a `python\` folder brings its own Python (python.org's Windows embeddable package; the installer copies it to `%LOCALAPPDATA%\moe-cache\python\` and the `moe-cache` command uses it; tested in Windows CI with no Python on the PATH). Kits without that folder (every release before the one that adds it) need Python 3.8 or newer (`winget install Python.Python.3.12`, or python.org); the installer never installs Python itself and says so if one is needed and missing. To use your own Python with any kit, set `MOE_CACHE_PYTHON` to its `python.exe`. It downloads the Windows zip of the release (the official llama.cpp is inside), **checks it against `SHA256SUMS-windows` and refuses if it does not match**, unpacks to `%LOCALAPPDATA%\moe-cache\kit`, writes the command `%LOCALAPPDATA%\moe-cache\bin\moe-cache.cmd` and adds that `bin` folder to **your user PATH** (never the machine PATH). Open a new terminal, then:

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
| 4. Starting | | **1** the server in this window (Ctrl+C stops it), **2** on-demand: a small listener that loads the model on the first request and lets go of the memory when idle (the expert cache's RAM after 5 minutes without a request, the whole model after 15; `on-demand --idle-release N --idle N` changes them), **3** only print the commands. It waits until the model answers |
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

The README has the short path; this page keeps every option. Building llama.cpp or the plugin yourself: [build from source](build-from-source.md).

## Other ways to install

**You need:** Python 3.8 or newer (3.11 or newer only for `connect codex --write`; a Windows kit with a `python\` folder brings its own) and a MoE model as a `.gguf` file (step 2 below); a GPU is optional. The Windows zip and the Linux `-ggml0.26` tarball include llama.cpp, so nothing else is needed. With the other Linux file, or your own llama.cpp, you also need a `llama-server` built with the shared ggml libraries moe-cache needs: llama.cpp's official downloads (the Windows `.zip` and the Linux `llama-bNNNNN-bin-ubuntu-*.tar.gz` files; we tested the Windows ones, not the Linux ones) or your own build with `-DBUILD_SHARED_LIBS=ON`. Tested llama.cpp: b13565 (the kits' build from v0.4.0), b12969 (v0.3.9.2 to v0.3.10.x), b12651 (v0.3.9) and b12207 (ggml 0.29.0, backend API 3); each needs the plugin built for its backend API ([build from source](build-from-source.md#which-plugin-build-for-which-llamacpp)). Other versions may work; `check` tells you.
Ollama user? The models in `ollama list` are plain GGUF files: the path is on the line starting with `FROM` in `ollama show NAME --modelfile`.

### 1. Install (pick one)

| | Best if | What you do |
|---|---|---|
| **A. Prebuilt** (2 minutes) | Windows 11, or Linux with or without your own `llama-server` | download the file for your system from [Releases](https://github.com/IbrahimSiddiqui007/moe-cache/releases) (table below). Windows: unzip it (see [Windows step by step](#windows-step-by-step)). Linux: `tar xzf` it and `cd` into the folder. Releases built by CI can be verified: `gh attestation verify FILE -R IbrahimSiddiqui007/moe-cache` |
| **B. One script** (10 to 20 minutes) | fresh Ubuntu / Debian, nothing installed | `git clone https://github.com/IbrahimSiddiqui007/moe-cache && cd moe-cache && ./install.sh`: builds the matching llama.cpp and the plugin ([build from source](build-from-source.md) has the caveats) |
| **C. From source** | you want to build it yourself | [build from source](build-from-source.md) |

Which file to download (`vX.Y.Z` stands for the newest version on the Releases page; replace it with that number):

| Your system | File on the Releases page |
|---|---|
| Windows 11 | `moe-cache-vX.Y.Z-windows-x64.zip` (llama.cpp included in `llama\`) |
| Linux, llama.cpp from commit `23b0202a1` or newer (ggml 0.26 and up), or no llama.cpp yet | `moe-cache-vX.Y.Z-ggml0.26-linux-x86_64.tar.gz`: **includes llama.cpp b13565 (from v0.4.0; b12969 in v0.3.9.2 to v0.3.10.x, b12651 in v0.3.9; Vulkan + CPU build, with moe-cache's patch set: 0097 (Windows only), 0108 (AVX-512 CPUs) and 0111 on by default, the hand-over patches turned on by the launcher where their check holds, the error-path fixes 0093 and 0106 without a switch, the other patches off unless switched on) in its `llama/` folder**, so there is nothing else to download |
| Linux, older llama.cpp (ggml 0.24 / 0.25, up to commit `7fe450e19`, e.g. Arch `llama.cpp-cuda`) | `moe-cache-vX.Y.Z-linux-x86_64.tar.gz` (no llama.cpp inside: it needs your own build of that era) |

Not sure? Run `check` (step 3): it says which file fits.

**Linux, the `-ggml0.26` file:** the launcher, `check`, the picker and the control page find the bundled `llama/llama-server` by themselves (llama.cpp's MIT licence and a note are next to it, and `llama/PATCHES-moe-cache.txt` names the patches and which are on by default; it is llama.cpp built by this project's CI from the official source plus the patch set in `patches/llama.cpp`, with the tarball's sha256 and a build attestation; the official unpatched build still works: put it on the `PATH` or name it in `LLAMA_SERVER`). A `llama-server` of your own wins when it is named in `LLAMA_SERVER`, or when it is on the `PATH` and a plugin that ships with the kit supports it (a `PATH` llama-server of an older ggml, such as a distro's, gives way to the bundled one, and the start-up line says so), and among the default folders the newest build wins: use that for a CUDA or ROCm card (the bundled build is the Vulkan + CPU one: AMD, Intel and NVIDIA through Vulkan; it needs `sudo apt install libvulkan1 mesa-vulkan-drivers` on Ubuntu / Debian). `./install.sh` in that folder builds nothing and needs no compiler; `./install.sh --own-llama` builds llama.cpp as before. The plugin needs glibc 2.34 or newer and a libstdc++ from GCC 12 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later).

Which `llama-server` on Linux?

| Your situation | Use |
|---|---|
| no llama.cpp yet | the one in the `-ggml0.26` tarball (found by itself) |
| Arch / CachyOS with the AUR package `llama.cpp-cuda` | `/usr/bin/llama-server` (this is what we test with) |
| Anything else | the official llama.cpp download for your system (`llama-bNNNNN-bin-ubuntu-*.tar.gz`; built with shared libraries; not tested by us on Linux; the plugin prints a version warning if the version differs), or [build the matching commit](build-from-source.md) |

### Windows step by step

| Step | What to do |
|---|---|
| 1. The kit | Download `moe-cache-vX.Y.Z-windows-x64.zip` (take the newest version) from this project's [releases](https://github.com/IbrahimSiddiqui007/moe-cache/releases). **Unblock it before you extract it** (see below), then unzip it, e.g. to `C:\moe-cache` |
| 2. llama.cpp | **Included in the kit** (folder `llama\`: llama.cpp b13565 Vulkan from v0.4.0; b12969 in v0.3.9.2 to v0.3.10.x, b12651 in v0.3.9; our build plus moe-cache's patch set, as on Linux above; kits before v0.3.3 had none). It works for AMD, Intel and NVIDIA cards. Your own llama.cpp instead: the **Vulkan** zip, the file whose name ends in `-bin-win-vulkan-x64.zip`, from [github.com/ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases), unpacked to `C:\llama`; the CUDA zip is untested with moe-cache, and the HIP zip was slower in our test; skip the SYCL zip. The kit's b13565 build is tested in CI; its PC kit test is pending |
| 3. Python | A kit with a `python\` folder brings its own: use `python\python.exe` where the steps below say `python`. Kits without it (every release before the one that adds it): Python 3.8 or newer from python.org (tick "Add python.exe to PATH"), standard library only; if typing `python` opens the Microsoft Store instead, use `py` in its place |
| 4. A model | Not sure which? `python bin\moe_cache.py pick` names one and prints the download command (see [2. Get a model](#2-get-a-model-once)) |
| 5. Check | In a command prompt in the kit folder: `python bin\moe_cache.py check D:\models\model.gguf` (finds the kit's `llama\llama-server.exe`, or `C:\llama\llama-server.exe`, by itself; `--version` prints the version). Every line says OK, WARN or FAIL and what to do |
| 6. Run | Double-click `moe-cache.bat`: the control page opens; pick a model and press Start. The first start is slow, see [4. Run your model](#4-run-your-model). `moe-cache.bat --shortcut` adds it to the Start menu. Or in a command prompt: `python bin\moe_cache.py server D:\models\model.gguf --open` |
| 7. Agents | Add `--agent`, then `python bin\moe_cache.py connect opencode --write` (or `hermes`); the page also has Connect buttons |

**Windows may warn: "unknown publisher".** The kit's DLLs and `.bat` files are not code-signed (a certificate costs money every year; the code is open source and the zip is built by GitHub Actions from the tagged commit), so Windows treats the downloaded zip as untrusted. Before you extract it: right-click the zip > **Properties** > tick **Unblock** > **OK**. If SmartScreen still says "Windows protected your PC", click **More info** > **Run anyway**. To check that your zip is the one CI built, compare its SHA256 with `SHA256SUMS-windows` on the release page: `Get-FileHash moe-cache-vX-windows-x64.zip` in PowerShell (or `gh attestation verify moe-cache-vX-windows-x64.zip -R IbrahimSiddiqui007/moe-cache`).

**Page file.** Keep the Windows page file at "system managed" (or 14 GB or more): the cache costs no commit (it keeps experts in read-only views of the model file), but Windows counts the GPU's memory against RAM + page file. What the launcher does by itself on Windows, the known limits and where the RAM goes: [platforms, Windows in detail](../reference/platforms.md#windows-in-detail).

`--llama-server` can be left out when llama.cpp is in the kit or unpacked to `C:\llama` (or `LLAMA_SERVER` is set, or llama-server is on the PATH). The bash wrappers (`moe-cache-server` ...) do not run on Windows: use `python bin\moe_cache.py <command>` wherever this page says `bin/moe-cache-...`.

### 2. Get a model (once)

Models are single `.gguf` files from Hugging Face, 20-120 GB each. **Not sure which one?** `python3 bin/moe_cache.py pick` (Windows: `python bin\moe_cache.py pick`) reads your RAM, graphics card and free disk, names one model and prints the download command; it never downloads by itself. That command starts with `hf`: install it once with `pip install -U huggingface_hub`. You need free disk space of the file size plus about 10 GB. Keep the file on an SSD, for example in `D:\models`. Any MoE GGUF you already have works too (Ollama's models are plain GGUF files, see above).

### 3. Check your setup (changes nothing)

| System | Command |
|---|---|
| Linux | `bin/moe-cache-check /path/to/model.gguf --llama-server /path/to/llama-server` |
| Windows | `python bin\moe_cache.py check D:\models\model.gguf --llama-server C:\llama\llama-server.exe` |

Every line says OK, WARN or FAIL and what to do about it: whether your llama-server can load the plugin, whether a GPU is found, whether the model is a MoE and can be read with direct reads, and how the model size compares with your memory (it also times a short read test on the model's drive and warns when the drive is too slow). Add `--run` to also start llama-server with the plugin for one short request (about a minute): "cache runs: yes" means the cache really computed on your machine. **Run this first, on Windows too.** `check` and `doctor` are the same command; it ends with a table of your GPU, driver, RAM, disk and llama-server and a list of what to fix.
If the GPU also drives your screen and answers slow down sharply, the card is too full: add `--gpu-margin 2` to the server command (GiB of VRAM left free; default about 0.5).
**Using the PC while a model runs?** By default moe-cache takes almost everything (RAM up to total minus 4 GiB or 12.5 %, whichever is more, the GPU, all cores), so the desktop can stutter. Tick **Leave room for me** on the control page, or add `--leave-room`: the server then keeps 8 GiB or 25 % of the RAM (whichever is more), 2 GB of GPU memory and 2 CPU cores free and runs at a lower priority; smoother PC, slower model (`MOE_CACHE_LEAVE_ROOM=1` makes it the default). A desktop with a CPU that has its own graphics (most Ryzen 7000/9000, Intel non-F): plug the monitor into the **motherboard**, so the graphics card holds no desktop memory at all.

### 4. Run your model

Not sure which model fits your machine? `python3 bin/moe_cache.py pick` recommends one; `pick --apply` makes it the default for `moe-cache-server` without a file name.

```bash
bin/moe-cache-server /path/to/model.gguf --ram 12 --llama-server /path/to/llama-server --open
```

- `--ram 12` is the memory (GB) the cache and the GPU/CPU plan are sized for. It is a sizing hint, not a hard limit (the hard cap is `--max-ram`). Leave it out to use the free RAM.
- The launcher asks the planner how many layers' experts can live on your GPU, keeps the rest in the managed cache, starts `llama-server` with the plugin and opens the chat page (the same address, `http://localhost:8080`, is an OpenAI-compatible API for editors, Open WebUI and scripts).
- `--dry-run` prints the exact command without starting anything. `--n-cpu-moe N` forces the split yourself (N layers keep their experts on the CPU).
- `--cpu-only` runs on the processor alone (llama-server gets `--device none -ngl 0`). The launcher also chooses it by itself when `llama-server --list-devices` answers and lists no GPU; a `--device` of your own (after `--`) wins.
- The first start of a model that fits in the memory the server may use may spend up to 180 s auto-tuning; `--retune` measures again, `--exact` or your own flags skip it. On Windows the launcher may refuse to start when free memory commit is too low: close big programs or raise the page file as the message says (see [TROUBLESHOOTING](troubleshooting.md#crashes-on-windows-with-other-programs-open); `--no-commit-check` skips the check).
- The first run learns which experts your prompts use and saves a profile in `~/.cache/moe-cache/`; later runs warm-start from it. To prepare one first (or with your own prompts): `bin/moe-cache-learn /path/to/model.gguf --ram 20 --llama-server /path/to/llama-server [--prompts my_prompts.txt]`.

**The first start is slow.** The server is ready after about 20 seconds; the first answer to a long prompt can take minutes on a model bigger than your RAM (a cold first turn of 7,461 tokens on our laptop, [docs/guides/agents.md](agents.md); a 63k-token prompt on our Windows PC, old Windows results diary, section 64). The chat page shows progress. Later turns are much faster because the conversation is kept.

**What the default changes.** The default is not byte-identical to plain llama.cpp: long-prompt mode from 32k context when the card has room and the model is bigger than RAM (a model that fits in RAM is left off), f16 KV cache (q8_0 only when f16 cannot fit the card), and prompt n-gram drafting for any dense, non-recurrent model (measured only on Qwen3-4B wholly on the GPU; on by default for users, `--no-ngram` turns it off; our speed tests run with it off). MTP drafting is off by default since 2026-12-28 (a wrong-output guard; the scope of the check is in the [CHANGELOG](../../CHANGELOG.md); `--mtp` turns it on). `--exact` turns every token-changing default off and gives plain llama.cpp's tokens.

**Speed options that change the answers a little (all off by default; the launcher suggests `--fast` when it would help):**

| Option | What it does | Cost |
|---|---|---|
| `--fast` | also skips a low-ranked expert that is not in RAM instead of reading it from the SSD; faster only in a laptop test with memory far below the model; no win on the PC | output no longer identical to stock; about 1 top token in 40-50 differs from stock |
| `--fast=2` | up to 4 low-ranked picks may be skipped (at least half are kept), for memory far below the model size (Flash-Next at 12 GB: faster than `--fast`) | same answers in different words; KL 0.022 |
| `--fast=kv` | only the q8_0 KV cache (half the KV memory), every expert is computed (at ctx 262144 the freed memory bought more GPU layers on our test PC, old Windows results diary section 72, an older plan; speed figures follow in a later release) | on the quality gate's 512-token windows inside a 4k-8k context, mean KL 0.0045-0.015 against f16 (laptop and our test PC): Flash-Next Q2_0 passed (KL 0.0079, top-1 96.7 %, 190/202 tasks = stock); Flash-Next IQ3_XXS **failed** the strict gate (KL 0.014-0.015, top-1 94.1-94.8 %, under the 95 % limit; one run) and passed only our same-meaning check (10 of 10 document questions at 55k kept their meaning); a later 8k run passed thinly (Flash-Next IQ3_XXS, llama.cpp b12651, KL 0.011, top-1 95.5 %, one run, machine not recorded). Longer contexts: Flash-Next KL 0.009 at 32k and 0.011 at 60k (one probe; machine and quant not recorded); on one laptop model (Qwen3-30B-A3B Q4_K_M) the KL at 8k and 32k was about the same as the KL from halving `-ub` with the f16 KV cache (32k chat 0.0049 against 0.0053; documents up to 0.0006 above it; one run each, a forecast); nothing measured at 64k or above; opt-in since 2026-12-03 (it was the default from 128k context); users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next; the launcher still picks it itself when f16 cannot fit the GPU at all |
| `--long-prompt` (default from 32k to 128k context; `--no-long-prompt` turns it off) | the long-prompt mode (default since v0.3.8): a prompt chunk of 4096 tokens (`-ub 4096`) with the f16 KV cache since 2026-12-03 (before it also used q8_0), only when the memory plan of your card leaves room for it (else nothing changes). **With f16, speed was measured for one model only and quality is not measured**; answers may be slower. For agents and documents; the page has it as **Long-prompt mode** | a bigger batch can change the rounding of a few tokens; `--exact` and `--stock` keep it off; your own `--ub` or `--fast` win |
| `--fast=fewer` | `--fast` plus two fewer experts per token on the CPU-held layers | failed the gate on the PC at 64k (KL 0.0637 over 0.060, no speed win; 2026-11-09 screen, one run); the 4k run (KL 0.034, 192/202 tasks) is not the shipped scope |

**Easiest: the control page**: `bin/moe-cache-server --ui` (Windows: double-click `moe-cache.bat` in the kit folder) opens http://127.0.0.1:8070, a three-pane chat app with your models (each with the planner's verdict and why), the chat, live speed, cache hit rate, expert reads, RAM and VRAM, and a settings drawer. See [docs/guides/gui.md](gui.md).

**Coding agents (Hermes Agent, OpenCode).** They only talk to an OpenAI-compatible address; moe-cache provides it. Easiest, a local OpenAI-compatible server: a small
listener that loads the model on the first request and unloads it when idle (`--install-autostart` starts it at every login):
```bash
python3 bin/moe_cache.py on-demand /path/to/model.gguf --llama-server /path/to/llama-server --install-autostart
python3 bin/moe_cache.py connect hermes --write      # and/or: connect opencode --write (writes URL, model, 65k context, API key); connect claude prints the lines for Claude Code
```
**Agent context limit.** Keep the agent's own context limit below the server's window (65536 by default); the reason and the numbers are in [docs/guides/agents.md](agents.md#keep-the-agents-own-context-limit-below-the-servers).

Several models: `on-demand /path/to/model2.gguf --add` adds one; the request's `"model"` picks it, one is loaded at a time (`connect opencode` lists them all).
Or start a server yourself with `bin/moe-cache-server /path/to/model.gguf --agent` and run the same `connect` line. Measured on a Windows desktop
(old Windows results diary, section 60, recorded sessions replayed, cold, stock vs moe-cache): Flash-Next (68 GB on 32 GB RAM) OpenCode session 175 -> 73 s, Hermes 164 -> 82 s,
two agents at once 335 -> 145 s. Details and the Desktop-app steps: [docs/guides/agents.md](agents.md).

### 5. Optional: prove it is correct on your model (1-5 minutes)

```bash
tests/identity.sh /path/to/model.gguf --llama-server /path/to/llama-server      # PASS = the same tokens as stock llama.cpp
```

It runs the model once without and once with the plugin and compares the generated tokens. You want `PASS` (identical). Do this once per model. The Windows kit has `tools\windows_test.ps1` instead ([build from source, Windows](build-from-source.md#windows-build-the-plugin-dll-and-run-the-identity-test)).

## What speed to expect

Rule of thumb from our measurements: if the model fits in your RAM, stock llama.cpp is usually as good or better, and the launcher runs it for a dense model, when every expert fits on the graphics card, and since v0.3.9 when the model only nearly fits the GPU (the plugin plan would keep more than 1.29 times stock's expert layers on the CPU; `--always-plugin` keeps the plugin). A MoE model that fits in RAM but keeps some expert layers on the CPU runs through the plugin by default (since v0.3.8), also with no GPU (the planner then puts every expert layer on the CPU); `--stock` or `MOE_CACHE_STOCK_WHEN_FITS=1` runs plain llama.cpp instead. Evidence: on one laptop with an 8 GB card the plugin was not faster than stock for such a model (release code, paired 40k-token chat; an earlier gain did not reproduce); on our test PC (16 GB card), Qwen3.6-35B-A3B IQ3_XXS with 7 expert layers on the CPU and the plugin forced on was about the same as stock in a 65k conversation (dated: v0.3.8, llama.cpp b12064, two runs per arm; not measured again on this release, so no figure is quoted here); a later one-run forecast on our test PC of the plugin's own plan for that model was slower than stock, but its arms also differed in `-ub`, KV type and expert layers on the CPU, so it is not a clean comparison (no figure quoted). The same rule in the FAQ: [when to use something else](faq.md#when-to-use-something-else).
If it does not fit, moe-cache is the tool meant for it; speed numbers follow in a later release ([Windows desktop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-windows-desktop.md), [old laptop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-old-laptop.md) for Linux).

## Update, uninstall

Update: `moe-cache update --check`, then `update --apply` (see the table at the top), or download the newer release file (in a checkout, pull the repository and run `./build.sh` again). Uninstall: first `python3 bin/moe_cache.py on-demand --remove-autostart` if you set up the on-demand endpoint (its service would keep starting from the deleted folder), then run the installer's uninstall (top of this page) or delete the folder. Other files: `~/.cache/moe-cache/` (usage profiles, control-page settings `ui.json`, the API key `api.key`), benchmark results in `~/.local/share/moe-cache-bench/`, and agent configs that `connect --write` changed (their old versions are kept as `.bak` next to them).

## First-run problems

| Symptom | Fix |
|---|---|
| `plugin disabled` message | `MOE_CACHE_GGUF` must be the model file the server loads; with `moe-cache-server` this is automatic |
| `plugin not loaded` / a version warning | the plugin and your llama-server do not match: take the other release file, or [build the matching plugin](build-from-source.md#which-plugin-build-for-which-llamacpp); `MOE_CACHE_DISABLE=1` runs without the plugin |
| `check` warns "this llama.cpp build is not one we tested" | only a note: the warning names the builds we tested, and other builds usually work; if the plugin does not load, the lines after it say why |
| Server killed by the system ("out of memory") | Lower `--ram`, or close other programs; the cache sizes itself to `--ram` but is not a hard limit, and the rest of the system matters |
| Slower than stock | Normal when the model fits in RAM and the cache is cold: run `bin/moe-cache-learn` once, or just use it for a while |

More: [troubleshooting](troubleshooting.md), [known issues](../reference/known-issues.md).

## Benchmark it on your own model and your own use case

**Quick, on Windows or Linux:** `python bin/moe_cache.py bench-report MODEL.gguf` runs stock llama.cpp and moe-cache (stock, moe-cache, moe-cache, stock)
on a model bigger than your RAM and writes a report to paste into a [Benchmark report issue](https://github.com/IbrahimSiddiqui007/moe-cache/issues/new?template=benchmark_report.yml).
It only measures, and the report holds no prompts, answers or names. Recipe: [docs/guides/share-your-numbers.md](share-your-numbers.md). Reports from other machines are very welcome. A check with a small model (`check MODEL.gguf --run`) only validates the installation; it says nothing about speed on a big model.

The older stand-alone benchmark repository ([moe-cache-benchmark](https://github.com/IbrahimSiddiqui007/moe-cache-benchmark)) is no longer maintained: use `bench-report` above or **Share my numbers** on the control page.
