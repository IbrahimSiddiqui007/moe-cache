# Quick start on Linux: run a MoE model bigger than your RAM with llama.cpp

**The short version** (details below):

```bash
tar xzf moe-cache-vX.Y.Z-ggml0.26-linux-x86_64.tar.gz && cd moe-cache-vX.Y.Z-ggml0.26-linux-x86_64   # 1. get it (Releases page; llama.cpp with ggml 0.25: the file without -ggml0.26)
bin/moe-cache-check /path/to/model.gguf --llama-server /path/to/llama-server              # 2. check
bin/moe-cache-server /path/to/model.gguf --ram 12 --llama-server /path/to/llama-server --open   # 3. run
```

No model yet? `python3 bin/moe_cache.py pick` names one for your machine and prints the download command (`pip install -U huggingface_hub` gives you the `hf` command). Models are 20-120 GB: keep the file size plus about 10 GB of disk free.

**Fastest way on a fresh Ubuntu / Debian machine:** `./install.sh` (see the README). The rest of this page is the manual route.

You need: Linux, `python3`, and a MoE model in GGUF format. With the `-ggml0.26` release file (Option A in section 1) that is all: it includes llama.cpp (b13565 from v0.4.0, b12969 in v0.3.9.2 to v0.3.10.x, b12651 in v0.3.9; our build of llama.cpp plus moe-cache's patch set: 0097 (Windows only), 0108 (AVX-512 CPUs) and 0111 on by default, the hand-over patches turned on by the launcher where their check holds, the error-path fixes 0093 and 0106 without a switch, the other patches off unless switched on), so no compiler and no separate `llama-server` are needed. Only if you build the plugin yourself (Option B) or use another llama.cpp do you also need `g++` and a `llama-server` from a **shared-library** llama.cpp build (a distro package or an official release).
CI tests the plugin against llama.cpp b13565, b12969, b12651 and b12207 (see [platforms](../reference/platforms.md)), and **a plugin build only works with the ggml backend API it was compiled for**:

| llama.cpp | ggml | backend API | build the plugin with |
|---|---|---|---|
| release **b13565** = commit `223a76a1f` (the build in the kits from v0.4.0) | 1.3.0 | 3, built as `moe-cache-api=4` | `GGML_API=4 ./build.sh` |
| release **b12969** = commit `74e7f4465` (the build in the kits from v0.3.9.2 to v0.3.10.x) | 1.1.1 | 3, built as `moe-cache-api=4` | `GGML_API=4 ./build.sh` |
| release **b12651** = commit `f5e6915c2` (the build in v0.3.9) | 1.0.0 | 3, built as `moe-cache-api=4` | `GGML_API=4 ./build.sh` |
| release **b12207** = commit `998200491` (2026-11-08; the previous kit build, bundled until v0.3.8; the vendored headers differ from it by new declarations, optional hooks at the end of `ggml_backend_buffer_i` and one more tensor type, `tools/check_ggml_headers.py`) | 0.29.0 | 3 | `GGML_API=3 ./build.sh` |

Other versions may work; the plugin prints a warning if the version differs, and refuses to load (the model then loads normally) when it knows the API differs.
Currently tested on: Linux, Intel CPU, NVIDIA GPU. Everything else is in `platforms.md`.

## 0. If your distro's llama.cpp is not usable: build the matching llama.cpp with Vulkan (about 20 minutes, once)

Works on any Linux GPU that has a Vulkan driver (AMD with the open Mesa/RADV driver, Intel, NVIDIA). This is exactly how we built and tested the Vulkan setup.

```bash
# packages: cmake ninja g++ and the Vulkan development files + glslc + SPIR-V headers
#   Ubuntu/Debian: sudo apt install cmake ninja-build g++ libvulkan-dev glslc spirv-headers mesa-vulkan-drivers
#   Fedora:        sudo dnf install cmake ninja-build gcc-c++ vulkan-devel glslc spirv-headers-devel mesa-vulkan-drivers
#   openSUSE:      sudo zypper install cmake ninja gcc-c++ vulkan-devel shaderc spirv-headers
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 7fe450e19   # the commit this recipe was tested on (API 2); for the kits' pin b13565 use `git checkout 223a76a1f` and build the plugin with GGML_API=4 (b12207 = `998200491` with GGML_API=3)
cmake -B build -G Ninja -DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server -j8
./build/bin/llama-server --list-devices        # find your graphics card's name in this list
```

The card is not always `Vulkan0`: with a CPU that has its own graphics, that built-in GPU is often `Vulkan0` and the graphics card is `Vulkan1`. The launcher prints a line `moe-cache: GPU NAME (VulkanN): ...` at start that names the card it uses. If it picked the wrong one, pass `-- --device VulkanN` (the name from the list) to `moe-cache-server`.

Then in the moe-cache folder: `GGML_LIB_DIR=/path/to/llama.cpp/build/bin ./build.sh` (add `GGML_API=3` for 998200491 / b12207) and use `--llama-server /path/to/llama.cpp/build/bin/llama-server` below.
The launcher detects this kind of build and loads the plugin with `GGML_BACKEND_PATH` automatically. Package names differ between distro versions; the tools you need are cmake, ninja, a C++ compiler, the Vulkan headers/loader, `glslc` and the SPIR-V headers.

## 1. Get it (2 minutes)

**Option A, prebuilt plugin (no compiler needed; the `-ggml0.26` file also includes llama.cpp b13565 Vulkan + CPU (our build plus moe-cache's patches; `llama/PATCHES-moe-cache.txt` names them and which are on by default) in `llama/`, which the launcher finds by itself; the other file needs your own llama.cpp of the 7fe450e19 era):** download the newest `moe-cache-vX.Y.Z-ggml0.26-linux-x86_64.tar.gz` (or, for your own older llama.cpp, `moe-cache-vX.Y.Z-linux-x86_64.tar.gz`) from the [Releases page](https://github.com/IbrahimSiddiqui007/moe-cache/releases), check it against `SHA256SUMS`, unpack it and `cd` into the folder. Releases built by GitHub Actions (v0.1.3 and later) can also be verified with `gh attestation verify moe-cache-vX.Y.Z-linux-x86_64.tar.gz -R IbrahimSiddiqui007/moe-cache`, which proves the file was built from the tagged commit.
The plugin in it needs glibc 2.34 or newer and a libstdc++ from GCC 12 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later; RHEL 9 has an older libstdc++; the release workflow checks both) and a llama.cpp built with shared ggml libraries.
Each release has two Linux files; take the one that matches your llama.cpp's ggml: `moe-cache-vX.Y.Z-ggml0.26-linux-x86_64.tar.gz` for ggml 0.26 and newer (llama.cpp 23b0202a1 and newer, including today's ggml 0.28 releases), `moe-cache-vX.Y.Z-linux-x86_64.tar.gz` for ggml 0.24 / 0.25 (up to commit 7fe450e19). `bin/moe-cache-check` says so when the plugin and your llama-server do not match.

**Option B, build it yourself:**

```bash
git clone https://github.com/IbrahimSiddiqui007/moe-cache && cd moe-cache
GGML_API=4 ./build.sh            # llama.cpp b12651 and newer, the kits' pin b13565 included (backend API 3, built as moe-cache-api=4); GGML_API=3 for b12207 / 23b0202a1; finds libggml-base.so next to your llama-server, or: GGML_LIB_DIR=/path/to/libs GGML_API=4 ./build.sh
./build.sh                       # legacy only: llama.cpp 7fe450e19 / ggml 0.25.1 (backend API 2); the default of build.sh
```

Then, for both options:

```bash
pip install gguf                 # optional: the planner has its own header reader and only falls back to it for older setups
bin/moe-cache-check /path/to/model.gguf --llama-server /path/to/llama-server     # checks your setup, changes nothing
```

`moe-cache-check` tells you with OK / WARN / FAIL whether your llama-server can load the plugin, whether a GPU is found, whether the model is a MoE and can be read with direct reads, and how the model size compares with your memory.

## 2. Check that it is correct on YOUR model (1-5 minutes)

```bash
tests/identity.sh /path/to/model.gguf --llama-server /path/to/llama-server
```

It runs the model once without and once with the plugin and compares the generated tokens. You want `PASS` (identical). Do this once per model.

## 3. Run it

The first start of a model that fits in the memory the server may use may spend up to 180 s auto-tuning; `--retune` measures again, `--exact` or your own flags skip it. On Windows the launcher may refuse to start when free memory commit is too low: close big programs or raise the page file as the message says (see [TROUBLESHOOTING](troubleshooting.md#crashes-on-windows-with-other-programs-open); `--no-commit-check` skips the check).

```bash
bin/moe-cache-server /path/to/model.gguf --ram 12 --ctx 8192 --llama-server /path/to/llama-server --open
```

- `--ram 12` is the memory (GB) the cache and the GPU/CPU plan are sized for. It is a sizing hint, not a hard limit (the hard cap is `--max-ram`). Leave it out to use the free RAM.
- The tool asks the planner how many layers' experts can live on your GPU and keeps the rest in the managed cache.
- `--open` opens the web UI in your browser (it is the built-in llama.cpp UI at http://localhost:8080). The same address is an OpenAI-compatible API, so tools like Open WebUI, editors and scripts can connect to it.
- `--dry-run` prints the exact command without starting anything.
- Force the split yourself with `--n-cpu-moe N` (N layers keep their experts on the CPU).
- `--cpu-only` runs on the processor alone (llama-server gets `--device none -ngl 0`). The launcher also chooses it by itself when `llama-server --list-devices` answers and lists no GPU; a `--device` of your own (after `--`) wins.

The `--fast` levels (all optional; each one changes the output a little on purpose; the default is not byte-identical to plain llama.cpp either, see below, and `--exact` turns every token-changing default off):

| Flag | What it does | Measured (from `--help` and RESULTS) |
|---|---|---|
| (none) | the default: long-prompt mode from 32k context when the card has room and the model is bigger than RAM (a model that fits in RAM is left off), f16 KV cache (q8_0 only when f16 cannot fit the card), MTP on where the model has the head inside its file and prompt n-gram drafting for any dense, non-recurrent model (measured only on Qwen3-4B wholly on the GPU; both on by default for users, `--no-mtp` / `--no-ngram` turn them off; our speed tests run with both off); not byte-identical to plain llama.cpp | the default (the control page's **Default** mode passes no flag); `--exact` gives plain llama.cpp's tokens (no long-prompt mode, no MTP) |
| `--fast=kv` | only the q8_0 KV cache (half the KV memory), every expert is computed (opt-in; users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next) | on the quality gate's 512-token windows inside a 4k-8k context, mean KL 0.0045-0.015 against f16 (laptop and our test PC): Flash-Next Q2_0 passed (KL 0.0079, top-1 96.7 %, 190/202 tasks = stock); Flash-Next IQ3_XXS **failed** the strict gate (KL 0.014-0.015, top-1 94.1-94.8 %, under the 95 % limit; one run) and passed only our same-meaning check (10 of 10 document questions at 55k kept their meaning); a later 8k run passed thinly (Flash-Next IQ3_XXS, llama.cpp b12651, KL 0.011, top-1 95.5 %, one run, machine not recorded). Longer contexts: Flash-Next KL 0.009 at 32k and 0.011 at 60k (one probe; machine and quant not recorded); on one laptop model (Qwen3-30B-A3B Q4_K_M) the KL at 8k and 32k was about the same as the KL from halving `-ub` with the f16 KV cache (32k chat 0.0049 against 0.0053; documents up to 0.0006 above it; one run each, a forecast); nothing measured at 64k or above |
| `--fast` | also skips a low-ranked expert that is not in RAM instead of reading it from the SSD | meant for models much bigger than RAM; speed figures follow in a later release; about 1 top token in 40-50 differs from stock |
| `--fast=fewer` | `--fast`, and the 2 lowest-ranked experts of every token are never computed on the CPU-held layers | opt-in, new |
| `--fast=2` | up to 4 low-ranked picks may be skipped (at least half are kept), for memory much smaller than the model | for Flash-Next at 12 GB; KL 0.022; speed figures follow in a later release |

## 4. Tuning for your machine (optional)

The first run learns which experts your prompts use and saves a profile in `~/.cache/moe-cache/`. Later runs warm-start from it.
To prepare a profile before you start (or use your own prompts):

```bash
bin/moe-cache-learn /path/to/model.gguf --ram 20 --llama-server /path/to/llama-server [--prompts my_prompts.txt]
```

## Measure it on your own model

Run `python3 bin/moe_cache.py bench-report MODEL.gguf` (or press **Share my numbers** on the control page): it runs stock llama.cpp and moe-cache on your model and prints both speeds and whether the tokens were identical. A check with a small model (`moe-cache-check MODEL.gguf --run`) only validates the installation; it says nothing about speed on a big model. The older, separate [moe-cache-benchmark](https://github.com/IbrahimSiddiqui007/moe-cache-benchmark) tool does the same under a memory limit.

## What speed to expect

Rule of thumb from our measurements: if the model fits in your RAM, stock llama.cpp is usually as good or better, and the launcher runs it for a dense model, when every expert fits on the graphics card, and since v0.3.9 when the model only nearly fits the GPU (the plugin plan would keep more than 1.29 times stock's expert layers on the CPU; `--always-plugin` keeps the plugin). A MoE model that fits in RAM but keeps some expert layers on the CPU runs through the plugin by default (since v0.3.8), also with no GPU (the planner then puts every expert layer on the CPU); `--stock` or `MOE_CACHE_STOCK_WHEN_FITS=1` runs plain llama.cpp instead. Evidence: on one laptop with an 8 GB card the plugin was not faster than stock for such a model (release code, paired 40k-token chat; an earlier gain did not reproduce); on our test PC (16 GB card), Qwen3.6-35B-A3B IQ3_XXS with 7 expert layers on the CPU and the plugin forced on was about the same as stock in a 65k conversation (dated: v0.3.8, llama.cpp b12064, two runs per arm; not measured again on this release, so no figure is quoted here); a later one-run forecast on our test PC of the plugin's own plan for that model was slower than stock, but its arms also differed in `-ub`, KV type and expert layers on the CPU, so it is not a clean comparison (no figure quoted). The same rule in the FAQ: [when to use something else](faq.md#when-to-use-something-else).
If it does not fit, moe-cache is the tool meant for it; speed numbers follow in a later release ([Windows desktop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md), [old laptop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md) for Linux).

## Which llama-server do I use?

| Your situation | Use |
|---|---|
| Arch / CachyOS with the AUR package `llama.cpp-cuda` | `/usr/bin/llama-server` (this is what we test with) |
| Anything else | the official llama.cpp download for your system (`llama-bNNNNN-bin-ubuntu-*.tar.gz`; built with shared libraries; not tested by us on Linux; the plugin prints a version warning if the version differs), or build the matching commit with `./install.sh` or section 0 above |

## Update, uninstall

Update: `python3 bin/moe_cache.py update --check`, then `update --apply` (or download the newer tarball, or `git pull && ./build.sh`). Uninstall: first `python3 bin/moe_cache.py on-demand --remove-autostart` if you set up the on-demand endpoint (its service would keep starting from the deleted folder), then delete the folder. Other files: `~/.cache/moe-cache/` (usage profiles, control-page settings `ui.json`, the API key `api.key`), benchmark results in `~/.local/share/moe-cache-bench/`, and agent configs that `connect --write` changed (their old versions are kept as `.bak` next to them).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `libggml-base.so not found` | `GGML_LIB_DIR=/dir/with/libggml-base.so ./build.sh` |
| `plugin disabled` message | `MOE_CACHE_GGUF` must be the model file the server loads; with `moe-cache-server` this is automatic |
| Warning about an untested ggml version | Usually fine. If the server crashes at start, rebuild against matching headers or set `MOE_CACHE_DISABLE=1` to run without the plugin |
| Server killed by the system ("out of memory") | Lower `--ram`, or close other programs; the cache sizes itself to `--ram` but is not a hard limit, and the rest of the system matters |
| Slower than stock | Normal when the model fits in RAM and the cache is cold: run `bin/moe-cache-learn` once, or just use it for a while |
