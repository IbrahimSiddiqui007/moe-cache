# Build llama.cpp and moe-cache from source (Linux and Windows; NVIDIA, AMD, Intel, Vulkan)

Most people do not need this page: the release files already contain the plugin and, in the Windows zip and the Linux `-ggml0.26` tarball, llama.cpp itself ([install guide](install.md)). Build from source when you want your own llama.cpp (a CUDA, ROCm or SYCL build), a llama.cpp the kits do not ship, or the plugin from a checkout.

On a fresh Ubuntu / Debian machine one script does both builds: `git clone https://github.com/IbrahimSiddiqui007/moe-cache && cd moe-cache && ./install.sh` (add `--vulkan` for AMD / Intel / NVIDIA through Vulkan). It builds the matching llama.cpp and the plugin and prints the next commands. We have not tried it on Ubuntu yet (only on Arch with `--no-apt`); on Debian 12 `--vulkan` fails because its `glslc` is too old for the flash-attention shaders (they use cooperative matrices), so there use a newer Vulkan SDK or a newer release than Debian 12, and please report problems. The rest of this page is the manual route.

## GPU backends: what is tested

moe-cache talks to llama.cpp only through ggml's generic backend interface, so it is not tied to CUDA. This table says what is **verified** and what is **expected to work but untested**.

| Backend | Status | Notes |
|---|---|---|
| CUDA (NVIDIA) | **tested** (RTX 4060 Laptop, CUDA 13) | plugin, executor, llama.cpp GPU expert cache, identity |
| Vulkan on an Intel iGPU | **tested** earlier (llama.cpp 7fe450e19, loadable backends) | plugin and identity; not re-run on the newer commit |
| Vulkan on AMD (RX 9070 XT, Windows 11 and a user's Linux; Vega 8 iGPU on Linux) and NVIDIA (Linux) | **tested**: identity 4/4 (details and dates: [platforms](../reference/platforms.md)) | the Windows desktop is the speed reference |
| Vulkan on Intel Arc (discrete) | untested | expected to behave like the Intel iGPU case |
| ROCm / HIP (AMD) | **loads, not identity-checked** (Windows, official b11669 HIP zip, RX 9070 XT) | generic ggml calls only; the llama.cpp GPU expert cache is backend-neutral upstream code. On that card (older build) HIP was slower than Vulkan even without the plugin. The launcher reads the card's free memory from the server's device list on Windows, and on Linux when nvidia-smi and the amdgpu sysfs give none, only if the server's probe exited with 0, the list names exactly one GPU (an integrated one aside; an unknown backend name counts) and you chose no device (`--device`, `--main-gpu`, `--split-mode`, `--tensor-split`, `--rpc`, or the environment variables `LLAMA_ARG_DEVICE`, `LLAMA_ARG_MAIN_GPU`, `LLAMA_ARG_SPLIT_MODE`, `LLAMA_ARG_TENSOR_SPLIT`, `LLAMA_ARG_RPC`; BLAS-type accelerator rows and a CPU row are not GPUs, an RPC device is); the plan prints which source it used and, when it does not guess, why; `--vram GiB` overrides |
| SYCL (Intel Arc, Intel GPUs) | **untested** | same as above |
| Intel NPU (Core Ultra, Lunar Lake) | **untested** | llama.cpp has an OpenVINO backend (`-DGGML_OPENVINO=ON`, `GGML_OPENVINO_DEVICE=NPU`), labelled a preview. Its formats are FP16, Q8_0, Q4_0/Q4_1/Q4_K (Q5_K/Q6_K converted at load), so IQ2 / Q2_0 models such as Qwen3.8-Flash-Next cannot use it; a Q4_K MoE can. Not tried with this plugin |
| AMD NPU (XDNA, Ryzen AI) | not supported | no ggml backend for it; AMD's own Ryzen AI software is separate |

## Which plugin build for which llama.cpp

CI tests the plugin against llama.cpp b13565, b12969, b12651 and b12207 (see [platforms](../reference/platforms.md)), and **a plugin build only works with the ggml backend API it was compiled for**:

| llama.cpp | ggml | backend API | build the plugin with |
|---|---|---|---|
| release **b13565** = commit `223a76a1f` (the build in the kits from v0.4.0) | 1.3.0 | 3, built as `moe-cache-api=4` | `GGML_API=4 ./build.sh` |
| release **b12969** = commit `74e7f4465` (the build in the kits from v0.3.9.2 to v0.3.10.x) | 1.1.1 | 3, built as `moe-cache-api=4` | `GGML_API=4 ./build.sh` |
| release **b12651** = commit `f5e6915c2` (the build in v0.3.9) | 1.0.0 | 3, built as `moe-cache-api=4` | `GGML_API=4 ./build.sh` |
| release **b12207** = commit `998200491` (2026-11-08; the kit build until v0.3.8; the vendored headers differ from it by new declarations, optional hooks at the end of `ggml_backend_buffer_i` and one more tensor type, `tools/check_ggml_headers.py`) | 0.29.0 | 3 | `GGML_API=3 ./build.sh` |

Other versions may work; the plugin prints a warning if the version differs, and refuses to load (the model then loads normally) when it knows the API differs. Older llama.cpp builds and backend API 2 (ggml 0.25, up to commit `7fe450e19`) are not tested any more (since 2026-11-26).

## 1. Build llama.cpp for your GPU (shared libraries, as moe-cache needs)

moe-cache needs a llama.cpp built with shared ggml libraries (`-DBUILD_SHARED_LIBS=ON`). Check llama.cpp's own `docs/build.md` if a flag has moved.

```bash
# packages for the Vulkan build: cmake ninja g++ and the Vulkan development files + glslc + SPIR-V headers
#   Ubuntu/Debian: sudo apt install cmake ninja-build g++ libvulkan-dev glslc spirv-headers mesa-vulkan-drivers
#   Fedora:        sudo dnf install cmake ninja-build gcc-c++ vulkan-devel glslc spirv-headers-devel mesa-vulkan-drivers
#   openSUSE:      sudo zypper install cmake ninja gcc-c++ vulkan-devel shaderc spirv-headers
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 223a76a1f   # b13565, the kits' pin (plugin: GGML_API=4); b12207 = 998200491 (GGML_API=3)
# any GPU with a Vulkan driver (AMD with the open Mesa/RADV driver, Intel, NVIDIA): the easiest first try (the Vulkan recipe this project tested)
cmake -B build -G Ninja -DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
# NVIDIA
cmake -B build -G Ninja -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
# AMD ROCm / HIP: find your GPU target with `rocminfo | grep gfx` (for example gfx1100, gfx1151 for Strix Halo)
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -B build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
# Intel Arc / Intel GPUs with oneAPI
source /opt/intel/oneapi/setvars.sh
cmake -B build -G Ninja -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
# then, for any of them (about 20 minutes, once)
cmake --build build --target llama-server -j8
./build/bin/llama-server --list-devices        # your GPU must appear here
```

The card is not always `Vulkan0`: with a CPU that has its own graphics, that built-in GPU is often `Vulkan0` and the graphics card is `Vulkan1`. The launcher prints a line `moe-cache: GPU NAME (VulkanN): ...` at start that names the card it uses. If it picked the wrong one, pass `-- --device VulkanN` (the name from the list) to `moe-cache-server`.

Package names differ between distro versions; the tools you need are cmake, ninja, a C++ compiler, the Vulkan headers/loader, `glslc` and the SPIR-V headers. The launcher detects this kind of build and loads the plugin with `GGML_BACKEND_PATH` automatically.

## 2. Build the plugin

```bash
git clone https://github.com/IbrahimSiddiqui007/moe-cache && cd moe-cache
GGML_API=4 GGML_LIB_DIR=/path/to/llama.cpp/build/bin ./build.sh   # llama.cpp b12651 and newer, the kits' pin b13565 included (backend API 3, built as moe-cache-api=4)
GGML_API=3 GGML_LIB_DIR=/path/to/llama.cpp/build/bin ./build.sh   # b12207 / 23b0202a1 (ggml 0.26 to 0.29)
./build.sh                                                         # legacy only: llama.cpp 7fe450e19 / ggml 0.25.1 (backend API 2); the default of build.sh
```

`build.sh` needs g++ and finds `libggml-base.so` next to your llama-server; `GGML_LIB_DIR` points it elsewhere. The plugin needs glibc 2.34 or newer and a libstdc++ from GCC 12 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and later; RHEL 9 has an older libstdc++). `pip install gguf` is optional: the planner has its own header reader and only falls back to it for older setups.

Then check, prove and run it as in the [install guide](install.md#3-check-your-setup-changes-nothing), with `--llama-server /path/to/llama.cpp/build/bin/llama-server`. A small report for a tester:

```bash
tools/friend_test.sh --llama-server /path/to/llama.cpp/build/bin/llama-server --model /path/to/small-moe.gguf
```

`tools/friend_test.sh` writes one report file (hardware names, results, no prompts or paths); to share it, see [share your numbers](share-your-numbers.md).

## Windows: build the plugin DLL and run the identity test

The kit already ships the DLLs (`ggml-moe-cache-api4.dll` for llama.cpp b12651 and newer, `ggml-moe-cache-api3.dll` for b12207 and older ggml 0.26 to 0.29 builds). To build one yourself, cross-compile on Linux with mingw-w64:

- `GGML_API=4 ./build.sh --windows` (`GGML_API=3` for b12207, `./build.sh --windows` for API 2) writes `build/win/ggml-moe-cache.dll`, or `$BUILD_DIR` (`BUILD_DIR=build/win-api3 GGML_API=3 ./build.sh --windows` keeps both APIs side by side). The launcher picks the DLL that matches the server's ggml (it also finds the kit's `ggml-moe-cache-api2.dll` / `-api3.dll` next to `moe_cache.py`).
- Your own llama.cpp instead of the kit's: an official release zip from https://github.com/ggml-org/llama.cpp/releases works (for an NVIDIA GPU the `win-cuda` build plus its `cudart` zip, unpacked into the same folder); pick the DLL for its ggml API as above.
- Point the launcher at it when it is not next to `moe-cache.bat` or in `build\win*\`:

```
set MOE_CACHE_LIB=C:\moe-cache-kit\ggml-moe-cache-api3.dll
set LLAMA_SERVER=C:\llama\llama-server.exe
```

- To copy a build to a dual-boot Windows disk: mount the Windows partition (`lsblk -f` shows which partition is NTFS; if it says the volume is hibernated, boot Windows once and shut down with "Shift + Shutdown" or disable Fast Startup) and copy the kit and one model to it; Windows cannot read a Linux btrfs disk.

**The identity test, `tools\windows_test.ps1`.** It starts an official `llama-server.exe` twice on the same GGUF (stock, then with the plugin DLL through `GGML_BACKEND_PATH`), sends 4 prompts at temperature 0 and prints PASS / FAIL, decode speed and the plugin's `moe-cache:` log lines. Use a model that **fits in RAM** for it (an 18 GB Qwen3-Coder 30B-A3B Q4_K_M on a 31 GB machine): the script puts each llama-server in a Windows job object capped at RAM minus max(4 GiB, 12.5 %) (`-MemLimitGB N` sets another cap, `-1` none; `MOE_CACHE_MAX_RAM_GB` overrides as in the launcher) and refuses a model file bigger than that cap unless `-AllowBigModel` is given. It is the identity test, not the way to run big models.

```
powershell -ExecutionPolicy Bypass -File tools\windows_test.ps1 -LlamaDir C:\llama -Model D:\models\qwen3-coder-30b-q4km.gguf -Dll C:\moe-cache-kit\ggml-moe-cache-api3.dll
```

Pick the DLL by API: **api3** for llama.cpp 23b0202a1 or newer, **api2** for ggml 0.25.x; a newer llama.cpp may have a newer backend API, and the plugin then prints a clear message and the model loads normally without it. Send back the printed result, `%TEMP%\moe-cache-test\plugin.err.txt` and the llama.cpp release name. Failure modes to report: the DLL fails to load (missing ggml symbol), the plugin refuses on API mismatch (the message names both), or the plugin loads but fewer than 4 of 4 prompts are identical (a bug). The test turns the cache on at 0.5 GiB (`-CacheGiB`), far below the model, so experts are evicted and read again; it fails if the log has no `moe-cache: cache mode` line.

The launcher is Python (`bin\moe_cache.py`, standard library only) and runs on Windows the same way; the bash wrappers (`moe-cache-server` ...) do not, so use `python bin\moe_cache.py <command>`. On Windows the plugin is always loaded with `GGML_BACKEND_PATH`.

## What to expect on a unified-memory machine (Ryzen AI Max, Apple-like layouts)

When the whole model fits in the shared memory the plugin has nothing to cache and steps aside; the useful settings are then llama.cpp's own (`-ngl 99`, a larger `-ub`, flash attention). moe-cache matters when the model is bigger than the memory you can give it.

## Build problems

| Symptom | Fix |
|---|---|
| `libggml-base.so not found` | `GGML_LIB_DIR=/dir/with/libggml-base.so ./build.sh` |
| `plugin not loaded` / an API mismatch message at start | the plugin was built for another ggml backend API: rebuild with the `GGML_API` of the table above |
| Warning about an untested ggml version | Usually fine. If the server crashes at start, rebuild against matching headers or set `MOE_CACHE_DISABLE=1` to run without the plugin |
| Debian 12 `--vulkan` build fails in the flash-attention shaders | its `glslc` is too old: use a newer Vulkan SDK |
