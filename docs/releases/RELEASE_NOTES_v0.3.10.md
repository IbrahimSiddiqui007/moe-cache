# moe-cache v0.3.10 (2026-12-11)

**What this release is.** Inkling 2 Mini runs on plain llama-server at 64k and 128k and is faster on our test PC (Inkling 2 Small not measured; figures follow after an empty-answer check, see below), a lower RAM peak while loading a big model on Windows, `update --apply` working again, and a batch of reliability fixes in the plugin and the launcher. Same llama.cpp as v0.3.9.2 (**b12969**, commit 74e7f4465, plus our patches).

**Answers are not token-identical to plain llama.cpp's by default**, as before; `--exact` gives plain llama.cpp's answers.

## Before you update

| Change | What you will notice |
|---|---|
| **Inkling 2 runs on plain llama-server** (up to 128k, where the plan fits; see below). | Faster on our test PC with Inkling 2 Mini (Small not measured; figures follow after the empty-answer check, see below), and the server uses more RAM (see below). Answers can differ from the old default. `MOE_CACHE_LOOP_UB=dense` gives the old rule; `--always-plugin` keeps the plugin. |
| **Windows: the model file is no longer read in whole when it is mapped** (our llama.cpp patch 0097). | Lower RAM peak while loading a model bigger than RAM. `LLAMA_NO_MMAP_PREFETCH=0` turns it off. |
| **Windows: the warm start's experts are read in the background while the model loads**, only when the whole model file fits the RAM limit. | Meant to keep the first prompt fast; on the final kit one run on our test PC met its first-prompt bar (see "Checked on the final kit"). **Only one run.** `MOE_CACHE_PREFETCH_EXPERTS=0` turns it off. |
| **Short prompts no longer push out the experts that answering uses** (`MOE_CACHE_SCAN_TOKENS` 32, was 512). | Only the eviction order changes. `MOE_CACHE_SCAN_TOKENS=512` restores the old value. |
| **The usage profile counts a prompt batch as one t## Inkling 2 Mini

Faster on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan, Inkling 2 Mini UD-IQ4_XS, 64k and 128k); figures after the empty-answer check. **No Inkling speed figures are published in this release.** Some bench turns on Inkling came back with an empty answer, and until that is explained the speed and answer comparisons for it are not used here.

- **It uses more RAM** with the new rule than with the old one on our test PC (the figures follow with the speed table).
- **The default path was not re-checked on this build.** The switch logic changed after the build that was measured at 64k. At 128k the faster runs were forced by hand; the new default was checked there by a dry run only.
- **Quality is not exact** (the GPU now computes the prompt of the CPU-held layers). On our test PC, mean KL divergence 0.0042, against 0.0040 for halving `-ub` alone. On one laptop (UD-Q2_K_XL, experts on the CPU), 0.0140 against 0.0036. A second PC check with more layers on the CPU gave 0.0045 against 0.0044. These are 2,048-token windows: **quality at 128k context was not measured**.
- Above 128k, and on a card where the plan would put other layers on the CPU, nothing changes. CUDA, older llama.cpp builds and `--exact` are unchanged.

## Checked on the final kit (a1eafe40)

All figures: on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), MTP off, A B B A, one bench tool, v0.3.9.2 against the final kit. Forecasts, not promises.

| Check | Result (v0.3.9.2 vs final kit) | Meaning |
|---|---|---|
| Qwen3.6-35B-A3B at 128k, 6-turn conversation, two runs per kit (quant not recorded here) | prompt 1375.9 vs 1402.6 tok/s (-1.9 %), decode 43.47 vs 43.66 tok/s (-0.4 %), answer text identical | No change. No speed gain is claimed for this model. |
| Qwen3.6-35B-A3B Q4_K_M at 128k, first turn of a 6-turn conversation, one run | first-turn prompt 1795.0 tok/s against the written bar of at least 1170; warm start 0.7 s; no out-of-memory, 0 empty answers | The Windows first-prompt slowdown seen on earlier builds is not seen on the final kit. |
| Qwen4-35B-A3B at 128k | loads and runs to the end on the final kit (one run) | Loads and runs. **No Qwen4 speed claim**: the plan puts more expert layers on the CPU than v0.3.9.2 did and that is being fixed; see Known limits. |

 where the plan would put other layers on the CPU, nothing changes. CUDA, older llama.cpp builds and `--exact` are unchanged.

## Windows: loading

**Lower RAM peak while loading.** On our test PC, Qwen3.8-Flash-Next IQ3_XXS (76 GB file): peak used RAM during the load 30.9 / 27.9 GiB without the change, 19.6 / 19.4 GiB with it (build d713a76e); load time 26 / 22 s against 20 / 20 s (two runs each, a forecast). This is the load only: during the first answer used RAM reached about 25 GiB with and without the change.

**First prompt.** On an earlier build (ab01dbed), the lower-RAM change alone made the first prompt slower on a model that fits in RAM (on our test PC, Qwen3.6-35B-A3B Q4_K_M at 128k, first prompt of about 17,000 tokens: 1071 and 1085 tok/s against 1223 for v0.3.9.2, one reference run). The background read was added for this; in the form shipped here one run on the final kit read the first prompt at 1795 tok/s (Qwen3.6-35B-A3B Q4_K_M, 128k, six turns, our test PC, forecast; an earlier form, build f81328b6, read that first prompt at 1310, 1236 and 1243 tok/s, a forecast). For a model larger than the RAM limit nothing is read ahead and the plugin says why.

No speed gain is claimed for other models.

## What changed

| Where | Change | State |
|---|---|---|
| `update --apply` | Works again. Since 0.3.8 every update was rolled back and the old version stayed. | Linux tested with a local release folder; Windows not run |
| Plugin, failed disk read | A read that still fails after the retries no longer ends the server: the requests in progress get an error and the next one reads again. A cut-short file under a file view can still end the process. | Unit tests; not run on a real failing disk |
| Plugin, long-prompt GPU blocks | One error no longer switches GPU blocks off until restart: they back off and are tried again (the fifth error, or one out of the GPU graph allocator, switches them off). | Unit tests |
| Launcher, split model files | All parts of a split GGUF are counted when the load mode is chosen. | Unit tests |
| Launcher, `--dry-run` | Exits with an error and prints the reason when a real start would refuse. | Unit tests |
| Launcher, stopping | A server that does not stop is ended after Ctrl-C twice or three times, or after a wait. | Unit tests |
| Launcher, graphics cards | Linux integrated Radeon graphics and Intel Arc cards are recognised by name. | Unit tests |
| Launcher, GPU plan | A built-in compute-buffer estimate table for the Qwen3.6-35B-A3B shape only (up to 128k). For Qwen4-35B-A3B there is no table: a recorded load is scaled to the planned `-ub`. The plan table and control page show the GPU memory figure the plan used. | Built; table from loads on our test laptop and PC |
| Launcher, `--always-plugin` | No longer turns long-prompt mode on for a model that fits in RAM. | Unit tests |
| Launcher, memory | A warning when your `--ram` is more than the process limit or the free RAM. A dense model started with `--no-auto-fit` that ran out of GPU memory now retries correctly. | Unit tests |
| Bundled llama.cpp | Vulkan: after running out of memory, the next request no longer uses an empty buffer (patch 0093). | Source-checked, not run |
| Bundled llama.cpp | New patches 0095 (Vulkan timing logger) and 0096 (generated shaders, **off**, `GGML_VK_CODEGEN=1`). The kits now include the Shaderc licence. | CI; no speed claim |

The full list is in `CHANGELOG.md`.

## Known limits

- Most launcher and plugin fixes here are built and covered by unit tests, not measured on a PC.
- **Inkling 2 Mini: some bench turns returned an empty answer, not yet explained.** The Inkling speed figures wait for that check. Earlier empty turns were traced to the bench asking for no thinking in a way Inkling's template ignores, so the model ran out of tokens while thinking; the new ones are open.
- **Qwen4-35B-A3B on the final kit**: one 64k run placed 35 expert layers on the CPU against 31 on v0.3.9.2 and decoded slower (34.77 against 38.16 tok/s, one run each, MTP off, forecast); the cause is a memory estimate used for the plan. A fix is being made for this release; no Qwen4 speed is claimed.
- Generated Vulkan shaders (patch 0096) stay off: with them on, Inkling decode on one laptop was 13 % slower (two runs, forecast) and answers differ.
- Qwen3.8-27B at 64k, and Qwen3.6-35B-A3B at 256k late in a long session, can spill into shared GPU memory on our test PC. This is not fixed here; the Qwen3.8-27B spill is the same in v0.3.9.2.
- See README "Known issues".

## Update

Run `moe_cache.py update --apply` (fixed in this release; Linux checked with a local release folder, Windows not run), or run `install.sh` / `install.ps1` from this release. If `update --apply` from an installed 0.3.8-0.3.9.2 rolls back, run the installer.
