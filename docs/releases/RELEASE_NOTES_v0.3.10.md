# moe-cache v0.3.10 (2026-12-08)

**What this release is.** Much faster Inkling 2 Mini at 64k and 128k on our test PC (Inkling 2 Small not measured), a lower RAM peak while loading a big model on Windows, `update --apply` working again, and a batch of reliability fixes in the plugin and the launcher. Same llama.cpp as v0.3.9.2 (**b12969**, commit 74e7f4465, plus our patches).

**Answers are not token-identical to plain llama.cpp's by default**, as before; `--exact` gives plain llama.cpp's answers.

## Before you update

| Change | What you will notice |
|---|---|
| **Inkling 2 runs on plain llama-server** (up to 128k, where the plan fits; see below). | Much faster prompts with Inkling 2 Mini on our test PC (Small not measured), and the server uses more RAM (see below). Answers can differ from the old default. `MOE_CACHE_LOOP_UB=dense` gives the old rule; `--always-plugin` keeps the plugin. |
| **Windows: the model file is no longer read in whole when it is mapped** (our llama.cpp patch 0097). | Lower RAM peak while loading a model bigger than RAM. `LLAMA_NO_MMAP_PREFETCH=0` turns it off. |
| **Windows: the warm start's experts are read in the background while the model loads**, only when the whole model file fits the RAM limit. | Meant to keep the first prompt fast; **built, not measured on a PC in this form**. `MOE_CACHE_PREFETCH_EXPERTS=0` turns it off. |
| **Short prompts no longer push out the experts that answering uses** (`MOE_CACHE_SCAN_TOKENS` 32, was 512). | Only the eviction order changes. `MOE_CACHE_SCAN_TOKENS=512` restores the old value. |
| **The usage profile counts a prompt batch as one token**, not every prompt token. | A different warm start over time. `MOE_CACHE_PROFILE_PROMPT_WEIGHT=0` leaves prompts out. |

## Inkling 2 Mini

All figures: on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), Inkling 2 Mini UD-IQ4_XS, f16 KV cache, six-turn conversation, order A B B A, two runs each, llama-server's own timings. Two runs on one machine are a forecast, not a promise.

| Context | Prompt tok/s, before → after | Decode tok/s, before → after | "Before" is | Build of "after" |
|---|---|---|---|---|
| 64k | 385 → 764 | 31.7 → 36.2 | v0.3.9.2 | an earlier build of this release (438f6399) |
| 128k | 147 → 531 | 19.5 → 26.8 | the old engine choice on 438f6399 (not the v0.3.9.2 kit) | the same flags, forced by hand |

- **It uses more RAM.** Peak RAM of the server process went from 9.1 to 16.1 GiB at 64k and from 12.3 to 16.4 GiB at 128k (same runs as the table; our test PC has 32 GB).
- **The default path was not re-checked on this build.** The switch logic changed after the build measured at 64k.
- Where the decode gain comes from: a day earlier, on one earlier build (build e7b3cd01) with plain llama-server on both sides, the new rule (`-ub` 512, op offload on) against the old one (`-ub` 128, op offload off) at 64k, two runs each, gave prompt 269 to 776 tok/s and decode 36.1 to 36.3. These runs are from another day and another build than the table's, so this is an inference: the decode gain over v0.3.9.2 most likely comes from running plain llama-server instead of the plugin.
- At 128k the faster runs were forced (`--stock` and `MOE_CACHE_INKLING_OP_OFFLOAD=1`). The new default was checked there by a dry run only, which prints the same llama-server flags. Other contexts between 64k and 128k use the same rule and were not run.
- **Quality is not exact** (the GPU now computes the prompt of the CPU-held layers). On our test PC, mean KL divergence 0.0042, against 0.0040 for halving `-ub` alone. On one laptop (UD-Q2_K_XL, experts on the CPU), 0.0140 against 0.0036. A second PC check with more layers on the CPU gave 0.0045 against 0.0044. These are 2,048-token windows: **quality at 128k context was not measured**.
- Above 128k, and on a card where the plan would put other layers on the CPU, nothing changes. CUDA, older llama.cpp builds and `--exact` are unchanged.

## Windows: loading

**Lower RAM peak while loading.** On our test PC, Qwen3.8-Flash-Next IQ3_XXS (76 GB file): peak used RAM during the load 30.9 / 27.9 GiB without the change, 19.6 / 19.4 GiB with it (build d713a76e); load time 26 / 22 s against 20 / 20 s (two runs each, a forecast). This is the load only: during the first answer used RAM reached about 25 GiB with and without the change.

**First prompt.** On an earlier build (ab01dbed), the lower-RAM change alone made the first prompt slower on a model that fits in RAM (on our test PC, Qwen3.6-35B-A3B Q4_K_M at 128k, first prompt of about 17,000 tokens: 1071 and 1085 tok/s against 1223 for v0.3.9.2, one reference run). The background read was added for this; in the form shipped here it is **built, not measured on a PC** (an earlier form, build f81328b6, read that first prompt at 1310, 1236 and 1243 tok/s, a forecast). For a model larger than the RAM limit nothing is read ahead and the plugin says why.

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
- Qwen3.8-27B at 64k, and Qwen3.6-35B-A3B at 256k late in a long session, can spill into shared GPU memory on our test PC. This is not fixed here; the Qwen3.8-27B spill is the same in v0.3.9.2.
- See README "Known issues".

## Update

Run `moe_cache.py update --apply` (fixed in this release; Linux checked with a local release folder, Windows not run), or run `install.sh` / `install.ps1` from this release. If `update --apply` from an installed 0.3.8-0.3.9.2 rolls back, run the installer.
