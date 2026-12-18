# moe-cache v0.3.10 (2026-12-12)

**What this release is.** Inkling 2 Mini runs on plain llama-server at 64k and 128k (speed table below, Inkling 2 Small not measured), thinking can be turned off for Inkling 2, a lower RAM peak while loading a big model on Windows, `update --apply` working again, and a batch of reliability fixes in the plugin and the launcher. Same llama.cpp as v0.3.9.2 (**b12969**, commit 74e7f4465, plus our patches).

**Answers are not token-identical to plain llama.cpp's by default**, as before; `--exact` gives plain llama.cpp's answers.

## Before you update

| Change | What you will notice |
|---|---|
| **Inkling 2 runs on plain llama-server** (up to 128k, where the plan fits; see below). | Faster prompts with Inkling 2 Mini on our test PC, figures in the table below (Small not measured), and the server uses more RAM (see below). Answers can differ from the old default. `MOE_CACHE_LOOP_UB=dense` gives the old rule; `--always-plugin` keeps the plugin. |
| **Inkling 2: a request to turn thinking off now works through the launcher.** | Before, it was silently ignored and could return an empty answer. With `--exact` / `--stock` the model's own template is used and the start line says thinking stays on. Tested on one laptop; PC check done: on our test PC, Inkling 2 Mini at 64k, two runs per arm, every turn finished normally with an answer, 0 empty (see the table below). Requests that declare tools are not changed and keep thinking; the model may still open a thinking block after its answer text. |
| **Launcher: a load whose micro-batch was capped is recorded at what really ran, the plan names any stored load it skipped and why, and the GPU room line is always printed** | Planning fix for Qwen4-35B-A3B placement: on our test PC (Qwen4-35B-A3B Q4_K_M, 64k, A B B A, two runs per arm, MTP off, forecast), v0.3.9.2 vs this release: CPU expert layers 31 vs 31 (an earlier build of 12-11 had 35, the bug fixed here); prompt 1299.9 / 1318.7 vs 1299.9 / 1308.8 tok/s (-0.4 %); decode 36.86 / 36.62 vs 37.21 / 37.30 tok/s (+1.4 %). No speed gain is claimed for Qwen4. Measured on release candidate 2ba11ca9. |
| **Windows: the model file is no longer read in whole when it is mapped** (our llama.cpp patch 0097). | Lower RAM peak while loading a model bigger than RAM. `LLAMA_NO_MMAP_PREFETCH=0` turns it off. |
| **Windows: the warm start's experts are read in the background while the model loads**, only when the whole model file fits the RAM limit. | Meant to keep the first prompt fast; on an earlier release candidate (a1eafe40) one run on our test PC met its first-prompt bar (see "Checked on an earlier release candidate"). **Only one run.** `MOE_CACHE_PREFETCH_EXPERTS=0` turns it off. |
| **Short prompts no longer push out the experts that answering uses** (`MOE_CACHE_SCAN_TOKENS` 32, was 512). | Only the eviction order changes. `MOE_CACHE_SCAN_TOKENS=512` restores the old value. |
| **The usage profile counts a prompt batch as one token**, not every prompt token. | A different warm start over time. `MOE_CACHE_PROFILE_PROMPT_WEIGHT=0` leaves prompts out. |

## Inkling 2 Mini

All figures: on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), Inkling 2 Mini UD-IQ4_XS, f16 KV cache, six-turn conversation, two runs per arm (64k: order A B B A in one session; 128k: not paired, see below), MTP off, thinking off on both arms (v0.3.9.2 was given the same template file by hand so both arms answer), llama-server's own timings, v0.3.9.2 against this release. The 64k row ran on release candidate 2ba11ca9. A forecast, not a promise.

| Context | Prompt tok/s, v0.3.9.2 → this release | Decode tok/s, v0.3.9.2 → this release |
|---|---|---|
| 64k | 305.2 / 305.0 → 775.4 / 774.8 | 35.52 / 35.54 → 36.05 / 35.96 |
| 128k | 147.4 / 131.0 (v0.3.9.2, two runs) → 283.2 / 282.6 (this release, GPU room set to 13.2 GiB, two runs) | 19.31 / 17.48 (v0.3.9.2, two runs) → 22.72 / 22.86 (this release, same setting) |

64k row: A B B A in one session. 128k row: not paired; v0.3.9.2's two runs come from an earlier session on its default plan (the GPU room picked by the launcher), this release's two runs were forced to 13.2 GiB of GPU room with `--vram` (the case that used to fall back to the plugin). Same model, quant and bench; the plan took the new `-ub` 256 step (plain llama-server, two loop layers on the CPU) and printed the step line. **With more spare GPU memory the `-ub` 512 plan runs faster** (one earlier run, same model, quant and context: prompt 535 tok/s, decode 25.7 tok/s); the `-ub` 256 step reaches about half of that prompt speed. In these runs the card reached its 15.8 GiB limit and spilled about 165 MiB into shared GPU memory, so the `-ub` 256 step leaves little or no margin on a 16 GB card.

Earlier test runs counted turns where the model only thought; these figures come from runs with thinking off and answers checked non-empty.

- **It uses more RAM:** on an earlier build peak server RAM went from 9.1 to 16.1 GiB at 64k and from 12.3 to 16.4 GiB at 128k; not recorded for this release's runs (our test PC has 32 GB).
- Other contexts between 64k and 128k use the same rule and were not run. The 64k runs used each kit's own default plan; the plans differ by design: v0.3.9.2 `-ub` 128 without op offload, this release `-ub` 512 with op offload (10 CPU expert layers on both).
- **Correction 2026-12-18:** peak RAM was recorded for these runs at 64k (v0.3.9.2 15.9 GiB, v0.3.10 release candidate 2ba11ca9 16.1 GiB; GPU 11.6 -> 12.3 GiB), and v0.3.9.2 ran `-ub` 256 (its auto-tune pick over the planned 128) in both runs ([run record](../../benchmarks/runs/2026-12-11_pc_31e48e.json), claim `v0310-inkling-mini-64k`).
- **Quality is not exact** (the GPU now computes the prompt of the CPU-held layers). On our test PC, mean KL divergence 0.0042, against 0.0040 for halving `-ub` alone. On one laptop (UD-Q2_K_XL, experts on the CPU), 0.0140 against 0.0036. A second PC check with more layers on the CPU gave 0.0045 against 0.0044. These are 2,048-token windows: **quality at 128k context was not measured**.
- Above 128k, and on a card where the plan would put other layers on the CPU, nothing changes. CUDA, older llama.cpp builds and `--exact` are unchanged.

## Checked on an earlier release candidate (a1eafe40, before the last Inkling and Qwen4 planning fixes)

All figures: on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), MTP off, A B B A, one bench tool, v0.3.9.2 against release candidate a1eafe40. Forecasts, not promises.

| Check | Result (v0.3.9.2 vs a1eafe40) | Meaning |
|---|---|---|
| Qwen3.6-35B-A3B at 128k, 6-turn conversation, two runs per kit (quant not recorded here) | prompt 1375.9 vs 1402.6 tok/s (-1.9 %), decode 43.47 vs 43.66 tok/s (-0.4 %), answer text identical | No change. No speed gain is claimed for this model. |
| Qwen3.6-35B-A3B Q4_K_M at 128k, first turn of a 6-turn conversation, one run | first-turn prompt 1795.0 tok/s against the written bar of at least 1170; warm start 0.7 s; no out-of-memory, 0 empty answers | The Windows first-prompt slowdown seen on earlier builds was not seen on a1eafe40. |
| Qwen4-35B-A3B at 128k | loads and runs to the end on a1eafe40 (one run) | Loads and runs. Not re-run on this kit at 128k (the first start after an update still puts 35 expert layers on the CPU, see Known limits). |

## Windows: loading

**Lower RAM peak while loading.** On our test PC, Qwen3.8-Flash-Next IQ3_XXS (76 GB file): peak used RAM during the load 30.9 / 27.9 GiB without the change, 19.6 / 19.4 GiB with it (build d713a76e); load time 26 / 22 s against 20 / 20 s (two runs each, a forecast). This is the load only: during the first answer used RAM reached about 25 GiB with and without the change.

**First prompt.** On an earlier build (ab01dbed), the lower-RAM change alone made the first prompt slower on a model that fits in RAM (on our test PC, Qwen3.6-35B-A3B Q4_K_M at 128k, first prompt of about 17,000 tokens: 1071 and 1085 tok/s against 1223 for v0.3.9.2, one reference run). The background read was added for this; in the form shipped here one run on an earlier release candidate (a1eafe40) read the first prompt at 1795 tok/s (Qwen3.6-35B-A3B Q4_K_M, 128k, six turns, our test PC, forecast; an earlier form, build f81328b6, read that first prompt at 1310, 1236 and 1243 tok/s, a forecast). For a model larger than the RAM limit nothing is read ahead and the plugin says why.

No speed gain is claimed for other models.

## What changed

| Where | Change | State |
|---|---|---|
| Inkling 2 Mini, 128k plan | At contexts above 64k and up to 128k, the fast plain-llama-server plan was kept only when about 1.2 GiB of GPU memory was spare after the plan. With about 0.13 GiB less, the launcher silently fell back to the plugin at `-ub` 128 with 20 expert layers on the CPU (on our test PC, Inkling 2 Mini UD-IQ4_XS, 128k: prompt 120 against 535 tok/s, one run each on the same release candidate, about 0.13 GiB less GPU room in the slower run, forecast). Now: a second check at `-ub` 256 keeps the fast plan in more cases (**`-ub` 256 at 128k was not measured before this release**); the plan prints which check failed; the engine line names the real reason; the plugin fallback is sized with the compact attention buffer, so fewer expert layers stay on the CPU (planner's formula: 14 instead of 20 at 128k; one load on our test PC placed 16 layers and used less compute buffer than planned, 139 vs 318 MiB; speed not measured); auto-tune prints a one-run lead with its figures. `MOE_CACHE_LOOP_UB_STEP=0` and `MOE_CACHE_LOOP_COMPACT_SIZING=0` turn the two changes off. | Unit tests; speed on our test PC: Inkling 2 Mini UD-IQ4_XS, 128k, GPU room set to 13.2 GiB, two runs: prompt 283.2 / 282.6 tok/s, decode 22.72 / 22.86 tok/s (v0.3.9.2: 147.4 / 131.0 and 19.31 / 17.48) |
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
- **First start after an update, Qwen4-35B-A3B:** the first start still plans from a built-in estimate (one slower start: decode 34.65 tok/s with 35 CPU expert layers on our test PC, one run); from the second start on the plan uses the measured value.
- Generated Vulkan shaders (patch 0096) stay off: with them on, Inkling decode on one laptop was 13 % slower (two runs, forecast) and answers differ.
- Qwen3.8-27B at 64k, and Qwen3.6-35B-A3B at 256k late in a long session, can spill into shared GPU memory on our test PC. This is not fixed here; the Qwen3.8-27B spill is the same in v0.3.9.2.
- `MOE_CACHE_GPU_COMPACT=1` (experimental, off by default) gives wrong text on Vulkan when a block is split over GPU parts (seen on one laptop with one prompt); with no split it does nothing. Leave it off. A fix is planned for the release after this one. The default path does not use it.
- See README "Known issues".

## Update

Run `moe_cache.py update --apply` (fixed in this release; Linux checked with a local release folder, Windows not run), or run `install.sh` / `install.ps1` from this release. If `update --apply` from an installed 0.3.8-0.3.9.2 rolls back, run the installer.
