# moe-cache v0.3.9.2 (2026-12-04)

**What this release is.** Support for **Qwen4-35B-A3B**, our build of llama.cpp moved to **b12969** (commit 74e7f4465, plus our patches), a full-precision KV cache by default, and a batch of launcher fixes.

**Answers are not token-identical to plain llama.cpp's by default**, as in v0.3.9; `--exact` gives plain llama.cpp's answers.

## Fixed: wrong output or a crash on CUDA

**CUDA users whose long-prompt blocks split got wrong output or a crash.** When a long-prompt block does not fit in GPU memory it runs in parts, and the rows of the other parts could make CUDA write out of bounds. We reproduced it on one test laptop with an 8 GB card (Qwen3.6-35B and Qwen3.8-Flash-Next, with the split forced); how often the default settings reach it was not measured. v0.3.9.1 has the same fault by reading its code (not reproduced there). Vulkan did not show it in our check. Fixed in this release.

## Before you update

| Change | What you will notice |
|---|---|
| **The KV cache is f16 (full precision) at every context.** Before, it was q8_0 from 128k and in the long-prompt mode. | The first start plans and tunes again (up to 180 s, once). Prompt states saved with a q8_0 cache are not reused (they stay on disk). At 128k the GPU expert cache can drop, and answers may be slower there: **not measured**. q8_0 is still used when f16 cannot fit, or when you ask (`--fast=kv`, `-ctk`/`-ctv`). |
| **Long-prompt mode** stays on (32k to 128k) with `-ub 4096`, now with the f16 cache. | This combination is not measured. `--no-long-prompt` goes back to `-ub 2048`. |
| **First start of a model** now runs the plan the next start would make, once the auto-tune has measured. | A different command from the old first start. Not measured on our test PC. |

## Measured

No speed claim is made (no comparison with stock, no gain claimed); the figures below are single-run records.

On our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, Windows, Vulkan) the release candidate without the CUDA fix above ran six-turn conversations with the launcher's own plans: at 64k context on Qwen3.8-Flash-Next IQ3_XXS, Qwen4-35B-A3B Q4_K_M and Qwen3.6-35B (two quantisations), and once at 128k on Qwen3.8-Flash-Next. There was no crash and no out-of-memory in any of the nine runs, including the 128k run. Four runs, the 128k one among them, were first set aside by a harness check that misread the server log; the plugin was on in all of them. The harness set `MOE_CACHE_LIB` (the launcher swapped in the library a user gets) and `MOE_CACHE_STATS_SIGNAL=1` (a statistics dump on request). All of this is a forecast: one machine, one or two runs per model and context.

**128k, Qwen3.8-Flash-Next, on our test PC:** one run, kit built from commit 31ad7370 with llama.cpp b12969, llama-server's own timings over the six-turn replay: prompt 208.3 tok/s, decode 18.24 tok/s. There is no reference to compare it with.

**Prompts were slower on Qwen3.8-Flash-Next at 64k.** On our test PC it read long prompts slower than the previous kit with a q8_0 KV cache; decode was level. The KV cache type (q8_0 to f16), the llama.cpp build, the kit and the CPU split (`--n-cpu-moe` 45 before, 47 and 46 now) changed together, so the cause is not separated (a forecast, one machine).

## Qwen4-35B-A3B

| What | State |
|---|---|
| Loading | Needs llama.cpp b12969 or newer (older builds stop with `unknown pre-tokenizer type`). The kits bundle it. |
| Catalogue | UD-Q4_K_M and UD-IQ3_XXS entries; no speed figures yet. |
| MTP | **Off by default; `--mtp` turns it on.** In a test on our test PC with the stock engine (not our kit; a forecast), `--mtp` gave faster decode and slower prompts, and replies were not word-identical to MTP off. It is off because it ran out of GPU memory in some test runs on our smaller test laptop. A separate `mtp-*.gguf` head is used only when you pass `--mtp`; not tried with a real separate file. |
| State | Loads and runs. Checked on our test laptop (Linux, 8 GB GPU, 8k context) and in the 64k conversation on our test PC above, with MTP off (the default). No speed figure is claimed. |

## What changed

| Where | Change | Measured |
|---|---|---|
| llama.cpp | Pin b12651 to **b12969** (ggml 1.1.1, same plugin build key). Looped models (Inkling 2) get llama.cpp's compact position bias on Vulkan and CUDA flash attention. | CI (identity against the unpatched build of the same commit); speed not measured on the new build unless listed above |
| Launcher, looped models | Planned at the `-ub 128` their rule runs (Vulkan), with the bias counted. Opt-in `MOE_CACHE_LOOP_UB=compact` allows up to `-ub 1024`. | Laptop and PC forecasts only |
| Launcher, GPU plan | Below 32k, MoE models keep less long-prompt room on the GPU when that frees an expert layer. NVIDIA free memory is `memory.free`. Out-of-memory re-plans and the plan table fixed. | Planner forecasts and unit tests |
| Launcher, memory | The whole-server memory limit is passed to the plugin. A plain warning when the weights left in RAM will not fit beside your open programs. | Built, not measured |
| Prompts (opt-in) | `MOE_CACHE_PROMPT_OFFLOAD=1`: long prompts through llama.cpp's own GPU offload, decode through the plugin (experimental, off by default). | One laptop run; no figure claimed |
| Windows, AMD / Intel (opt-in) | `MOE_CACHE_REAL_ROOM=1`: the launcher learns the GPU's real room. | Built, not measured |
| Bundled llama.cpp | Vulkan running out of memory at the first compute now fails the request instead of ending the process. | Built; the forced failure was not run |
| Control page, agents, installer | The Agents card lists every server; `connect AGENT --remove`; stricter installer. | Tests |
| Docs | Moved to `docs/guides/`, `docs/reference/`, `docs/results/`. | - |

The full list is in `CHANGELOG.md`.

## Known limits

Most launcher changes here are built and not measured, or measured on one laptop only; the table above says which. See README "Known issues".

## Update

`moe_cache.py update --apply`, or run `install.sh` / `install.ps1` from this release.
