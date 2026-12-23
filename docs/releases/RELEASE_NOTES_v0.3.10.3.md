# moe-cache v0.3.10.3 (DRAFT for the owner: not released)

**What this release is.** A point fix for wrong answers on models whose experts carry a per-expert scale (for example Inkling 2 Mini, whose files carry NVFP4, Q2_0 and IQ experts). Nothing else changes.

## Before you update

| Change | What you will notice |
|---|---|
| **The launcher turns off the plugin's long-prompt GPU block for such a model.** The block gave each expert another expert's scale. | One line at start says so. Prompts of the experts on the CPU side run on the CPU and are slower (not measured). |
| **The launcher also turns off the plugin's own CPU executor for such a model** (`MOE_CACHE_EXEC=0`). It never applied the scales, so decode with experts on the CPU gave wrong answers, most of all with the Q2_0 / IQ files. | The same start line says so. Decode then runs on llama.cpp's own CPU kernels (speed not measured). `--fast` skips no expert there, and `--hybrid`'s GPU bank is off. |
| **A value you set yourself is kept.** | `MOE_CACHE_GPU_MIN_TOKENS` or `MOE_CACHE_EXEC` of yours wins, with a WARNING where it keeps a wrong path on. |

Models without expert scales are not affected.

## What was measured

On our laptop (RTX 4060 Laptop 8 GB, llama.cpp b12969, Vulkan), a perplexity KL check against plain llama.cpp, 512-token context, 3 chunks, one run each:

| Case | Model | KLD against stock | Same top token |
|---|---|---|---|
| Long-prompt block on (before) | Inkling-2-Mini-UD-IQ4_XS, 17 to 24 expert layers on the CPU | 1.19 to 1.62 | 51 to 57 % |
| Long-prompt block off (this release's guard) | the same | 0.003 | 98 % |
| Decode-shaped (-ub 8), executor on (v0.3.10.2's code, built from the tag on our laptop) | Inkling-2-Mini-UD-Q2_K_XL, every expert layer on the CPU | 12.4 | 3 % |
| The same, executor off (this release's guard) | the same | 0.004 | 97.8 % |

The release binary of v0.3.10.2 and a start through its launcher were not run; v0.3.10.2 is expected to behave as its code does.

## On v0.3.10.2

Set `MOE_CACHE_GPU_MIN_TOKENS=0` and `MOE_CACHE_EXEC=0` for these models until you update. Details: [known issues](../reference/known-issues.md).
