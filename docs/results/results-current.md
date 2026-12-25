# Current results (v0.3.10.x)

> **The only speed figures claimed for v0.3.10.x** are for Inkling 2 Mini on our test PC, v0.3.10 (measured on its release candidate 2ba11ca9) against v0.3.9.2 ([release notes v0.3.10](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10/docs/releases/RELEASE_NOTES_v0.3.10.md)). No figure against plain llama.cpp is claimed in this release. Older pages (earlier llama.cpp builds, not v0.3.10 numbers) are in [archive/](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md).

The block between the `card` markers is generated from [benchmark-card.html](benchmark-card.html) (`python3 tools/card_markdown.py --write`; the quick tests check it). The README image is `python3 tools/card_image.py --width 1100`.

<!-- card:begin -->

**Benchmark card · v0.3.10.x · on our test PC**

moe-cache is a llama.cpp plugin and launcher that keeps the experts a model uses in RAM and reads the rest from the SSD. The only speed figures claimed for v0.3.10.x are for Inkling 2 Mini, v0.3.10 (measured on its release candidate 2ba11ca9) against v0.3.9.2. No figure against plain llama.cpp is claimed in this release.

| Machine | |
|---|---|
| CPU | Ryzen 9 7950X (16 cores) |
| GPU | RX 9070 XT 16 GB |
| RAM | 32 GB DDR5 at 6000 MT/s |
| OS | Windows 11 |
| llama.cpp builds | bundled llama.cpp b12969 (ggml 1.1) |

| Headline | What it is |
|---|---|
| 2.5× | faster prompts, Inkling 2 Mini at 64k: 305 → 775 tok/s (v0.3.9.2 → v0.3.10 release candidate 2ba11ca9, A B B A, two runs per arm, on our test PC, drafting off, forecast) <!-- claim:v0310-inkling-mini-64k --> |
| 0 empty | answers: every turn of every run answered, thinking off on both versions |
| 36.0 tok/s | answering at 64k, was 35.5 tok/s: about the same, +1 % (same runs, drafting off) <!-- claim:v0310-inkling-mini-64k --> |
| +263 MiB | peak server RAM 15.9 → 16.1 GiB, GPU memory 11.6 → 12.3 GiB (+729 MiB; process working set with the mapped model file, and the GPU memory of the server process, peaks of the same runs). Answers are not exact (mean KL 0.0042) <!-- claim:v0310-inkling-mini-64k --> |

### Inkling 2 Mini UD-IQ4_XS at 64k, v0.3.9.2 against the v0.3.10 release candidate

| Inkling 2 Mini UD-IQ4_XS, 64k, mean of two runs per arm, drafting off | v0.3.9.2 | v0.3.10 RC 2ba11ca9 |
|---|---|---|
| Prompt reading | 305 tok/s | 775 tok/s <!-- claim:v0310-inkling-mini-64k --> |
| Answering (decode) | 35.5 tok/s | 36.0 tok/s <!-- claim:v0310-inkling-mini-64k --> |
| Peak server RAM / GPU memory | 15.9 / 11.6 GiB | 16.1 / 12.3 GiB |

### Catalogue models (no speed figure claimed in this release)

| Model | File | Bigger than 32 GB RAM? | Good for |
|---|---|---|---|
| Qwen3.8-Flash-Next IQ3_XXS <br><sub>the default chat pick on a 32 GB RAM + 16 GB GPU PC</sub> | 75.8 GB | yes: experts read from the SSD | chat, agents |
| Qwen3.8-Flash-Next Q2_0 | 66.4 GB | yes | chat, agents, documents |
| gpt-oss-120b MXFP4 | 63.4 GB | yes | chat |
| Qwen3.5-122B-A10B UD-IQ2_XXS | 36.6 GB | yes | chat |
| Qwen4-35B-A3B Q4_K_M / IQ3_XXS | 35.2 / 28.7 GB | Q4_K_M yes, IQ3_XXS no | agents, chat, documents |
| Qwen3.6-35B-A3B Q4_K_M | 22.1 GB | no: stock llama.cpp is as good or better | agents, chat, documents |
| Nemotron 3.5 Bolt 74B | 22.0 GB | no: stock llama.cpp is as good or better | agents, chat, 128k documents |

### What the Inkling figures mean

- **Where it comes from.** In v0.3.10 the launcher runs Inkling 2 on plain llama-server (llama.cpp b12931 or newer, Vulkan) up to 128k where the plan fits, with op offload on and `-ub` 512 (256 in the tight 128k step); v0.3.9.2 planned `-ub` 128 without op offload, and its start-up auto-tune picked and ran `-ub` 256 in both measured runs (server logs); that is the v0.3.9.2 arm. The rule and its switches: [CONFIGURATION](../reference/configuration.md) (`MOE_CACHE_LOOP_UB`).
- **128k.** The 128k figures are in the [release notes v0.3.10](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10/docs/releases/RELEASE_NOTES_v0.3.10.md); they are not on this card (not paired, and the v0.3.9.2 runs are not booked as a claim).
- **Quality.** Not exact: the GPU computes the prompt of the CPU-held layers. Mean KL divergence 0.0042 against 0.0040 for halving `-ub` alone, on 2,048-token windows; quality at 128k is not measured.
- **Scope.** One PC, one model and quant, two runs per arm: a forecast, not a promise. Inkling 2 Small is not measured. Full table: [release notes v0.3.10](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10/docs/releases/RELEASE_NOTES_v0.3.10.md).

### Where it does not help

- **Models that fit in RAM.** Stock llama.cpp is as good or better. If all experts fit on the card, or the model only nearly fits the GPU, the launcher runs plain llama.cpp; if some expert layers stay on the CPU it runs the plugin by default (`--stock` opts out; on one laptop with an 8 GB card it was not faster than stock).
- **Short answers at shallow depth.** A short chat on a model that already fits in RAM does not gain.
- **CPU kernels.** Any gain comes from which experts are in RAM and how they are read, not from faster math: llama.cpp's own CPU kernels run on both sides.
- **Small samples.** One or two runs per arm on one PC; speed depends on RAM speed, SSD and GPU.

### Output quality

The plugin does not change the math: with the same settings its answers are the same as stock's, except on Inkling 2 Mini: same meaning, not bit-exact. Against stock at the same settings the mean KL is 0.0041 (UD-Q2_K_XL, the expert executor on) and 0.0036 (UD-IQ4_XS, which the executor does not run); stock against itself gives 0.000001, and 0.0042-0.0045 when only `-ub` changes (on our test laptop: RTX 4060 Laptop GPU 8 GB, Linux, Vulkan, llama.cpp b13565, quality-gate KL run of 3 windows of 512 tokens at `-b 8 -ub 8`, all experts on the CPU, the long-prompt GPU block off; [details](../reference/exactness.md#what-the-same-means)) ([EXACTNESS](../reference/exactness.md)). The defaults are not token-identical to plain llama.cpp: the long-prompt mode (`-ub 4096` from 32k to 128k context; quality not measured), the Inkling plan above, the auto-tuned micro-batch and the model-card sampling defaults can change tokens. `--exact` turns all of them off; for answers identical to plain llama.cpp also turn MTP off, set the KV type and fix the layer split and `-ub` on both sides (`--exact` alone does not remove every difference: [EXACTNESS](../reference/exactness.md)).

### Method

- **ABBA order.** A, B, B, A in one session, so a steady drift over the session (warming up, a slowly filling cache) falls on both sides alike; it cannot make sure that heat or background work hit both equally (here the first run's load took 159 s against 12-16 s for the others, which suggests a cold file cache for it alone: an inference; the records say "cold" for all four).
- **Same conversation.** A seeded six-turn script of user turns, the whole history re-sent every turn, real answers, until the script ends (final conversation depth, the model's answers included: 58,438 tokens on v0.3.9.2 and 58,476 on the v0.3.10 RC, of a 65,536-token context). The model's own answers become part of the history.
- **One instrument.** llama-server's own prompt and decode timings, per turn.
- **Text identity** is checked separately (stock against plugin, byte for byte, with `--exact` and the matched settings of [EXACTNESS](../reference/exactness.md)), not in the conversation.

### Commands

**moe-cache (launcher defaults; it prints the llama-server command it runs)**

```
python bin\moe_cache.py server C:\models\model.gguf --dry-run
```

**Measure your own machine**

```
python3 bin/moe_cache.py bench-report MODEL.gguf
```

<!-- card:end -->

## Older results (earlier builds, not v0.3.10 numbers)

| Page | What is in it |
|---|---|
| [Windows desktop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md) | every earlier measurement on our test PC, newest first |
| [Current results of v0.3.8](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-current-v0.3.8.md) | the per-depth tables of v0.3.8 (llama.cpp b12064) |
| [Benchmark card v0.3.8](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/benchmark-card-v0.3.8.html) and [older card](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/benchmark-card-older.html) | the earlier cards |
| [Old Linux laptop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md) | the first measurements, on a Linux laptop with an 8 GB card |

Measure your own machine: the control page's **Share my numbers** button, or the `bench-report` command ([share-your-numbers](../guides/share-your-numbers.md)).
