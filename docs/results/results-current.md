# Current results (v0.4.1)

> **The speed figures on this page for v0.4.1** are for Inkling 2 Mini (the [release notes](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.1/docs/releases/RELEASE_NOTES_v0.4.1.md) list three more models) on our test PC (RX 9070 XT 16 GB, v0.4.1 kit 4748678e, 64k, the long conversation script of 46 turns, drafting off, mean of two runs). No figure against the release before or against plain llama.cpp is claimed. Older pages (earlier llama.cpp builds, not v0.4.1 numbers) are in [archive/](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-windows-desktop.md).

The block between the `card` markers is generated from [benchmark-card.html](benchmark-card.html) (`python3 tools/card_markdown.py --write`; the quick tests check it).

<!-- card:begin -->

**Benchmark card · v0.4.1 · on our test PC**

njae is a llama.cpp plugin and launcher that keeps the experts a model uses in RAM and reads the rest from the SSD. The speed figures here are for Inkling 2 Mini at 64k with the v0.4.1 kit (two runs, on our test PC, drafting off). No figure against the release before or against plain llama.cpp is claimed.

| Machine | |
|---|---|
| CPU | Ryzen 9 7950X (16 cores) |
| GPU | RX 9070 XT 16 GB |
| RAM | 32 GB DDR5 at 6000 MT/s |
| OS | Windows 11 |
| llama.cpp builds | bundled llama.cpp b13565 |

| Headline | What it is |
|---|---|
| 593 tok/s | prompt reading, Inkling 2 Mini UD-IQ4_XS at 64k: mean of two runs (605 and 581 tok/s), 46-turn conversation, v0.4.1 kit 4748678e, on our test PC, drafting off <!-- claim:2027-01-01_pc_5f737d --> |
| 0 empty | answers: every turn of both runs answered, thinking off |
| 43.0 tok/s | answering at 64k (same two runs, drafting off, first token of each answer left out) <!-- claim:2027-01-01_pc_5f737d --> |

### Inkling 2 Mini UD-IQ4_XS at 64k, v0.4.1 kit

| Inkling 2 Mini UD-IQ4_XS, 64k, mean of two runs, drafting off | v0.4.1 kit 4748678e |
|---|---|
| Prompt reading | 593 tok/s <!-- claim:2027-01-01_pc_5f737d --> |
| Answering (decode, first token left out) | 43.0 tok/s <!-- claim:2027-01-01_pc_5f737d --> |
| Peak server RAM / GPU memory | 9.8 / 13.0 GiB |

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

- **Where it comes from.** The v0.4.1 kit (4748678e) with llama.cpp b13565 on Vulkan, Inkling 2 Mini UD-IQ4_XS at 64k: nine expert layers (0-5 and 18-20) on the CPU, op offload off (`--no-op-offload`), `-ub` 512 and `-b` 2048, f16 KV, thinking off, drafting off; the full llama-server command is in the run record (`benchmarks/runs/2027-01-01_pc_5f737d.json`).
- **128k.** Not measured in these runs: this card has no 128k figure.
- **Quality.** Not measured for this plan. The mean KL figures in the Output quality section below were taken on other setups; no KL run exists for the plan behind these figures (op offload off, nine expert layers on the CPU).
- **Scope.** One PC, one model and quant, two runs on one setting: measured, not a promise. No comparison with another release or with plain llama.cpp is claimed. Inkling 2 Small is not measured. On another night the same kit read prompts faster than here, with v0.4.0 at the same speed beside it (see the release notes): these figures move between nights on our test PC. Record: `benchmarks/runs/2027-01-01_pc_5f737d.json`.

### Where it does not help

- **Models that fit in RAM.** Stock llama.cpp is as good or better. If all experts fit on the card, or the model only nearly fits the GPU, the launcher runs plain llama.cpp; if some expert layers stay on the CPU it runs the plugin by default (`--stock` opts out; on one laptop with an 8 GB card it was not faster than stock).
- **Short answers at shallow depth.** A short chat on a model that already fits in RAM does not gain.
- **CPU kernels.** Any gain comes from which experts are in RAM and how they are read, not from faster math: llama.cpp's own CPU kernels run on both sides.
- **Small samples.** Two runs on one PC; speed depends on RAM speed, SSD and GPU.

### Output quality

The plugin does not change the math: with the same settings its answers are the same as stock's, except on Inkling 2 Mini: same meaning, not bit-exact. Against stock at the same settings the mean KL is 0.0041 (UD-Q2_K_XL, the expert executor on) and 0.0036 (UD-IQ4_XS, which the executor does not run); stock against itself gives 0.000001, and 0.0042-0.0045 when only `-ub` changes (on our test laptop: RTX 4060 Laptop GPU 8 GB, Linux, Vulkan, llama.cpp b13565, quality-gate KL run of 3 windows of 512 tokens at `-b 8 -ub 8`, all experts on the CPU, the long-prompt GPU block off; [details](../reference/exactness.md#what-the-same-means)) ([EXACTNESS](../reference/exactness.md)). The defaults are not token-identical to plain llama.cpp: the long-prompt mode (`-ub 4096` from 32k to 128k context; quality not measured), the Inkling plan above, the auto-tuned micro-batch and the model-card sampling defaults can change tokens. `--exact` turns all of them off; for answers identical to plain llama.cpp also turn MTP off, set the KV type and fix the layer split and `-ub` on both sides (`--exact` alone does not remove every difference: [EXACTNESS](../reference/exactness.md)).

### Method

- **One setting, two runs.** The same setting ran twice, one run after the other; there is no A against B on this card. A first set of two runs was discarded as void (their prompt speeds differed by 20.9 %) and the setting was run again; the figures are from the re-run. The records say the file cache was cold for both runs.
- **Same conversation.** A seeded script of 46 user turns, the whole history re-sent every turn, real answers, until the script ends (final depth, the model's answers included: 60,092 tokens of a 65,536-token context). The model's own answers become part of the history.
- **One instrument.** llama-server's own prompt and decode timings, per turn.
- **Text identity** is checked separately (stock against plugin, byte for byte, with `--exact` and the matched settings of [EXACTNESS](../reference/exactness.md)), not in the conversation.

### Commands

**njae (launcher defaults; it prints the llama-server command it runs)**

```
python bin\moe_cache.py server C:\models\model.gguf --dry-run
```

**Measure your own machine**

```
python3 bin/moe_cache.py bench-report MODEL.gguf
```

<!-- card:end -->

## Older results (earlier builds, not v0.4.1 numbers)

| Page | What is in it |
|---|---|
| [Windows desktop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-windows-desktop.md) | every earlier measurement on our test PC, newest first |
| [Current results of v0.3.8](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-current-v0.3.8.md) | the per-depth tables of v0.3.8 (llama.cpp b12064) |
| [Benchmark card v0.3.8](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/benchmark-card-v0.3.8.html) and [older card](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/benchmark-card-older.html) | the earlier cards |
| [Old Linux laptop results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.6/docs/results/archive/results-old-laptop.md) | the first measurements, on a Linux laptop with an 8 GB card |

Measure your own machine: the control page's **Share my numbers** button, or the `bench-report` command ([share-your-numbers](../guides/share-your-numbers.md)).
