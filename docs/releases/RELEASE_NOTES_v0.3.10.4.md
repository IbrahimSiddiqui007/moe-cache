# moe-cache v0.3.10.4

**What this release is.** A point release with one speed fix. Nothing else changes.

## What changed

When a mixture-of-experts model nearly fits your GPU, the launcher used to pick plain llama-server. On our test PC that was about 2x slower than the plugin, for decode and prompt reading alike. The plugin now runs there with its own plan.

| Measured on our test PC (claim v03104-engpick-q36-64k) | Plain llama-server (old pick) | Plugin (new pick) |
|---|---|---|
| Expert layers on the CPU | 4 | 7 |
| Decode, tok/s | 44.6 | 98.9 |
| Prompt reading, tok/s | 1033 | 2146 |

Setup: RX 9070 XT 16 GB, Windows 11, Vulkan, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k context, a 6-turn conversation, drafting off, A B B A, 2 runs per arm, 2026-12-24. Drafting (on for users) adds more on top.

Measured on an experimental build with the same engine choice (kit d51d6959, with llama.cpp b13565, 2026-12-24). This release bundles llama.cpp b12969; on it these figures are a forecast until we measure it.

- This is one model on one PC. On other machines it is a forecast.
- When the plugin would keep more than 7/4 of plain llama-server's CPU layers, plain llama-server still runs, because that case is not measured. The start line says so.
- `--stock` always runs plain llama-server. `--exact` keeps the old choice.

## Upgrade

`moe_cache.py update --apply` (or the installer as before).
