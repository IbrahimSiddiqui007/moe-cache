# moe-cache v0.3.10.4

**What this release is.** A point release with one fix to the engine choice. Nothing else changes.

## What changed

When a mixture-of-experts model nearly fits your GPU, the launcher checks whether the plugin would have to keep more expert layers on the CPU than plain llama-server. That check guessed the plugin's layers without asking llama-server for its build, so it over-counted: on our test PC it saw 11 against 8, where the plugin's real plan keeps 8, and it picked plain llama-server. The check now counts what the plan will really keep, so the plugin runs there with plain llama.cpp's own placement. On our test PC (RX 9070 XT 16 GB, drafting off) that decoded about 6 % faster (84.6 against 79.6 tok/s, 2 runs per arm); the prompt-reading runs were too far apart to compare.

| Measured on our test PC, RX 9070 XT 16 GB, drafting off (claim v03104-newvsstock-q36-l46) | Plain llama-server (old pick) | Plugin (new pick) |
|---|---|---|
| Expert layers on the CPU | 8 | 8 |
| Decode, tok/s | 79.6 | 84.6 |
| Prompt reading, tok/s | 1959 | not compared: the plugin's two runs were 6 % apart |

Setup: RX 9070 XT 16 GB, Windows 11, Vulkan, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k context, a 46-turn conversation (it stops when the 64k context fills, at turn 32-33), drafting off, A B B A, 2 runs per arm, 2026-12-24: the plugin at the 8 CPU layers this release's plan picks (the launcher's `--dry-run` shows it), started directly with the same llama.cpp b12969, against plain llama-server at 8, with 13.59 GiB of GPU memory free (`--vram 13.59`) and programs open on the desktop. Drafting (on for users) adds more on top.

- This is one model on one PC. On other machines it is a forecast.
- Where the plugin's plan keeps more CPU layers than plain llama-server's (an unknown or older (under b12651) llama.cpp build, or another model), the plugin still runs up to 7/4 of them; beyond that plain llama-server runs, because that case is not measured, and the start line says so.
- Where the plugin would keep fewer CPU layers than plain llama-server, the engine is v0.3.10.3's own choice (not measured faster); the start line says so when that is plain llama-server, and `--always-plugin` keeps the plugin. The plugin at plain llama-server's own placement is measured at one placement (8 vs 8); other equal placements are a forecast.
- `--stock` always runs plain llama-server. `--exact` keeps the old choice.

## Upgrade

`moe_cache.py update --apply` (or the installer as before).
