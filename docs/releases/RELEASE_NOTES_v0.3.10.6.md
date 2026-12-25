# moe-cache v0.3.10.6

v0.3.10.5 was tagged but never published: its release check stopped on an out-of-date speed claim. v0.3.10.6 is the same code, with that claim updated.

**What this release is.** A point release with one fix to the stored load figures. Who is affected: a mixture-of-experts model started without `--vram` with some expert layers on the CPU, on a machine that stores loads. There, the next starts after upgrading can plan a different number of expert layers on the GPU (a larger reserve means fewer), or the other engine, until the plan settles. Dense models and starts with `--vram` are not affected.

## What changed

After each start the launcher stores what llama-server's load measured (the model's weights, the KV cache and the compute buffer), and the next start plans the GPU placement with those figures. Each load overwrote the stored compute-buffer size. That size depends on the engine and on how many expert layers the load kept on the CPU, so each start planned from the previous start's placement, and the next placement moved again.

| On our test PC, one command, no `--vram` | Start 1 | Start 2 | Start 3 |
|---|---|---|---|
| v0.3.10.4 (engine, expert layers on the CPU) | plain llama-server, 8 | plugin, 7 | plain llama-server, 3 |
| v0.3.10.3, the same stored loads (laptop replay) | plain llama-server, 8 | plain llama-server, 4 | plain llama-server, 3 |
| v0.3.10.6, the same loads, each stored under the engine that ran it (laptop replay) | plain llama-server, 8 | plugin, 7 | plugin, 6 |

Setup: RX 9070 XT 16 GB, Windows 11, Vulkan, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k context, llama.cpp b12969, drafting off, 2026-12-25. The v0.3.10.4 row is the PC's own runs. The v0.3.10.3 and v0.3.10.6 rows replay, on our laptop, the compute buffers that PC stored (the last of the smoke run's plain llama-server loads, then the plugin's load). In v0.3.10.5 the plugin plans with the plain llama-server figure until it has a load of its own (start 2), then with its own (start 3). What comes after start 3 depends on what the plugin's load at 6 layers measures, which is not recorded: the plan stays at 6, or moves once to 7 if that load needs a larger buffer, and then stays. None of the v0.3.10.5 starts were run on the PC.

- The store now keeps the **largest** compute buffer of the last 8 loads for each model, context, micro-batch and KV type; one unusually large load ages out after 8 more. The plan settles after the first loads and never reserves less than the largest of that engine's last 8 loads.
- The plugin's loads and plain llama-server's are kept apart: each engine plans with the figures its own loads measured.
- **This release stops the plan moving from start to start once it has settled; it does not fix the slow case where a plan keeps too few expert layers on the CPU for the card's real free memory, and the plan can still settle there** (that is the next version's work).
- The plan's `gpu_compute_mib` row (`--dry-run`) says over how many loads (up to the last 8) the figure was taken, when it was measured, and when it comes from the other engine's loads because this one has none yet.
- **The plan settles once the engine it picks has its own loads recorded.** Until then it can move: the first start on a machine plans without a record, and an engine with no loads of its own plans with the other engine's figure. After that it moves only if a later load needs a larger buffer than that engine's last 8, or when an unusually large one ages out. On our laptop, with each load stored under the engine that ran it and made-up figures per placement, the plan stopped moving by the third start on Qwen3.6-35B-A3B and on another mixture-of-experts model, from either engine's first load.
- Figures stored by older versions are kept and grow from there.
- `--vram` (which does not use the store), `MOE_CACHE_LOAD_RECORD=0` and `--exact` are unchanged.
- In v0.3.10.4's notes, the engine-choice line about "an unknown or older llama.cpp build, or another model" also applies once stored loads change the placement; with this release the stored loads stop changing it after the first loads.
- Dense models are not affected: their loads are not stored.
- Not measured for speed. This is one model on one PC; on other machines it is a forecast.

## Upgrade

`moe_cache.py update --apply` (or the installer as before).
