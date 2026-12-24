# moe-cache v0.3.10.5

**What this release is.** A point release with one fix to the stored load figures. On a machine that already has stored loads, the next start after upgrading can plan a different number of expert layers on the GPU, or the other engine, and then keeps it.

## What changed

After each start the launcher stores what llama-server's load measured (the model's weights, the KV cache and the compute buffer), and the next start plans the GPU placement with those figures. Each load overwrote the stored compute-buffer size. That size depends on the engine and on how many expert layers the load kept on the CPU, so each start planned from the previous start's placement, and the next placement moved again.

| On our test PC, one command, no `--vram` | Start 1 | Start 2 | Start 3 |
|---|---|---|---|
| v0.3.10.4 (engine, expert layers on the CPU) | plain llama-server, 8 | plugin, 7 | plain llama-server, 3 |
| v0.3.10.3, the same stored loads (laptop replay) | plain llama-server, 8 | plain llama-server, 4 | plain llama-server, 3 |

Setup: RX 9070 XT 16 GB, Windows 11, Vulkan, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k context, llama.cpp b12969, drafting off, 2026-12-25. The v0.3.10.4 row is the PC's own runs. The v0.3.10.3 row replays the compute buffers that PC stored, on our laptop. What v0.3.10.5 settles at on that PC is not measured yet: on our laptop, with each start's load stored under the engine that ran and made-up figures per placement, its plan stopped moving by the third start on Qwen3.6-35B-A3B and on another mixture-of-experts model, from either engine's first load.

- The store now keeps the **largest** compute buffer of the last 8 loads for each model, context, micro-batch and KV type; one unusually large load ages out after 8 more. The plan settles after the first loads and never reserves less than the largest of that engine's last 8 loads.
- The plugin's loads and plain llama-server's are kept apart: each engine plans with the figures its own loads measured.
- **This release makes the plan the same from start to start; it does not fix the slow case where a plan keeps too few expert layers on the CPU for the card's real free memory, and the plan can still settle there** (that is the next version's work).
- The plan's `gpu_compute_mib` row (`--dry-run`) says over how many loads (up to the last 8) the figure was taken, when it was measured, and when it comes from the other engine's loads because this one has none yet.
- **The first start on a machine plans without a record, so it may differ. After the first loads the plan stays the same**; it moves only if a later load needs a larger buffer than that engine's last 8, or when an unusually large one ages out.
- Figures stored by older versions are kept and grow from there.
- `--vram` (which does not use the store), `MOE_CACHE_LOAD_RECORD=0` and `--exact` are unchanged.
- In v0.3.10.4's notes, the engine-choice line about "an unknown or older llama.cpp build, or another model" also applies once stored loads change the placement; with this release the stored loads stop changing it after the first loads.
- Dense models are not affected: their loads are not stored.
- Not measured for speed. This is one model on one PC; on other machines it is a forecast.

## Upgrade

`moe_cache.py update --apply` (or the installer as before).
