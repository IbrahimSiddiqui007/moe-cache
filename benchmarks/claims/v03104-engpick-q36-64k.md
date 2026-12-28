---
id: "v03104-engpick-q36-64k"
runs: ["2026-12-24_pc_f81181"]
cells: [{"run": "2026-12-24_pc_f81181", "arm": "stock", "metric": "prompt_tps"}, {"run": "2026-12-24_pc_f81181", "arm": "stock", "metric": "decode_tps"}, {"run": "2026-12-24_pc_f81181", "arm": "plugin", "metric": "prompt_tps", "vs": "stock"}, {"run": "2026-12-24_pc_f81181", "arm": "plugin", "metric": "decode_tps", "vs": "stock"}]
valid_moe_cache: ["0.3.10.4", "0.3.10.4"]
valid_llama_builds: [12969, 13565]
withdrawn: ""
---
# v0.3.10.4 engine pick on Qwen3.6-35B-A3B UD-IQ3_XXS at 64k: the plugin's own plan (7 CPU expert layers) against plain llama-server (4): decode 44.7 -> 98.9 tok/s, prompt 1033 -> 2146 tok/s, drafting off, n=2 per arm, on our test PC

Measured on our test PC (RX 9070 XT 16 GB, Windows 11, Vulkan) with experimental kit d51d6959 and its llama-server build 13565 (223a76a1f), drafting off, A B B A, 2 runs per arm, 64k six-turn replay. v0.3.10.4 makes the same engine choice (the plugin's own plan within 7/4 of plain llama-server's CPU expert layers) but bundles llama.cpp b12969: for b12969 these figures are a forecast until re-measured. One model on one PC; other machines: forecast.

Valid for 0.3.10.4 with llama.cpp b12969 to b13565: measured on b13565 only. Not this release's plan on that PC: with llama.cpp b12969 the v0.3.10.4 launcher plans the plugin at plain llama.cpp's own 8 CPU expert layers (LAUNCHER-1685), not 7 against 4; the release text cites claim v03104-newvsstock-q36-64k instead. Kept as the record of the 7/4 bound.
