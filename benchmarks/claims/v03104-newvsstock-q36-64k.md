---
id: "v03104-newvsstock-q36-64k"
runs: ["2026-12-24_pc_915100"]
cells: [{"run": "2026-12-24_pc_915100", "arm": "stock", "metric": "decode_tps"}, {"run": "2026-12-24_pc_915100", "arm": "new", "metric": "decode_tps", "vs": "stock"}]
valid_moe_cache: ["0.3.10.4", "0.3.10.4"]
valid_llama_builds: [12969, 12969]
withdrawn: ""
---
# v0.3.10.4 engine choice on Qwen3.6-35B-A3B UD-IQ3_XXS at 64k: the plugin at plain llama.cpp's own placement (8 CPU expert layers) against plain llama-server (8): decode 81.1 -> 86.6 tok/s (+7 %), drafting off, n=2 per arm, forecast, on our test PC

Measured on our test PC (RX 9070 XT 16 GB, Windows 11, Vulkan), the plugin at the 8 CPU layers the v0.3.10.4 plan picks (the launch-plan test's dry-run at 9b5187e7 with the PC profile, build 12969, --vram 13.59: --n-cpu-moe 8; tests/engine_check_build_test.py) and plain llama-server at 8, both started directly on the v0.3.10.3 kit (llama.cpp b12969) with the launcher at 04005d94 (before the LAUNCHER-1685 fix) by the chainkit harness: not the default launch path (test environment variables MOE_CACHE_LIB, MOE_CACHE_STATS_SIGNAL=1, MOE_CACHE_NO_AUTOTUNE=1; rule 7), --vram 13.59, drafting off, A B B A, 2 runs per arm, 64k six-turn replay, programs open on the desktop. Decode only: the plugin's two prompt runs differ by 7.0 % (over the 5 % bar), so no prompt figure is claimed. One model on one PC; other machines: forecast.
