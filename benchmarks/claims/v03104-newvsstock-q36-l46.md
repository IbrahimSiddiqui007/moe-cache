---
id: "v03104-newvsstock-q36-l46"
runs: ["2026-12-24_pc_d5bb68"]
cells: [{"run": "2026-12-24_pc_d5bb68", "arm": "stock", "metric": "decode_tps"}, {"run": "2026-12-24_pc_d5bb68", "arm": "new", "metric": "decode_tps", "vs": "stock"}]
valid_moe_cache: ["0.3.10.4", "0.3.10.4"]
valid_llama_builds: [12969, 12969]
withdrawn: ""
---
# v0.3.10.4 engine choice on Qwen3.6-35B-A3B UD-IQ3_XXS at 64k: the plugin at plain llama.cpp's own placement (8 CPU expert layers) against plain llama-server (8): decode 79.6 -> 84.6 tok/s (about 6 %), 46-turn replay, drafting off, n=2 per arm, on our test PC

Measured on our test PC (RX 9070 XT 16 GB, Windows 11, Vulkan): the plugin at the 8 CPU layers the v0.3.10.4 plan picks (the launch-plan test's dry-run at 9b5187e7 with the PC profile, build 12969, --vram 13.59: --n-cpu-moe 8; tests/engine_check_build_test.py) and plain llama-server at 8, both started directly on the v0.3.10.3 kit (llama.cpp b12969) with the launcher at 9b5187e7 by our PC test runner: not the default launch path (test environment variables MOE_CACHE_LIB, MOE_CACHE_STATS_SIGNAL=1, MOE_CACHE_NO_AUTOTUNE=1; rule 7). 13.59 GiB of GPU memory free (--vram 13.59), programs open on the desktop, drafting off, A B B A, 2 runs per arm, the 46-turn replay at 64k (it stops when the context fills: turn 32 for the plugin, 33 for plain llama-server). Decode only: the plugin's two prompt runs differ by 6.3 % (over the 5 % bar), and the arms' turn lists differ, so no prompt or whole-conversation figure is claimed. One model on one PC; other machines: forecast. Backing record: our PC run record, claim v03104-newvsstock-q36-64k (6-turn). Engine choice: this is the one measured placement where the plugin keeps plain llama.cpp's own CPU layers (8 vs 8); other equal placements are a forecast, and where the plugin would keep fewer layers v0.3.10.3's own choice stays (tests/engine_check_build_test.py; laptop sweep of --vram 11.0-16.0 at build 12969 against v0.3.10.3: engine_sweep_b12969_10.3_vs_10.4a.txt, kept outside this repository).
