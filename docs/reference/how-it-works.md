# How moe-cache works: expert caching for MoE models bigger than RAM

Why llama.cpp slows down when a Mixture-of-Experts model does not fit in RAM, and what the plugin does about it.


In short, moe-cache manages the CPU-side experts itself:

- keeps the **hot experts in RAM** and reads the rest from your SSD with large, parallel reads (direct reads, or read-only views of the model file, the default on Windows and Linux today);
- **sizes its cache from your real memory limit** and re-checks it as other memory grows; this lowers memory pressure but does not guarantee that the whole process or the system never runs out of memory (the cap is approximate: the limit is read from the cgroup or the Windows commit budget, `--ram` sets it);
- **learns which experts you use** and warm-starts from that next time (`moe-cache-learn` builds a profile in a minute);
- produces **token-identical output** to stock llama.cpp when the settings are the same (checked on every model in [RESULTS](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md) and [RESULTS_OLD_LAPTOP](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md); the Hunyuan test was short only). The launcher's default long-prompt mode (since v0.3.8, from 32k to 128k context) is the exception: it reads prompts with `-ub 4096`, so answers are close but not byte-identical (since 2026-12-03 the KV cache is f16 unless f16 cannot fit the card; quality in this form is not measured); `--exact` turns it off. A second exception in v0.3.10.2 on NVIDIA (CUDA), also with `--exact`: when the card is nearly full and the plugin splits a long-prompt block, the first token's probabilities can differ from stock; `MOE_CACHE_GPU_SUM=0` keeps the first token's probabilities exact ([known issues](known-issues.md#found-after-or-not-fixed-in-the-v03102-release));
- works with speculative decoding (MTP; it helps when the model or most of it fits: Qwen3.6 at 12 GB is faster, but it was slower on Qwen3.8-Flash-Next with an 8 GB card), split GGUF files, MXFP4 / K-quants / IQ4_XS / Q5_0, CPU-only machines and Vulkan GPUs;
- runs long prompts on the GPU like stock llama.cpp does;
- **expert executor** (on by default): while missing experts load from the SSD it already computes the ones in RAM, and on hybrid Intel CPUs it can use the efficiency cores too. Results are bit-identical (every output was compared byte for byte with llama.cpp's own on the test models);
- **faster Q2_0 kernel**: llama.cpp has no SIMD Q2_0 dot product on x86; the plugin supplies one (bit-identical, faster), which matters for models whose down projections are Q2_0 (for example Qwen3.8-Flash-Next).

The path of one operation:

```
 llama.cpp builds the graph of the model
          |
  ggml scheduler hands each operation to a backend
          |
   +------+------------------+
   |  GPU backend            |  attention, norms, shared layers, the experts you put on the GPU
   |  CPU backend            |  everything else
   |  moe-cache backend  <-----+  the CPU-side expert matrix multiplications:
   +-------------------------+    1. look at which experts the router picked
                                  2. make sure those experts are in RAM (read the missing ones from the SSD, in the background)
                                  3. compute the experts that are ready while the others still load (several threads, optionally efficiency cores)
                                  4. give back the memory of experts nobody needs (LRU)
                                  5. use llama.cpp's own dot-product functions, so every number is identical
```

Each expert keeps its normal address inside one large reserved block of memory; moe-cache decides which experts have real memory behind them.
It plugs into **ggml**, not into llama.cpp's model code, so a model that llama.cpp runs through its expert multiplication should work; the architectures that were actually tested are listed in [platforms](platforms.md), [RESULTS](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md) and [RESULTS_OLD_LAPTOP](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md).

## The patched llama.cpp build

Alongside the plugin there is room for a small set of changes to llama.cpp itself (`patches/llama.cpp/`), applied to the exact release the Windows kit bundles. It is optional: the plugin runs on stock llama.cpp, and every change has its own switch that is off until a paired run shows it helps. At the moment (2026-11-03) the folder holds four patches (0004, 0020, 0030, 0040; see patches/llama.cpp/README.md), all off by default; the ones that lost a paired run were moved to `archive/`. One of them, 0022, won on prompts in two pairs; the same fix is merged upstream (llama.cpp #31266) and arrives with the pin b12064, so the patch (and 0027, also merged upstream) moved to `archive/`. The patched build is a manual CI job and is not what the releases ship.
