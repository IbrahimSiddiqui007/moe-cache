# FAQ: running Mixture-of-Experts models bigger than your RAM with llama.cpp

Short answers to the questions people ask most. Setup is in [INSTALL](install.md), models in [MODELS](../reference/models.md), this release's results in [RESULTS_CURRENT](../results/results-current.md) (speed figures follow in a later release; older per-depth records in [results-archive](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-current-v0.3.8.md)).

### How do I run a MoE model that is bigger than my RAM?

Use moe-cache with llama.cpp: the plugin keeps the experts the model actually uses in RAM and reads the rest from your SSD, instead of leaving it to the operating system, which keeps dropping weights and reading them from the disk again. Install, then `moe-cache launch` ([README](../../README.md#quick-start)); `moe_cache.py pick` names the model that suits your RAM and graphics card.

### Why is llama.cpp slow when the model does not fit in RAM?

MoE models such as Qwen3, gpt-oss or DeepSeek only use a few "experts" per token, but stock llama.cpp keeps all expert weights in memory-mapped files.
When they do not fit in RAM, the operating system keeps dropping weights from its page cache and reading the ones the next token needs from the disk again, and speed falls off a cliff.

### When to use something else

| Your situation | Best choice |
|---|---|
| The model **fits in your RAM** | **Stock llama.cpp** is usually as good or better, and the launcher runs it for a dense model, when every expert fits on the graphics card, and since v0.3.9 when the model only nearly fits the GPU (the plugin plan would keep more than 1.29 times stock's expert layers on the CPU; `--always-plugin` keeps the plugin). A MoE model that fits in RAM but keeps some expert layers on the CPU runs through the plugin by default (since v0.3.8), also with no GPU (the planner then puts every expert layer on the CPU); `--stock` or `MOE_CACHE_STOCK_WHEN_FITS=1` runs plain llama.cpp instead. Evidence: on one laptop with an 8 GB card the plugin was not faster than stock for such a model (release code, paired 40k-token chat; an earlier gain did not reproduce); on our test PC (16 GB card), Qwen3.6-35B-A3B IQ3_XXS with 7 expert layers on the CPU and the plugin forced on was about the same as stock in a 65k conversation (dated: v0.3.8, llama.cpp b12064, two runs per arm; not measured again on this release, so no figure is quoted here); a later one-run forecast on our test PC of the plugin's own plan for that model was slower than stock, but its arms also differed in `-ub`, KV type and expert layers on the CPU, so it is not a clean comparison (no figure quoted). llama.cpp's own GPU expert cache (`--moe-cache-mib N`, not part of moe-cache) is optional: on our Windows Vulkan PC it was slower than without it (RESULTS 59), and its output can differ slightly from stock (not measured by us). |
| The model is **bigger than your RAM**, or it is **another MoE architecture**, or you want to stay on **stock llama.cpp with the same tokens** | **moe-cache**: **built for models bigger than your RAM** on Windows and on Linux (measured on Windows since 2026-10-27, RESULTS 59, and on Linux since 2026-10-15; speed numbers follow in a later release; measurements in [RESULTS](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md) and [RESULTS_OLD_LAPTOP](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md)). No gain when the model fits in RAM. |


### Do I need this if my model fits in RAM?

Usually not, and you do not have to choose: the launcher runs plain llama.cpp by itself when every expert fits the GPU, for a dense model, and when the model only nearly fits the GPU. The main case where it runs the plugin by default is a MoE model that fits in RAM but keeps some expert layers on the CPU; `--stock` runs plain llama.cpp there (stock also runs with `--cpu-only` or when no plugin build loads on this machine). The rule and the evidence: [When to use something else](#when-to-use-something-else). moe-cache's gain is when memory is short or the model is larger than your RAM.

### Do you check answer quality?

We measure it; we do not promise equal meaning on arbitrary prompts. How, in one page: [docs/reference/exactness.md](../reference/exactness.md). The plugin itself changes no number: with `--exact` (or below 32k context, or when the card has no room for the long-prompt plan) and the same layer split the tokens are identical to stock llama.cpp. In v0.3.10.2 there is one exception on NVIDIA (CUDA): when the card is nearly full and the plugin splits a long-prompt block, the first token's probabilities can differ from stock, also with `--exact`; set `MOE_CACHE_GPU_SUM=0` for exact output (see [known issues](../reference/known-issues.md#found-after-or-not-fixed-in-the-v03102-release)). The KV cache is f16 by default at every context (since 2026-12-03); the launcher picks q8_0 itself only when f16 cannot fit the GPU at all, and then answers are **not byte-identical** to stock (KL 0.014-0.015 at 4k-8k on Flash-Next IQ3_XXS, same top token 94-95 %; nothing measured at 64k or above). By default, from 32k to 128k context on a GPU with room, the long-prompt mode (not applied to a model that fits in RAM) reads prompts with `-ub 4096` and the f16 KV cache (**not measured** in this form); `--exact` keeps stock's settings (`tests/identity.sh`, CI on Linux and Windows). The approximate modes (`--fast`, `--fast=kv`, `--fast=fewer`, `--hybrid`) must pass a [quality gate](../reference/quality-gate.md) whose limits were fixed before measuring: KL divergence and same-top-token rate against stock, the 202 exact-answer tasks, and a loop count. Limits: `kv` KL at most 0.015, top-1 at least 95 %, tasks within 2 of stock; `fast` 0.040 / 90 % / 4; `fewer` 0.060 / 88 % / 5. Measured on Flash-Next Q2_0: `kv` KL 0.0079, top-1 96.7 %, 190 tasks = stock; `fewer` KL 0.034, 192 vs 190, unproven at 64k-256k. If answers look wrong or loop on your machine, see [docs/guides/troubleshooting.md](troubleshooting.md).

### What cache policy does it use?

LRU at expert granularity; the experts of the operation that is running are protected. We replayed 13,464 real decode layer-steps of gpt-oss-120b at the real cache size: LRU 84.2 % hits, 2Q 83.6 %, LFU 84.1-84.2 %, LRU with the hottest experts pinned from a profile 84.3-84.8 %, the offline optimum 92.5 %. No policy beat LRU by more than 0.6 points, so LRU stayed ("Smarter eviction").

### Is a very long prompt still slow?

Less than before, but a long prompt is still a wait. Prompt reading runs on the GPU. On our Windows PC (Flash-Next Q2_0) a 64k-token prompt was measured on v0.3.4 and v0.3.5 (agent mode, 2026-10-28) (§78). A 222k-token prompt at 256k context is a longer wait (launcher default `-ub 2048`, 2026-11-03). Speed figures follow in a later release.

### Is there a gain when my model already fits in RAM?

Because there is nothing to fix: stock llama.cpp then runs from the page cache with the same kernels. On Qwen3.6-35B at 24 GB, decode needs about 0.5 GB of expert weights per token (8 experts x 32 CPU layers x 1.9 MB), which the memory bus delivers at about 35 GB/s, close to the measured maximum of our test laptop (40 GB/s; one machine, one run, a forecast), so it is bandwidth-bound for everyone. moe-cache is aimed at memory that is short (the same model at 12 GB), models larger than RAM, and models with slow kernels (Q2_0 and the IQ types); speed numbers follow in a later release.

### Does it use my GPU?

Yes, through llama.cpp as usual. `moe-cache-server` picks how many layers' experts live on the GPU from your free VRAM (that is the plan, instead of keeping everything on the CPU). moe-cache itself manages the experts that stay on the CPU side.

### Is the output really the same as stock?

With `--exact`, yes (and below 32k context, and without a GPU plan with room); by default from 32k to 128k context the long-prompt mode (`-ub 4096`, f16 KV cache, not measured) can change the rounding of a few tokens (see [exactness](../reference/exactness.md); `--no-long-prompt` turns it off). The plugin's own check: `tests/identity.sh` compares the tokens of stock llama-server and llama-server with the plugin (temperature 0, seed 42, same command line) and every model in [RESULTS](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md) and [RESULTS_OLD_LAPTOP](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md) passed it (Hunyuan only a short test). It runs in CI on Linux and Windows. `--fast`, `--fast=kv`, `--fast=fewer`, `--fast=2` and `--hybrid` can change the output; `--fast=kv` (q8_0 KV cache) is opt-in; the launcher picks q8_0 by itself only when f16 cannot fit the GPU at all (conditions: [CONFIGURATION.md](../reference/configuration.md)), and MTP can change text too ([exactness](../reference/exactness.md)).

### Why not just let the OS page cache / mmap handle it?

That is what stock llama.cpp does, and it is the slow case in our measurements ([RESULTS](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md) and [RESULTS_OLD_LAPTOP](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md)): when the model does not fit, missing experts come in through tens of thousands of small page faults per token, and the kernel evicts pages without knowing which experts matter. moe-cache keeps whole experts resident and loads them with a few hundred large parallel reads (direct reads, or the file-view cache that is the default on Windows and Linux today; the 79,000 vs 770 figure below was measured with direct reads in October) (gpt-oss-120b: about 79,000 vs 770 reads per token for the same 325 MB, RESULTS_OLD_LAPTOP 12b). `--no-mmap` or `--mlock` need the whole model in RAM, so they do not help a model bigger than RAM.

### Does it work with llama.cpp's own offload options?

Yes: moe-cache works together with `--n-cpu-moe` / `-ot` (every comparison row in the results uses the same `--n-cpu-moe` on both sides). It is a plugin for the unmodified upstream `llama-server` and keeps its exact tokens.


### Windows: llama-server uses a lot of RAM with GPU layers, should I add `--no-mmap`, `--mlock` or `--moe-cache-mib`?

(In newer llama.cpp `--no-mmap` and `--mlock` are `--load-mode none` and `mlock`.) No. llama.cpp's Windows loader leaves the model-file pages of the GPU tensors in llama-server's working set (about as much RAM as the GPU layers; RESULTS 56 I37). It is not the GPU driver. The plugin releases those pages at the first graph (the log says "released N GiB of model-file pages from the working set"). `--moe-cache-mib` is llama.cpp's GPU cache, not this plugin's. Keep the page file system-managed: the cache costs no commit, but Vulkan's GPU memory does. Details: [platforms, Windows in detail](../reference/platforms.md#windows-in-detail), "Where the RAM goes".

### Does it run on a Mac?

No. The plugin uses Linux (and Windows) memory and direct-I/O calls, and on Apple Silicon the GPU and CPU share one memory, which changes the problem.

### Does it wear out my SSD?

It only reads the model file; reads do not wear an SSD. It writes small files: the expert profile, and in `--agent` mode the saved conversations (`--no-warm` turns that off).

### Is there a GUI?

Yes: the control page (`bin/moe-cache-server --ui`, see [docs/guides/gui.md](gui.md)), plus llama-server's own chat page (`--open`). Any OpenAI-compatible app such as [Open WebUI](https://github.com/open-webui/open-webui) can use `http://localhost:8080/v1` (we have not tested Open WebUI ourselves).

### Why not an own inference engine?

moe-cache is a small layer for the MoE models stock llama.cpp runs (tested list in platforms.md), so a new model works as soon as llama.cpp runs it.

### Who is it for, and when does the launcher run plain llama.cpp?

**Who it is for:** you have a PC with 32 GB RAM (16 GB for smaller models), perhaps a 16 GB graphics card (AMD, NVIDIA or Intel, Windows 11 or Linux), a fast SSD, and you want to run a large local Mixture-of-Experts model (60-120 GB file) for chat, long documents or a coding agent, and plain llama.cpp is too slow because the model does not fit in RAM. **Who it is not for:** if the whole model fits in RAM, or in your graphics card, plain llama.cpp is fine — stock is as good or better there, and for those the launcher runs stock when the model is dense, when all experts fit on the card and when it only nearly fits the GPU, and the plugin when part of the experts stay on the CPU (`--stock` opts out; see Known issues; [when to use something else](../guides/faq.md#when-to-use-something-else)). **Dense models:** any GGUF starts with `moe-cache-server MODEL.gguf`, a dense (non-MoE) one too, but moe-cache adds nothing to it: there are no experts to cache, so the launcher runs plain llama-server and llama.cpp's `--fit` (or the FFN-in-RAM rule below) places the layers. Our catalogue and the model picker name only MoE models (no measured plan for a dense one); `moe_cache.py pick` also lists the other `.gguf` files it finds in your model folders, with their type, size and whether they fit.

MoE models (Qwen3, GLM, gpt-oss, DeepSeek) use only a few "experts" per token. When the file is bigger than your RAM, plain llama.cpp leaves it to the operating system, which keeps dropping weights and reading them from the disk again; moe-cache keeps the experts the model actually uses in RAM and reads only the rest. If your model already fits in RAM and all its experts fit on the graphics card, the launcher runs stock llama.cpp — stock is as good or better there. If it fits in RAM but some layers keep their experts on the CPU, it runs through the plugin by default (stock is usually the better choice there; `--stock` turns the plugin off); on the 8 GB laptop it was not faster than stock for models that fit in RAM (measured on the release code; the result is labelled laptop, and this text quotes no figures for it; an earlier claim that it was faster was retracted when it did not reproduce); since v0.3.9 a MoE model that only nearly fits the graphics card also runs stock ([when to use something else](../guides/faq.md#when-to-use-something-else)).

### What happens on the first start, and can I use the PC while the model runs?

If something is off, `python bin\moe_cache.py check D:\models\model.gguf` says what to fix. The first start of a model may spend up to 180 s auto-tuning (auto-tune now covers models that fit the memory the server may use, not only small ones; `--retune` measures again, `--exact` or your own flags skip it); on Windows the launcher may refuse to start when free memory commit is too low: close big programs or raise the page file as it says ([TROUBLESHOOTING](../guides/troubleshooting.md), `--no-commit-check` skips the check). Every install option: [docs/guides/install.md](../guides/install.md#windows-step-by-step); Windows details: [platforms, Windows in detail](../reference/platforms.md#windows-in-detail).

**Using the PC while the model runs?** Tick **Leave room for me** on the control page (or `--leave-room`): the model leaves more RAM, GPU memory and CPU to your own programs and gets a little slower. A CPU with its own graphics: plug the monitor into the motherboard. The GPU also draws your desktop, and the screen flickers or the browser stutters while a long prompt runs? Reserve GPU memory for it with `--gpu-margin GiB` (for example `--gpu-margin 3`): the launcher plans fewer expert layers on the GPU and leaves that much free. Without the option it already keeps more free when other programs hold GPU memory at start.

"RESULTS n" on this page is section n of an old results diary, no longer in the tree: [which diary holds which section](../reference/benchmark-template.md#old-resultsmd-sections-up-to-79).
