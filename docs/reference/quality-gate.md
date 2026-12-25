# Quality gate for the approximate mode

Written 2026-10-29 **before any approximate item was measured**. The thresholds below are fixed; an item that misses one is not kept, and a threshold is changed
only with a written reason and the maintainer's say-so (the table is the contract, not the measurement).

Exact mode (no `--fast`) keeps the token-identity tests (`tests/identity.sh`, `tests/kl_batch.sh`, CI job `identity`). The approximate items cannot be token-identical,
so they pass this gate instead: *the meaning has to match* (rule of 2026-10-29).

## What is measured (`tools/quality_gate.py`)

| Part | How | Against |
|---|---|---|
| KL divergence and top-1 agreement | `llama-perplexity`, 3 chunks x 512 tokens, `-b 8 -ub 8` (every step goes through the executor's small-batch path), `--kl-divergence`; the method of [result 25.3](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md#result-25-quality-evidence-quantisations-thinking-approximate-routing-code-generation) / [result 61, run R11](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md#result-61-windows-desktop-list-a) | stock llama.cpp, f16 KV, same model, same offload |
| Floor arm | every KL run also runs the base arm again (stock with a clean environment; the plugin base under `--base-lib`) with f16 KV and only `-ub` halved (same base logits, same `-b`), so the floor is how far the reference itself moves when nothing but the micro-batch changes (since 2026-12-25; before, the floor ran the candidate's plugin environment, so a plugin error present at both micro-batches was in the floor too and cancelled out; `gate.json` now records `floor_arm`, and a record without it had that older floor); the report shows KL(mode), KL(floor), their difference and the PPL ratio, and the verdict judges the difference (KL over the floor <= the level's limit; same top token at most 100 minus its minimum points under the floor); the old absolute line is still printed. The top-1 limit "100 minus the minimum points under the floor" (5 for `kv`) is provisional: it was not derived from a measurement, and the KL difference is the binding rule so far. A 32k window with `--chunks 1` is a single window. Records now name the maximum KLD `max_kld` (it was `kld_max`, which read like the limit); older gate.json files keep the old key. `--no-floor` skips it, `--batch N` gives every window the same `-b` (default: 8 at the 512 window, 512 above it) | the KL that a change which loses no precision reaches on this model and text: a mixed-quant hybrid file on repetitive text reached KL 0.43 that way, as much as q8_0 KV |
| Task score | the 202 exact-answer tasks of `tools/quality_tasks.json`, greedy, through `llama-server` (`tools/quality_yardstick.py run --tasks-only`) | the same tasks on the stock server |
| Loops (IQ2 failure mode) | the yardstick's repeat detector on the task answers | stock |

`--base-lib`: the base (KL logits and task answers) runs the same plugin with the same memory settings, without the level, `--env` and `--args`. It judges one setting on the plugin path alone (for example `--env GGML_SCHED_HANDOVER=1`), and it fits a model bigger than RAM, where a stock base would page the whole file. Its cache files are `base_plugin.kld` and `tasks_plugin_base.json`; `gate.json` records `"base": "plugin"`.

`--passthrough`: every plugin run (the candidate; with `--base-lib` also the base and the floor) runs in pass-through mode: `MOE_CACHE_SIZE_GIB` is left unset, also when the shell exported it (printed as removed), so the plugin loads and claims its ops but keeps no expert cache. `MOE_CACHE_SIZE_GIB` in `--env` or `--ram-env`, or `--no-plugin`, is refused with it; `gate.json` records `"passthrough": true`. Every plugin arm must print the mode asked for: `moe-cache: pass-through mode` under `--passthrough`, `moe-cache: cache mode` without it; a run in the other mode fails the gate (a size the plugin refused or ignored never passes as the other mode).

Cached bases (`--cache-dir`): a base's logits (`base.kld` / `base_plugin.kld`) and task answers are reused only when the file is not empty, its `.fp.json` manifest's fingerprint matches this run and the file's sha256 is the one the manifest names. The fingerprint holds the perplexity or server command without the output path, the child's final environment (every `GGML_*`, `LLAMA_*`, `MOE_CACHE_*`, `LD_*`, GPU-driver and thread-library key, inherited ones included), and the content of every model shard, the text, task list, binaries and plugin library, keyed by full path (files over 2 GiB: size, mtime, inode and 64 sampled 1 MiB blocks). A base is written to a temp file of its own, checked (with `--base-lib`: the plugin was seen active; a stock base: the plugin was NOT seen) and only then published with its manifest; a failed check moves it to `.VOID`. A stock arm (the stock base, `--no-plugin`) never inherits `GGML_BACKEND_PATH`, a `MOE_CACHE_*` key or the plugin's `LD_PRELOAD` entry (printed as removed). Settings for both arms go in `--ram-env`; the same key in `--env` with another value is refused, and a compute switch (`GGML_SCHED_HANDOVER*`) in `--ram-env` is refused. The base and floor arms never get the candidate's own `--env` keys or any `GGML_SCHED_HANDOVER*` key, also when the shell exported them (printed as removed); this is checked on the final environment.

## Levels and thresholds

A level = the settings of one approximate package. A run passes when **all three** limits hold.

| Level | Settings on top of exact | Mean KLD at most | Same top token at least | Tasks right, at least stock minus | Based on (measured earlier) |
|---|---|---|---|---|---|
| `exact` | none (plugin only) | 0.00001 | 100 % | 0 (identical) | RESULTS 25.3, CI identity |
| `kv` | q8_0 KV cache (`-ctk q8_0 -ctv q8_0`) | 0.015 | 95 % | 2 | KL 0.0045 on its own, 0.012 on Vulkan ([result 53](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-old-laptop.md#result-53-laptop-ideas-under-a-day-i15-at-12-gb-i18-starter-profiles-i11-split-i35-by-calculation), [result 61, run R11](https://github.com/IbrahimSiddiqui007/moe-cache/blob/2ebe88b56f8041e6273db424ded95fb1427da1cf/docs/results/archive/results-windows-desktop.md#result-61-windows-desktop-list-a)); Flash-Next Q2_0 4k: KL 0.0079, top-1 96.7 % (pass); Flash-Next IQ3_XXS 4k-8k: KL 0.014-0.015, top-1 94.1-94.8 % (**fails** the top-1 limit), a later 8k run (b12651, machine not recorded) KL 0.0108, top-1 95.5 % (passes, thin; one run); Flash-Next 32k / 60k probe (machine and quant not recorded): KL 0.009 / 0.011; Qwen3-30B-A3B Q4_K_M (laptop) at 8k and 32k: about the same as the KL from halving -ub with f16 KV (chat at or below it, documents up to 0.0006 above; one run each, a forecast); nothing at 64k+ |
| `fast` | route skip + q8_0 KV (today's `--fast`) | 0.040 | 90 % | 4 | KL 0.025, top-1 93.6 % (25.3) |
| `fewer` | `fast` + the lowest-ranked 2 experts dropped on CPU-held layers (B3) | 0.060 | 88 % | 5 | none: new; Q2_0 is already 80.6 % top-1 vs Q8_0 (a third-party figure, not re-measured by us), errors stack |

Rules that apply to every level:

- No level may raise the number of looping task answers by more than 2.
- Thresholds are for the **target model** (Flash-Next Q2_0, PC queue). KL depends on the model and on the text, so the numbers on another model are not comparable.
- CI uses Granite 1B-A400M, which is far more sensitive than a 100 B model (few experts, 4 bits, tiny). There the gate is a **smoke guard only** (`--smoke`):
  mean KLD at most 0.25, same top token at least 70 %, tasks within 10, and `exact` must stay at KLD 0. It proves that every level runs, that
  the plugin really was active and that nothing went wrong by an order of magnitude; it does not prove quality.
- A speed gain only counts if the level passes. A level that is faster in every ABBA pair at 4k, 64k and 128k **and** passes is kept.
- The default stays exact until the maintainer decides with these numbers.
- The q8_0 KV cache (`kv`) is no longer a default (decided 2026-12-03: the KV cache is f16 at every context). It is taken only on your `--fast=kv` / `--approx safe`, or by the launcher when f16 cannot fit the GPU at all (row `kv-fit`). The gate was measured at 4k-8k; nothing at 64k or above, which is why a 64k+ check (needle retrieval, long-document questions, KL through the server) is queued.
- The opt-in `--approx safe|careful|aggressive` tiers ([CONFIGURATION](configuration.md)) use these levels as their gates: safe = `kv`, careful = `fast`, aggressive = `fewer`. `tests/approx_test.py` fails if the numbers in `bin/moe_cache_approx.py` and this table drift apart. The startup canary (about 256 tokens) is a guard only; it never replaces a gate run.

"RESULTS n" on this page is section n of an old results diary, no longer in the tree: [which diary holds which section](benchmark-template.md#old-resultsmd-sections-up-to-79).
