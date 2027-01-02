# Archive index: built, tested, did not win

Code that lost or gained nothing in a paired run leaves the program and is recorded here, so it can come back if the situation changes. Until commit 71b6f292 each item was a patch file under `archive/` at the top of the repo; the files left the working tree after that commit and stay in git history. Every `archive/...` path below means that file at commit 71b6f292: `git show 71b6f292:archive/plugin/NAME.patch`. A new loser is a row here plus the commit id that still holds its code.

The figures in the rows below are historical records, not current claims: each was measured on our test PC (or the machine named in the row) at the date shown, with drafting as recorded at the time, and none is a published speed number.

## Restore
Plugin: `git show 71b6f292:archive/plugin/NAME.patch | git apply` from the top of the repo. llama.cpp: `git show 71b6f292:archive/llama.cpp/FILE > patches/llama.cpp/FILE`. Later changes to the same lines may need a small manual fix.

## Branches kept as git tags

Branches that lost or were only for a test are kept as tags so the commits stay reachable after the branch is deleted. Restore one with `git checkout -b NAME TAG`.

| Tag | Was the branch | What it holds | Why it was not merged |
|---|---|---|---|
| `archive/block-prefetch` | `claude/block-prefetch-52b3eb` | next-block weight prefetch into a second GPU buffer by a helper thread, with the design note and laptop results | identity held, speed was not readable on the laptop; the helper-thread idea was dropped |
| `archive/r02-prefetch` | `claude/exec-prefetch-r02` | software prefetch in the CPU executor (`MOE_CACHE_EXEC_PREFETCH`, off by default) | lost on the laptop |
| `archive/cache623-without-1541b0e` | `ci/cache623-without-1541b0e` | a CI test branch: the same code with only one hunk of an older commit reverted, to A/B a cache-eviction change | test only, never for merging |
| `archive/workflows/patch067_shader.yml` | (a workflow file, not a branch) | one-off CI for branch `claude/patch067-b12207` on the old b12207 pin; the branch is gone from the remote | one-off finished; kept out of `.github/workflows/` so it no longer counts as a workflow. Restore: `git mv` it back |
| `archive/n23-pipe` | `claude/n23-pipe` (10-29) | N23 long-prompt block in parts, and N23-F3: the cache fill overlapped with the upload | the in-parts block landed through later commits (85 % of its lines are in experimental); the F3 overlap commit was never merged as such (68 % of its lines reached experimental by other commits) and no speed result was recorded for it. A related upload-overlap idea is now an open idea (12-25); this branch is kept for reference |
| `archive/wt-agent-ab1eab` | an agent worktree branch (11-03) | the AUD CI batch (quick on PRs, the experimental nightly, one test list, kernel checks per pin, set_version after a release) | 6 of its 9 commits are in experimental by patch-id; the other 3 reached it in part through later AUD commits (79 %, 95 % and 98 % of their lines). The rest was not reviewed or merged and is kept here for reference, not planned |
| `archive/next-v0.3.7` | `next/v0.3.7` (11-06) | the two-models-at-once page prototype (MULTIMODEL-010): a design table, a split plan, a group start, and rules for the same model twice, memory next to running servers, stop/restart of one, a half-started group and connecting to a port, with tests (commits af0ec4087, 99ae3aecc, plus the desktop commits d8528dd58, a3210d949, 0506add43; 6935957 is in the base) | the desktop app it lived in was dropped by the owner on 2026-11-14 (folder removed before v0.3.8); about half of its lines reached experimental in later work. Kept for reference, not planned |
| `archive/wt-planner-smi-test` | an agent worktree branch (11-04) | one test, tests/planner_smi_test.py: a hanging nvidia-smi does not hang planner/plan.py (5 s timeout) (commit 62457b137) | in experimental: cherry-picked as 5b4c60ce, later folded into tests/plan_inputs_test.py by 71d56a57. The tag is kept only as the original branch |
| `archive/multimodel-010` | the multimodel-010 branch (11-04) | two-models page work of the desktop app (commits 8de202234, d8528dd58, a3210d949, 0506add43; 6935957, the lan_test list line, is in the base; 862457a, launch-plan golden lines, was accepted as in the base by the 2026-11-09 audit, but the golden file has been regenerated since and only 4 of its 16 lines remain, the rest superseded by later goldens) | the desktop app was dropped by the owner on 2026-11-14 (folder removed before v0.3.8). Kept for reference, not planned |

## What is here
`llama.cpp/patch067/` (0101-0104): Vulkan shader patches for the old pin b12207, a re-check kit used only by `workflows/patch067_shader.yml`. They do not apply to the current pin: do not copy them into `patches/llama.cpp/`.

Results: Flash-Next Q2_0, 34k prompt, -ub 1024, RX 9070 XT + 7950X, Windows, 2026-11-01, one baseline against each arm in mirrored order. Baseline 252.1 / 251.9 tok/s prompt, decode about 27.7. Keep-or-drop runs, not chart numbers.

| File | Switch | What it did | Prompt tok/s | Decode | Why archived | Retest if |
|---|---|---|---|---|---|---|
| plugin/gpu_keep_pin.patch | `MOE_CACHE_GPU_KEEP_PIN=1` with `MOE_CACHE_GPU_KEEP_MIB=N` (in `src/mc_backend.inl`) | keeps the first expert tensors on the GPU between blocks, so they are not uploaded again | 251.3 / 251.5 | 27.6 | no gain | much more free VRAM, or uploads become the largest cost |
| plugin/gpu_whole_runs.patch | `MOE_CACHE_GPU_WHOLE_RUNS=N` (`src/mc_backend.inl`) | uploads a whole expert tensor in runs, each after its own wait | 247.4 / 249.9 | 27.7 | no gain | cold-disk waits inside uploads become large |
| plugin/gpu_rb_pipe.patch | `MOE_CACHE_GPU_RB_PIPE=N` (`src/mc_backend.inl`) | reads a block's result back in slices, overlapping host copy and transfer | 247.5 / 250.8 | 27.4 / 26.9 | no gain, decode lower | read-back becomes the largest cost |
| plugin/timer_1ms.patch | `MOE_CACHE_TIMER_1MS=1` (`src/platform.h`, `src/mc_state.inl`) | asks Windows for a 1 ms timer tick | 249.4 / 250.2 vs 248.7 / 250.7 | 27.4 vs 27.3 | no gain | a wait is shown to depend on the tick |
| llama.cpp/0001-vulkan-fence-spin-iters.patch | `GGML_VK_FENCE_SPIN_ITERS=N` (`ggml-vulkan.cpp`) | polls the GPU fence more often in the last 20 % of a graph | 247.4 / 247.2 | 27.8 / 28.0 | prompts about 2 % slower | never expected to gain much; another GPU or driver |

### Night run 2026-11-02 (quiet PC, Flash-Next Q2_0 34k, -ub 2048, GPU_SUM, 41 CPU layers; baseline prompt 501-539, decode 26.3-26.8)

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| llama.cpp/0021-qwen4exp-no-cont.patch | `LLAMA_QWEN4EXP_NO_CONT` | 511, decode 26.4 | no gain seen | upstream adopts it |
| llama.cpp/0023-vulkan-matmul-tile-switch.patch | `GGML_VK_AMD_LARGE_TILE`, `GGML_VK_MMID_SMALL_TILE` | 505, 519; large tile changes text | no gain | another GPU |
| llama.cpp/0024-vulkan-submit-flops-div.patch | `GGML_VK_SUBMIT_FLOPS_DIV` | 508 / 551 | inside noise | - |
| llama.cpp/0025-vulkan-gdn-pipeline.patch | `GGML_VK_GDN_PIPELINE` | 528 / 512 | inside noise | - |
| llama.cpp/0041-vulkan-prealloc-alias.patch | `GGML_VK_PREALLOC_ALIAS` | 524 | inside noise | 128k+ with a large scratch |
| llama.cpp/0060-vulkan-q2_0-int8-coopmat.patch | `GGML_VK_Q2_0_INT8` | 531, base 526-540 | no gain, approximate | - |
| llama.cpp/0061-vulkan-gdn-subgroup-size.patch | `GGML_VK_GDN_SUBGROUP` | 540 | no gain, not bit-identical | - |
| llama.cpp/0062-vulkan-rdna-split-k-large.patch | `GGML_VK_RDNA_SPLIT_K_LARGE` | 539 | no gain | - |
| llama.cpp/0063-vulkan-rdna-split-k-small-n.patch | `GGML_VK_RDNA_SPLIT_K_SMALL_N` | 516 | no gain | MTP verify batches |
| plugin/gpu_compute_async.patch | `MOE_CACHE_GPU_COMPUTE_ASYNC` | 503, decode 26.5 | no gain | - |
| plugin/pool_where_lite.patch | `MOE_CACHE_POOL_WHERE_LITE` | 514 / 541 | inside noise | - |
| plugin/pred_fast.patch, stats_lite.patch, pool_chunk_adapt.patch, sibling_order.patch | `MOE_CACHE_PRED_FAST`, `STATS_LITE`, `POOL_CHUNK_ADAPT`, `SIBLING_ORDER` | together with two others: 560 / 579 vs 557 / 575 | group gained nothing | - |

### PC 2026-11-02 late morning (owner's update running; pairs compared inside each pair)

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| llama.cpp/0026-vulkan-top-k-mask.patch | `GGML_VK_TOP_K_MASK` | 560 / 569 off, 565 / 571 on; decode same | no gain at 34k; it saves VRAM, which may matter at 256k | VRAM is short at 256k |
| llama.cpp/0050-layerwise-prefill.patch (design note: in git history at 2ebe88b5) | `LLAMA_LAYERWISE_PREFILL=N` | 2026-11-02: 344 / 347 vs 395 / 366 and 402 / 407 vs 448 / 448; upload stayed 652 GB with KEEP_MIB 1200, 2400, 4000 | 10 % slower and saved no upload: the plugin's held tensors never cut uploads in layer order | the plugin gets a keeper built for layer order (a day or two of work) |

Layer-wise prefill, port to b12064 (2026-11-06): `llama.cpp/0050-layerwise-prefill-b12064.patch` is the patch moved to the pin b12064 (four small context fixes, the `decode` loop wrapped as before, `self_k_rot` / `self_v_rot` are now lists). It applies after 0004, 0020, 0030, 0040 and 0042 in name order, `libllama` builds on the laptop (CPU), and on the tiny random qwen4exp model (8 layers, 600 tokens, `-ub 128`, greedy) the logits of the last token and the next 8 steps equal the stock run exactly (max |diff| 0) for `LLAMA_LAYERWISE_PREFILL` = 2, 3 and 4; 1 is refused with one line. Checker: `llama.cpp/0050-tests/layerwise_check.cpp` and `layerwise_compare.py`. It is archived, not shipped: the PC re-test (A / B2 / B3 / B2 / A, `MOE_CACHE_GPU_KEEP_MIB` on, packing now off by itself) decides whether it comes back. To use it, copy the patch into `patches/llama.cpp/` on the `ci/llama-patched` branch and push (the workflow builds the Windows server).
| plugin/gpu_prefetch.patch (branch claude/block-prefetch-52b3eb, never merged) | `MOE_CACHE_GPU_PREFETCH=1` | 34k 598 / 593 off, 598 / 597 on; 128k 414 vs 418 | no gain: the gaps did not hide the upload | uploads become slower than compute |
| plugin/pin_compute.patch | `MOE_CACHE_PIN_COMPUTE=1` | two pairs, both drifted (381 -> 548, 511 -> 638 within the pair) | nothing provable in four tries | a steady PC |
| llama.cpp/0042-n-outputs-max.patch | `LLAMA_N_OUTPUTS_MAX=8` | at 39 CPU layers 585 / 598 off, 606 / 590 on | inside noise | VRAM is short at 128k+ |
| llama.cpp/0002-server-adaptive-draft-length.patch | `LLAMA_SPEC_ADAPT` | MTP decode 16.35 both | no gain | another draft model |
| llama.cpp/0003-vulkan-mmid-vec-max-tokens.patch | `GGML_VK_MMID_VEC_MAX_TOKENS` | 16.45 vs 16.2-16.35 | no gain | - |
| plugin/decode_tier.patch (design: the maintainers' private note DECODE_TIER_DESIGN; also deletes `src/mc_tier.h`, `tests/tier_test.cpp`) | `MOE_CACHE_DECODE_TIER=38,39` (+ `_CHECK`, `_KEEP_MIB`) | 2026-11-03, 64k ctx, 34k prompt, restarted PC: check mode exact (0 groups above 0.05); decode 26.71 / 26.22 vs 26.72 / 26.65, prompt 311 / 313 vs 488 / 585 | kill check: no decode gain, prompt -41 % (letting llama.cpp place 2 more layers gives +15 %: the gain needs the loader, see the engine re-check) | a llama.cpp patch keeps a decode-only GPU copy of layers |

### PC 2026-11-05 (IQ3_XXS, 64k prompt, timers off, A B B A + C + R)

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| llama.cpp/0070-decode-reloc.patch (design note: in git history at 2ebe88b5) + plugin/decode_reloc_launcher.patch (launcher hook `planner/decode_reloc.py`, the stage in `bin/moe_cache.py`, `tests/decode_reloc_test.py`, `tests/decode_reloc_live.*`, the CI steps, the `MOE_CACHE_DECODE_RELOC` row) | `LLAMA_DECODE_RELOC=1` (launcher: `MOE_CACHE_DECODE_RELOC=1`) | moving 2 layers back to the GPU after the prompt: decode 11.41 vs 12.07 tok/s (-5.5 %), prompt 171.6 vs 184.0 (-6.8 %); shrink-only mode -21 %. The gain came from the smaller `-ub`, not from the layers (C and R +39.7 % / +48.6 % decode, prompts -16 / -21 %) | all three forms lost; the 64k decode loss is GPU memory spilling into system RAM at `-ub 2048` | a GPU with much more free VRAM after the prompt |

Restore: copy `llama.cpp/0070-decode-reloc.patch` back to `patches/llama.cpp/` and the design note (`archive/llama.cpp/0070-DECODE_RELOC_DESIGN.md` at commit 2ebe88b5) to `docs/DECODE_RELOC_DESIGN.md`, then `git apply --exclude=README.md archive/plugin/decode_reloc_launcher.patch` from the top of the repo (the README hunk no longer applies since the docs restructure of 2026-11-06: leave it out; docs/CONFIGURATION.md rows and `docs/DECODE_RELOC_DESIGN.md` paths are the old ones, `docs/internal/` and `docs/results-archive/` hold the moved files) (it restores the launcher hook, tests, CI steps and the doc rows; later changes to `.github/workflows/llama_patched.yml`, `bin/moe_cache.py` or the README may need a small manual fix). The patch was checked with `git apply --check` on the tree it was removed from.

### Switches that stayed off, removed on 2026-11-06 (v0.3.8 cleanup; a review marked each safe on 2026-11-05)

Each patch is the removal read backwards: `git apply archive/plugin/NAME.patch` from the top of the repo puts the switch, its code and its `docs/CONFIGURATION.md` row back (checked with `git apply --check` on the tree each one was removed from; later edits of the same lines may need a small manual fix).

| File | Switch | Why archived | Retest if |
|---|---|---|---|
| plugin/reader_affinity.patch | `MOE_CACHE_READER_AFFINITY` | off, no gain seen; ideas triage 2026-11-05 | reads queue behind compute threads on a many-core CPU |
| plugin/warm_sort.patch | `MOE_CACHE_WARM_SORT` | PC test 2026-11-05 (cache switch bundle): no gain, prompt -3.4 % | a disk that reads in file order much faster than at random |
| plugin/async_coalesce.patch | `MOE_CACHE_ASYNC_COALESCE` | same bundle, no gain. The merged-read code (`io_job_t::more`, `coalesced`) is shared with the synchronous path and stays | - |
| plugin/demand_first.patch | `MOE_CACHE_DEMAND_FIRST` and the `demand_pending` counter | same bundle, no gain | guessed reads are shown to delay needed ones |
| plugin/layer_share.patch | `MOE_CACHE_LAYER_SHARE` | built, never measured, off | one layer is shown to hold most of the cache |
| plugin/evict_siblings.patch | `MOE_CACHE_EVICT_SIBLINGS` | same | - |
| plugin/residency_check.patch | `MOE_CACHE_RESIDENCY_CHECK` | a diagnostic only (mincore sample at exit), off | the OS is suspected of reclaiming cached experts |
| plugin/refill_after_prompt.patch | `MOE_CACHE_REFILL_AFTER_PROMPT` | built, never measured, off | - |
| plugin/preload_skip_tokens.patch | `MOE_CACHE_PRELOAD_SKIP_TOKENS` | built, never measured, off | - |
| plugin/gpu_upload_threads.patch | `MOE_CACHE_GPU_UPLOAD_THREADS` | PC test 2026-11-05: no gain; unsafe without resizable BAR | uploads are shown to be limited by one thread |
| plugin/gpu_stage_threads.patch | `MOE_CACHE_GPU_STAGE_THREADS` | PC test 2026-11-05: its parent `GPU_STAGE` lost; this only worked with it. `GPU_STAGE` itself is still in the tree (is only partly archived) | - |
| plugin/plan_cost.patch | `MOE_CACHE_PLAN_COST` | off; ideas triage | the planner must pick `-ub 2048` at 64k+ with no table row |
| plugin/compute_db.patch | `MOE_CACHE_COMPUTE_DB`, `gguf_plan.py --record-buffer` | off, never used | per-model compute buffers must be recorded |
| plugin/idle_adapt.patch | `MOE_CACHE_IDLE_ADAPT` | off; its own estimate is under 1 % | tool pauses are long and varied |
| plugin/proxy_keepalive.patch | `MOE_CACHE_PROXY_KEEPALIVE` | off, setup cost per request is small against a model reply | many very short agent calls |
| llama.cpp/0005-tokenize-cache.patch (notes: in git history at 2ebe88b5) | `LLAMA_TOKENIZE_CACHE` | exact match only; an agent loop changes the text every request | the same long prompt arrives again and again |

Not touched on purpose: `MOE_CACHE_WIN_OPEN_HINT` stays until the 30-minute Windows read-path gate has run, and every feature a review marked as shipped or only partly archived. Four other items had no code left to move.

### Night run 2026-11-07 (PC, kit k39c8e0b / v037rc, timers off; the run's own keep/kill rules)

Removed on 2026-11-07; each patch is the removal read backwards (`git apply archive/plugin/NAME.patch` from the top of the repo; checked with `git apply --check` on the tree it was removed from).

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| plugin/gpu_extra_ops.patch | `MOE_CACHE_GPU_EXTRA_OPS` | prompt -0.3 %, decode +0.4 %, text identical | no gain | a model with clamp/scale between the expert matrices on the GPU path |
| plugin/pool_spin_us.patch | `MOE_CACHE_POOL_SPIN_US` | 300 us: prompt +6.2 % (pairs +18.4 / -3.8), decode -0.1 %; 1000 us: +0.9 % / +0.1 % | inside the pair spread, decode flat | workers are shown to sleep between layers (`pool_parks` high) |
| plugin/prefill_lend_mib.patch (also removes `src/mc_lend.h`, `tests/lend_test.cpp`) | `MOE_CACHE_PREFILL_LEND_MIB` | LEND_MIB=2048: prompt -2.6 % (pairs -1.2 / -4.0), decode +1.3 %, text identical | prompt lost | RAM pressure during prompts on a smaller machine |
| plugin/exec_pool_decode.patch (also removes `src/mc_poolsize.h`, `tests/poolsize_test.cpp`) | `MOE_CACHE_EXEC_POOL_DECODE` | `-t 16 -tb 32`: decode +0.6 % (pairs +0.3 / +0.8) | no gain | a CPU where `-tb` and `-t` differ much |
| plugin/probe_cache.patch | `MOE_CACHE_PROBE_CACHE` | start-up saves 367 ms (off 372 ms, on 4.6 ms) | the rule needed 1000 ms | the probe becomes slow on some driver |
| llama.cpp/0050-layerwise-prefill-b12064.patch (second attempt, keeper fix) | `LLAMA_LAYERWISE_PREFILL=N` + `MOE_CACHE_GPU_KEEP_MIB` | IQ3_XXS 34k prompt: N=8 prompt -51.9 % (241 vs 501), uploads 684 vs 652 GB (did not fall); N=34 uploads 0 GB but prompt -77.9 %, decode -10.4 % | the 8-layer mode does not cut uploads, the 34-layer mode costs far more in graph machinery than it saves | the machinery (one graph per layer and chunk, hidden state through host memory) becomes much cheaper |
| llama.cpp/0042-n-outputs-max.patch | `LLAMA_N_OUTPUTS_MAX` | compute buffers identical with and without it: 2,021 MiB at `-ub 2048`, 4,660 MiB at `-ub 4096` | inert by design at b12064: llama-server sets `n_outputs_max` = 4 itself (n_parallel auto 4) and 0042 acts only when it is 0. The real top tensor is the lightning-indexer score tensor (512 MiB at `-ub 2048`), which 0042 does not touch | the indexer score tensor is chunked and the logits reserve grows again |

### Removed 2026-11-08 (Windows scheduling tuning)

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| plugin/sched_tuning.patch (also removes `src/mc_sched_rule.h`, `tests/sched_rule_test.cpp`, the `sched_rule` entry in `tools/run_quick_tests.sh` and the launcher's `MOE_CACHE_SCHED_TUNING=0` line) | `MOE_CACHE_SCHED_TUNING` (default on since 50022b4), `MOE_CACHE_ECOQOS_OFF`, `MOE_CACHE_PROC_PRIO`, `MOE_CACHE_GPU_PRIO`, launcher `--no-sched-tuning` | Windows, Flash-Next IQ3_XXS, 64k prompt, kit ksched (59a4112), default scheduling (A) against `--no-sched-tuning` (B), two pairs each night: 2026-11-07 prompt 282.4 vs 284.5 tok/s (-0.7 %), decode 15.46 vs 16.59 (-6.8 %); 2026-11-08 prompt 206.3 vs 205.4 (+0.4 %), decode 13.19 vs 14.21 (-7.1 %). An earlier test had shown +2.0 % prompt with decode unchanged and was the reason for the default | decode lost 7 % in both repeats with no prompt gain; the owner removed the whole bundle on 2026-11-08 (not opt-in). Source: the PC logs `cn_sched.log` and `cn_sched2.log` in `C:\dl\abba`; no bench record was ingested for them | another CPU, another Windows build, or a paired run that shows decode no worse and prompt +2 % or more |

Restore: `git apply archive/plugin/sched_tuning.patch`. The launcher still accepts `--no-sched-tuning` (it does nothing) so old commands keep working; that flag is removed one release after v0.3.8.

### Archived 2026-12-21 (owner decision, with the pin move to b13565)
| Patch | Switch | Why archived | Restore |
|---|---|---|---|
| llama.cpp/0090-vulkan-iq3xxs-mmv.patch (upstream PR #30904, closed unmerged) | `GGML_VK_IQ3XXS_MMV=1` | never won: slower on the laptop RTX 4060 (about +9 % kernel time); the PC A B B A never ran. On b13565 the IQ3_XXS expert mat-vecs go through upstream's fused MoE shader (#33745), so the patch no longer reaches MoE decode, and it would need a port (3 of 6 hunks rejected on b13565) | copy it back to `patches/llama.cpp/`, then restore the README section below and the llama_patched.yml step "IQ3_XXS mat-vec kernel (patch 0090)" from the git history (the parent of the archive change). It applies to b12969 (`git apply --check`), not to b13565 without a port |

The README section as it was:

> ## 0090-vulkan-iq3xxs-mmv
>
> **What:** upstream pull request ggml-org/llama.cpp#30904 ("vulkan: optimize mul_mat_vec kernel for iq3_xxs", still open when taken, 2026-11-08; MIT, author WakeUpMorty, who says an AI assistant helped write it) applied to b12064 behind a switch. It restructures the IQ3_XXS mat-vec shader: 8 or 16 invocations per block, the sign selects hoisted, one accumulator per invocation. `GGML_VK_IQ3XXS_MMV=1` builds the IQ3_XXS mat-vec pipelines (f32, f16 and the expert `_id` one) with the new kernel through a new specialization constant (`MC_IQ3_NEW`, constant id 3); unset or 0 = the original kernel, unchanged (constant-folded away at pipeline creation). The shader file `mul_mat_vec_iq3_xxs.comp` holds both versions; the PR's diff alone applies cleanly to b12064 (`git apply --check`), no other upstream change is needed.
>
> **Soundness:** same maths, different summation order, so results are not bit-identical to the original kernel; they match the CPU result within the tolerance of llama.cpp's own `test-backend-ops` (53 of 53 `MUL_MAT` / `MUL_MAT_ID` iq3_xxs cases pass with the switch off and on, run on the RTX 4060 laptop GPU 2026-11-08, and in CI on mesa lavapipe in `llama_patched.yml`). The "same meaning" rule applies: an A B B A run checks the text of a 65k chat as well as the speed.
>
> **Measured:** by the author, on an RX 9070 XT on Windows: kernel -23 to -27 %, end to end +1.8 to 5 %, a 27B Q3_K_XL model +2 %. Ours: on the laptop's NVIDIA RTX 4060 the new kernel is slower (`test-backend-ops perf`, MUL_MAT iq3_xxs m=4096 n=1 k=14336: 1272 us off, 1380-1397 us on, about +9 % time), so it is a vendor-specific gain and stays off by default. Needs the paired PC run on the 9070 XT (IQ3_XXS, 65k chat, A B B A).

### Covered upstream (2026-12-21, pin move b12969 -> b13565; drops in plan v2, main's go 12-21; 0094 found covered while porting)
| Patch | Switch | Why archived | Restore |
|---|---|---|---|
| llama.cpp/0094-vulkan-buffer-leak.patch | none (error path) | covered upstream: since #34027 (b13565 `ggml-vulkan-buffers.cpp`) `buf->device` and `buf->size` are set before `mapMemory` / `bindBufferMemory` / `getBufferAddress`, so when one of them throws the `vk_buffer` shared pointer's destructor frees the memory and destroys the buffer (Vulkan allows freeing mapped memory; imported host memory is freed the same way). 1 of 1 hunk rejected on b13565 | copy it back to `patches/llama.cpp/` and restore its part of the 0093 README section and the 0094 grep checks in `tests/apply_llama_patches_test.sh` from the git history; applies to b12969 only |
| llama.cpp/0095-vulkan-perf-logger-open-ctx.patch | none (`GGML_VK_PERF_LOGGER` path only) | covered upstream: #34256 (b13154) removes the same assert | as 0094; applies to b12969 only |
| llama.cpp/0096-vulkan-generated-epilogue-fusion.patch | `GGML_VK_CODEGEN=1` (ours, off) | merged upstream: #33412 (b13393), a later head than our 925a2e66e port. Upstream turns it ON by default; `GGML_VK_DISABLE_CODEGEN` turns it off (plan v2 section 4.4). Upstream now builds shaderc itself (static by default), so the shaderc licence must still ship with the kit (llama_patched.yml / bundle / release checks to be rewritten in the same pin move, plan 4.6) | as 0094; applies to b12969 only; the CI steps for it are in the git history of `.github/workflows/llama_patched.yml` |

The README sections as they were:

> ## 0095-vulkan-perf-logger-open-ctx
>
> **What:** with `GGML_VK_PERF_LOGGER` set, `ggml_backend_vk_graph_compute` asserted `ctx->compute_ctx.expired()` before writing its first timestamp. An async tensor read or same-device copy (`get_tensor_async`, `cpy_tensor_async`) opens the compute context before the next graph, so on a graph split between the CPU and the GPU llama-server aborted. The patch drops the assert; `ggml_vk_get_compute_ctx` already reuses an open context, and its pending commands come before the first timestamp, so no node's time includes them.
>
> **Switch:** none needed: the changed lines run only when `GGML_VK_PERF_LOGGER` is set, so a run without it is unchanged.
>
> **Evidence:** laptop RTX 4060, Qwen3.6-35B-A3B UD-IQ3_XXS `-ngl 99 -ncmoe 24`, llama-server, `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1`: upstream master ee4671584 aborted at the assert during the prompt. A separate run of a b12651 + 0004..0095 build (its own prompt, not the same request) finished with no assert and logged 996 timing blocks, prompt graphs included (31 decode graphs). Greedy 64 tokens with the logger on and off were identical on that build. Small enough to offer upstream; not offered yet.

> ## 0096-vulkan-generated-epilogue-fusion
>
> **What:** upstream llama.cpp PR #33412 "vulkan: generated epilogue fusion" (open when taken; head 925a2e66e; MIT, Vulkan backend maintainer), ported onto the pin plus 0004-0095. At first use it generates SPIR-V (shaderc, linked in at build time) for a matmul or mat-vec followed by its element-wise tail (add, mul, GLU, scale, ...) and runs the whole sequence as one dispatch: fewer dispatches and barriers per token (laptop perf log of the 35B with `-ncmoe 24`, GPU part: 1300 -> 950 per token, upstream master ee4671584 vs the PR head 925a2e66e, not our port; the laptop was busy, so a direction, not a measurement). Port notes: on b12931 two conflicts (the PR moves 14 unary ops into `unary_ops.glsl`; our 0093 renamed `graph_compute` to `graph_compute_impl`); on b12969 one more in `unary.comp` (upstream #33226 changed `op_elu`/`op_expm1`; the PR's `unary_ops.glsl` already has that change, so the PR side was taken). Fork additions: the switch below and two stderr lines so a run can prove which arm it was: `codegen ON (GGML_VK_CODEGEN set)` once at Vulkan start-up (not in the kit's llama-server log on Windows, which starts after the backend loads), then `codegen ON: N epilogue pipelines generated, T ms total compile` at 1, 2, 4, 8, ... generated pipelines. Test logs check the second line: it shows codegen really generated a shader.
>
> **Switch:** only a non-zero number turns it on (`GGML_VK_CODEGEN=1`); unset, empty, `0`, `00` and words such as `true` or `false` all leave it off = the stock fused paths (the PR's own default is on; ours is off until a paired run wins; the value is read with `atoi` like 0004's switch). `GGML_VK_DISABLE_CODEGEN` (set at all) wins over it. A build without shaderc compiles it out with a CMake warning; the CI fails the patched Vulkan jobs on that warning, so a kit always has it built in.
>
> **Off = stock:** 0096 also rewrites stock Vulkan code outside the switch (the existing mat-vec bias fusions, ADD+RMS_NORM set-up, several shaders now go through a store hook), so "off" was checked against a build without 0096 on the laptop GPU (RTX 4060, b12969 + 0004..0095 vs + 0096 with the switch unset, 2026-12-04): greedy 256 tokens at temperature 0 byte-identical on granite 1B Q4_K_M (all on the GPU) and Qwen3.6-35B-A3B UD-IQ3_XXS (`-ncmoe 24`), one prompt and seed per model; granite tg128 (`llama-bench -fa 1 -r 5`) 410.9 tok/s without 0096 vs 410.1 with 0096 off (n=2 each, A B B A, forecast; the gap is inside the run-to-run spread). One NVIDIA laptop GPU only: not checked on AMD or Intel. **Alignment:** the first version of 0096 made the Vulkan buffer alignment at least 128 bytes for everyone; the audit (Fable, 2026-12-06) found that this ran with the switch off. Now the 128-byte minimum applies only when `GGML_VK_CODEGEN` is on; with it unset the alignment is the device minimum, as in the official build. The patch was edited, not run: it applies to b12969 + 0004..0095 (`apply_llama_patches.sh`), and the identity check above was made with the earlier version, so the paired CI/laptop identity check is still to be run.
>
> **Soundness (switch on):** same maths, different summation order and fewer round trips through memory, so not bit-identical. `test-backend-ops` Vulkan vs CPU passes with the switch on and off on b12969 (laptop RTX 4060, 26006 of 26006 each). Same-meaning gate (laptop, n=1, forecast; measured on the b12931 port with the PR head, not re-run on b12969; `llama-perplexity --kl-divergence` against the switch off, floor = switch off at `-ub 256`): granite 1B Q4_K_M, 40 x 512 tokens, KLD 0.00076 vs floor 0.00093; Qwen3.6-35B-A3B UD-IQ3_XXS (`-ncmoe 24`) 0.00475 +- 0.00024 vs floor 0.00624 +- 0.00098, same top-1 96.19 vs 96.23 % (not distinguishable from the floor). The 35B was re-run at 40 chunks because a first 10-chunk run had top-1 0.9 points under the floor (95.37 vs 96.31 %, KLD 0.00522 vs 0.00530). Greedy decode can flip at near-ties: in 2 of 3 test prompts (35B, 512 tokens) it flipped where the `-ub 256` floor did not, each time at a top-2 margin under 0.05 (0.001 and 0.007); in a fourth prompt the floor flipped the same way (margin 0.02).
>
> **Measured:** laptop only (forecast), no speed claim. The PC A B B A (RX 9070 XT, 35B all-GPU 64k) decides; until it passes the switch stays off and nothing in the launcher sets it.

### Merged upstream (2026-11-03, pin move b11966 -> b12064)

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| llama.cpp/0022-vulkan-count-experts-fast.patch | `GGML_VK_COUNT_EXPERTS_FAST` | +5 % prompts at 34k, +7 % at 64k (PC) | merged upstream as PR 31266, in the pin from b12064 (always on there; no switch) | - |
| llama.cpp/0027-batched-tensor-copy.patch | `GGML_BACKEND_BATCHED_COPY` | slot save / restore faster on Vulkan (see PRs) | merged upstream as PR 30881 + 31418, in the pin from b12064 (always on there; our patch only added the switch) | - |

### Round 4 2026-11-08 (laptop 8 GB CUDA, Qwen3.6-35B-A3B IQ3_XXS, 30 expert layers on the CPU)

| File | Switch | Result | Why archived | Retest if |
|---|---|---|---|---|
| llama.cpp/0080-cpu-moe-glu-fuse-and-split-profile.patch | `GGML_CPU_FUSE_MOE=1`; timers `GGML_R4_PROF=1/2/3` | identical text; +4 to +7 % in the machine's fast phase (2 pairs), -7 % in its slow phase (6 pairs); notes in git history at 2ebe88b5 | no robust gain (barrier skew under foreign load stays) | quiet machine or a barrier-free expert-parallel scheme |
| llama.cpp/0081-cpu-mmid-dynamic-rows.patch | `GGML_CPU_MMID_ROWS=N` | identical text; +17 % in a noisy phase, 0 with a controlled disturbance (13.4 vs 13.4) and when quiet (24.2 vs 23.1); notes in git history at 2ebe88b5 | no robust gain; the plugin executor (+13 % quiet, +40 % disturbed) is the better fix | threads not strictly pinned, or a chunk-based barrier in the stock pool |
| plugin/fast_iq2s_gather.patch | (kernel + `src/iq_tables.h` IQ2S_GRID + test case in `tests/kernel_variants.cpp`; the executor hook was not written) | IQ2_S x Q8_K dot with one 64-bit gather per 4 grid entries; bit-exact vs the library (0 mismatches in 5,120 dots, AVX2 and AVX-VNNI); i7-13620H, single thread, 4096 weights: library 472 ns, gather 533 ns (x0.89), gather+VNNI 520 ns (x0.91) | slower than ggml's own AVX2 function (its four scalar loads beat a 64-bit gather); the IQ3_XXS gather helped (x1.13) only because that grid is 32-bit | a CPU with fast 64-bit gathers (Zen 4 gathers were slower still for IQ3) |

## Notes on 0001
`ggml_vk_wait_for_fence` waits for the last 20 % of a graph by polling `getFenceStatus` with 1000 `pause` instructions between polls. The patch made the count an env value (N blocks of 10 pauses, unset = 100 = stock). Only the poll interval changes, so output cannot change. Tested at N = 10.

| plugin: the lookahead and AVX-512 removal patch (the file whose name starts `lookahead_avx512_removal`) | `MOE_CACHE_LOOKAHEAD*`, `MOE_CACHE_AVX512` (restore: `git show "71b6f292:$(git ls-tree --name-only 71b6f292 archive/plugin/ | grep lookahead_avx512_removal)" | git apply -R`) | lookahead prefetch -25 / -12 / -74 % decode on three models; AVX-512 IQ kernels 0.60-0.77x of llama.cpp on a Zen 4 (Intel AVX-512 never measured); both off by default, removed 2026-11-23 |
