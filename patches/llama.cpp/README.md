# Patches for the bundled llama.cpp

Since v0.3.8 the Windows kit and the Linux `-ggml0.26` tarball bundle llama.cpp (b12207, then b12651 in v0.3.9, b12931 from PATCH-1336, b12969 from MODELS-1364) built by CI from the official source plus this patch set (`llama/PATCHES-moe-cache.txt` names the patches; the launcher prints the line at start-up). The plugin does not need the patches: moe-cache keeps working on stock llama.cpp, and the official build can be used instead (`LLAMA_SERVER`).

**Pinned base:** release `b12969`, commit `74e7f44650e264c311e777cd894e24f9847dc050` (ggml 1.1.1, backend API 3, our API 4 tag), moved from b12931 (`cdaf1d9e8`, never released by us) on 2026-12-04 (MODELS-1364) because b12969 is the upstream release that adds Qwen4 (PR 33626). 38 commits; no op number or struct change in the public headers (ggml.h adds the internal-op macro on GGML_OP_CUSTOM); all nine patches of that time apply unchanged (0095 and 0096 were added later, made for b12969) (`apply_llama_patches.sh`); the paired PC run the "new model architecture" rule asks for is the v0.3.9.2 kit test. b12931 was moved from b12651 (`f5e6915c2`) on 2026-12-03 (PATCH-1336) for upstream's compact attention bias (#32740, #33053, #33063, #32898), which lets a looped model run a larger `-ub`. Pin-move checklist run: no patch had a recorded losing test, so none was archived (PATCH-129); 0004 needed a port (its context in `llama_context::decode` moved, and it now skips the new `embd_row` tokens); the other eight apply unchanged. b12932 (one commit later) has no published release build, so the pin is b12931. Before that: b12207 (`998200491`, ggml 0.29.0, backend API 3), moved from b12064 (`51fe42c5d`) on 2026-11-09 by the owner's decision (upstream's own MoE expert cache landed: PRs 30966, 31233, 31888); patches 0004, 0020, 0030, 0040 and 0090 were checked against b12207 with `git apply --check` (all apply); 0020 needed a port (upstream turned the prompt checkpoints into `shared_ptr<const common_prompt_checkpoint>`: it compiled nowhere until its three uses were changed; the async slot file is byte-identical to the normal one, checked with Granite on b12207). Earlier: moved from b11966 (`ff0d396e3`) on 2026-11-03. 0022 (upstream #31266) and 0027 (upstream #30881 + #31418) are merged upstream and moved to `archive/`.

Patches: `0004-ple-prefetch-ahead`, `0020-server-slot-save-async`, `0030-vulkan-global-queue-priority`, `0040-reserve-top-tensors`, `0090-vulkan-iq3xxs-mmv`, `0091-cpu-gpu-row-split`, `0092-vulkan-moe-loop-cont`, `0093-vulkan-oom-catch`, `0094-vulkan-buffer-leak`, `0095-vulkan-perf-logger-open-ctx`, `0096-vulkan-generated-epilogue-fusion`, `0097-no-mmap-prefetch`, `0099-vulkan-perf-logger-concurrent` (sections below). **Only 0097 is default-on, and only for the Windows launcher** (it sets `LLAMA_NO_MMAP_PREFETCH=1` unless you set it or pass `--exact`; see its section). All other patches are off: the first seven patches, 0096 and 0097 are built into the kits (0093 and 0094 are error-path fixes with no switch, 0095 and 0099 only change the `GGML_VK_PERF_LOGGER` path; see their sections) and every switch is off in the build unless set (`LLAMA_PLE_PREFETCH_AHEAD`, `LLAMA_SLOT_SAVE_ASYNC`, `GGML_VK_GLOBAL_PRIORITY`, `LLAMA_RESERVE_TOP`, `GGML_VK_IQ3XXS_MMV`, `GGML_CPU_GPU_SPLIT`, `LLAMA_MOE_LOOP_CONT`, `GGML_VK_CODEGEN`, `LLAMA_NO_MMAP_PREFETCH`), until a paired run wins (0097 has won its A/B on one PC and the Windows launcher sets it). Owner decision 2026-11-08: ship the patched build now so later patches have a path to users; the first one to be turned on will be one that has a measured paired win, set by the launcher.

## Rules

Patches that lost a paired run move to `archive/` at the top of the repo, with how to restore them (0005-tokenize-cache, PATCH-022, and 0070-decode-reloc, DECODE-630: `archive/llama.cpp/`).

1. Small numbered patches: `0001-short-name.patch`, `0002-...`, applied in name order. One idea per patch.
2. Each patch has its own runtime switch (an environment variable or flag), **off by default**. A patch only becomes default-on after a paired run (with and without it) shows a win.
3. The plugin must still work on stock llama.cpp. Nothing in `src/` may require a patch.
4. Patches apply to exactly the pinned commit. Moving the pin means re-checking every patch.

## When the pin moves

Owner's decision, 2026-11-02. We do not rebuild for every llama.cpp release. Patches never hold a move back: an upstream fix should not wait for a patch of ours.

| Reason to move | Testing |
|---|---|
| Security fix | at once: CI and a short PC check |
| ggml backend API change | full paired PC run |
| New model architecture we want | full paired PC run |
| Upstream speed gain that a paired run confirms | full paired PC run |

Non-security moves wait at most a week, so one test cycle covers everything pending. Before a move, losing patches go to `archive/`, so only patches still in play are re-checked.

Checklist for every move:

| Step | What |
|---|---|
| 1 | Archive the patches that lost their test (no repeatable gain, or covered upstream) into `archive/llama.cpp/` with a restore note in `archive/README.md`; only live patches are re-checked against the new pin (PATCH-129; first run at the next move, UPSTREAM-039) |
| 2 | AMD: do not pick a build from 10-13 to 10-16 (host-import regression, Linux confirmed; #29741, #30468). Pins b11669 and b11966 are outside that range (UPSTREAM-016) |
| 3 | Read the open Vulkan memory pull requests and note which ones touch the allocation or host-import path before choosing the build |
| 4 | Pin tracking is by hand today; an automatic check of new releases is an open item on the roadmap |

## Apply

```bash
tools/apply_llama_patches.sh /path/to/llama.cpp
```

It checks the base commit, runs `git apply --check` on each patch, then applies it. It stops at the first failure and succeeds when there are no patches.

## CI

`.github/workflows/llama_patched.yml` runs only when asked: a push to the branch `ci/llama-patched` (manual dispatch needs the file on main). It builds the patched `llama-server` for Windows (Vulkan) and Linux (Vulkan) with the flags, runners and Vulkan SDK of llama.cpp's own release workflow at the pin and uploads them as artifacts. Windows is two artifacts, as upstream: server + CPU backends, and `ggml-vulkan.dll`; put them in one folder. First run 2026-11-01 green with patches 0001-0005 (about 12 min); the version line then said build 11966, commit ff0d396e3.

## Shipping it (v0.3.8)

`release.yml` calls `llama_patched.yml` (a `workflow_call`) in the same run, then packs its artifacts: the Linux job unpacks `llama-patched-linux-x64-tgz` (sha256 checked) and passes it to `tools/make_release.sh` as `LLAMA_PATCHED_LINUX_DIR`; the Windows kit job unpacks `llama-patched-win-x64-zip` and passes it to `tools/make_windows_kit.sh` as `LLAMA_PATCHED_WIN_DIR`. Both call `tools/bundle_llama_patched.sh`, which also writes `llama/PATCHES-moe-cache.txt`, the README and the licence. Without those variables (a local build) the scripts bundle the official release build as before, and a manual release run can choose `llama_build: official`. `llama_patched.yml` also runs the identity check (`tools/llama_identity_run.sh`): official vs patched with switches off vs patched with 0004, 0020 and 0040 on, three prompts, 100 tokens, temperature 0, byte-identical, a failure stops the release.

## 0004-ple-prefetch-ahead (P22)

**What:** b11966 already prefetches the lazily read per-layer-embedding (PLE) rows of a ubatch (`llama_prefetch_rows`, called from `llm_graph_input_gemma4_ple::set_input`, so right before that ubatch computes; `madvise(MADV_WILLNEED)` on Linux, `PrefetchVirtualMemory` on Windows). The reads for the first rows of a ubatch can therefore still stall that ubatch. The patch adds a look-ahead: with `LLAMA_PLE_PREFETCH_AHEAD=1`, `llama_context::decode` hints the rows of every token of the whole batch (up to `n_batch`) once, before the first ubatch, so the reads of ubatch 2, 3, ... overlap with the compute of ubatch 1, 2, ... Only Gemma 4 (row index = token id) with a lazy PLE tensor in a host buffer; any other model or a non-lazy load does nothing. The existing per-ubatch call stays.

**Soundness:** a hint only; the data read and the graph are unchanged, so output cannot change. Risk: on a box short of RAM the read-ahead can push out pages that are still needed (the page cache then holds up to `n_batch` rows of `n_embd_per_layer * n_layer` values each); the time is spent in the syscall (sorted and merged ranges, one `madvise` per merged range), measure it.

**Not here:** token-id lookahead across batches (the server only knows the next chunk when it builds it), and Gemma 3n (loaded without lazy read, so there is nothing to prefetch). The audit notes the old profile attributes only about 3 % of a prompt to these gaps; expect at most that.

**Compiled:** `libllama` (Linux, Release). Not run: no Gemma 4 model on the laptop. The Windows branch is the existing upstream `llama_prefetch`, not compiled here.

**Test (under 20 minutes, Windows PC):** a Gemma 4 GGUF with lazy PLE (the default `--lazy-mode auto` decides; the log line `enabling prefetch for 'per_layer_token_embd.weight'` must appear), same long prompt (about 34k tokens), `MOE_CACHE_SEG_TIMES=1`, A B B A with A = unset and B = `LLAMA_PLE_PREFETCH_AHEAD=1`, cold file cache each run if you can (otherwise the rows are already resident and nothing can be seen). Compare total prompt time and the per-ubatch time of the first rows. Accept only if B is faster by more than the A-vs-A spread; output tokens must be identical.


## 0020-server-slot-save-async

**What:** `LLAMA_SLOT_SAVE_ASYNC=1` writes a saved slot (prompt state) on a background thread instead of inside the request; `LLAMA_SLOT_SAVE_ASYNC_MAX_MIB` caps what may wait. Off unless set. Writes use a temp file named per task and stale `*.tmp` files older than an hour are removed. The saved bytes are the ones the normal path writes.

## 0030-vulkan-global-queue-priority

**What:** `GGML_VK_GLOBAL_PRIORITY=low|medium|high` asks the Vulkan driver (VK_KHR_global_priority) to schedule this process's queues ahead of or behind other programs' GPU work. Unset = unchanged. If the driver refuses, the device is created the normal way and a line is printed. Scheduling only: no arithmetic changes.

## 0040-reserve-top-tensors

**What:** a diagnostic and nothing else. `LLAMA_RESERVE_TOP=N` prints the N largest tensors alive at the estimated peak of the reserved prompt graph (name, operation, shape, size). It allocates nothing, reserves nothing, frees no GPU memory and changes no output, whether set or not. Unset: no line, no behaviour change. The name is misleading (it was meant to find what to shrink); an earlier ledger note that it "frees GPU memory" and was "tested and kept" was wrong: no speed or memory win was ever measured for it, and none can exist. It shipped in the kit so a user can send the line with a bug report (the largest tensor of the qwen4exp graph is the 512 MiB lightning-indexer score tensor at `-ub 2048`, PATCH-802). The identity check runs it switched on (the log line must appear) and the answers match the official build byte for byte.


## 0090-vulkan-iq3xxs-mmv

**What:** upstream pull request ggml-org/llama.cpp#30904 ("vulkan: optimize mul_mat_vec kernel for iq3_xxs", still open when taken, 2026-11-08; MIT, author WakeUpMorty, who says an AI assistant helped write it) applied to b12064 behind a switch. It restructures the IQ3_XXS mat-vec shader: 8 or 16 invocations per block, the sign selects hoisted, one accumulator per invocation. `GGML_VK_IQ3XXS_MMV=1` builds the IQ3_XXS mat-vec pipelines (f32, f16 and the expert `_id` one) with the new kernel through a new specialization constant (`MC_IQ3_NEW`, constant id 3); unset or 0 = the original kernel, unchanged (constant-folded away at pipeline creation). The shader file `mul_mat_vec_iq3_xxs.comp` holds both versions; the PR's diff alone applies cleanly to b12064 (`git apply --check`), no other upstream change is needed.

**Soundness:** same maths, different summation order, so results are not bit-identical to the original kernel; they match the CPU result within the tolerance of llama.cpp's own `test-backend-ops` (53 of 53 `MUL_MAT` / `MUL_MAT_ID` iq3_xxs cases pass with the switch off and on, run on the RTX 4060 laptop GPU 2026-11-08, and in CI on mesa lavapipe in `llama_patched.yml`). The "same meaning" rule applies: an A B B A run checks the text of a 65k chat as well as the speed.

**Measured:** by the author, on an RX 9070 XT on Windows: kernel -23 to -27 %, end to end +1.8 to 5 %, a 27B Q3_K_XL model +2 %. Ours: on the laptop's NVIDIA RTX 4060 the new kernel is slower (`test-backend-ops perf`, MUL_MAT iq3_xxs m=4096 n=1 k=14336: 1272 us off, 1380-1397 us on, about +9 % time), so it is a vendor-specific gain and stays off by default. Needs the paired PC run on the 9070 XT (IQ3_XXS, 65k chat, A B B A).

## 0091-cpu-gpu-row-split (DECODE-917)

**What:** `GGML_CPU_GPU_SPLIT=auto|FRACTION` (0.05-0.6; `auto` follows the measured wait) lets the GPU compute a share of the rows of every decode-time mat-vec whose weights stay in host RAM, while the CPU threads compute the rest of the rows. Only a single-token `MUL_MAT` of at least 1024 rows on plain host weights (not a repacked buffer) is split; everything else runs as before. Unset = unchanged. `GGML_CPU_GPU_SPLIT_STATS=1` prints, at exit, the begin cost, the CPU time and the GPU wait per op and the final share (`GGML_CPU_GPU_SPLIT_SERIAL=1` times the GPU path alone). Launcher: `--cpu-gpu-split [auto|FRACTION]`, opt-in.

**How:** the CPU backend's `MUL_MAT` (`ggml-cpu.c`) asks `cpu-gpu-split.cpp` before it computes. Thread 0 starts the GPU half asynchronously (activation into a pinned bounce buffer, GPU mat-vec, result back into the bounce buffer), the CPU threads compute rows `[0, n - n_gpu)`, thread 0 waits for the GPU and copies its rows into the result. Everything goes through the public backend API plus one proc address, so a second backend only has to offer a way to reach host memory: CUDA page-locks the weight buffer (`cudaHostRegister`, plain flag when the read-only flag is refused) and copies the GPU's rows by DMA into a staging tensor (12.9 GB/s alone, 11.5-12.7 beside CPU decode in C1); Vulkan imports the host rows as a GPU buffer (`VK_EXT_external_memory_host`) and the kernel reads them in place (no copy: async copies cost 30-37 % on the PC in the gpu-expert-cache session). The graph and the scheduler are not touched, which avoids the scheduler's GPU synchronisation on every cross-backend copy.

**Needs:** page-lockable weights. A file-backed `mmap` cannot be page-locked: load with `--load-mode none` (`--no-mmap`) and `--no-repack` (the launcher does both with the flag). If the weights cannot be locked or imported, that tensor is computed by the CPU alone and one line says so. When a weight buffer is freed (a model unloaded or replaced), a callback (`ggml_backend_buffer_set_free_hook`, added by this patch) unregisters its page-lock and drops every staging tensor and import, so a new buffer at the same address starts clean. One split op runs at a time over the whole process (a second context waits at its split ops; it never reads another's data).

**Soundness:** the GPU quantises the activation itself (Q8_1) where the CPU uses Q8_K, and sums in another order, so results are not bit-identical to the CPU path. Greedy 160-token answer, Qwen3-14B Q4_K_M, 18 FFN layers in RAM: the first 148 tokens are identical (CUDA); Vulkan (the laptop's NVIDIA driver): identical for 90, same content after. CI (`llama_patched.yml`, Linux job) runs `tests/test-cpu-gpu-split.cpp`: Q4_0, Q8_0 and Q4_K weights, 300 ops each with the automatic share moving, every row against a float reference, then a freed and replaced weight buffer. A second CPU backend plays the GPU there (`GGML_CPU_GPU_SPLIT_TEST=1`), so the test checks the row bookkeeping, the plans and the reload, not CUDA or Vulkan.

**Measured (laptop, RTX 4060 8 GB, Qwen3-14B Q4_K_M, FFN of layers 22-39 in RAM, `llama-bench -n 24`, 12 runs in A B B A order, per arm the median).** Quiet laptop: **+6.7 % and -2.6 %, below the +10 % bar, with a 25 % spread inside each arm: no gain shown.** With one core kept busy (controlled disturbance): +19 % (6 threads, share 0.35) and +39 % (the launcher's thread layout `-t 8 -C 0xff`, `auto` settles at 0.30-0.35); the run ranges of the two arms overlap in the second case (A 3.98-6.14, B 5.34-7.16), and a busy core slows the CPU half, which favours any offload, so this is the best case, not the typical one. GPU memory: +56 MiB. Not measured: the PC, AMD, Windows, any other model. Therefore off by default, and the deciding run is the PC (Vulkan, a dense model that spills, 64k context).

**Reopen / archive:** at the next pin move, if the PC run (patch 0091 item in the test plan) shows no paired gain beyond the A-vs-A spread, move it to `archive/llama.cpp/`.

## 0092-vulkan-moe-loop-cont (INKLING-1250 fix 1, experimental, site unconfirmed)

**What:** `LLAMA_MOE_LOOP_CONT=N` (a bit mask, default unset = the stock graph, byte for byte) adds a `ggml_cont` in `build_moe_ffn` (`src/llama-graph.cpp`), the file name says Vulkan because that is where the report came from, the change itself is backend-independent: **bit 1** (`=1`): the router-weight scale reads a contiguous copy, `ggml_scale(ggml_cont(weights), w_scale)`; **bit 2** (`=2`): in the `LLM_FFN_SITU` branch (Inkling 2) the gate and up tensors, which are strided views of the merged gate_up output, are made contiguous before the `ggml_scale` / `tanh` that read them; `=3` both.

**Why (a report, not our finding):** llama.cpp #32710 is reported to be fixed by "ggml_cont before ggml_scale in build_moe_ffn" (Inkling 2 Mini garbage output with the looped-layer experts in host RAM, +58 % decode on an RX 9070 XT, third-party figure, not measured by us). We do not have the reported diff, so the site is our reading of the pin (f5e6915c2): Inkling reaches the router scale (`ffn_moe_weights_scaled`, bit 1: its input is already contiguous, so on Vulkan/CUDA the cont mainly breaks the fused top-k router + scale node) and the four SITU scales (bit 2: the only non-contiguous `ggml_scale` inputs on Inkling's path, the literal "cont before scale"). Which bit, if any, matters is for the PC A/B (Inkling 2 Mini, Vulkan, 64k; arms 0 / 1 / 2).

**Soundness:** `ggml_cont` copies, so the maths is the same; on CPU the values are identical, on a GPU the arithmetic may run in different kernels (un-fused) and was not compared. The switch is global: it also touches every other model with a router weight scale other than 0 or 1 (bit 1) and any model using SITU (bit 2), where it can only add nodes.

**Measured:** applies after 0004-0091 on a clean export of the pin commit (`git apply`); `llama_patched.yml` builds it and its identity check (switch unset) must stay byte-identical. The switch **on** is not run anywhere (not on a GPU, not in CI). Off by default. **Reopen / archive:** if the PC A/B shows no change, or upstream fixes #32710, move it to `archive/llama.cpp/`.

## 0093-vulkan-oom-catch and 0094-vulkan-buffer-leak (PATCH-834, PATCH-835; error paths only, no switch)

**What:** two robustness fixes for Vulkan error paths, both also valid for stock llama.cpp b12651. **0093**: `ggml_backend_vk_graph_compute` is wrapped in a `try`; the lazy growth of `prealloc_x/y/split_k` at the first compute throws `vk::OutOfDeviceMemoryError` out of `llama_decode` (nothing catches it) and the process exits. Now the exception is caught: out-of-memory (`vk::OutOfDeviceMemoryError`, `vk::OutOfHostMemoryError`, `std::bad_alloc`) returns `GGML_STATUS_ALLOC_FAILED`, every other exception (device lost, ...) `GGML_STATUS_FAILED`; `llama_decode` returns -2 / -3. The server treats both alike (`ret < -1`: "Compute error." to every active slot, slots cleared, the `decode()` try/catch in `update_slots` keeps the process up; read in b12651 `tools/server/server-context.cpp`). State after the catch: device drained (`waitIdle`), `compute_ctx` and `transfer_ctx` dropped, `submit_pending` cleared, `transfer_semaphore` value reset to the counter it really reached (a submit that threw after `value++` would otherwise leave the next compute waiting forever) and `ggml_vk_graph_cleanup` run (tensor contexts, semaphores, events, command pools, sync flags: the reset a normal synchronize does). A device-lost backend will fail every later request the same way (FAILED); it does not recover. **Scratch buffers (PLUGIN-1397, 2026-12-06):** `ggml_vk_preallocate_buffers` destroys a scratch buffer before it creates the bigger one, and the wanted size (`prealloc_size_*`) is raised before the call; when the create threw, the buffer stayed empty and the next request skipped the create (the size already looked big enough) and dereferenced the empty buffer (this holds for the paths checked in b12969 (mat-mul, and the flash-attention split-K and mask scratch), where the call to `ggml_vk_preallocate_buffers` is guarded by `prealloc_size_* < wanted`; an operator that calls it unconditionally would create the null buffer again; checked in source 2026-12-06). The failure path now sets the wanted size of `x`, `y` and `split_k` back to the size that exists, so the next request creates the buffer again (or fails again with a status). Source-checked, not run: the two-request test (small `GGML_VK_FORCE_MAX_ALLOCATION_SIZE`) is still to be run on the laptop. **0094**: in `ggml_vk_create_buffer`, `mapMemory`, `bindBufferMemory` or `getBufferAddress` failing after `allocateMemory` left the memory and the buffer unfreed (`size` is still 0 so the destructor frees nothing); now the failure path unmaps, frees, destroys and rethrows.

**Switch:** none (rule 2 above does not fit an error path: on every path that worked before, the code is the same). Output cannot change; only a run that used to die or leak behaves differently. The bundle line therefore says "switches all off" (not "all off"): 0093 and 0094 are built in with no switch, and the line, the kit README and the docs say so.

**Measured:** applies after 0004-0092 on the pin commit (`apply_llama_patches.sh`); model-free grep checks in `tests/apply_llama_patches_test.sh`; the Vulkan backend and `llama-server` build on the laptop (see the report). The forced-failure runs (VRAM shortfall at first compute, forced map/bind failure) are not run yet: PC plan in `handover/sessions/main32_2026-11-25/files/PATCH-834-835_pc_plan.md`.

## 0095-vulkan-perf-logger-open-ctx

**What:** with `GGML_VK_PERF_LOGGER` set, `ggml_backend_vk_graph_compute` asserted `ctx->compute_ctx.expired()` before writing its first timestamp. An async tensor read or same-device copy (`get_tensor_async`, `cpy_tensor_async`) opens the compute context before the next graph, so on a graph split between the CPU and the GPU llama-server aborted. The patch drops the assert; `ggml_vk_get_compute_ctx` already reuses an open context, and its pending commands come before the first timestamp, so no node's time includes them.

**Switch:** none needed: the changed lines run only when `GGML_VK_PERF_LOGGER` is set, so a run without it is unchanged.

**Evidence:** laptop RTX 4060, Qwen3.6-35B-A3B UD-IQ3_XXS `-ngl 99 -ncmoe 24`, llama-server, `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1`: upstream master ee4671584 aborted at the assert during the prompt. A separate run of a b12651 + 0004..0095 build (its own prompt, not the same request) finished with no assert and logged 996 timing blocks, prompt graphs included (31 decode graphs). Greedy 64 tokens with the logger on and off were identical on that build. Small enough to offer upstream; not offered yet.

## 0096-vulkan-generated-epilogue-fusion (DECODE-969)

**What:** upstream llama.cpp PR #33412 "vulkan: generated epilogue fusion" (open when taken; head 925a2e66e; MIT, Vulkan backend maintainer), ported onto the pin plus 0004-0095. At first use it generates SPIR-V (shaderc, linked in at build time) for a matmul or mat-vec followed by its element-wise tail (add, mul, GLU, scale, ...) and runs the chain as one dispatch: fewer dispatches and barriers per token (laptop perf log of the 35B with `-ncmoe 24`, GPU part: 1300 -> 950 per token, upstream master ee4671584 vs the PR head 925a2e66e, not our port; the laptop was busy, so a direction, not a measurement). Port notes: on b12931 two conflicts (the PR moves 14 unary ops into `unary_ops.glsl`; our 0093 renamed `graph_compute` to `graph_compute_impl`); on b12969 one more in `unary.comp` (upstream #33226 changed `op_elu`/`op_expm1`; the PR's `unary_ops.glsl` already has that change, so the PR side was taken). Fork additions: the switch below and two stderr lines so a run can prove which arm it was: `codegen ON (GGML_VK_CODEGEN set)` once at Vulkan start-up (not in the kit's llama-server log on Windows, which starts after the backend loads), then `codegen ON: N epilogue pipelines generated, T ms total compile` at 1, 2, 4, 8, ... generated pipelines. Test logs check the second line: it shows codegen really generated a shader.

**Switch:** only a non-zero number turns it on (`GGML_VK_CODEGEN=1`); unset, empty, `0`, `00` and words such as `true` or `false` all leave it off = the stock fused paths (the PR's own default is on; ours is off until a paired run wins; the value is read with `atoi` like 0004's switch). `GGML_VK_DISABLE_CODEGEN` (set at all) wins over it. A build without shaderc compiles it out with a CMake warning; the CI fails the patched Vulkan jobs on that warning, so a kit always has it built in.

**Off = stock:** 0096 also rewrites stock Vulkan code outside the switch (the existing mat-vec bias fusions, ADD+RMS_NORM set-up, several shaders now go through a store hook), so "off" was checked against a build without 0096 on the laptop GPU (RTX 4060, b12969 + 0004..0095 vs + 0096 with the switch unset, 2026-12-04): greedy 256 tokens at temperature 0 byte-identical on granite 1B Q4_K_M (all on the GPU) and Qwen3.6-35B-A3B UD-IQ3_XXS (`-ncmoe 24`), one prompt and seed per model; granite tg128 (`llama-bench -fa 1 -r 5`) 410.9 tok/s without 0096 vs 410.1 with 0096 off (n=2 each, A B B A, forecast; the gap is inside the run-to-run spread). One NVIDIA laptop GPU only: not checked on AMD or Intel. **Alignment (PLUGIN-1398, 2026-12-06):** the first version of 0096 made the Vulkan buffer alignment at least 128 bytes for everyone; the audit (Fable, 2026-12-06) found that this ran with the switch off. Now the 128-byte minimum applies only when `GGML_VK_CODEGEN` is on; with it unset the alignment is the device minimum, as in the official build. The patch was edited, not run: it applies to b12969 + 0004..0095 (`apply_llama_patches.sh`), and the identity check above was made with the earlier version, so the paired CI/laptop identity check is still to be run.

**Soundness (switch on):** same maths, different summation order and fewer round trips through memory, so not bit-identical. `test-backend-ops` Vulkan vs CPU passes with the switch on and off on b12969 (laptop RTX 4060, 26006 of 26006 each). Same-meaning gate (laptop, n=1, forecast; measured on the b12931 port with the PR head, not re-run on b12969; `llama-perplexity --kl-divergence` against the switch off, floor = switch off at `-ub 256`): granite 1B Q4_K_M, 40 x 512 tokens, KLD 0.00076 vs floor 0.00093; Qwen3.6-35B-A3B UD-IQ3_XXS (`-ncmoe 24`) 0.00475 +- 0.00024 vs floor 0.00624 +- 0.00098, same top-1 96.19 vs 96.23 % (not distinguishable from the floor). The 35B was re-run at 40 chunks because a first 10-chunk run had top-1 0.9 points under the floor (95.37 vs 96.31 %, KLD 0.00522 vs 0.00530). Greedy decode can flip at near-ties: in 2 of 3 test prompts (35B, 512 tokens) it flipped where the `-ub 256` floor did not, each time at a top-2 margin under 0.05 (0.001 and 0.007); in a fourth prompt the floor flipped the same way (margin 0.02).

**Measured:** laptop only (forecast), no speed claim. The PC A B B A (RX 9070 XT, 35B all-GPU 64k) decides; until it passes the switch stays off and nothing in the launcher sets it.

## 0097-no-mmap-prefetch (MEM-1387)

**What:** stock `llama_model_loader::init_mappings` passes `prefetch_size = -1` for every mmap load, so on Windows `llama_mmap` calls `PrefetchVirtualMemory` over the whole non-lazy file (Linux: `POSIX_MADV_WILLNEED`, asynchronous, and `MAP_POPULATE` when the file has no lazy ranges; the patch drops both on Linux too, not measured there). On Flash-Next (75.8 GB) the probe saw used RAM jump by about 22 GB for a few seconds at load. The patch passes 0 instead.

**Switch:** `LLAMA_NO_MMAP_PREFETCH=1` (a non-zero number, read with `atoi`); unset, empty or `0` = stock. Since 2026-12-05 the launcher sets it on Windows unless you set it yourself (`0` = off) or pass `--exact`; Linux does not set it.

**Turn-1 cost and the plugin's fix (LAUNCHER-1396):** without the whole-file prefetch the model file is cold when the plugin's warm start runs at the first graph, so on the 35B at 128k (Windows) the warm start read 12.6 GiB from disk inside turn 1 (3.2 s against 0.9 s in server logs). The plugin now asks the system to read the warm start's file ranges ahead in the background while llama.cpp loads, only when the whole model file fits the RAM limit (`MOE_CACHE_PREFETCH_EXPERTS`, default on Windows, off on Linux; `docs/reference/configuration.md`); this patch is unchanged. Measured on build f81328b6 (before the RAM-limit rule), Windows PC 2026-12-06, 35B 128k first-prompt tok/s: 1310 / 1236 with it, 1071 / 1085 without, 1231 / 1234 with the whole-file read-ahead (n=2, forecast); Flash-Next IQ3_XXS 64k turn 1 340 against 367 (one run), so a model larger than the RAM limit reads nothing ahead. The effect on the load RAM peak is not measured. A hint the system may drop. The first start with no usage profile (and experts that do not all fit) still reads cold.

**Evidence:** PC A/B 2026-12-05 (Flash-Next, 75.8 GB; records `handover/sessions/chain31/files/records/mem1387_20261205/`, n=2 per arm, forecast): load peak used RAM off 30.9 / 27.9 GB, on 19.6 / 19.4 GB; load time 22-26 s vs 20 s; prompt and decode equal; answers identical 4/4. The cause was read from source (MEM-1386, inferred). Linux is not measured.

## 0099-vulkan-perf-logger-concurrent (DECODE-1437)

**What:** a fix of llama.cpp's own `GGML_VK_PERF_LOGGER_CONCURRENT` mode so that its per-op profile does not slow decoding much. The mode times each group of nodes between two barriers the graph already has. Stock also added a second barrier at each of those points, an extra submit and fence wait per graph, rebuilt the group names and printed after every graph, and never timed the last group of a graph. The patch drops the extra barrier, submit and wait (results are read when they are ready, at the next graph or at synchronize), builds each group's name once per graph id, prints every 64 graphs, and adds the missing end timestamp.

**Switch:** `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1`, as before. Without them the logger code does not run. The per-node mode (no `CONCURRENT`) is unchanged.

**Output:** blocks of up to `GGML_VK_PERF_LOGGER_FREQUENCY` graphs (default 64 in this mode), a new block when the row count changes, with a header `Graphs: n, with logits: m, rows: r, GPU time: x us, GPU idle between graphs: y us`. The time between two command buffers of one graph is its own entry. `tools/gpu_prof_parse.py LOG` prints GPU milliseconds per token by op type. A group that holds more than one op type cannot be split and is shown as `mixed`. "With logits" relies on llama.cpp's node name `result_output`.

**Evidence** (one laptop, RTX 4060 Vulkan, b12969 + the patches before it, `llama-bench` decode, 2026-12-08, forecast):

| Model | Logger off | Concurrent logger on | Cost |
|---|---|---|---|
| granite-3.1-1b-a400m Q4_K_M, all on the GPU, before the patch (one run each) | 415.6 / 407.8 tok/s | 334.4 | about 19 % |
| same, with the patch (off, on, on, off) | 404.8 / 414.3 | 397.2 / 398.3 | 2.9 % |
| Qwen3.6-35B-A3B UD-IQ3_XXS, experts on the CPU (about 41 graphs per token), with the patch: 10 off/on pairs, order alternating, 6 pinned threads | median 28.5 | median 27.8 | 2.8 % (pairs 0 to 5.4 %) |

Three shorter Qwen series before that (unpinned or on a busy laptop) read from 2 % faster to 9.8 % slower; neighbouring off runs in the 10-pair series differ by 0.4 to 2.7 %. Timers placed in the logger code for one run (not part of the patch) gave 0.88 ms of host time per token. Mixed groups held 27-28 % of GPU time on the Qwen model and 3 % on granite. Answers at temperature 0 were identical with the logger on and off on both models. `test-backend-ops` Vulkan vs CPU passes with the concurrent logger on (26032 of 26032). Not measured on AMD or Intel, on Windows, or at long context.
