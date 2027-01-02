# njae v0.4.1

**What this release is.** A fix release on top of v0.4.0. On Windows, a dense model's plan that stays more than 2.0 GiB over the GPU room is no longer only warned about. Split model files are read and checked part by part. The Windows GPU memory lookup no longer takes another card's figures. The plugin's long-prompt GPU buffer on Windows can now stay in VRAM where its check passes. A batch of engine fixes from a code review (tests only, not measured on a real run). New: `njae migrate` for the rename, `njae bench-pack` for testers, `--gpu-plan` and `--kv-pool`. Who is affected: everyone on v0.4.0 (update), most of all dense-model users on Windows and anyone with split (`-00001-of-0000N`) model files.

Built on our build of llama.cpp commit 223a76a1f (build b13565) plus our patches, the same llama.cpp as v0.4.0. Everything below is on by default where it says so; `--exact` turns our answer-changing defaults off.

## Speed (on our test PC, drafting off)

Machine for every row: Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB DDR5, Windows 11, Vulkan; kit a7654f69 for Qwen3.6, Qwen4 and Flash-Next (not re-measured on the v0.4.1 kit: a launcher dry run on our test PC on kit 66e13f10, which has the planner of v0.4.1, gave these three models the same plan, the same CPU expert layers and batch size, so the figures are a forecast for v0.4.1, and the plan can differ run to run: 5 or 7 CPU expert layers for Qwen3.6-35B-A3B, 26 or 27 for Qwen4-35B-A3B, seen on our test PC; the later changes are a fix to saving learned loads, an engine message line and text) and 4748678e, the v0.4.1 tag kit, for Inkling; llama.cpp b13565; 64k context; f16 KV cache; the long conversation script (46 turns; Qwen4-35B-A3B stops at context full); **drafting off** (no MTP, no n-gram); apps closed; two runs of one setting, no A against B.

| Model (file, quant) | Prompt reading tok/s (two runs, mean) | Answering (decode) tok/s (two runs, mean) | Time to first token s | Peak RAM / GPU memory GiB | Claim id |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_XXS | 2323 (2328, 2319) | 119.6 (119.3, 119.8) | 0.27, 0.27 | 11.5 / 13.4 | 2027-01-01_pc_244325 |
| Qwen4-35B-A3B UD-Q4_K_M (32 turns) | 1382 (1383, 1382) | 53.8 (53.9, 53.6) | 0.59, 0.55 | 15.1 / 13.7 | 2027-01-01_pc_8e9fe1 |
| Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS | 296 (297, 294) | 22.7 (22.7, 22.8) | 1.20, 1.17 | 18.4 / 11.7 | 2027-01-01_pc_a2941e |
| Inkling-2-Mini UD-IQ4_XS | 593 (605, 581) | 43.0 (43.4, 42.6) | 0.63, 0.64 | 9.9 / 13.0 | 2027-01-01_pc_5f737d |

Inkling on another night: the same v0.4.1 tag kit read prompts at 683 tokens per second (693 and 672) and decoded at 43.0 (43.4 and 42.6), and the v0.4.0 kit beside it on the same night, in alternating order with the same plan, read 682 (691 and 672) and decoded at 43.2 (43.7 and 42.7), on our test PC (64k, the long conversation script, drafting off, decode with the first token left out for both). So v0.4.1 reads Inkling prompts at the same speed as v0.4.0; the gap between 593 and 683 is between nights on our test PC, not between versions.

Qwen4-35B-A3B UD-Q4_K_M on that night, the same way: the v0.4.1 tag kit read prompts at 1470 tokens per second (1489 and 1451) and decoded at 53.5 (53.5 and 53.4), the v0.4.0 kit at 1389 (1392 and 1387) and 53.4 (53.5 and 53.2), same plan (27 CPU expert layers, `-ub 4096`), on our test PC (64k, the long conversation script, drafting off, decode with the first token left out). That is at 27 CPU expert layers; the table's 1382 and v0.4.0's published 1510 were both at 26, and there is no same-night pair at 26 (see Known issues).

Peak RAM is the server's process RAM peak, peak GPU memory the server's dedicated GPU memory peak, each the higher of the two runs, in GiB (from the run records: RAM 11782, 15448, 18863, 10106 MiB; GPU 13729, 13995, 11988, 13292 MiB). Decode for Qwen3.6-35B-A3B comes from the 8 of 46 turns that answered at length (up to 22,058 tokens deep) and for Qwen3.8-Flash-Next from 11 of 46 (up to 41,636 tokens deep), not from the full 64k depth; Qwen4 and Inkling decode covers the whole script. Decode here leaves out each answer's first token (it is counted in the time to first token); the v0.4.0 table counted it. For Qwen3.6-35B-A3B a first set of two runs was void (decode differed by 9.9 % between the runs) and was run again; the figures are from the re-run.

These figures are with drafting off: our own speed tests run without it. Where drafting is on for you, it adds more on top. On these four models it is not on by default (see "Drafting" below), so what you get at the defaults is the table.

The table claims no figure against plain llama.cpp. Below it, a same-night check against v0.4.0 on two models, and one known issue compares with v0.4.0.

## Drafting (what is on by default)

- **MTP drafting: still off by default** (a wrong-output guard since 2026-12-28, unchanged in v0.4.1). `--mtp` turns it on.
- **Prompt n-gram drafting: on by default only for dense, non-recurrent models**, and not with `--stock`, your own `--spec-type`, MTP on, an embeddings server, or a llama-server without the ngram-simple type. On a mixture-of-experts or a recurrent / hybrid model it stays off unless you pass `--ngram` (not measured there).
- A start prints one n-gram line, and an MTP line when the model has an MTP head, saying whether each is on and why.

## What changed for you

**The long-prompt GPU block stays on where the plan was switching it off (bug fix).**
- When matching plain llama.cpp's placement left the plugin's long-prompt GPU block under its 128 MiB minimum, the block was switched off and long prompts read much slower. Now the planner gives back the fewest GPU expert layers that leave the block its room, and a start line says how many. On our test PC (Inkling-2-Mini UD-IQ4_XS, 64k, the long conversation script, drafting off, two runs each) prompt reading went from 368 to 593 tokens per second. `NJAE_FLOOR_KEEPS_BLOCK=0` keeps the old rule.

**The hand-over says when it cannot engage because of the GPU (clearer message).**
- When the plugin's pinned buffers are on another GPU than the one llama.cpp runs the model on, a start line says the hand-over cannot engage and how to fix it; the line is repeated at exit. In one run on our test PC with both GPUs made visible by hand (`GGML_VK_VISIBLE_DEVICES=0,1`), `GGML_SCHED_HANDOVER=1` and `--device Vulkan1`, the hand-over did not engage: when you set those variables yourself, the launcher leaves the hand-over to them and says only that it is off (known issue). The normal launch is not affected.

**Dense models on Windows: a plan far over the GPU room is no longer only warned about (bug fix).**
- Before, a dense model's default plan could stay more than 2.0 GiB over the card's room with only a warning. 2.0 GiB is the most that ran without a crash on our test PC.
- Past that 2.0 GiB mark:
  - the fit margin has no 20 %-of-the-card cap;
  - the margin is no longer held back by a low RAM figure;
  - with no RAM left, the launcher first shortens its own context in 4k steps, never below 8192 (64000 with `--agent` / `--project`), and applies the margin only when no context fits. A start line says which.
- At 128k and above, a plan still more than 2.0 GiB over after the one-slot and micro-batch rule gets a shorter context, with a line that names the old and the new one. Nothing stops the start.
- A `--ctx` you type is never shortened. `--exact` keeps everything as you set it.
- Windows only (measured only on one AMD RX 9070 XT 16 GB card). The past-2.0 GiB path (the shortened context, the uncapped margin, 128k and above) is built and tested, not yet measured on a real model.
- The fit margin below the mark: on our test PC (Qwen3.8-27B UD-IQ4_XS, 64k, agent mode, drafting off, two runs, a plan about 1.3 GiB over) it kept the run out of shared GPU memory (+0.13 GiB over idle, no crash). One model, one card.

**Split model files (bug fixes).**
- A split model (`name-00001-of-00003.gguf`) is found part by part: a sibling quant in the same folder is never mixed in.
- A missing part stops the launch and the planner with its name; the control page shows such a model as incomplete.
- A model named without zero padding (`model-1-of-10.gguf`) now reads all ten parts.
- The saved-prompt key, the warm state and the auto-tune key cover every part, so a replaced later part is no longer served from an old save. Old-key warm states are not reused, and a line says so once.

**Windows: the right card's memory.**
- The Windows GPU memory lookup no longer takes another card's registry entry: a stale entry of a bigger card (Ti, Super, XT, ...) or a laptop entry for a desktop card is not taken. A name that differs only by a vendor or brand word still matches the same card.
- A typed `--device` is measured on the card you named.

**Windows: the long-prompt GPU buffer can stay in VRAM.**
- The launcher now passes the other programs' GPU use to the plugin. Its VRAM-only check can then run on Windows instead of always falling back, and it judges the block at the full batch size llama-server sends.
- The margin it keeps free:
  - The margin is max(1664 MiB, 10 % of the card) on cards of 15 GiB or more. The 1664 MiB floor is an earlier floor from one 16 GB card, kept, not a new measurement. The 10 % part for bigger cards is not measured. Cards under 15 GiB keep max(2048 MiB, 15 %).
  - On our test PC (RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, drafting off), forcing the VRAM-only buffer made a 6-turn conversation 7.3 % shorter with the same answers, in one valid set of two runs per arm. Two more sets were void by their own rules. That was with the VRAM-only buffer forced on (`NJAE_GPU_DEVICE_LOCAL=1`): at the defaults on that card and model about 1470 MiB is left after the block, under the 1664 MiB margin, so the default buffer is still used there.
- `NJAE_GPU_DEVICE_LOCAL=0` / `=1` still force it off or on.

**Engine fixes from a code review (built and tested, not measured on a real run).**
- With approximate routing on, the tiled CPU fallback could read an expert that was not loaded. No dropped pick reaches llama.cpp now, and a bad expert id fails the graph at once.
- Hybrid (CPU + GPU) groups:
  - a failed CPU part is no longer dropped;
  - transfers no longer outlive their buffers;
  - a reused graph can no longer pair the wrong inputs;
  - a replaced graph no longer leaks.
- A split GPU sum gets the same NaN / inf check as a whole one.
- The executor's self-check no longer counts a failed reference as a passed comparison.
- A hang: a late-starting hot-list owner could stall a warmed job (found in the review, low odds; now fixed).
- Each of these is built and tested, not measured on a real run.

**New.**
- `njae migrate`:
  - reports the old moe-cache names and paths in what njae set up (shell rc files, Windows Startup / Start menu) and in a project you name with `--dir`; it writes nothing;
  - `njae migrate --dir PROJECT --apply` rewrites only the command words it can tell are safe, in that project's scripts, keeping a copy of every file (`--undo RUN` restores it); what njae set up on your machine is never edited;
  - `--link` makes `njae` a link to the real moe-cache folder;
  - a once-a-day notice points to it.
- Release files now come under both names (`njae-v*` beside `moe-cache-v*`).
- `njae bench-pack SPEC.json --model MODEL.gguf --out DIR`: a benchmark pack for testers. It runs with drafting off, opens no network port and uploads nothing.
- `njae connect NAME --go` (write + check), and a "messages api" step in `connect claude --check`. Its checks pass against a small real model server in Windows CI.
- `njae-server --gpu-plan` prints the planned GPU memory per part (a plan, not a measurement). `--kv-pool GIB` refuses a plan whose KV cache would be under that floor.
- A note when you ask for `--gpu-cache` on Vulkan, with the one measurement we have there (drafting off).
- `--exact` now says at start that it also turns CPU pinning and the efficiency-core split off.

**New, off by default, built and not measured** (each has its own switch):
- `NJAE_HYBRID_PHASE`: Intel P/E-core phase scheduling of the executor (same answers).
- `NJAE_POOL_FAST_BARRIER=1`: executor pool fast barrier (same answers).
- `NJAE_MULTI_COL_Q4K=1`: a multi-column AVX2 Q4_K kernel (per column the same bits as llama.cpp's).
- `LLAMA_MOE_CACHE_DYN_CPU_SHARE=1` (patch 0133): dynamic CPU share. It changes where cache misses are computed; no same-meaning check yet.
- `LLAMA_SPEC_TRACE=<file>` (patch 0134) is a read-only diagnostic. It writes one line per speculative verify step to the file you name, and is off unless you name one.

**Smaller fixes.**
- Planner:
  - no crash when `/proc/meminfo` has no MemAvailable line;
  - no hang on a huge block count;
  - a header number that is missing or larger than the file can hold is refused with its name;
  - a looped sliding-window model's KV cache (Inkling 2) now follows `-ub` and `--swa-full`. The old count was wrong both ways: 1.5 % high at 64k and `-ub 128`, too small at `-ub 2048` or with `--swa-full` (on a model-shaped test fixture, against the size our test PC recorded).
- `njae pack`: one packer per output, a journal with each layer's checksum and a recheck on resume. The plugin refuses a pack whose model file changed (pack format 2).
- `ingest`: the early cache reuse also compares the imatrix tool.
- install.ps1: retries the unpack move when Windows holds a folder.
- Keep-awake: says "keeping awake" only when the lock is really held.
- The spill watch says when it took no reading, and names the plugin's pinned buffers. The GPU room's inputs are printed in MiB.
- The exit line counts pauses inside answers.

Internal (no change to what you run): the Rust launcher's planner and probe libraries. The planner library now also has the launcher's lookup of its learned load records (the stored figures of earlier runs), and CI checks that the lookup, and plans made from its answers, match the Python launcher's on generated inputs. It is a library and scaffold only: the `njae` command does not use it yet. Also: test suites merged; CI and release tooling.

## Known issues

- **Long prompts on Qwen3.6-35B-A3B-type models are about 4 % slower in prompt processing** because of a safety copy in the long-prompt GPU path.
  - Measured on our test PC (RX 9070 XT, 64k, 6-turn replay, drafting off, one A B B A run) for v0.4.0; not re-measured for v0.4.1. Decode is not affected.
- **Prompt processing on Qwen4-35B-A3B-UD-Q4_K_M: on the published figures, both at 26 CPU expert layers, v0.4.1 reads about 8 % slower than v0.4.0** (1382 tokens per second, claim 2027-01-01_pc_8e9fe1, against 1510, claim 2026-12-29_pc_1c25d1; on our test PC, 64k, the long conversation script, drafting off, two runs each; v0.4.1 on kit a7654f69, v0.4.0 on its release kit, on different nights). In a same-night run at 27 CPU expert layers on the v0.4.1 tag kit, v0.4.1 took 4.7 % less prompt time than v0.4.0 (on our test PC, figures above). The two comparisons differ in the night, the plan (26 against 27 CPU layers) and the v0.4.1 kit, so which of these explains the gap is not known. Decode and answers are the same. Being looked at.
- **The launcher's GPU room for Qwen3.6-35B-A3B-type models may be about 0.3 GiB too small:** with `--vram 15.0` (a value you set) the whole conversation took about 13 % less time than with the launcher's plan (our test PC, UD-IQ3_XXS, 64k, drafting off, A B B A, n=2, same meaning, no extra spill; one card, one model). Measured for v0.4.0, not re-measured for v0.4.1.
- **With the integrated GPU made visible and the hand-over forced on by hand, the hand-over can stay off.** In one run on our test PC (RX 9070 XT plus the Ryzen 9 7950X's integrated GPU, Qwen3.6-35B-A3B UD-IQ3_XXS) with `GGML_VK_VISIBLE_DEVICES=0,1`, `GGML_SCHED_HANDOVER=1` and `--device Vulkan1` all set by hand, the hand-over engaged on 0 of 512 decode graphs, and the start line said only that your own `GGML_SCHED_HANDOVER` / `GGML_VK_VISIBLE_DEVICES` decides. Answers are not affected, only the hand-over's speed. In a run on the same PC with the integrated GPU visible and none of these set, the launcher picked the card and the hand-over engaged on every decode graph; the runs behind the table above had only the card visible and engaged on every decode graph too. The normal launch is not affected. If you set these yourself, leave the integrated GPU out of `GGML_VK_VISIBLE_DEVICES`. Being fixed.
- **`--fast` (approximate routing, off by default) can change answers when the expert cache holds only a small share of the model's experts:** on our test PC, with a deliberately small cache (4 GiB for about 20 GB of experts, Qwen4-35B-A3B-UD-Q4_K_M, drafting off), it gave up about a third of the lowest-ranked expert picks, and answers differed from the standard path (140 of 202 reference tasks right against 143; the same top token 89 % of the time, against 91 % for the test's own noise floor, the standard path against itself). In a separate run with every expert held in RAM (Qwen4-35B-A3B-UD-Q4_K_M, `--n-cpu-moe 999`, a RAM-sized cache, drafting off), it gave up 0 of 91,662 low-ranked picks and the answers matched the standard path (same top token 100 %, 143 of 202 tasks right on both). Leave `--fast` off if you need the same answers.
- MTP drafting is still off by default (above): you give up decode speed where it would have run.
- The hand-over is on by default only on an AMD RX 9000 series card (RDNA4) on Windows, unchanged.
  - Checked for v0.4.1 on our test PC on kit a7654f69 with only the RX 9070 XT visible to Vulkan (the hand-over code is the same in the tag kit; Qwen3.6-35B-A3B UD-IQ3_XXS, level exact: the same plugin with the hand-over off against on): mean KL divergence -0.000001, the same top token 100 %, 23 of 101 reference tasks right on both, and the hand-over engaged on every decode graph.
- Everything else is in [known issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.1/docs/reference/known-issues.md).

## Upgrade

`njae update --apply`, or the installer as before. After an update from a moe-cache install, `njae migrate` shows what still uses the old names.

## Credits and links

llama.cpp and ggml (MIT, Copyright The ggml authors). [CHANGELOG](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.1/CHANGELOG.md) · [known issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.1/docs/reference/known-issues.md) · [current results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.1/docs/results/results-current.md).
