# njae v0.4.0.1

**Why 0.4.0.1.** This is the v0.4.0 release. No release was made from the v0.4.0 tag: its release build stopped on a broken build check (fixed). Release tags here cannot be moved, so the release takes the next number. Nothing else changed.

**What this release is.** A larger release than the v0.3.10.x point releases. The launcher now holds the plugin's plan to plain llama.cpp's placement (the floor), the start check looks at the first answer for loops and garbage, long prompts on a nearly full card run in slices, the Windows kit carries its own Python, and several wrong-output risks were switched off or fixed. Who is affected: everyone who updates; the changes you may notice at start are the MTP default (off), the hand-over (on only on an AMD RX 9000 series card on Windows) and the floor line in the plan.

Built on our build of llama.cpp commit 223a76a1f (build b13565) plus our patches. Everything below is on by default where it says so; `--exact` turns our answer-changing defaults off.

## Speed (on our test PC; no drafting runs by default on these models)

Machine for every row: Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB DDR5, Windows 11, Vulkan; kit b86ac94c; llama.cpp b13565; 64k context; f16 KV cache; the long conversation script (46 turns; Qwen4-35B-A3B stopped at context full after 32 turns); **drafting off** (no MTP, no n-gram: the default for these models); apps closed; two runs of one setting, no A against B. All four models are MoE models: MTP is off by default and prompt n-gram drafting is on by default only for dense, non-recurrent models, so none of them drafts by default and the table below is the default speed too; `--ngram` or `--mtp` turn drafting on (neither measured in these runs). No figure against plain llama.cpp and none against the release before is claimed in v0.4.0: we did not run that comparison on the same protocol.

| Model (file, quant) | Prompt reading tok/s (two runs, mean) | Answering (decode) tok/s (two runs, mean) | Time to first token s | Peak RAM / GPU memory GiB | Claim id |
|---|---|---|---|---|---|
| Inkling-2-Mini UD-IQ4_XS | 685 (695, 675) | 43.0 (43.4, 42.6) | 0.55, 0.55 | 9.8 / 13.0 | 2026-12-29_pc_4e2592 |
| Qwen4-35B-A3B UD-Q4_K_M (32 turns) | 1510 (1496, 1524) | 54.2 (54.15, 54.16) | 0.45, 0.38 | 14.8 / 13.7 | 2026-12-29_pc_1c25d1 |
| Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS | 302 (300, 304) | 22.7 (22.5, 23.0) | 1.22, 1.13 | 18.6 / 11.7 | 2026-12-29_pc_03d05a |
| Qwen3.6-35B-A3B UD-IQ3_XXS (the two runs placed 6 and 5 expert layers on the CPU, the launcher's own pick) | 2451 (2411, 2492) | 130.2 (128.3, 132.2) | 0.25, 0.24 | 11.4 / 13.4 | 2026-12-29_pc_bf39bc |

Peak RAM is the server's process RAM peak, peak GPU memory the server's dedicated GPU memory peak, each the higher of the two runs, in GiB (from the run records: RAM 10071, 15188, 19045, 11722 MiB; GPU 13286, 13997, 11988, 13731 MiB). Prompt figures are llama-server's own timings over turns of at least 64 new tokens. Each claim notes that it was measured on kit b86ac94c and lists what changed after it (none re-measured). The two Qwen3.6 runs differ in prompt tokens by 0.14 % (61314 and 61226) because their placements differed; the record merge allows that with a labelled 1 % tolerance.

## What changed for you

| Change | What it means | Off flag |
|---|---|---|
| **The floor** (default) | The launcher plans plain llama.cpp's own placement after its own and holds the plugin to it, plus the room the plugin's long-prompt GPU block needs. On a model that nearly fits the GPU the plan line says which engine and why. Not yet measured against plain llama.cpp: no speed claim rests on it. | `--no-floor` (`NJAE_FLOOR_KEEPS_BLOCK=0` gives the older floor) |
| **MTP drafting is off by default** (since 2026-12-28) | A wrong-output guard: answers with MTP on differed from off on 35 % of prompts in our laptop check, and one got stuck. One start line says so for a model with an MTP head. | `--mtp` turns it on |
| **Scheduler hand-over only on an AMD RX 9000 card on Windows with the normal KV cache** | Elsewhere it is off (wrong-output and out-of-memory guards); on NVIDIA with Vulkan it stays off. | `--no-handover`, `NJAE_HANDOVER=0/1` |
| **Token slices for long prompts on a nearly full card** (default) | A long-prompt GPU block that does not fit the free GPU memory runs over slices of the batch. Its speed gain is a forecast (laptop, one run; AMD not measured). | `NJAE_TOKEN_SLICE=0` (`--exact` also turns it off) |
| **Output head in RAM for dense models** (default) | A dense model whose plan does not fit the GPU keeps its output head in host RAM. | `--no-head-cpu`, `NJAE_HEAD_CPU=0` |
| **Deep checkpoints** (default) | An edit far back in a long conversation is no longer read again from the start on models with recurrent or window layers. | `--no-deep-checkpoints`, `NJAE_DEEP_CKPT=0` |
| **Windows kit carries its own Python** | Tested in Windows CI with no Python on the PATH (not "no Python needed"; see known issues). | n/a |
| **`njae ingest DIR`** | Converts and quantizes a Hugging Face safetensors folder on the first run. | n/a |
| **Start check** | After the server is healthy, one greedy 8-token request; a loop or garbage restarts once at `-ub 2048` and then stops with a message instead of serving wrong output. A long-prompt probe is optional (`NJAE_START_CHECK_LONG=1`). | `--no-start-check` (also `--no-probe`), `NJAE_START_CHECK=0` |
| **Windows Ctrl+Break** stops the launcher like Ctrl+C, with its exit line | | n/a |
| **Installers** no longer need `gh`; the SHA256 check always runs | | n/a |

Fixes for output that could differ: on CUDA the first token's probabilities of a long prompt could differ from plain llama.cpp's (whether the text changed was not checked; fixed in v0.4.0, checked on one laptop with an NVIDIA card, one run; Vulkan not checked), per-expert scales for Inkling 2 (also in v0.3.10.3), the QSA indexer block width checked at load. The full list, with each row's scope and evidence, is the [CHANGELOG](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.0.1/CHANGELOG.md) section for this release. This release includes v0.3.10.3 to v0.3.10.6 (v0.3.10.5 was tagged but never published; its change is in the v0.3.10.6 notes).

## Known issues (the full, detailed list is [known-issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.0.1/docs/reference/known-issues.md))

- **Long prompts on Qwen3.6-35B-A3B-type models are about 4 % slower in prompt processing:** a safety copy in the long-prompt GPU path. Measured on our test PC (RX 9070 XT, 64k, 6-turn replay, drafting off, one A B B A run). Decode is not affected. Other models are not measured for this (a first check on another model did not run the long-prompt GPU block, so it says nothing). A fix is planned.
- **On Windows the long-prompt GPU block buffer stays in the default (movable) memory:** the VRAM-only mode is held back until the launcher can report other programs' GPU use. On our test PC (16 GB card, Qwen4-35B-A3B UD-Q4_K_M, 64k, long conversation script, drafting off) the card keeps about 2162 MiB free after the first block, under the check's margin of 2446 MiB, so the default buffer is chosen there too. The setting `NJAE_GPU_DEVICE_LOCAL=1` forces VRAM-only, `=0` turns it off. No speed claim rests on it. Linux has not been measured.
- **The launcher's GPU room for Qwen3.6-35B-A3B-type models may be about 0.3 GiB too small:** with `--vram 15.0` (a value you set) the whole conversation took about 13 % less time than with the launcher's plan (our test PC, UD-IQ3_XXS, 64k, drafting off, A B B A, n=2, same meaning, no extra spill; one card, one model). The default plan is unchanged in v0.4.0; a fix is planned.
- **Measured on kit b86ac94c; since then, with no re-measurement:** a launcher start-up crash guard (launcher only), a fix for freeing buffers on Intel AMX CPUs (it affects only those CPUs), a plugin fit-check message rewording, and the project rename (names only; the project is now called njae).
- MTP drafting off by default and the hand-over only on RDNA4 (above): you give up decode speed where they would have run.
- Windows: the kit's own Python is new; only part of it is proven. A first start with no recorded load can plan a slower split than the second start.
- Everything else (the garbage-answer report on one model, `--hybrid`, `--hf-token` shown in the process list, the NVIDIA Linux exit crash, spills on dense models, unsigned Windows zip) is in [known issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.0.1/docs/reference/known-issues.md) with who sees it and what to do.

## Upgrade

`njae update --apply` (or the installer as before). A first start after the update may plan differently from the second (the load record).

## Credits and links

llama.cpp and ggml (MIT, Copyright The ggml authors). [CHANGELOG](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.0.1/CHANGELOG.md) · [known issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.0.1/docs/reference/known-issues.md) · [current results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.0.1/docs/results/results-current.md).
