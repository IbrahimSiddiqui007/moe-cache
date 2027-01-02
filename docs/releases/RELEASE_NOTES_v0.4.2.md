# njae v0.4.2

**What this release is.** A fix-and-groundwork release on top of v0.4.1. The default path gives the same answers as v0.4.1, and on our test PC it takes the same time. New opt-in switches come off by default. When a visible integrated GPU blocks the hand-over, the plugin now says so and names the fix. On Windows, llama-server now stops cleanly, so its exit lines reach the log. A dry run no longer writes an API key file, and the LAN address rules now give the same answer on every Python version.

Built on our build of llama.cpp commit 223a76a1f (build b13565) plus our patches, the same llama.cpp as v0.4.1. Everything below is on by default where it says so; `--exact` turns our answer-changing defaults off.

## Speed (on our test PC, drafting off)

Speed is unchanged from v0.4.1, whose table still holds ([v0.4.1 notes](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.1/docs/releases/RELEASE_NOTES_v0.4.1.md)). The v0.4.2 default-path changes were checked on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, Windows 11, Vulkan) with a v0.4.2 candidate kit (6b3815b0) against the v0.4.1 kit (4748678e): Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS and Q2_0, 64k, 6-turn replay, drafting off, three runs each in alternating order. Every answer was byte-identical, and the whole conversation took the same time within the runs' own spread (0.25 % and 0.09 % less, not claimed as a gain). Commits after that kit changed messages, tests and opt-in code only; they were not run on the PC.

## Drafting (what is on by default)

Unchanged from v0.4.1:

- **MTP drafting: still off by default** (a wrong-output guard since 2026-12-28). `--mtp` turns it on.
- **Prompt n-gram drafting: on by default only for dense, non-recurrent models**, with the same exceptions as v0.4.1.

## What changed for you

**The hand-over says why it cannot engage behind a visible integrated GPU (clearer message).** On Vulkan, llama.cpp puts every pinned host buffer on the first visible device. So when the model runs on a card listed after the integrated GPU, the hand-over cannot engage. The plugin now says so at its first pinned compute buffer and again at the end, naming both devices and the fix: list your card first in `GGML_VK_VISIBLE_DEVICES`, or hide the other device. The launcher no longer says "hand-over off" when your own `GGML_SCHED_HANDOVER` turned it on.

**Windows: llama-server stops cleanly.** The launcher stops the server with a Ctrl+Break to the server's own process group, or through its stop event, instead of ending the process, so the server's exit lines reach its log. If the server is still running 30 s later it tries again, and it ends the process at 45 s. A Ctrl+Break pressed in the console is no longer passed on twice.

**Smaller fixes.**

- A dry run no longer writes the API key file.
- An IPv4-mapped LAN address (`::ffff:` plus an IPv4 address) is judged as its IPv4 address on every Python version.
- The standalone tools (`tools/quality_gate.py`, `planner/gguf_plan.py`) read the `NJAE_` setting names.
- With the opt-in `NJAE_ROUTE_PRUNE_*` routing, the routing weights are read from the right multiply. Before, answers could differ from what the setting promised.
- `njae pack` writes `MODEL.njaepack` and still reads an older `MODEL.moepack`. After 4 pack reads fail in a row, the pack is set aside for the rest of the run.
- `njae check` on AMD Linux warns when you cannot open `/dev/kfd`.
- `build.sh` has `--o3`, `--pgo-gen=DIR` and `--pgo-use=DIR`.

**New, off by default, built and not measured.** Each has its own switch, and [configuration](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.2/docs/reference/configuration.md) says for each whether it is exact, close to exact, or changes answers. They include a fused CPU gate/up pass, expert prefetch, multi-column CPU kernels, and a batched Linux disk reader. [Configuration](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.2/docs/reference/configuration.md) lists every one.

## Known issues

- The three limits from v0.4.1 on prompt speed and the GPU room are unchanged and not re-measured for v0.4.2: Qwen3.6-35B-A3B-type long prompts, Qwen4-35B-A3B-UD-Q4_K_M prompt processing, and the GPU room about 0.3 GiB too small. They are in [known issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.2/docs/reference/known-issues.md).
- **With the integrated GPU visible, the hand-over still cannot engage.** It now tells you so and names the fix (above).
- MTP drafting is still off by default: you give up decode speed where it would have run.
- The hand-over is on by default only on an AMD RX 9000 series card (RDNA4) on Windows, unchanged.

## Upgrade

`njae update --apply`, or the installer as before.

## Credits and links

llama.cpp and ggml (MIT, Copyright The ggml authors). [CHANGELOG](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.2/CHANGELOG.md) · [known issues](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.2/docs/reference/known-issues.md) · [current results](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.4.2/docs/results/results-current.md).
