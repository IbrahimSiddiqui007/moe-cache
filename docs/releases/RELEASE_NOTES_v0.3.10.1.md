# moe-cache v0.3.10.1 (2026-12-12)

**What this release is.** A fix release for the launcher, the model picker, the control page and two plugin bugs. It changes how model downloads treat files you already have, and it stops `--approx` from being applied to dense models. Same llama.cpp as v0.3.10. **No speed claim is made**: nothing here was measured as faster or slower, and most of it is covered by unit tests only.

**Answers are not token-identical to plain llama.cpp's by default**, as before; `--exact` gives plain llama.cpp's answers.

## Before you update

| Change | What you will notice |
|---|---|
| **A download never replaces or deletes a file of yours.** | If a file with a catalogue model's name is already at the download path and is not the catalogue's file byte for byte, `launch`, `pick` and the control page's download refuse and say why, with the way forward (move it away, or `--model PATH`). Only `.part` files are resumed. |
| **`launch` and `pick` download the catalogue files themselves.** | Resumable, sha256-checked, no `hf` tool needed; a partly downloaded set is continued. The disk check counts only what is left to fetch. |
| **`--approx` is not applied to a dense model.** | The launcher says so and runs the default settings; the page shows the tier as not applied. MoE models are unchanged. |
| **A file named like a catalogue model is checked.** | Size, shards, bytes and finetune words in the name or header. A file that is a different build, a finetune or an incomplete set is listed with the reason and not taken for the catalogue's model; `--model PATH` still runs it. |

## What changed

| Where | Change | State |
|---|---|---|
| Downloads (launch, pick, control page) | The no-overwrite rule above; the page's download also re-checks right before the rename. | Unit tests with sparse fake files; no real download run |
| Downloads (launch, pick) | Own resumable fetch, exact file list (no glob), partial sets continued, free disk measured at the folder the download goes to, a file already checked while writing is not hashed again. | Unit tests; no real download run |
| Picker and models list | Catalogue checks (size, shards, bytes, finetune words); imatrix, adapter, projector and draft-head files are not taken for a model; other `.gguf` files of yours are listed with kind, size and a fit verdict; a used file that is not byte-equal prints a note (also at server start, `launch --model PATH` and the page's plan). | Unit tests |
| Dense models | `--approx` not applied (line printed); GPU fit counts the KV cache and free VRAM, labelled as an estimate; the page labels dense models. | Unit and node tests; not run on a PC with a dense model |
| Start lines | With no model card the line names the sampling keys the GGUF carries (llama.cpp applies them). | Unit tests |
| Plugin, split GPU block | `MOE_CACHE_GPU_COMPACT=1` (off by default) no longer gives garbage text on Vulkan (PLUGIN-1383). | Checked on one laptop (RTX 4060, Vulkan, one prompt) on the fix's first build, not the final one; test `tests/compact_shape_test.cpp` |
| Plugin, long-prompt GPU block | **New default, not measured on a PC.** The block's buffer is released when less than 256 MiB of GPU memory is free, so a long prompt should no longer end in `CUDA error: out of memory` on an 8 GB card (PLUGIN-1383). `MOE_CACHE_GPU_GIVEBACK=0` turns it off; the start line names it. | Model-free replay test; not run on a PC |

The full list is in `CHANGELOG.md`.

## Known limits

- Everything above except the one laptop check is covered by unit tests, not run on a PC. No real download was run; no live control page was checked on a PC.
- Free disk for a download is read from the folder it goes to; a drive that reports free space wrongly (network shares) is not detected.
- A file of yours that is not the catalogue's is never replaced, so a damaged finished download has to be moved away by hand before the download is run again.
- The not-byte-equal note says the first load will tell; the launcher does not hash a model you gave it.
- See README "Known issues".

## Update

Run `moe_cache.py update --apply`, or run `install.sh` / `install.ps1` from this release.
