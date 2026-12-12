# moe-cache v0.3.10.2 (2026-12-12)

**What this release is.** A fix release on top of v0.3.10.1: the launcher's `--mmproj` handling, the `--exact` start note, the control page's download list, the model picker's "no GPU" warning, `on-demand --status`, and one plugin bug in the GPU give-back. Same llama.cpp as v0.3.10.1. **No speed claim is made**: nothing here was measured as faster or slower, and everything is covered by unit tests only, not run on a PC.

**Answers are not token-identical to plain llama.cpp's by default**, as before; `--exact` gives plain llama.cpp's answers.

## Before you update

| Change | What you will notice |
|---|---|
| **A projector given only after `--` is now checked.** | `-- --mmproj FILE` (or `-mm FILE`, `--mmproj=FILE`, `-mm=FILE`) must name an existing file, is counted in the RAM floor and printed on the `--mmproj (PROTOTYPE)` line. Before, it was passed to llama-server without a check. |
| **Exactly one `--mmproj FILE` reaches llama-server.** | If you give several (also together with the launcher's own `--mmproj`), the last one wins and one line names each earlier one that was ignored. `auto` (in any case) is resolved next to the model. An empty or missing value is an error. |
| **`--no-mmproj`, `--no-mmproj-auto` and `--mmproj-url` / `-mmu` after `--` are your choice.** | The launcher adds no projector, and drops your own `--mmproj` / `-mm` tokens beside them, naming each. |

## What changed

| Where | Change | State |
|---|---|---|
| Launcher, `--mmproj` | The behaviour above, in one function for every spelling; a file whose name starts with `-` is taken when it exists (one line says so); a relative file is also looked for in the model's folder. | Unit tests, including whole-launch runs that count the projector flags on the final command |
| Launcher, `--exact` start line | The note says it lists flags (environment settings are not in the list). The flash-attention clause is printed only when `-fa on` is in the list, and says the compute path differs, without a claim about digits. `--mmproj auto` lists the launcher's file; `-nkvo` and `-cmoe` count as spellings of `--no-kv-offload` and `--cpu-moe`. | Unit tests and the launch-plan golden files (only the two `--exact` cases changed) |
| Models and downloads | A renamed or re-split file set with the same total size but other per-file sizes gets the "not byte-equal" note; "1 byte", not "1 bytes"; the control page lists a file the launcher uses as it is (within 10 % of the catalogue's size) as here, with its note, not as "to fetch". A present shard that is not byte-exact is still never replaced. | Unit tests with sparse fake files; no real download run |
| Model picker | When `nvidia-smi` is installed but fails, the "no GPU" warning prints what it said (or its exit code when it said nothing). | Unit tests with a faked `nvidia-smi` |
| `on-demand --status` | With no model chosen it says so and exits 0 (it ended in a traceback). | Unit test |
| Plugin, GPU give-back | The block graphs kept by the opt-in `MOE_CACHE_GPU_TMPL=1` are dropped when the long-prompt block gives its GPU buffer back (they pointed into the freed buffer). Found by reading the code; not seen failing on a GPU. | Unit test; not run on a GPU |
| Plugin, long-prompt GPU block (from v0.3.10.1) | **Unchanged default, restated: unit tests only, not measured on a PC.** The block's buffer is released when less than 256 MiB of GPU memory is free. `MOE_CACHE_GPU_GIVEBACK=0` turns it off. | Model-free replay test; not run on a PC |

The full list is in `CHANGELOG.md`.

## Known limits

- Everything above is covered by unit tests, not run on a PC. No real download was run; no live control page was checked on a PC.
- A file of yours that is not the catalogue's is never replaced, so a damaged finished download has to be moved away by hand before the download is run again.
- A projector given after `--` that llama-server itself rejects is still llama-server's error; the launcher only checks that the file exists.
- See README "Known issues".

## Update

Run `moe_cache.py update --apply`, or run `install.sh` / `install.ps1` from this release.
