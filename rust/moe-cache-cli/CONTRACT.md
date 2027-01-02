# Launch-plan contract v1

What a launcher run takes in and gives out, frozen 2026-12-25 from the golden runs. The
Python launcher (`bin/moe_cache.py`) is the source of truth; this Rust workspace must match it under these rules. Checked by
`tests/launch_plan_contract_test.py` (Python side, in `tools/run_quick_tests.sh`) and `cargo test` (Rust side).

Parts marked **frozen** are checked today. Parts marked **defined** say what will be compared; their files and checks are built in the milestone named.

## The runs it is frozen on

`tests/launch_plan_test.py` has 67 option sets (CASES) × 2 fake machines (MACHINES: a Linux laptop with an 8 GB NVIDIA card, a Windows PC with a 16 GB
AMD card) = 134 runs per GGUF header. Two headers: the synthetic 18 GB MoE (`tests/launch_plan_golden_synth.json`) and the Qwen3.6-35B-A3B-UD-IQ3_XXS
header twin (`tests/twin35b.py`, `tests/launch_plan_golden.json`). So the contract covers **268 runs**: 250 give a plan, 18 are refusals (no plan,
rc 1, one `SystemExit:` line). These are the runs at the v0.4.0 tag (32b7e018), which the Rust port is built against; the count is re-frozen only
on purpose, with a line in the change log below. `--emit DIR` writes the counts to `DIR/_manifest.json`, and the Rust test reads them there. Every run's `--dry-run` record is checked equal to its golden file record, and its plan's `dry_run_lines` equal to
its `--dry-run` lines, on every run of the test (not only with `--emit`).

The golden test fakes the planner's answer (`PLANNER_ANSWER`, tests/launch_plan_test.py), so these runs fix the launcher's decisions and text, **not**
the placement in `planner/gguf_plan.py`. The planner gets its own differential check (the planner fuzz: `tests/launch_plan_contract_test.py --emit-fuzz`).

The golden runs start with an empty cache folder and no environment settings (run_case clears `MOE_CACHE_*`): the state and environment paths below
are not exercised by them.

## C1 inputs

| Part | State | What |
|---|---|---|
| argv | frozen | `server MODEL --llama-server PATH [--dry-run | --plan-json] OPTIONS [-- LLAMA-SERVER OPTIONS]` |
| C1a machine facts | frozen | the fake machines' answers to the probes the golden test fakes (27 patched functions: memory, Windows commit, GPU listing, free/total VRAM, drivers, CPU cores, plugin API, stored key, default llama-server, other servers). `contract/facts/{linux,win}.v1.json`, written with `--write-facts`, drift-checked. `other_llama_servers`, `cpu_hybrid_sysfs` and `files` are fixed constants of the fake. **Not covered by the fake, listed instead:** `contract/reads.v1.json`, recorded by a tracer during every golden run (an audit hook and a recording environment): the environment names read, the files opened and folders listed (paths masked), the programs started, `shutil.which` and `os.cpu_count` calls. A change prints a drift NOTE; `--write-env` records it. The list is not everything the runs touch: checks that only stat a path (`os.path.exists`, `os.stat`), sockets, `os.spawn*`, environment names built at run time or not spelled out in bin/ and planner/, and reads made while the modules are imported are not recorded |
| C1b environment | names and parse rules recorded | `contract/env_names.v1.json`: every `MOE_CACHE_*` / `LLAMA_ARG_*` name in bin/ and planner/, and per name its `uses`: each expression that reads and parses it, exactly as Python writes it (`read: ...`, so the default, the comparison and the conversion are all there), `written` (set for llama-server), `listed: <statement>` (a name in a tuple a loop then reads), `named: <statement>` (passed on as a value), `named only in text` (a fragment from a comment or docstring, not a name the code reads: not ported). A new or dropped name fails the contract run (the Rust port must know every name); a changed use alone prints a drift NOTE (Python is the truth until cut-over); `--write-env` records both. Each Rust slice that reads a name ports its listed uses. Also read: XDG_CACHE_HOME, LOCALAPPDATA, HOME and the rest in `reads.v1.json` |
| C1c state tree | defined (the list here; its checks are to come) | the files a plan reads: load records, learned room ceilings and overheads, profiles/*.usage, never_list.json, models.json, plan files, install.json / .installed (own_cache), the GGUF tensor cache. The goldens run with none of them |
| C1d llama-server texts | defined | the real `--help`, `--version` and `--list-devices` output per supported llama.cpp pin and backend (CUDA, Vulkan, CPU; Linux and Windows), as a corpus; parity runs over the corpus, not only the two strings the goldens fake. The corpus is `contract/llama_texts/corpus.v1.json`: real Linux texts (CUDA and Vulkan builds of b13565 and one distribution build, on our test laptop) and the listings the tests use (marked hand-written); the Windows texts and a CPU-only build are still to be captured |
| C1e Windows probes | defined | memory, commit and cores (kernel32), the DXGI adapters, the PDH GPU memory counters, the registry's adapter memory and driver versions: their parsers equal Python's on every OS (tests/launch_plan_contract_test.py --emit-win), the live readings equal Python's on a Windows CI runner (a software adapter, no registry display adapter); a real GPU is checked on the test PC |
| GGUF header | frozen (by the two headers) | header and tensor table only; the file size counts, the weights are never read |

## C2 plan JSON (`--plan-json`) — frozen

`LaunchPlan.to_dict()`. Schema: `contract/launch_plan.v1.schema.json`; Rust types: `crates/mc-contract` (`LaunchPlan`, `PlanFile`, `SettingRow`,
`Autotune`, `Floor`). 24 keys always present, `approx` and `floor` when those steps ran. The plan file block (`settings`) has schema 1 and one row per
decided setting `{setting, value, source, why, class}`; source is one of probe / measured / constant / user / llama. An unknown, missing or retyped key
fails both checks; the Python check also refuses four mutated plans (so it cannot pass everything).

There is no `--dry-run --json` flag: the JSON form is `--plan-json`, and the Rust binary keeps that name.

**Key order and number type (F5a).** On `--plan-json` stdout they are not part of v1 (C5 decides). In the plan file written to disk (`--plan-file`,
`<cache>/plans/port-PORT.json`) they are: Rust writes the same key order, the same int/float type per value, and the same JSON formatting as Python's
`json.dump` call there (to be checked when the state files are ported).

## C3 dry-run text — frozen

`--dry-run` prints the reasons (stdout), the Windows job-limit note, the command line (PowerShell form on Windows), then the warnings (stderr).
`dry_run_lines` equals those lines (non-empty ones, in order). A refusal prints no plan and exactly one `SystemExit: <message>` line, rc 1. Text is
compared byte for byte: 246 distinct reason/warning lines (113 templates) in the 252 runs.

**Interleaved stream (F5b).** Each bundle also records `[["out"|"err", text], ...]` in write order (Python's writes to its stdout and stderr buffers, in
process; the terminal's own merge of two pipes may differ). Rust must give the same write sequence. The Python test checks the stream's stdout part; the
Rust test checks both parts of both runs.

## C4 child-call log — recorded, not yet a parity rule

The commands the launcher runs while planning, in order. In the 252 runs they are `llama-server --help` (0-4 per dry run; 22 dry runs make no call) and `llama-server --version` once per process
(the first case's dry run, synth and twin `linux/plain_ram12`), and
the list depends on in-process memos and the case order (the bundles run each case's dry run first, as the golden test does; 2 bundles' `--plan-json`
calls differ from their dry run's). A Rust run is a fresh process per case, so C4 is defined **per fresh process**: the Rust comparison records Python one case per
process and compares that list.

## C5 equality ("field-identical") — frozen

Two outputs are field-identical when, after the path masks, their JSON values are equal: same keys (order free), same values, an integer equals a float
of the same value (24000000000 == 24e9), **a boolean never equals a number** (stricter than Python's ==, where True == 1), text byte-identical.
`field_identical` in `tests/launch_plan_contract_test.py` and `mc_contract::field_identical` are the two forms.

**Masks.** Exactly three, applied as plain string replacement to every text and plan string: the model's full path → `<MODEL>`, the case's temp
folder → `<TMP>`, the checkout root → `<HERE>`. The test proves them complete (the same case with the model and temp folder in two other folders gives
the same masked plan, for all 117 synthetic cases that give a plan) and not hiding (the same cases with the model under another file name differ).
Integers and floats compare exactly in both forms (2^53 + 1 is not 2^53.0).

**Python as the oracle.** Every bundle records the Python version that made it (3.14.10 for v1). Known places where Python and Rust differ on
the same formula, to be matched on purpose (found by the planner fuzz, not by these 252 runs): `round()` is half-to-even; `//` floors
(Rust `/` truncates for negatives); `sum()` of floats is compensated from Python 3.12; `sorted` is stable and dicts keep insertion order (no
`sort_unstable`, no HashMap iteration in output); float text is Python `repr`/`format` (`str(1.0)` = `1.0`); paths with spaces, non-ASCII, UNC and long
Windows paths, `\` vs `/` in printed text.

## What the Rust side checks today

`cargo test`: the committed samples (checked current by the Python test) and the facts files round-trip through the typed structs; four mutated plans
are refused; with `MC_BUNDLES=DIR` (from `--emit DIR`) every bundle parses, its plan round-trips field-identically and its streams hold its stdout and
stderr. Without `MC_BUNDLES` the bundle test is skipped locally and **fails when `CI` is set**. The dry-run text, the child calls and the facts are not
compared against a Rust run yet: the Rust planner does not make whole plans yet. Values typed loosely as JSON today (to be typed when the tune is ported): `approx` (in none of the 234
plans), `autotune.picked/changed/rows/total_s/budget_s/tuned_at/prompt_tokens/decode_tokens`, the `floor` lists, each setting row's `value`.

**Windows.** The test is in `tools/run_quick_tests.sh` (Linux CI); it is not in `windows.yml` yet and has not been run on Windows.

**Not done yet:** a test that `tools/set_version.sh` keeps the binary's version equal to `VERSION` (the binary reads it at build time); the crate licence
list (serde, serde_json and their dependencies: MIT or Apache-2.0, to be listed before the first release that ships the Rust binary).

## C6 behaviour traces — defined (to be built)

Runtime behaviour outside the dry run, recorded from Python against a scripted fake llama-server and replayed on Rust: the out-of-memory re-plan,
the cache fallback command, ready-time learning, the Ctrl-C ladder, exit status 128 + signal, the environment handed to the child (LD_PRELOAD ...), log
pass-through. A trace is argv, env, signals sent, exit codes, the interleaved stream.

## C7 state-file compatibility — defined

During the opt-in release and for a rollback both launchers read and write the same files (load records, room ceilings and learned overheads,
`gguf_tensors_v1.json`, XUSE profiles, plan files). Each format gets a spec and cross-read tests both ways (Python writes, Rust reads, and back).
The specs: `contract/state_files.v1.md` (every file, its writer and reader, path rule, format, write method and damaged-file rule). Cross-read both ways
in CI so far: `gguf_tensors_v1.json` (the Rust parity test reads Python's file and writes its own entry; `--read-back-gguf` has Python read that back).

## Cut-over

Python stays the truth until the Rust launcher gives Python's answer on every contract item above (C1 to C7). A Python change to the plan shape changes the schema here in the same
branch (version 2 and a line below).

Scope (owner 2027-01-02): the Rust binary is meant for the launch commands (server, project, launch, check, doctor, connect, key, room, models, on-demand, update,
`--version`). The GUI and the dev tools (bench, ingest, pick, learn, pack, diffusion, migrate) keep planning through Python, so the Python plan path stays live
after cut-over, and this contract stays the parity gate for good.

## Change log

| Version | Date | Change |
|---|---|---|
| 1 (net helpers) | 2027-01-02 | the fuzz emit gains a `net` part (bin/mcinc_net.py split_equals_flags, flag_positions, arg_after; LLAMA_VALUE_FLAGS; bin/njae_env.py message_names and PATCH_READ), compared with the Rust `mc-plan` net module in the same run and left out of the FUZZ_SHA hash; plan shape, runs and rules unchanged |
| 1 (env names) | 2026-12-31 | `env_names.v1.json` recorded again (MOE_CACHE_GPU_OTHERS_MIB added; new uses of six names); a new or dropped name now fails the run, a changed use stays a NOTE |
| 1 (re-based) | 2026-12-29 | the Rust port's target: the 268 runs at experimental 874184649f18 (4 option sets added on the Python side since 91042e91; plan shape and the rules above unchanged). The count is pinned in `tests/launch_plan_contract_test.py` (EXPECTED_RUNS), which fails on any other. Counts in `_manifest.json`; the GGUF reader fixtures and their oracle (`--emit-gguf`, `tests/gguf_build.py`) added for the reader port |
| 1 (re-frozen) | 2026-12-30 | the same 268 runs at the v0.4.0 tag (32b7e018), merged in: printed text and environment names in messages changed (the new name prefix), plan shape, run count and the rules above unchanged |
| 1 | 2026-12-25 | frozen from the 252 runs at experimental 91042e91; review fixes (env names, interleaved stream, dry-run tied to goldens, masks test, bool rule, oracle version); second review fixes: C4 per fresh process, dry-run checks on every run, facts +2, env names only and a drift note, all synthetic cases in the mask test, samples checked current, exact int/float compare in Rust |
