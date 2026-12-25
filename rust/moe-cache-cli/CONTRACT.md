# Launch-plan contract v1

What a launcher run takes in and gives out, frozen 2026-12-25 from the golden runs (LAUNCHER-1747 A.1). The Python launcher (`bin/moe_cache.py`) is the
source of truth; this Rust workspace must match it under these rules. Checked by `tests/launch_plan_contract_test.py` (Python side) and `cargo test`
(Rust side).

## The runs it is frozen on

`tests/launch_plan_test.py` has 63 option sets (CASES) × 2 fake machines (MACHINES: a Linux laptop with an 8 GB NVIDIA card, a Windows PC with a 16 GB
AMD card) = 126 runs per GGUF header. Two headers are compared in CI: the synthetic 18 GB MoE (`tests/launch_plan_golden_synth.json`) and the
Qwen3.6-35B-A3B-UD-IQ3_XXS header twin (`tests/twin35b.py`, `tests/launch_plan_golden.json`). So the contract covers **252 runs**: 234 give a plan,
18 are refusals (no plan, rc 1, one `SystemExit:` line).

The golden test fakes the planner's answer (`PLANNER_ANSWER`), so these runs fix the launcher's decisions and text, **not** the placement in
`planner/gguf_plan.py`. The planner gets its own parity grid (track plan, A.2d).

## C1 inputs

| Input | What |
|---|---|
| argv | `server MODEL --llama-server PATH [--dry-run | --plan-json] OPTIONS [-- LLAMA-SERVER OPTIONS]` |
| C1a machine facts | every answer the plan path asks the machine: memory, Windows commit, GPU listing (`llama-server --list-devices` text), free/total VRAM, drivers, CPU cores, plugin API, `llama-server --help` text, other servers running. Files: `contract/facts/{linux,win}.v1.json`, generated from the fake machines (`--write-facts`) and drift-checked |
| GGUF header | the model file's header and tensor table only; the size of the file counts, the weights are never read |

## C2 plan JSON (`--plan-json`)

`LaunchPlan.to_dict()`. Schema: `contract/launch_plan.v1.schema.json`; Rust types: `crates/mc-contract` (`LaunchPlan`, `PlanFile`, `SettingRow`,
`Autotune`, `Floor`). 24 keys always present, `approx` and `floor` when those steps ran. The plan file block (`settings`) has schema 1 and one row
per decided setting `{setting, value, source, why, class}`; source is one of probe / measured / constant / user / llama. An unknown, missing or
retyped key fails both checks.

There is no `--dry-run --json` flag: the JSON form is `--plan-json`, and the Rust binary keeps that name.

## C3 dry-run text

`--dry-run` prints the reasons (stdout), the Windows job-limit note, the command line (PowerShell form on Windows), then the warnings (stderr).
`dry_run_lines` in the plan equals those lines (non-empty ones, in order). A refusal prints no plan and exactly one `SystemExit: <message>` line, rc 1.
Text is compared byte for byte: 246 distinct reason/warning lines (113 templates) appear in the 252 runs.

## C4 child-call log

The commands the launcher runs while planning, in order (in the golden runs: `llama-server --help`, `llama-server --version`). Part of each golden record.

## C5 equality ("field-identical")

Two outputs are field-identical when, after the same path masks (`<MODEL>`, `<TMP>`, `<HERE>`), their JSON values are equal: same keys (order free),
same values, an integer equals a float of the same value (24000000000 == 24e9, as Python's `json.loads(a) == json.loads(b)`), **a boolean never equals
a number** (stricter than Python, where True == 1), text byte-identical. `mc_contract::field_identical` is the Rust form.

## Cut-over

Python stays the truth until every item of the track plan's cut-over rule holds (parity 252/252 and the planner grid on two batches in a row, probe
agreement on four machines, the subcommands' tests, one opt-in release, his yes). A Python change to the plan shape changes the schema here in the
same branch (version 2 and a line below).

## Change log

| Version | Date | Change |
|---|---|---|
| 1 | 2026-12-25 | frozen from the 252 runs at experimental 91042e91 |
