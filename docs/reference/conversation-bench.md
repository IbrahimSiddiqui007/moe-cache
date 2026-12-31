# Conversation benchmark: a long chat that fills the context

One 32k prompt, or a chat at 8k context, does not show what a user sees in a long coding or agent session. There the model reads a history that grows turn
after turn: most of it comes back from the server's prompt cache, but every new paste (a file, a log, a diff) still has to be read, and every answer is
decoded at a deeper and deeper position. `tools/conversation_bench.py` plays such a session against a running `llama-server` and records what happened turn
by turn. It is a measuring tool: nothing in this page is a measured result. Numbers go into this file only after a run has been recorded.

## What one run does

- A fixed script of user turns, built from a seed (default 42): small follow-up questions, code pastes, tool-output-like logs and a few big pastes. The same
  seed gives the same conversation every time, so stock and njae read exactly the same text. `--script FILE` plays your own JSON list of messages
  instead.
- Every turn is sent with the whole history so far (system message, all earlier turns and the model's earlier answers), `cache_prompt` on (`--no-cache-prompt` sends it off, so the server re-reads the whole history every turn: a check that a deep answer is the same without the cached state, never a speed run; the record says on, OFF or mixed, and each run carries its own `cache_prompt`), temperature 0, a
  fixed `--max-tokens` per answer (default 256; 128 with `--legacy`), thinking off (and, when the model's chat template reads `reasoning_effort` instead of `enable_thinking`, as Inkling 2's does, `reasoning_effort` too: see "Thinking effort" below), and every user message ends with "Please answer in at least three full sentences." (see "Visible answers" below). The answer is appended and the next turn follows, until the next turn would not fit into the context (`--ctx`,
  default 65536; it is cut to the server's own `n_ctx` when `/props` reports one). The tool never sends a request it expects the server to refuse: before each turn it asks the server's `/tokenize` for the real size of the new user message (a characters-per-token guess only when the server has no `/tokenize`), adds the real depth of the last answer, a margin for the chat template and `--max-tokens`, and stops with `context full` when that would not fit. If the server still refuses a later turn as too big for the context (HTTP 400 "exceeds the available context size"), the run ends as `context full` too, not as an error; a refusal of the very first turn stays an error (the context is too small).
- It stops with a reason: `context full`, `max turns reached`, `script ended`, or `error: ...` (the server's answer, for example an HTTP 400).

Per turn it records: the turn number and kind, tokens added since the last answer, the depth before and after the answer, new tokens read and tokens reused
from the cache, prompt and decode tok/s (the server's own `timings`; its decode tok/s is (generated tokens - 1) / decode time, because the first token comes out of the prompt pass), time to first token, and, when it can see them, the plugin's `hits_dec` and `misses_dec`
for that turn. A value the server did not give is `null` in the run file and "not recorded" in the record.

Per depth band (a quarter of the context each, 0-16k, 16-32k, 32-48k and 48-64k at 65536): the number of turns that start in the band, prompt tok/s
(new tokens divided by prompt time, over turns that read at least 64 new tokens), decode tok/s (over turns that generated at least 16 tokens), the share of the
prompt that came from the cache, the median time to first token, and the plugin's decode hit rate.

## How the decode figure of a run is counted

The decode tok/s of a whole run and of each depth band is the sum of (generated tokens - 1) over the turns that generated at least 16 tokens, divided by the
sum of their decode times: the same basis as the server's own per-turn figure. Records made before 2026-12-31 divided the generated tokens without the
- 1, which reads about 1 % higher at 100-token answers and up to 3 % at 32-token answers; each run of a new record keeps that older figure in
`decode_tps_incl_first`, so a new run can be set beside an older stored figure on the same basis. Never compare a new `decode_tps` with an older record's
`decode_tps` directly. The record's notes name the basis, and each run writes it as `runs[].decode_basis` (`n-1`; an older record without the field is `incl-first`).

Each run also records `decode_turns` (how many turns the decode figure comes from) and `deepest_decode_turn_depth`. When every such turn lies in the first
half of the depth the run reached (the deep answers were too short), the run gets a warning that the figure is not the decode speed at the run's depth, and
a depth band with turns but no decode turn gets one too. Both warnings are written into the record's notes (`run N (arm): ...`) and into
`runs[].decode_warnings`. `--ignore-eos-from-depth N` forces full-length answers from depth N on, the same on every arm, and the record says so.

## What every run records besides the turns

The full-metrics rule: a run is only useful with its conditions. Each run in the record carries: peak VRAM, peak process RAM (working set and private
bytes), the lowest free system RAM and CPU averages and peaks (sampled during the run by the same sampler `bench-report` uses, on llama-server's process
tree: `--monitor-pid`), the load time (`--load-s`, from the server start to its first ready answer), logical expert loads (`logical_expert_gb` from the plugin counter, including warm mappings), storage reads (`/proc/<pid>/io` on Linux for either arm; on Windows the raw `PhysicalDisk` read counter of the drive holding the model, taken before and after the run: it sees memory-mapped page-ins but also other programs on that drive, and `runs[].disk_read_source` says so; the server's own `ReadTransferCount` is kept next to it in `disk_read_process_gb`, but it does not count mapped page-ins: a 1 GiB map touched on the PC showed 0.000 GB there and 1.074 GB on the drive counter), and the run's own
settings: the llama-server command line (`--command-line TEXT` or `--command-line @FILE`, with an `env A=1 ` prefix for environment variables), so ctx, `-ub`,
`--n-cpu-moe`, flash attention and KV types are stored, and the server logs (`--server-log`, repeat it for stderr and stdout: the plugin prints to stdout) for the thread count and the layer count; without a log line the layer count is the model's own GGUF `block_count`, so the GPU expert layers are worked out the same
way as in other records. A KV type that is not on the command line is the llama.cpp default f16, and the record says so. `settings.fact_sources` names where each filled value came from. The plugin's counters add per run `gpu_blocks`, `gpu_up_saved_gb` (upload bytes a held GPU copy made unnecessary) and `ssd_wait_s` (GPU upload waits for expert data, excluding executor worker waits); they are sums over the turns. The two arms can start llama-server with different layer plans, so settings are per run; the record's own settings block is taken from
the first run and a note says so. `runs[].vram_source` says whether VRAM is the server's own share or the whole card. A value that could not be read stays
"not recorded". The stock arm has no expert cache: its hit rate is written "n/a (no cache)", not left empty.

## Commands

Linux, a server that is already running (the plugin run needs `NJAE_STATS_SIGNAL=1` and its stderr in a file if you want hits and misses):

```bash
python3 tools/conversation_bench.py run --url http://127.0.0.1:8080 --arm njae --ctx 65536 --out run1.json \
    --stats-pid $(pgrep -n llama-server) --stats-log server.err.log
```

Both servers up at once (a model small enough for two copies): stock, njae, njae, stock, then the record and the tables:

```bash
python3 tools/conversation_bench.py ab --stock-url http://127.0.0.1:8081 --plugin-url http://127.0.0.1:8082 --ctx 65536 --out-dir conv1
```

Run files from separate runs, in the order they were run, into one bench record (`docs/reference/bench-record.schema.json`) and the tables:

```bash
python3 tools/conversation_bench.py assemble 1-stock.json 2-moe-cache.json 3-moe-cache.json 4-stock.json --out record.json \
    --model /models/model.gguf --llama-server /path/to/llama-server --command-line "llama-server -m ... -c 65536"
python3 tools/conversation_bench.py table record.json --turns
python3 bin/moe_cache.py bench-record ingest record.json --machine pc
```

**Linux, the whole A B B A through the launcher (`tools/conversation_bench_pair.sh`)**: the Linux twin of the PowerShell driver, for any two arms of the
launcher itself (two flags, two environments, or two checkouts of the code), one server at a time. Each arm gets its own `XDG_CACHE_HOME`, the server is
started in its own process group, `/health` is awaited, `conversation_bench.py run` plays the conversation with llama-server's pid (VRAM, RAM, CPU peaks),
an independent sampler writes `peaks-N-label.json` (whole-card VRAM peak, lowest MemAvailable), and the server is stopped with SIGTERM (SIGKILL after 40 s);
a trap does the same on SIGTERM to the driver (SIGINT is ignored in background jobs; `kill -9` of the driver cannot be trapped: a thermal wrapper that runs it in its own cgroup scope catches whatever is left; otherwise check `ps` for a llama-server). At the end `assemble` writes one record and `spread` prints the run-by-run table
and the spread between the two runs of each arm (give both arms the same arguments and `--prep`, so both start from one stored plan, and that is a rough spread, two runs per arm: A's runs 1 and 4 bracket the drift, B's 2 and 3 are adjacent; without `--prep` each arm's tuning walk adds noise it does not contain). On a laptop, run it inside a thermal wrapper if you have one (the driver does not manage heat); the commands below show a wrapper as `THERMAL_WRAPPER --`, drop it if you have none:

```bash
# two flags (same code):
THERMAL_WRAPPER -- tools/conversation_bench_pair.sh --out OUT --model M.gguf --llama-server LS --ctx 65536 \
    --args-a "" --args-b "--n-cpu-moe 24"
# two code versions (two worktrees, same flags):
THERMAL_WRAPPER -- tools/conversation_bench_pair.sh --out OUT --model M.gguf --llama-server LS --ctx 65536 \
    --root-a /path/to/worktree-old --root-b /path/to/worktree-new
```

`--prep` lets the launcher tune once per distinct setup before the arms (otherwise every arm tunes in its own empty cache); `--env-a/--env-b "K=V"` set environment per arm; `--cache-seed DIR` starts every arm from a copy of the same planner cache; `--help` lists the rest.
Test (no model): `tests/conversation_bench_pair_test.py`.

**Windows PowerShell, the whole A B B A on a PC with one model** (the PC cannot hold two servers, so the driver starts and stops one per run, flushes the
file cache before each, waits for a quiet CPU, runs the conversation and assembles the record). The first line is a short trial, the second the real run with
the Flash-Next IQ3_XXS file:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\conversation_bench_pair.ps1 -OutDir C:\bench\conv-trial -Model D:\models\Qwen3.8-Flash-Next-IQ3_XXS.gguf -Alias flash -Ram 24 -FlushOther "D:\other-models" -Ctx 8192 -MaxTurns 4
powershell -NoProfile -ExecutionPolicy Bypass -File tools\conversation_bench_pair.ps1 -OutDir C:\bench\conv -Model D:\models\Qwen3.8-Flash-Next-IQ3_XXS.gguf -Alias flash -Ram 24 -FlushOther "D:\other-models" -Ctx 65536
```

`-FlushOther` names other model files (never the one under test) that together are bigger than the RAM; `-Order "stock,mc,mc,stock"` is the default.
Outputs in `-OutDir`: one `N-kind.json` per run (every turn), `record.json`, `tables.md`, the server logs and `progress.log`. The driver was written from
`tools\agent_bench_pair.ps1` and has been run on the test PC (Windows desktop, see the records in `benchmarks/runs/`); on a new machine run the trial first.

## What the tables mean, and what they cannot say

- The side-by-side band table gives the mean over the runs of each arm. Two runs per arm is the same small sample as the other paired runs; look at the
  per-run numbers in the record before quoting a ratio.
- Prompt tok/s in a band is the speed of reading the NEW tokens of the turns that start there. A turn that mostly reuses the cache reads few new tokens, so
  it is left out below 64 new tokens; the cache share is reported next to it.
- Decode speed in a band is the speed of the answer at that depth. Answers that end early (the model writes an end-of-text token) can fall under 16 tokens
  and then do not count; `--ignore-eos` makes every answer exactly `--max-tokens` long, and thinking is off by default (`chat_template_kwargs {"enable_thinking": false}`, plus `"reasoning_effort"` for a template that reads only that, see "Thinking effort"; `--think` leaves it to the server).
- The size of the history before a turn is the server's own token count (`/tokenize`); only when the server has no `/tokenize` the driver estimates it as characters divided by 3, which is cautious: the last turns can then stop a little short of the limit.
- Texts are not compared between stock and njae here (`identical_to_baseline` is "not checked"). The conversation is the same, the answers are the
  model's own, so a different answer in turn 5 changes the history after it; use the identity tests for text.
- Hits and misses come from the plugin's own counters (`NJAE_STATS_SIGNAL=1`: SIGUSR1 on Linux, the named event `Local\moe-cache-stats-<pid>` on
  Windows). If the tool cannot reach them the columns stay empty.
- A run on a machine that is busy is not a clean run: the record carries the conditions (`--baseline`, `--other-programs`, file cache state) like every other
  record, and `docs/reference/benchmark-template.md` rules apply.

## Test

`tests/conversation_bench_test.py` runs the tool against a fake llama-server (no model): history growth, the stop at the limit, timing parsing, the band sums,
A B B A order, the plugin counters per turn and the record format. It is in `tools/run_quick_tests.sh`.

## Visible answers (changed 2026-11-07)

The first version asked for 128 tokens with the model's thinking on. The thinking block used the answer length, so many answers were empty, and from about turn 11 the model copied its own earlier one- or two-token replies: both arms (f16 and q8_0 KV, stock and njae) answered with 1-2 tokens deep in the conversation. Prompt reading was not affected (the user turns and their size are the same), but the decode speed of the deeper bands was measured over a handful of tokens and the conversation could not be used to judge meaning. The driver now defaults to thinking off, 256 tokens per answer and the answer hint on every user message; `--legacy` (`-Legacy` in `conversation_bench_pair.ps1`) restores the old settings so a run stays comparable with the v0.3.7 records, `--think`, `--no-answer-hint` and `--max-tokens` change one setting each. Every run carries `thinking`, `answer_hint` and `answer_stats` (median answer tokens, short and empty turns); when the median is under `--min-median-answer` (24 tokens) or more than a quarter of the turns have no visible answer, the log and the run say WARNING. A record made with the new defaults says "thinking off, answer hint on" in its sampler line.

Records made before this change (n_predict 128, thinking on): the v0.3.7 conversation records of 2026-11-05 and our test PC's overnight conversation runs of 2026-11-06/07 . Their prompt numbers stand; their decode numbers per depth band rest on short answers from turn 11 on and are not to be quoted as "decode at 60k" without that caveat. They were re-measured with the new defaults on 2026-11-08 and the old figures are withdrawn.

### Finding the cause of short answers

Every turn of a run now keeps `answer_head` (the first 400 characters of the visible answer), `finish_reason` and `reasoning_chars`, and `answer_stats` also says where the first short answer came in (`first_short_turn`), how likely a short answer is after a short one and after a long one (`p_short_after_short`, `p_short_after_long`: a large gap means the model is copying its own history), the median answer by kind of user turn and the finish reasons. Switches that change one suspect at a time: `--system neutral` (the system message without "Answer briefly."; any other text is used as given), `--hint TEXT` (another sentence instead of the default one), `--temperature F` (default 0, greedy), `--empty-marker TEXT` (what goes into the history for an answer with no visible text; the default is "(no visible answer)", '' stores an empty answer), `--no-keep-answers` (do not save the answer text). One daytime run on our test PC (`70_conv_cause`) ran five of these combinations on one model.

## Thinking effort

Some chat templates ignore `enable_thinking` and read `reasoning_effort` instead. Inkling 2's template does this, with a default effort of 0.9, so "thinking off" never was off: on the 12-06 Inkling replays the thinking used the whole `--max-tokens` on 3 to 6 of 6 turns and the visible answer was empty.

- The bench reads the template and its effort levels from the server's `/props` (`chat_template`, `chat_template_caps.reasoning_effort_levels`). When the template reads `reasoning_effort` and not `enable_thinking`, and the server lists `none` among its levels, thinking off also sends `"reasoning_effort": "none"`. A template that does not list `none` gets nothing extra (some templates raise on it).
- `--reasoning-effort VALUE` sends that value as given (a number such as `0.2` is sent as a number) whenever the template reads `reasoning_effort`; `''` never sends one. A value that is not usable (`nan`, `inf`) is refused before the first turn; a value that is not sent (thinking left on, or a template that does not read it) is named in a warning.
- Effort `none` shortens the thinking but does not switch it off on Inkling 2 (laptop screen, IQ4_XS, 3 short prompts and one 32k prompt, n=1 each, forecast): give answers enough `--max-tokens`.
- The sampler line of a record says what was sent: `thinking off, reasoning_effort none sent, answer hint on` when an effort was sent; a run that sent none keeps the old text (`thinking off, answer hint on`), so it compares with older records. Older Inkling runs ran with the template's default effort (the raw records of the Inkling runs inkabba_20261206 and ink128abba_20261206 are kept outside this repository).
- **Thinking really off (v0.3.10).** Inkling 2's own template cannot turn thinking off at all: effort `none` only writes "Thinking effort level: 0", and llama.cpp's Inkling handler (b12969) ignores `enable_thinking`. On the launcher's default path (not `--exact`, not `--stock`, no template of your own after `--` or in `LLAMA_ARG_CHAT_TEMPLATE[_FILE]`, Jinja not turned off by `--no-jinja` / `LLAMA_ARG_JINJA=off`, and a model file without a separate tool-use template) llama-server gets a copy of the model's template that opens the answer as a text block when a request turns thinking off. Which controls do that:
  - top-level `"reasoning_effort": "none"` (the word; a number at the top level is not read by llama-server b12969, so `0` there leaves thinking on);
  - `chat_template_kwargs` `{"enable_thinking": false}`, or `{"reasoning_effort": "none"}` or `0`;
  - `--reasoning off` after `--` (the server default; a request's own `chat_template_kwargs` `enable_thinking: true` turns it back on for that request);
  - within one request, any of these wins over an "on" setting next to it.
  Not covered: requests that declare tools are left as the model's own template (with the text opener the model stopped calling tools in a laptop check), so they keep thinking; a continued (prefilled) assistant message is rendered by llama.cpp as before; the model can still open a thinking block after its text (that text comes back as reasoning). Checked live only with Inkling 2 Mini (laptop, n=1 per request, forecast); another Inkling template gets the copy as "assumed" and the start line says so. With thinking on the prompt is the model's own, byte for byte.
  The copy still reads `reasoning_effort`, so the bench sends `enable_thinking: false` and `reasoning_effort: "none"` to it, as a client would.
- Every empty answer is a WARNING now (it was only past a quarter of the turns) and is named on its own turn line (`EMPTY ANSWER`); "the token cap ran out inside the thinking" is said only when `finish_reason` is `length` (`answer_stats.cap_in_thinking_turns`). With thinking off, a turn that still returns thinking (the reasoning field, or a thinking mark such as `<think>` inside the visible answer) is named (`THINKING NOT OFF`) and counted in `answer_stats.thinking_not_off_turns`. A failed request is kept out of these counts (`answer_stats.error_turns`; the run's stop reason names it). The band table's note and each run entry of the record carry `empty_turns` and `thinking_not_off_turns`.
- `answer_stats.thinking_only_turns` counts the turns with no visible answer and some reasoning text (the token cap ran out inside the thinking); the band table's note gives it per run, the empty-answer warning names it, and each run entry of the record carries `thinking_only_turns` and `reasoning_effort_sent`.
