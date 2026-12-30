# Share your numbers

The report carries the full benchmark record (VRAM, RAM, CPU, settings, versions; fields and recipes in [BENCHMARK_TEMPLATE.md](../reference/benchmark-template.md)). Anything the machine could not tell is written `not recorded`.

One command measures stock llama.cpp and njae on your machine and writes a report you paste into a GitHub issue. It takes 5-20 minutes, only
measures (the report itself downloads, uploads and changes nothing; you need a model file, see "Get a model" in the README), and the report holds no prompts, answers, user name, host name or folder names.

**No command line?** Use the control page (Windows: double-click `moe-cache.bat`): select the model in the list, open the **Benchmark** card and press
**Share my numbers**. It does the steps below for you, shows the report in a box with **Copy** and **Open the issue page**, and uploads nothing.

## Windows (10 / 11)

| Step | What to do |
|---|---|
| 1 | **llama.cpp**: included in the kit from v0.3.3 (`llama\` folder, Vulkan). Older kit or another GPU backend: from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), `llama-bNNNNN-bin-win-vulkan-x64.zip` for AMD, Intel and most NVIDIA cards (CI tests b12207, b12651, b12969 and b13565, the kits' pin; newer should work). AMD: use Vulkan, not HIP (HIP was slower on the test PC). NVIDIA: the CUDA zip should work but is untested on Windows. Unzip it to `C:\llama` |
| 2 | **Python 3.8 or newer** (tick "Add python.exe to PATH") and the **njae kit**: right-click the zip > Properties > Unblock, then unzip it |
| 3 | **A model bigger than your RAM.** When the model fits, the launcher runs stock llama.cpp and the report would only say so. `python bin\moe_cache.py pick` suggests one for your machine and prints the download command (`pip install -U huggingface_hub` first); the README has the table. Models are 20-120 GB: keep the size plus about 10 GB of disk free |
| 4 | **Leave the PC alone while it runs**: close the browser and games (they hold GPU memory and slow long prompts), plug in a laptop, no other big program |
| 5 | `python bin\moe_cache.py doctor D:\models\MODEL.gguf` and fix what it lists (AMD: driver 32.0.32015.7029 or newer) |
| 6 | `python bin\moe_cache.py bench-report D:\models\MODEL.gguf --flush-from D:\other-big-files` (no folder of other big files? leave `--flush-from` out; the report then says WARM) |
| 7 | Open a [Benchmark report issue](https://github.com/IbrahimSiddiqui007/moe-cache/issues/new?template=benchmark_report.yml), paste the `moe-cache-report-....md` file, tick the privacy box |

`--flush-from` names a folder with other big files (other models, videos, about as much as your RAM). Reading them pushes the model out of
Windows' file cache, so stock and njae both start cold, as in the README tables. Without it the report says **WARM**: still useful, but not
comparable with the README rows.

## Fair stock-vs-plugin timings on Windows: empty the file cache first

Stock llama-server reads the model through Windows' file cache, so a run after another run of the same model finds it in RAM. The file-view cache uses the same file cache (its evicted pages stay there, which is why a warm restart answers sooner than stock). So a run right after another run of the same model is warm for both; timing one side warm and the other cold compares two different things. Before **every** timed run (stock and plugin alike) push the model out of the cache by reading other big files (`bench-report --flush-from` does this for you):

```
powershell -ExecutionPolicy Bypass -File tools\win_flush_cache.ps1 -Target D:\models\model.gguf -Other D:\models\other1.gguf,E:\old-models
```

It reads other files (files of 100 MB or more in a folder, searched recursively) for 1.15x the machine's RAM, skips the target, and prints GB read and seconds (about 100 GB in 40 s on our test PC, one run). No admin rights; it only reads, never writes or deletes. It needs other big files totalling more than your RAM: if they are fewer it says so and exits with 1. For an A B B A series call it between runs.

## Linux

`./install.sh` (or your own llama.cpp built with `-DBUILD_SHARED_LIBS=ON`), then `python3 bin/moe_cache.py doctor MODEL.gguf` and
`bin/moe-cache-bench-report MODEL.gguf`. The cold start needs nothing extra on Linux (no root, no systemd-run).

## What the report says

| Line | Meaning |
|---|---|
| decode tok/s | answer speed (128 tokens, greedy); the main number |
| prompt tok/s | how fast a ~2000-token prompt is read (agents and long documents depend on it) |
| time to first token | wait before the answer starts |
| cache hit rate | share of experts found in RAM; the rest were read from the drive |
| tokens IDENTICAL / DIFFERENT / not judged | whether stock and njae wrote the same answer. By default both run their default plans with drafting off, and the answer is compared only where the two plans match in the settings the report lists; otherwise it says "not judged". `--exact` runs both arms with every speed feature off on one plan, always compares, and its speeds are not the default's. DIFFERENT can be normal when the two used different GPU/CPU splits (both plans are in the report); report it anyway |
| COLD / WARM | whether the model was pushed out of the file cache before each run |
| Details / Record (JSON) | the benchmark card's four lines (expert layers, context, VRAM and RAM peaks, CPU, versions) and the whole record; `not recorded` marks what this machine could not read |
| Backend | the GPU backend of your llama.cpp (Vulkan, CUDA, ROCm, CPU only); please correct it in the issue if it says UNKNOWN |

The runs go stock, njae, njae, stock (`--pairs 2` repeats that), so both sides see the same warm-up. Coding agents (OpenCode, Hermes, Claude Code): add `--scenario agent` for a 3-turn conversation with 5 s pauses (a tool running); the report then shows
the wait for the first token of every turn. Options: `--ram GB` (cache size),
`--ctx`, `--tokens`, `--prompt-tokens`, `--fast` (measures an approximate mode; identity is then n/a), `--exact` (both arms with every speed feature off: judges identity, the speeds are not the default's), `--force-plugin` (measure a model that fits).

**Fair comparison and Long chat (control page).** The Benchmark card has a **Fair comparison** button (cold start, stock njae njae stock, two pairs; same as `--pairs 2`),
a **ready-to-measure** panel above it (model against RAM, free disk, battery, other big programs, power plan, temperature, minutes to expect) and every report ends its
header with a **Verdict**: a difference under 10 %, or inside the spread of the runs themselves, is "within noise: do not claim". **Long chat (recommended)** is
`--chat`: each run plays one real multi-turn conversation filled to a long context (16k up to 20 GB of RAM, 32k up to 28 GB, else 65k; `--ctx` overrides), the method the
published numbers use (see [CONVERSATION_BENCH.md](../reference/conversation-bench.md)). It takes 30-120 minutes per pair on a big model; `--max-turns 6` makes a trial. Besides the report
it writes `...record.json` with every turn (the report itself holds the record without the per-turn lists: an issue takes 65,000 characters); `python bin/moe_cache.py bench-record ingest FILE.record.json`
adds it to `benchmarks/`.

**Results, memory-limit test, presets (control page).** **Results** opens charts of your own reports and of the board's runs (`benchmarks/runs/`): speed bars with the njae / stock ratio,
speed by conversation depth, expert cache hit rate, turn by turn, GPU and RAM peaks, and a per-turn table with the logical expert bytes per answered token; click a legend entry to hide a series. The charts use
the page's colours in both themes. On Linux with a user systemd, **Test as a smaller machine** (or `bench-report --limit-gb 16`) runs both arms inside a hard memory limit with no swap, so a 64 GB
machine can show what a 16 or 32 GB machine would do; the report says **EMULATED** above the result and in the record (`conditions.memory_limit`). It is not a real smaller computer: the limit counts
the model's file cache like RAM does, but the drive and CPU are yours. Windows has no such limit for the file cache. The panel above the buttons suggests settings for your RAM (16 GB class: a smaller MoE, 16k;
32 GB: Flash-Next Q2_0, 65k; 64 GB and more: take a bigger model or test as 32 GB) and **Use** applies them.

**Before you share, and after.** The report box says exactly what was removed from the text (home folder, user and host name, folder paths, with counts); what is in the box is what **Copy**
copies. **Copy image** (or **Save image**) draws a small result card from the record in the page, in the page's colours: model, machine, four numbers, the verdict, nothing else. When
you open the issue, a check comments within a minute: "Record check: valid" with the row the board would show for your numbers, or what is wrong with the record (it reads the JSON block as
text and runs nothing). The maintainer adds a valid record with `python bin/moe_cache.py bench-record ingest-issue NUMBER` (it lands in `benchmarks/runs/` as `DATE_community-NUMBER_ID.json`;
claims on the board stay hand-made).

## bench-pack: a benchmark spec for a tester

`njae bench-pack SPEC.json --model MODEL.gguf --out DIR` runs the arms of a small JSON spec on your machine and writes one zip into `DIR`: `results.json`, `report.md`, `machine.json`, `spec.json` and the log of every server start (your home folder and the user and host names of three or more characters are removed from every line; shorter names stay). It opens no port to the network (the servers listen on this computer only, and a plan or `LLAMA_ARG_HOST` that says otherwise is refused), uploads nothing (you send the zip yourself) and writes only its zip into `DIR` (the launcher it starts keeps its usual files, such as its caches and the stored key, where it always does). Names are removed as `bench-report` removes them; a user or host name shorter than three characters, and the Windows domain name, are not, so look through the zip before you send it. Drafting is off on every arm. `--check` only checks the spec and prints what would run.

The spec accepts only the keys below; anything else is refused with the key's name, and there is no field for command-line flags or paths.

| Key | Where | Values | Default |
|---|---|---|---|
| `arms` | top | 1 to 6 arms | required |
| `name` | arm | 1 to 16 letters, digits, `-` or `_` | required, each different |
| `engine` | arm | `default` (the launcher's own pick) or `stock` (plain llama.cpp) | `default` |
| `exact` | arm | `true`: the launcher's `--exact --no-long-prompt` plan; the exact arms are checked for byte identity | `false` |
| `ctx`, `ram_gb` | arm or top | context 2048 to 262144; GB the server may use, 1 to 1024 | 8192; what is free |
| `scenario` | top | `answer` (a long prompt and a greedy answer), `agent` (3 turns), `chat` (a long conversation, 30 to 120 minutes) | `answer` |
| `tokens`, `prompt_tokens`, `pairs`, `max_turns`, `label`, `schema` | top | answer length 16 to 512; prompt 256 to 32768; pairs 1 to 3; chat turns 0 to 200 (0 = fill the context); a label of 1 to 40 letters, digits, space, `.`, `-`, `_`; `1` | 128; 2000; 1; 0; none; 1 |

```json
{"label": "my box", "arms": [{"name": "A"}, {"name": "B", "engine": "stock"}, {"name": "X", "exact": true}], "pairs": 1}
```

The arms run mirrored (A B X X B A), so every arm runs twice per pair. Two runs of one arm more than 5 % apart in decode or prompt speed make that arm **VOID** in the report. The file cache is not flushed (the report says WARM). The numbers are your own measurement on one machine, not a published claim.

Answers look wrong, loop, or the speed is far from the README? See [TROUBLESHOOTING.md](troubleshooting.md) before you open an issue.
