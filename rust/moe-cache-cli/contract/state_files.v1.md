# State files: contract v1, C7

Every file the Python launcher and planner keep between runs, read from the Python code at the v0.4.0 tag: who writes and reads it, where it
lives, its format, how it is written, and what a reader does with a damaged, old or missing file. During the opt-in release and for a rollback both
launchers share these files, so the Rust port keeps each format as written here; the slice that ports a file checks its entry again at the source
and adds cross-read tests both ways (Python writes, Rust reads, and back). Done so far: `gguf_tensors_v1.json` (the GGUF reader's tensor table
cache), both ways in CI. Where an entry says "inferred", it was read from the surrounding code, not stated there.

## 0. Common rules

### 0.1 The cache dir (CACHE_DIR)
- bin/moe_cache.py:193: `CACHE_DIR = <XDG_CACHE_HOME or own_cache_base() or ~/.cache> / "moe-cache"`. `DEFAULT_CACHE_DIR` = the same value at import (:194).
- `own_cache_base()` (bin/moe_cache.py:162-189) is read before the `moe-cache` leaf is appended, so an own-prefix install gives `<prefix>/cache/moe-cache` (Linux) and `<root>\cache\moe-cache` (Windows). It is not `<prefix>/cache`.
  - Linux: the kit dir's parent must be named `versions`, and `<prefix>/.installed` must hold a line `own_cache=1`.
  - Windows: the kit dir must be named `kit`, and `<root>/install.json` must have `"own_cache": true`. It is read as utf-8-sig.
  - Anything unreadable gives None, so `~/.cache` is used.
- XDG_CACHE_HOME wins over own_cache. Windows also uses `~/.cache/moe-cache` here, because there is no LOCALAPPDATA step in this rule.
- Planner modules that run without the launcher use a different fallback. They find the launcher's CACHE_DIR through `sys.modules["moe_cache"|"__main__"]` (planner/gguf_plan.py:88-98, bin/moe_cache_fetch.py:cache_dir).
  - gguf_tensors_v1.json (:107-113): XDG, else on Windows `%LOCALAPPDATA%\moe-cache` (or `~\moe-cache`), else `~/.cache/moe-cache`.
  - fit-params-cache.json (:1616): XDG, else `~/.cache/moe-cache` on every OS. There is no LOCALAPPDATA step.
  - So the two planner fallbacks differ on Windows. This matters only when the planner runs outside the launcher.
- Env aliases: bin/njae_env.py. `NJAE_X` is copied to `MOE_CACHE_X` at start-up (NJAE wins). All env names below are the MOE_CACHE_ spelling the code reads.

### 0.2 Atomic-write idioms
Most files: write `<final>.<pid>.tmp` in the same folder, then `os.replace`. Exceptions are listed per file.
- A pid-only tmp name races between threads of one process. load_record and fit-cache add `.<thread id>`.
- plan files use the fixed name `<path>.tmp`.
- Some files are written in place with no tmp (approx stamp, server pid files, on-demand log). See each entry.

### 0.3 JSON format of the writers (matters for byte-exact sharing)
- All use Python's default `ensure_ascii=True`, so non-ASCII becomes `\uXXXX`.
- No `sort_keys` anywhere in persisted files except hashed keys (autotune key_of, probe cache_key).
- Dict insertion order is part of the format wherever eviction is "oldest first" (loads.json, fit cache, ls_version, gguf cache, verified_sha256, probe-cache). A Rust port must keep insertion order (an ordered map) and must move a re-saved key to the END (pop, then reinsert).
- `json.dump(..., indent=1)`: loads.json, gpu_room.json, measured/*.json, autotune/*.json, plans/*.json (the plan file also gets a trailing "\n"), ui.json.
- Compact default separators `", "` and `": "`: probe-cache, ls_version, vk-raw-order, engine_fit, drive-kind, start-check, verified_sha256, hermes-connected, ui-chats, node notes.
- `separators=(",", ":")`: gguf_tensors_v1.json only (planner/gguf_plan.py:155).
- Key strings built with `json.dumps(list)` use the default `", "` separators. Examples: `["gpu", "build", "model", true]` in loads.json, and the fit-cache key.

### 0.4 Reader policy (common pattern)
- Missing, unreadable or invalid JSON is treated as empty or a cache miss. Nothing raises, and the file is silently rewritten at the next save.
- Exception: ui.json. `mcmod_pick_fit.py:_backup_damaged` (:348-362) copies a non-object file to `ui.json.bad` before replacing it.
- Old-version handling differs per file (see each entry). The common model is "wrong version means ignore", with no migration.

### 0.5 Env switches that gate persistence

| Env | Effect | Evidence |
|---|---|---|
| `MOE_CACHE_LOAD_RECORD=0` | load recorder off (no read or write of loads.json) | bin/mcinc_loopfloor.py:999-1000; also turns off the gguf cache (planner/gguf_plan.py:104) |
| `MOE_CACHE_GGUF_CACHE=0` | gguf_tensors_v1.json off (words 0/off/false/no) | planner/gguf_plan.py:85,101 |
| `MOE_CACHE_REAL_ROOM=1` | opt-in for gpu_room.json learning and measured/*.json; `MOE_CACHE_LEARN_ROOM=0` turns it off again | planner/real_room.py:254 (enabled()) |
| `MOE_CACHE_FIT_CACHE=<path>` | moves fit-params-cache.json | planner/gguf_plan.py:1616 |
| `MOE_CACHE_FIT_PARAMS=<path>` | names the llama-fit-params tool | planner/gguf_plan.py:1600 |
| `MOE_CACHE_OTHER_BUILD_FIT=0` | turns the fit-figure rule off | planner/load_record.py:476-479 |
| `MOE_CACHE_LS_VERSION_CACHE=0` | ls_version cache off | bin/mcinc_lsbuild.py:101 |
| `MOE_CACHE_START_CHECK` / `MOE_CACHE_PROBE` = 0/off/false/no | start check off, so start-check.json is not used | bin/moe_cache_probe.py:applies |
| `MOE_CACHE_SLOT_SAVE_DAYS` | slot-save pruning age (0/off/no/false disables) | bin/mcinc_warm.py:402-414 |
| `MOE_CACHE_PEERS` | peers folder, set by launcher when `--peers` | bin/mcinc_stages1.py:711 |
| `GGML_VK_PIPELINE_CACHE_DIR` | user override of the Vulkan pipeline cache folder | bin/mcinc_stages1.py:491 |
| `MOE_CACHE_DEBUG` | verbose plan-file removal | bin/moe_cache_planfile.py:remove |

---

## 1. Files that matter most for the plan (the sharing set)

### 1.1 loads.json: load records, compute buffers, overheads, edges
- Writers and readers
  - Module: planner/load_record.py.
  - `_write` (:817-824), the one writer. Callers: `save` (:1117), `save_served_oom` (:793), `save_cache_fail` (:827), `save_cache_ok` (:853), `save_ready_gap` (:1095), `store_fit` (:1173).
  - Every writer does read, modify, write inside `_store_lock`.
  - Reader: `_read` (:379-390). Lookups: `lookup` (:528), `lookup_edge` (:757), `lookup_cache_fail` (:875), `stored_fit` (:1162), `explain_miss` (:688), `engine_gap` (:503).
  - Recorder (:1188) collects the llama-server log and calls `save`. It runs at "model loaded" and again at exit.
  - Callers in bin/: mcinc_loadrec.py:259-310 (builds the Recorder), mcinc_loads.py:10-65 (lookup), mcinc_rules.py:564, mcinc_warm.py:100.
- Path: `<CACHE_DIR>/loads.json` (FILE_NAME :39), plus a lock file `loads.json.lock` (:57-87). Off with `MOE_CACHE_LOAD_RECORD=0`.
  - `mcinc_loads.py:13` returns "no load recorded yet" when the file does not exist.
- Format
  - Top level: `{"schema": 1, "weights": {}, "buffers": {}, "overhead": {}, "drafts": {}, "edges": {}, "cachefail": {}, "served": {}}`. `SCHEMA = 1` (:40); the kinds are `KINDS` (:41).
  - Each kind is an object mapping a key string to an entry object.
  - Key string: `json.dumps(list(parts))` (:393-394). The key lists are below.
  - Key parts, by kind (the doc block is at :18-33):

| Kind | Key list | Entry fields |
|---|---|---|
| weights | `[machine, build, model, mtp(bool)]` | `non_expert_mib` (float, 1 decimal), `at` |
| buffers | `[machine, build, model, ctx(int), ub(int), kvname]` | see below |
| overhead | `[machine, build, engine, mtp(bool), free_source]` | `gap_mib` (the plan value), `at`, `how` ("ready" or "exit"), `recent` (list of `[value, at, how]`, max 8), `free_source` |
| drafts | same key as buffers | `draft_mib`, `draft_ub`, `at`, `parse` (3), optional `shared_compute_mib` |
| edges | `[machine, build, model, ctx, ub, kv, engine, mtp]` | `fail_ncmoe` (int), `free_mib` (int or null), `at` |
| served | same key as edges | `fail_ncmoe`, `at`, optional `draft_ub` |
| cachefail | `[machine, build, model, ctx, kv, engine]` | `fail_mib` (int), `free_mib`, `fails` (int), `ok_mib` (int or null), `at` |

  - `buffers` entry in full:
    - Fields: `at`; `compute_mib`, `compute_mib_at`, `compute_mib_recent`; `context_mib`, `context_mib_at`, `context_mib_recent`; `loads` (int).
    - Provenance fields: `base`, `engine`, `mtp`, `fa`, `patches` (sorted list).
    - Optional fit fields: `fit_mib` (float, 1 decimal), `fit_recipe`.
    - Per-engine part: `by_engine`: `{"plugin": {...}, "stock": {...}}`, each holding the same fields. The top-level fields repeat the engine that loaded last (keep_largest_buffers_by_engine :983-996).
    - `<field>_recent` is `[[value, at], ...]`, max `BUFFER_WINDOW` = 8 (:966). The plan uses the max of the window (keep_largest_buffers :999-1019).
  - Value strings:
    - `machine` is `gpu_identity()` (planner/gguf_plan.py:1646-1675):
      - `"nvidia:" + ";".join(f"{name}, {driver}" ...)`, from nvidia-smi.
      - Else `"drm:" + ",".join("<vendor>:<device>" per /sys/class/drm/card*/device) + ";" + drm_driver_version()` (:1131-1160, kernel driver names + module version, else `kernel <uname -r>`).
      - Else "", and then nothing is recorded or looked up. Windows adds nothing: inferred, since the code reads the Linux sysfs only. On Windows with no nvidia-smi the id is "" (inferred).
    - `build` is `build_id(llama_server)` (:317-335): sha256 (16 hex) of `json.dumps([basename(exe), content_id(exe), then for each sorted file next to it whose lowercase name starts with libllama/libggml/llama/ggml and contains .so/.dll/.dylib: name, content_id])`, with default dumps separators.
    - `content_id` (:351-372): sha256 hex[:16]. Whole file up to 256 MiB. Larger files hash `str(size)` plus samples: 4 MiB at offset 0 and at max(0, size-4 MiB), and 1 MiB at size*i//8 for i = 1..7.
    - `model` is `model_id` (:338-343): `f"{basename}:{size}:{content_id}"`.
    - `kvname` (:397-409): "f16/f16" for no or False; "q8_0/q8_0" for True; "K/V" for a pair; "x/x" for a string.
    - `engine` is "plugin" or "stock". `free_source` is e.g. "nvidia-smi", "nvidia-smi-free", "amd-sysfs", or None (JSON null).
    - `ub` is the micro-batch that really ran (`at_ub`) and `kv` the type that really ran (`at_kv`), not what was asked (:884-930, entries()).
    - The `at` format everywhere is local time `"%Y-%m-%d %H:%M"` (time.strftime).
- Ordering and caps
  - `KEEP = 400` newest per kind (:36). A save does `pop(key)`, reinserts at the end, then drops `list(d[kind])[:-KEEP]`.
  - `BUFFER_WINDOW = 8`.
  - Edge and cachefail age out at `EDGE_MAX_AGE_DAYS = 30` at read time only. Aged entries are not deleted, they are ignored by lookup.
  - Time compare: `time.mktime(time.strptime(at, "%Y-%m-%d %H:%M"))`, local time zone (:766-768).
- Atomic write: `<p>.<pid>.<threadid>.tmp`, opened with `os.open(..., O_WRONLY|O_CREAT|O_TRUNC, 0o600)`, `json.dump(d, f, indent=1)`, `os.replace` (:817-824). There is no fsync and no trailing newline.
- Reader policy
  - Unreadable or invalid JSON, or `schema != 1`: an empty store with all seven kinds (:379-390). The bad file is overwritten at the next save, so there is no migration and old data is dropped.
  - Entries missing fields are skipped per lookup, with type checks `isinstance(x, (int, float))`.
  - Old stores are partly understood: a `buffers` entry with no `by_engine` is treated as a single legacy load (:567-571). A drafts entry with `parse < 3` is ignored (:644-646). Entries with no `fa` or `base` are skipped by the other-build fallback.
  - The sections `lookup` scans without an exact key (other-build and other-KV fallbacks, engine_gap) re-parse each key with `json.loads` and compare list positions. A Rust writer must therefore keep the same 6/8-element list shape.
- Locking
  - `_store_lock` (:57-87): a thread lock plus a cross-process advisory lock on `loads.json.lock` (opened "a+").
    - POSIX: `fcntl.flock(LOCK_EX|LOCK_NB)`, polled every 50 ms.
    - Windows: `msvcrt.locking` of byte 0.
    - Gives up after 10 s and proceeds without the file lock. An unopenable lock file also proceeds unlocked.
  - Readers do not lock.
  - A Rust port must take the same flock or Python writers will lose entries. It should keep the 10 s fallback.
- Other readers: no C++ or tools reader found (grep of src/ and tools/ for loads.json: none). A UI reader: none found. bin/moe_cache_ui.py has no load_record import (checked by grep).

### 1.2 gpu_room.json: learned room ceiling, demand bracket, dense bracket
- Module: planner/real_room.py. Opt-in with `MOE_CACHE_REAL_ROOM=1`, off with `MOE_CACHE_LEARN_ROOM=0` (`enabled()` :254-259).
  - `room_ceiling`, `room_ceiling_info` and `room_learn` do NOT check `enabled()` themselves. The callers do, at bin/mcinc_loads.py:~348 (`learn = enabled() and not luid_amb`).
  - `demand_learn`, `demand_overhead_learn`, `demand_room`, `dense_learn` and `dense_k` check it inside.
  - `room_forget` and `room_ceiling_info` are called only when `learn` is true (inferred from mcinc_loads.py:366-378).
- Writers and readers
  - `_write_json` (:114-127), the only writer. Callers: `room_learn` (:312-340), `room_forget` (:196-204), `demand_learn` (:358-420), `demand_overhead_learn` (:445-462), `dense_learn` (:480-520).
  - Reader `_read_json` (:105-112). Readers: `room_ceiling` (:130-140), `room_ceiling_info`, `others_moved`, `demand_overhead` (:422-440), `demand_room` (:464-508), `dense_k`, `learned_text`.
  - Call sites: bin/mcinc_loads.py:360-409, mcinc_loadrec.py:150-175, planner/vram_watch.py (the run-side demand record; inferred from bin/mcinc_loadrec.py:496 passing `demand={"room": REAL_ROOM, "cache_dir": CACHE_DIR}`).
- Path: `<CACHE_DIR>/gpu_room.json` (:108). `njae room --reset` deletes it (reset_learned :211-218, bin/moe_cache_subcmds.py:836).
- Top-level key = the DEVICE name. It is the GPU name from llama-server's own device listing (REAL_ROOM["device"] = g[1], bin/mcinc_loads.py:276), e.g. "AMD Radeon RX 9070 XT". It is NOT the loads.json machine id.
  - Per-device object (all optional):
    - `ceiling_mib` (int), `paged_mib` (int), `t` (epoch float), `others_mib` (int).
    - `demand`: `{"config": [basename(model), ctx, ctk, ctv, ub], "bad": {"room","demand","layer","spilled","t","others_mib"?}, "ok": {"room","demand","t"}, "t", "overhead_recent": [[gap, t], ...] max 5, legacy "overhead_mib"/"overhead_t"}`. Ints rounded.
    - `dense`: `{"config": [...same shape], "bad": {"k","spilled","ffn","t"}, "ok": {"k","t"}}`.
  - `config` comes from `demand_config(model, ctx, ctk, ctv, ub)` (:343-351), with `os.path.basename(str(model))`.
- Rules: `ROOM_KEEP_S = 30*86400`, checked on read against `t`. `OTHERS_MOVED_MIB = 1024` forgets a ceiling. `DEMAND_OVERHEAD_N = 5`, `MIN_N = 3`, bounds -128..512. The stored values are floats from time.time().
- Atomic write: `<path>.<pid>.tmp`, `json.dump(data, f, indent=1)`, `os.replace`. Default umask permissions (no 0600). Returns False on OSError.
- Reader policy: any exception gives `{}`; a non-dict top level gives `{}`. There is no version field. A malformed per-device value is mostly guarded by try/except (TypeError, ValueError) in each function, but `others_moved` and `learned_text` assume dict values (inferred, partly read).
- Locking: none. Read-modify-write is last-writer-wins, and `demand_learn` re-reads right before writing (:386). Two launchers can lose each other's update (inferred from the absence of a lock).
- Other readers: none found outside Python.

### 1.3 measured/<key20>.json: stored load measurements (all-on-GPU need)
- Module: planner/real_room.py.
  - Writer `measure_save` (:~590-616) through `_write_json`. Reader `measure_load` (:~630-643). Counted and deleted by `learned_text` (:~188-209) and `reset_learned`.
  - Callers: bin/mcinc_loadrec.py:167 (`rr.measure_save`), bin/mcinc_loads.py:215 (`measure_load`).
- Path: `<CACHE_DIR>/measured/<key>.json` (`_measure_file`). The key is `sha256(json.dumps([[basename(model), size, int(mtime)], ctx, ctk, ctv, device, [exe_size, int(exe_mtime)] or [0,0], MEASURE_VERSION])).hexdigest()[:20]` (`measure_key`).
  - `exe_ident` is `(st_size, int(st_mtime))` of the llama-server found by `shutil.which`. The model stat falls back to `[basename, 0, 0]` on OSError.
  - The model identity here is name, size and integer mtime, unlike loads.json which uses content hashes.
- Format: `{"version": 3, "t": epoch, "device", "ctx", "ctk", "ctv", "ub", "np", "swa_full", "model_mib", "kv_mib", "rs_mib", "compute_mib", "cpu_mib", "spec", "head_cpu_mib", "dedicated_mib"?, "shared_mib"?}`.
  - `MEASURE_VERSION = 3`. A mismatch is ignored. `old_version_note` (:~620) prints one stderr line when a file of version 1 or 2 exists under the older key.
  - `MEASURE_KEEP_S = 90 d` on read. There is no cap on the file count, and no eviction (files only go via `njae room --reset`).
- Only written when the load put every layer on the GPU (offloaded n == total).
- Atomic: same `_write_json` (tmp `.<pid>.tmp`, `indent=1`, no 0600). No lock.
- Opt-in only (`MOE_CACHE_REAL_ROOM=1`): `mcinc_loads.py:212` imports `enabled`; the exact guard line was not read (inferred).

### 1.4 fit-params-cache.json: llama-fit-params compute buffers (FIT_DISK_NAME)
- Module: planner/gguf_plan.py. `FIT_DISK_NAME = "fit-params-cache.json"` (:1608), `FIT_DISK_KEEP = 400` (:1609).
- Writer `_fit_disk_store` (:1698-1714). Reader `_fit_disk_read` (:1690-1695). Users: `fit_params_buffer_mib` (:1717-1740), `fit_probe_mib` (:1769-1822). Callers: planner/gguf_plan.py rule_buffer_mib, prefetch_fit_params; bin/mcinc_loopfloor.py:935, mcinc_loads (fit_probe_for).
- Path: `fit_disk_file()` (:1612-1617) = `MOE_CACHE_FIT_CACHE` if set, else `<launcher cache dir>/fit-params-cache.json`, else `~/.cache/moe-cache/...` (XDG_CACHE_HOME first). There is no "off" switch for this cache; it exists only when a llama-fit-params tool is found.
- Format: a flat JSON object `{key: float}`, compact separators default `", "`/`": "`.
  - Plain figure key (`fit_disk_key`, :1678-1687): `json.dumps([[basename(realpath(fit_params)), size, mtime_ns], [[basename, size, mtime_ns] for each shard of the model], ctx, ub, kv_key(kv), gpu_identity()])`.
    - `kv_key` returns False / True / "K/V" (JSON false/true/"q4_0/q4_0").
    - Shard list comes from `shards(path)`; for one file it is a single-element list.
    - `gpu_identity()` is the same string as the loads.json machine id (see 1.1). If it is "" or any stat fails, no key and nothing is cached.
  - Probe figure key (`fit_probe_mib`): `<plain key> + "|probe|" + fit_recipe_tag(device, pin) + "|fa=" + str(fa)`, where the recipe tag is `"r3|dev=<device or ''>|pin=<pin or ''>"` (`FIT_RECIPE = "r3"` :1825) and `str(fa)` is "on", "off" or "None".
  - A value is accepted on read only if it is a positive non-bool number. A failure is never stored.
- Ordering and cap: `d.pop(key); d[key]=v`, then drop `list(d)[:-400]`.
- Atomic: `<f>.<pid>.<threadid>.tmp`, `json.dump(d, fh)`, `os.replace`. Errors ignored.
- Concurrency: an in-process `_FIT_LOCK` only. Read-modify-write is unlocked across processes (last writer wins).
- Reader policy: invalid or non-dict gives `{}`. There is no version field. The recipe version lives inside the key string.

### 1.5 gguf_tensors_v1.json (already ported; brief)
- planner/gguf_plan.py:101-160 (`_gguf_cache_file`, `_disk_cache_load`, `_disk_cache_save`); consumer `read_tensors` (:231-247).
- Format `{"v": 1, "t": {"<abspath>|<size>|<mtime_ns>": [[name, bytes], ...]}}`, separators `(",", ":")`. Cap `_DISK_CACHE_MAX = 64`. Older stat entries of the same path are dropped on save. Files < 1 MiB are not persisted. Atomic via `<p>.<pid>.tmp`.
- Off with `MOE_CACHE_GGUF_CACHE=0` or `MOE_CACHE_LOAD_RECORD=0`. The Rust side is `rust/moe-cache-cli/crates/mc-gguf/src/lib.rs:751` (`CACHE_NAME`).

### 1.6 plans/port-<PORT>.json: plan file
- Module: bin/moe_cache_planfile.py.
  - Builder `build(plan)` (:89-366), writer `write` (:383-395), `remove` (:477-526), `sweep_dead` (:429-455), `default_path` (:379-380).
  - Call site: bin/mcinc_server.py:62-90 (`plan_file_stage`). Atexit removal: `atexit.register(pf.remove, path, rec)`.
- Path: `<CACHE_DIR>/plans/port-<PORT>.json`, or whatever `--plan-file PATH` says (that one is also written on `--dry-run` and is not removed at exit).
  - A default-path write happens only on a real start (not `--dry-run` / `--plan-json`), and not when the port is busy (mcinc_server.py:75-76).
- Format
  - `{"schema": 1, "model": basename, "port": int, "engine", "context": int, "note": "...", "autotune": {"state","picked"} or null, "settings": [{"setting","value","source","why","class"}...], "launcher_pid": int}`.
  - `launcher_pid` is added only for default-path real starts (:77). `source` is one of probe / measured / constant / user / llama. `class` comes from planner/never_list.json (exact / placement / quality / input / "unknown").
  - `json.dump(rec, f, indent=1)` plus `"\n"`.
  - Key order and int/float typing are fixed by rust/moe-cache-cli/CONTRACT.md (to be checked when the state files are ported).
- Atomic: tmp `<path>.tmp` (fixed name, no pid), opened `O_WRONLY|O_CREAT|O_TRUNC, 0o600`, then `os.replace`. Writing failure returns False and never stops a launch.
- Lifetime
  - `remove` deletes the file at exit only if still ours: `launcher_pid == getpid()`, else content-equal to the written record. It retries the delete 9 times, 0.25 s apart.
  - `sweep_dead` removes `port-*.json` files whose `launcher_pid` is not alive. A file with no `launcher_pid` is left alone.
- Readers: only the launcher itself (sweep, remove). The UI does not read this dir (grep). No C++ reader.
- Concurrency: none beyond the pid checks. Two launchers on one port are prevented by `port_busy` before writing.

### 1.7 autotune/<key16>.json (+ autotune/tuning.lock): measured auto-tune picks
- Module: bin/moe_cache_autotune.py; driver bin/mcinc_tune.py (tune stage, `at.load` :97, `at.save` :217/:278, `mark_bad` from mcinc_warm.py:192).
- Path: `<CACHE_DIR>/autotune/<key_of(parts)>.json`.
  - `key_of` = `sha256(json.dumps(parts, sort_keys=True)).hexdigest()[:16]` (:243). `cache_path` :247; `load` :251; `save` :258; `mark_bad` :267.
  - `parts` = `key_parts(...)` (:233-240): `{"v": 5, "model", "ctx", "machine", "locked": sorted list, "agent", "engine", "limits": {...}, "launcher": VERSION, "build"}`.
    - `model` is `"<basename>:<size>:<content_id>"` (bin/mcinc_argenv.py:799).
    - `machine` is `{"cpu","cores","ram_gib","gpus": sorted list of listing lines with "(N GiB)", "os", "llama_server": "<size>:<content_id>"}` (mcinc_argenv.py:778).
    - `build` is `load_record.build_id`. `launcher` is the launcher VERSION string.
    - `limits` is built in bin/mcinc_tune.py:~22-55 (ram, vram, max_ram, gpu_margin, ... plus MOE_CACHE_TUNE_* flags, cache_ram, ctk, ctv, fa).
    - Because `launcher` and `build` are in the key, a new launcher version does not find an old file. For the cut-over, a Rust launcher that reports a different VERSION string will never read Python's picks. This is intended behaviour in the key, not a bug (inferred consequence).
- Format
  - `json.dump(dict(result, version=5, key=parts), f, indent=1)`.
  - `result` fields: `rows` (list of `{"id","label","status","edits": [{"dim","flag"|"env","value"|"delta"}], load_s, prompt_tps, decode_tps, decode_n, error, short_probe, score_s, "of"?}`), `total_s`, `budget_s`, `agent`, `prompt_tokens`, `decode_tokens`, `ub_untested`, `tuned_at` ("%Y-%m-%d %H:%M" local), `picked`, `changed`, `score_prompt`, `tune_id` (random 16 hex), `state` ("tuned"|"too_slow"|...), `why`.
  - Optional: `walk`, `walk_cut`, `walk_cut_tries`, `baseline_spread`, `score`, `mtp_layout`, `free_vram_mib`, `base_ncmoe`, `bad` `{"at","why"}`.
- Reader policy
  - `load` returns the dict only if `version == VERSION (5)` AND `d["key"] == parts` (full equality). Otherwise None, so the pick is measured again.
  - `VERSION` is bumped when pick meaning changes (comment :17). Picks older than `PICK_MAX_AGE_DAYS = 30` are ignored on read; a pick with `bad` is kept but never applied.
- Atomic: `<p>.<pid>.tmp`, `os.replace`; `os.makedirs(autotune/)`. Default permissions.
- Lock: `autotune/tuning.lock` (:273-343), a JSON `{"pid", "t"}` created through `mkstemp` + `os.link` (atomic), fallback `O_CREAT|O_EXCL`. Stale after `LOCK_STALE_S = 600` s or a dead pid (`_pid_alive`). A stale lock is unlinked only if its (dev, ino) is unchanged. `release_lock` unlinks only if the pid is ours. This is a mutual-exclusion lock, not a data lock. The data file itself is replaced atomically with no read lock.
- Other readers: tools/conversation_bench_pair.sh:208 only checks that `autotune/*.json` exists.

### 1.8 Usage profiles: `<model file name>[.<name>].usage` ("XUSE") and notes
- Writers
  - The C++ plugin: src/mc_state_profile.inl `save_profile` (:~145-198), at exit, and every 100000 groups (src/mc_compute.inl:1288). On Windows the launcher signals a save through the named event `Local\moe-cache-save-<pid>` (bin/mcinc_rules.py:287-314).
  - `profile_path(...)` (bin/moe_cache_model.py:~226-262) writes the note file `.id`.
  - Starter copy: `shutil.copyfile(starter, profile)` (bin/mcinc_stages1.py:~108-110), not atomic.
- Path rule
  - `<CACHE_DIR>/<basename(model)>.<name.>usage`, where the name part is `name + "."` when a `--profile NAME` was given (bin/moe_cache_model.py:224). This is the default and keeps old profiles warm.
  - If the note next to it (`<profile>.usage.id`, from `_note_path`) names another `header_fp`, the alternate is `<base minus ".usage">.<header_fp[:8]>.usage` (:255), with its own `.id`, and a `say` line explains. The note is written only when `dry` is false.
  - The plugin's own fallback when MOE_CACHE_PROFILE points at another model's file: `<path>.<16-hex fingerprint>` (src/mc_profile_path.h:own_path), written at the plugin side (src/mc_state.inl:714-720).
  - The launcher passes the path to llama-server as env `MOE_CACHE_PROFILE` (bin/mcinc_stages1.py:574). `MOE_CACHE_WARM` is the read-only warm start path (src/mc_state.inl:155,710).
  - Starters shipped in `profiles/<arch>-<layers>x<experts>[.agent].usage` (read-only; key from `gguf_plan.model_key`, which rejects names with `/`, `\` or `..`).
- On-disk format (binary, little-endian; src/mc_common.inl:159-208 reader, src/mc_state_profile.inl:187-190 writer)
  - Magic `"XUSE"` (4 bytes), `int32 n_layers`, `int32 n_experts`, `float32[n_layers*n_experts]` counts, optional trailer `uint64 fingerprint` (model fingerprint; FNV-1a over sorted tensor names and sizes, computed in src/mc_state.inl:~696-709 in the plugin, not in Python).
  - The reader accepts n_layers 1..4096, n_experts 1..65536, cells <= 32M, and a file length of at least 12 + 4*cells. NaN, inf or negative counts become 0.
  - The old format (int16 pairs layer/expert, most-used first) is still read (:~203-230).
  - Writer: `out = learned.at(l,e) * profile_decay (default 0.5) + session[l][e]`, as float32.
  - Python only copies, names and checks existence. It never parses XUSE (tools/ scripts do: tools/make_starter_profile.py, tools/expert_mix.py).
- Note file `<profile>.id` (JSON): `{"header_fp","id","arch","size","experts"}`, compact separators, written `<note>.<pid>.tmp` then `os.replace` (bin/moe_cache_model.py:241-246).
  - Reader `note_of` (:233-237): OSError or ValueError gives None, which is then adopted (a profile with no note is taken as this model's).
  - `header_fp` = sha256 hex[:16] over, for each shard, `struct.pack("<QQ", file_size, data_start)` + the raw header bytes `[0:data_start)` (bin/moe_cache_model.py:~168-182). `id` = `"<name[:40] sanitized by [^A-Za-z0-9_]->_>-<size>-<header_fp>"`, where name strips `-NNNNN-of-NNNNN` and `.gguf`.
  - A Rust launcher must reproduce `header_fp` byte for byte, or every existing profile reads as "another model" and a `.<fp8>.usage` file gets started.
- Atomic: C++ `<profile>.<pid>.tmp` created private (`fopen_private`), then `plat::replace_file`. The old file is kept if the write fails.
- Concurrency: tmp per process, no lock. Two servers that share a profile each replace the file, so the last one wins (the C++ comment says so at :178).
- Other readers: the C++ plugin loads it at start (`load_usage`); planner/plan.py:258 builds the default path `~/.cache/moe-cache/<basename>.usage` (a dev tool); bin/moe_cache_ui.py:1705 and bin/mcmod_on_demand_proxy.py:532 only parse a "profile <path>.usage" log line.

---

## 2. Other caches and state written by the launcher (launch path)

### 2.1 ls_version_v1.json: `llama-server --version` text
- Writer/reader: bin/mcinc_lsbuild.py:96-141 (function around :99-141, `ls_version`).
- Path: `<CACHE_DIR>/ls_version_v1.json`. Off with `MOE_CACHE_LS_VERSION_CACHE=0`.
- Format: `{ "<abspath of ls>": [size, mtime_ns, "<version text>"] }`. Insertion order is the eviction order; cap `LS_VERSION_CACHE_MAX = 32` (pop first until <= 32).
- A hit needs a list of length 3, with equal size and mtime_ns and a str. Written only when the run returned 0 and the text is non-empty. Atomic `<path>.<pid>.tmp`. No lock. A damaged or non-dict file is treated as empty.

### 2.2 probe-cache.json: `llama-server --help` text
- bin/mcinc_lsbuild.py:460-496 (`ls_help`); constants in bin/moe_cache_probe_util.py:9-11 (`PROBE_CACHE_NAME`, `PROBE_CACHE_KEEP = 8`, `PROBE_HELP_MIN_LEN = 200`).
- Path: `<CACHE_DIR>/probe-cache.json`. The disk cache is used for the real runner, or for any runner when CACHE_DIR is not the default dir (`can_use_disk`, :469).
- Format: `{ "<realpath of exe>": {"fp": [[path, mtime_ns, size], ...], "help": "<text>"} }`. `fp` is `ls_fingerprint` (:439-457): the exe, every file next to it matching `(lib)?(ggml|llama)`, and the ldd-listed ggml/llama libraries, `dict.fromkeys`-deduplicated.
- A hit needs `hit["fp"] == fp` (list equality, so JSON round-trip of tuples to lists matters) and `help_cacheable(text)` (length >= 200 and contains "--ctx-size"). A failed run is never stored. Cap 8 (oldest dropped). Atomic. No lock. Not concerned with Windows ldd (inferred).

### 2.3 start-check.json: the start-check verdict cache
- bin/moe_cache_probe.py: `cache_get` (:146-153), `cache_put` (:157-176), `cache_key` (:122-143), `CACHE_NAME = "start-check.json"`, `CACHE_MAX = 400` (:19).
  - Callers: bin/mcinc_warm.py:236,270,294,299,303,328,335,355. The directory used is `pdir = CACHE_DIR` (:250).
- Format: `{ "<sha1 hex>": {"r": "ok"|"bad"|"indeterminate"|"mtp-bad", "t": int(epoch), "why": str} }`.
- Key = `sha1(json.dumps({"server": [realpath, size, int(mtime)], "args": [...], "env": sorted (k, v) pairs, "plugin": [...], "shards": [...]}, sort_keys=True, default=str))`.
  - `args` is the command minus the flags in `CMD_SKIP_WITH_VALUE`, with the `-m` value replaced by a file signature.
  - `env` is the sorted pairs with prefixes in `ENV_PREFIX`, minus `ENV_SKIP`.
  - A byte-different key in Rust only loses a cache hit (a re-probe), except that a stored "bad" or "mtp-bad" verdict would stop applying (inferred consequence).
- Eviction: when over 400, the entries with the smallest `t` are deleted. Atomic `<path>.<pid>.tmp`. No lock. A damaged file returns None.

### 2.4 vk-raw-order.json: raw Vulkan device order
- bin/mcinc_draftwrap.py:622-690 (`_vk_raw_key`, `vk_raw_disk_get`, `vk_raw_disk_put`).
- Format: `{ key: {"at": epoch float, "raw": [[name, mib], ...]} }`. Key = `json.dumps([basename(ls), size, mtime_ns, sorted(listed.items())])`; `listed` maps a device id to `(name, mib)`, so the item pairs serialize as nested lists.
- `VK_RAW_MAX_AGE_S = 7 d`: on write, all stale entries are dropped. On read an entry older than 7 d is ignored. A read entry is then only trusted after one extra listing (`vk_raw_hit_ok`). Atomic `<p>.<pid>.tmp`. No lock. Failures swallowed.

### 2.5 engine_fit.json: plain vs plugin engine hysteresis
- bin/mcinc_planobj.py:182-230.
- Format `{ "<realpath(model)>|<int size>|<RAM GiB>": bool }`. Inside `ENGINE_FIT_MARGIN = 1.5e9` of the fit line the stored answer is returned (`bool(got) if bool else False`), outside it the fresh answer is stored. There is no cap or age. Atomic `<path>.<pid>.tmp`. A damaged file gives `{}`.

### 2.6 drive-kind.json (Windows only)
- bin/mcinc_sysinfo.py:109-145.
- Format `{ "<DRIVE LETTER>": {"kind": "SSD"|"HDD"|"unknown", "t": epoch} }`. Valid for 30 days; a future time counts as a miss. Atomic `<f>.<pid>.tmp`, with a tmp cleanup on error. Linux reads sysfs directly with no file.

### 2.7 ui.json: control-page settings (the launcher reads it too)
- Writer: `update_settings(change)` (bin/mcmod_pick_fit.py:400-415). Readers: `load_settings` (:341-346), `Store.__init__` / `fresh` in bin/moe_cache_ui.py:2441-2460, `saved_llama_server()` in bin/mcinc_lsbuild.py:33-39 (key `"llama_server"`), `moe_cache_pick` / `mcmod_pick_find.py:184` (key `"folders"`).
- Path: `<CACHE_DIR>/ui.json` (+ `ui.json.lock`, `ui.json.bad`, `ui.json.<pid>.tmp`).
- Format: a JSON object (`indent=1`), top-level keys I saw used:
  - `last` (dict of the Start form: model, port, ctx, agent, mode, ram, vram, api_key excluded, ...).
  - `pick` (what `pick --apply` chose and why).
  - `folders` (list of model folders).
  - `llama_server` (path string).
  - Others live in the UI code (not fully enumerated). A non-dict top level reads as `{}`.
- Writer discipline: exclusive lock on `ui.json.lock` (fcntl.flock LOCK_EX blocking on Linux; msvcrt LK_LOCK byte 0 with 200 x 50 ms retries on Windows, then an OSError), `_backup_damaged` first, tmp `ui.json.<pid>.tmp` with 0600, `os.replace`. Each writer changes only its own keys (read-modify-write inside the lock). Readers do not lock.
- A Rust launcher needs only: read `llama_server` (and `folders`/`last` for `server` with no model: mcmod_pick_fit.py:417-430 `apply`). If it writes ui.json at all it must use the same lock file and a read-modify-write of only its own keys.

### 2.8 api.key: the stable per-user API key
- bin/mcinc_net.py:249 (KEY_FILE), `_read_key` (:~281-300), `stored_key(create=True)` (:~320-380).
- Path `<CACHE_DIR>/api.key`. Content: `secrets.token_urlsafe(24)` (a key starting with "-" is regenerated) plus "\n". The cache dir is created with mode 0o700 (`harden_key_dir` fixes the ACL on Windows).
- Atomic publish: `mkstemp(prefix="api.key.", suffix=".tmp")` (0600), write + fsync, then `os.link(tmp, KEY_FILE)` (fails if it exists, so exactly one writer wins). On FileExistsError read the winner's key (waits up to 5 s for an empty file), else `os.replace`. A filesystem without hard links uses `O_CREAT|O_EXCL` 0600. Readers wait for the content (`_read_key(wait)`).
- Also read by tools/agent_bench.py:275 (path `~/.cache/moe-cache/api.key`, XDG aware).

### 2.9 servers/<port>.pid: "this launcher runs a server on that port"
- bin/mcinc_net.py:383 (`SERVER_DIR`), `OwnsPort` (:~461-482), `launcher_owns` (:~485-503).
- Content: `"<launcher pid> <pid_start token>"` (a space-separated line, no newline). `pid_start` is /proc/<pid>/stat field 22 on Linux, creation FILETIME high.low on Windows, `ps -o lstart=` otherwise.
- Written in place (`open(path, "w")`, no tmp), the dir created 0700. Removed at exit if the first field equals our pid. Reader `launcher_owns` accepts the record when `pid_is(pid, start)`.
- It gates whether the stored api.key may be sent to that loopback port. Another reader: `<CACHE_DIR>/on-demand.pid` has the same use (see 2.10).

### 2.10 On-demand listener files (`njae on-demand`)
- bin/mcmod_on_demand_proxy.py:10-18, 200-290; bin/moe_cache_on_demand.py; bin/mcmod_on_demand_serve.py:100-140.
- `on-demand.json` (CHOICE_FILE): the saved default model choice (`{"model": str, "args"/"extra": [...], "port", "idle", "idle_release", "concurrent", "peers", ...}`). Validated by `clean_choice` (:~120-165); the options and a possible API key are cleaned out and moved to the next two files. Written by `save_choice` through `write_private` (0600).
- `on-demand.key` (CUSTOM_KEY_FILE): the default model's `--api-key` plus "\n", 0600.
- `on-demand.hf` (HF_TOKEN_FILE): the Hugging Face token plus "\n", 0600.
- `on-demand.pid` (PID_FILE): `"<pid> <port> <pid_start>\n"` (`write_pid_file`, :247-264). Also read by bin/mcinc_net.py `launcher_owns` and bin/moe_cache_ui.py:427.
- `on-demand.log` (rotated to `on-demand.log.1` at :524; appended "ab") and `on-demand-listener.log` (append, written on Windows with no console).
- The write idiom: `<path>.<pid>.tmp` created with `O_EXCL` 0600 (a leftover is unlinked first), then `os.replace`. The log and the listener log are appended in place.
- The private-dir idiom: `os.makedirs(CACHE_DIR, mode=0o700)` plus `chmod 0700` on POSIX (`private_dir`, :213-219).

### 2.11 Slot saves and project files (llama-server writes, the launcher manages)
- Dirs: `<CACHE_DIR>/slots/agent/` (the warm agent session; bin/mcinc_loads.py:144, bin/moe_cache_ui.py:1133) and `<CACHE_DIR>/slots/<project>/` (`--project NAME`; bin/mcinc_launch_body.py:530, `NAME_RE = [A-Za-z0-9_-]+`). The server gets `--slot-save-path <dir>`.
- Files:
  - `<tag>-s<N>.bin`: saved slot state, written by llama-server via `/slots/N?action=save` with `filename=<tag>-sN.new.bin`; the launcher then `os.replace`s `.new.bin` to `.bin` (bin/mcinc_warm.py:525).
  - `<tag>` = `re.sub(r"[^A-Za-z0-9_-]", "_", f"{alias}-{ident}")`, `.rstrip("-_")`. `ident` = `slot_id(model, ctx, ctk, ctv)` = `"<name[:40] sanitized>-<size>-<sample_hash16>-c<ctx>-<ctk or f16>-<ctv or f16>"` (bin/moe_cache_model.py:~130-150).
  - `sample_hash` is sha256[:16] of the first 1 MiB plus 64 KiB at the offsets `max(0, min(size*frac, size-64 KiB) - 32 KiB)` for frac 0.5, 0.75, 1.0.
  - A split model (`name-00001-of-0000N.gguf`, more than one shard found) adds a suffix to that field (`shards_sample_hash` in bin/moe_cache_model.py): `<sample_hash16 of the first shard>s<8 hex>`, where the 8 hex are sha256 over, for each later shard in order, `struct.pack("<Q", its size)` plus its `sample_hash` (16 ASCII characters). A single file keeps the plain 16 characters, and so does a split name whose later shards are missing on disk (only the parts found count; llama.cpp cannot load it anyway). In the `ident` above, the `<sample_hash16>` field is this value for a split model.
  - Project files: `<name>.bin`, `<name>.bin.id` (identity text plus "\n", `write_text_atomic`), and `server.id` (the identity of the running server, `write_server_id`, `bin/mcinc_net.py:262-270`). `project_id_ok` (`:~270`) needs both ids equal and non-empty.
- Pruning (`prune_old_slot_saves`, bin/mcinc_warm.py:417-455): deletes `*-sN(.new).bin` of OTHER tags older than `slot_save_days()` (default 30), only in the folder the launcher chose (`SLOT_DIR_OURS`), never symlinks or files whose real dir differs. `clean_stale_saves` removes `<tag>-s*.new.bin` older than 120 s.
- Restore on start: up to `keep` (default 2, env `MOE_CACHE_WARM_KEEP`) longest `.bin` of the tag.

### 2.12 templates/<kind>-<sha1[:12]>.jinja: fixed chat templates
- planner/chat_template_fix.py:`fixed_template_file` (:~125-150), called at bin/mcinc_argenv.py:734 with `write=not dry`.
- Name = `<kind>-<sha1(fixed text)[:12]>.jinja`, `kind` = "midsystem" or "thinking-off". Content-addressed; rewritten only if it differs. Atomic `<path>.<pid>.tmp`, utf-8, newline "\n". The returned path uses forward slashes.
- The text is produced by the Python rewrite in planner/chat_template_fix.py (`fix`, `fix_inkling`). A Rust port that produces different text gets another file name (harmless, but a new file).

### 2.13 approx/canary_<key20>.json: `--approx` startup canary stamps
- bin/moe_cache_approx.py:272-294 (`canary_key`, `stamp_read`, `stamp_write`); users bin/mcinc_server.py:110-125.
- Key = `sha256(f"{abspath(model)}:{size}:{int(mtime)}|{abspath(lib)}:{size}:{int(mtime)}|{tier}")[:20]` ("?" form when a stat fails).
- Content: `{"kld": float, "top1": float, "tier", "model": basename, "time": int}`. Written in place with no tmp (`json.dump(rec, open(path, "w"))`, not atomic and the handle is not closed explicitly). An OSError is swallowed; a damaged file reads as None.

### 2.14 peers/<pid>.peer (plugin-owned)
- Folder `<CACHE_DIR>/peers` is only passed to the plugin as env `MOE_CACHE_PEERS` when `--peers` is on (bin/mcinc_stages1.py:711-714, a PROTOTYPE). The files are written by C++ (src/mc_state_peers.inl:86-101) as `moe-cache-peer 1 <pid> <beat_ms> <rss> <margin> <budget> <share> <floor> <active> <hungry>\n`, via `<pid>.tmp` + rename. The launcher never reads or writes them (inferred from the grep).

### 2.15 vk-pipeline-cache/ (driver pipeline cache, llama.cpp-owned)
- bin/mcinc_stages1.py:361-375 (`vk_pipeline_cache_dir`) and :~465-520. Env `GGML_VK_PIPELINE_CACHE_DIR` set by the launcher.
- Linux: `<CACHE_DIR>/vk-pipeline-cache`. Windows: `%LOCALAPPDATA%\moe-cache\vk-pipeline-cache` (CACHE_DIR if LOCALAPPDATA is unset). The user's own env value wins; an empty value means off.
- The launcher creates the dir privately (`vk_pipeline_cache_private_dir`), and sweeps old `.cache` files (`vk_pipeline_cache_sweep`: a newer file for the same card exists and the old one is unused for 30 days). A `.write-test-*` file is made and removed. The content format belongs to llama.cpp patch 0110.

---

## 3. Files from other subcommands (not on the plan path; listed for completeness)

| File | Where | What | Atomic? |
|---|---|---|---|
| `verified_sha256_v1.json` | bin/moe_cache_fetch.py:188-230 | `{ "<realpath>\|<size>\|<mtime_ns>": "<sha256 lower>" }`, cap 512 (the last 512 kept) | `<f>.<pid>.tmp` + replace |
| `download-locks/<sha256(realpath dest)[:32]>.lock` | bin/moe_cache_fetch.py:~100-110 | lock file for a download destination (flock) | n/a |
| `hermes-connected.json` | bin/mcmod_connect_write.py:41,48-60 | `{ "<hermes config.yaml path>": "<base URL connect set>" }` | `stage_private` tmp + replace |
| `backups/<sha1(realpath cfg)[:12]>-<basename>.bak` | bin/mcmod_connect_write.py:193 | the first backup of a user's coding-agent settings file | (not read in detail) |
| `bench.csv` (+ `.bak`, `.tmp`) | bin/moe_cache_ui.py:1250-1328 | append-only CSV of benchmark rows, migrated to the current header | append; migrate via tmp + replace |
| `ui-chats/<id>.json` | bin/moe_cache_ui.py:2302-2386 | `{id, title, model, system, tokens, files, messages, t}`, dir 0700 | `mkstemp` in the dir + replace, per-chat thread lock |
| `reports/` (`moe-cache-report-*.md/.json`) | bin/moe_cache_ui.py:882, bin/moe_cache_bench.py:1048-1052 | bench share reports, written in place | no |
| `.hash-memo.json` in the ingest cache dir | bin/mcmod_ingest_find.py:391-430 | safetensors input hash memo | `<memo>.<pid>` + replace |
| `<dest>/.ingest.json`, `calibration.txt`, `.tmp-<pid>` | bin/mcmod_ingest_make.py:80,195,225-284 | the safetensors ingest (GGUF conversion) state | tmp + replace |
| `moe-cache-learn.*.log` | bin/moe_cache_subcmds.py:~46 | `NamedTemporaryFile`, `delete=False`, scratch log of `njae learn` | n/a |
| Windows named events | bin/mcinc_rules.py:287, bin/moe_cache_stopevent.py | `Local\moe-cache-save-<pid>`, `Local\moe-cache-stop-<launcher pid>` (not files) | n/a |
| `~/.local/share/Trash/...` | bin/moe_cache_ui.py:~1215-1240 | the UI's "move to Trash" (freedesktop) | n/a |
| `.part` files and `<model>.part.lock` fallback | bin/moe_cache_fetch.py, bin/moe_cache_download.py | model download in progress | hard link publish |

Read-only inputs shipped with the kit (no writer): `profiles/*.usage` (starters), `planner/never_list.json` (`planner/never_list.py:12,29,145`), `planner/gpu_bandwidth.json` (`planner/multigpu.py:158-170`), `models.json` (bin/moe_cache_catalogue.py), `PATCHES-moe-cache.txt` next to llama-server (bin/mcinc_lsbuild.py:205-250: `llama_patch_line`, `llama_patch_codes`, `llama_base_tag`; these feed loads.json `base` and `patches`), `install.json` / `.installed` (own-cache flag and `command`; bin/moe_cache.py:162, bin/moe_cache_launch.py:199-215).

---

## 4. Which of these must be shared byte-compatibly during the cut-over 
These are the files both launchers could write and read in the same folder. "Key" means the string or hash a reader compares exactly. (Read from the code above; each slice confirms its file.)

| File | Cross-launcher hazard if Rust differs |
|---|---|
| loads.json | Key strings built with `json.dumps` default separators and `\u` escapes; `machine`, `build`, `model` hash rules; `at` string format; entry fields; ordered-map eviction; the `.lock` flock; `indent=1` JSON. |
| gpu_room.json | Device name (the llama-server listing name) and `config` list; float `t`; no lock, so concurrent write loses one update. |
| measured/*.json | The 20-hex key hash input (`json.dumps` list incl. the exe stat and `MEASURE_VERSION`); the version 3 fields. |
| fit-params-cache.json | Key: realpath-basename + size + mtime_ns of the tool and shards, `kv_key`, the GPU identity string, the `|probe|r3|dev=|pin=|fa=` suffix. |
| `.usage` + `.usage.id` | The `header_fp` algorithm and the note JSON; the XUSE bytes are plugin-written. |
| autotune/*.json | `key_parts` content and `sort_keys` JSON key hash; `VERSION`; the `launcher` field (a different version string never matches). |
| plans/port-*.json | Key order and number types (CONTRACT F5a), `launcher_pid` rules, the fixed `.tmp` name. |
| api.key, servers/*.pid, on-demand.* | Same file names and line formats, so `launcher_owns` and the key sharing keep working. |
| ls_version_v1.json, probe-cache.json, start-check.json, vk-raw-order.json, engine_fit.json | Cache-only: a key mismatch is a miss and a re-measure, with the one exception in 2.3. |
