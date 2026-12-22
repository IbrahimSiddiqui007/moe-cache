#!/usr/bin/env python3
"""LAUNCHER-994: measured auto-tune. On the first start for a model + machine + context the launcher tries a few candidate plans (at most BUDGET_S seconds in
total), measures prompt and decode speed on each, keeps the fastest and stores it; later starts read the stored pick (`--retune` measures again).

This file is the logic only: the candidates, the pick, the cache file and the text. Starting llama-server and sending the probe is the `runner` the caller
passes in (bin/moe_cache.py: autotune_stage), so tests drive it with fake timings.

A candidate is the plan as it is plus ONE or TWO edits ("dims"): ub (-ub), ncmoe (--n-cpu-moe, stored as a delta so a changed GPU memory later cannot
carry a stale absolute value over), kv (-ctk/-ctv), ramlock (MOE_CACHE_RAM_LOCK + MOE_CACHE_DROP_READAHEAD), np (-np 1). A dimension the user set (flag or
environment) is never tuned; --exact and --stock skip the tuner."""
import hashlib
import json
import os
import tempfile
import time

VERSION = 5                 # 5: stored picks with an MTP edit are never replayed (MTP is opt-in, owner 2026-12-07; DeepSeek critic of 9348c4f1). bump when the meaning of a stored pick changes: old files are then ignored (3: the edge walk, the chat score and the launcher / llama.cpp build in the key; 4: the confirm run, the 2-layer stride, answer classes, the 60 s load gate)
BUDGET_S = 180.0            # the owner's limit for the whole first start tuning, loads included
MARGIN = 0.05               # a candidate must beat the plan as it is by this much (run-to-run noise on one probe is about this big)
PROMPT_TOKENS = 1500        # the probe prompt (a prompt speed at this length ranks plans; it is not a 64k number)
DECODE_TOKENS = 512         # owner rule: decode probes are >= 512 tokens or say they are short
SHORT_MIN = 64              # below this a decode figure says nothing
SCORE_PROMPT = 1000         # score = seconds for this many prompt tokens + DECODE_TOKENS generated tokens: chat is weighted to decode (planner map fix 2: a chat turn
                            # reads only its new text, the earlier turns come from the prompt cache; 4000 until v0.3.8) ...
SCORE_PROMPT_AGENT = 16000  # ... (agents send long prompts)
SLOW_LOAD_S = 60.0          # LAUNCHER-1225 step 2 (replaces the 40 %-of-RAM skip): when the plan as it is takes longer than this to load, nothing more is loaded (one load already
                            # used a third of the budget); the next loads would come from the page cache, but a machine this slow is not tuned on its own (--retune tries again)
WIDE_FROM = 6               # LAUNCHER-1225: the walk moves two expert layers per load while the known fit limit is more than this many layers away
WALK_CUT_TRIES = 3          # LAUNCHER-1185: a walk the time budget cut is measured again at the next starts (warm page cache, faster loads), at most this many times in all
WALK_MAX = 12               # the edge walk tries at most this many steps of one more expert layer on the GPU (each step is a load; the 180 s budget usually ends it first)
RAMLOCK_ENV = (("MOE_CACHE_RAM_LOCK", "1"), ("MOE_CACHE_DROP_READAHEAD", "1"))
# DEFAULTS-1478 (MTP layout auto-pick, owner 2026-12-14 box "Yes, auto-pick per machine"): with --mtp the launcher plans 2-3 more expert layers on the CPU than with
# --no-mtp (room for the draft). Which layout is faster depends on the model and machine (PC 64k, sessions/chain31/files/records/mtpf_1214, forecast n=2 each: Qwen3.6-35B-A3B
# the --no-mtp placement 61.0 s vs 63.5 s per conversation; Qwen4-35B-A3B the MTP plan 87.3 s vs 119.9 s). An MTP start therefore measures both and keeps the faster one by the
# time of a whole conversation on fixed work (R23): every row of that tune is scored with the prompt and decode token counts of the standard 64k 6-turn test
# (conversation_bench, Qwen3.6-35B-A3B 64k run mtp_g_q36_2_N: 59,293 new prompt tokens, 1,613 generated tokens), not with the chat weights below.
CONV_PROMPT_TOKENS = 59300
CONV_DECODE_TOKENS = 1600
LAYOUT_MARGIN = 0.02        # the layout candidate needs this gain (or twice the baseline's spread, whichever is larger): both layouts are launcher plans, neither is a
                            # departure from the default, so the bar is the noise, not the 5 % a new setting must clear
LAYOUT_ID = "mtp-layout"


def flag_value(cmd, *names):
    v = None
    for i, t in enumerate(cmd):
        if t in names and i + 1 < len(cmd):
            v = cmd[i + 1]
    return v


def set_flag(cmd, name, value, also=()):
    """cmd with `name value` replaced (all copies) or appended before a trailing '--'-free end; `also` = other names that mean the same flag (long form)."""
    names = (name,) + tuple(also)
    out, i, done = [], 0, False
    while i < len(cmd):
        if cmd[i] in names and i + 1 < len(cmd):
            if not done:
                out += [cmd[i], str(value)]
                done = True
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    if not done:
        out += [name, str(value)]
    return out


def set_env(env, key, value):
    return [(k, v) for k, v in env if k != key] + [(key, value)]


class Candidate:
    def __init__(self, cid, label, edits):
        self.id, self.label, self.edits = cid, label, edits       # edits: [{"dim", "flag"|"env", "value"|"delta"}]
        self.ub_untested = None     # LAUNCHER-1563 (C0 only): the plan's -ub when the probe prompt is too short to rank a bigger one (-ub x2 above PROMPT_TOKENS): said in the summary
        self.load_cap = None        # seconds: the runner stops a load that takes longer ({"slow_load": True}); set on C0 only (SLOW_LOAD_S)

    @property
    def dims(self):
        return sorted({e["dim"] for e in self.edits})

    def to_dict(self):
        return {"id": self.id, "label": self.label, "edits": self.edits}

    @staticmethod
    def from_dict(d):
        return Candidate(d["id"], d["label"], d["edits"])


def apply_edits(cmd, env, edits, locked=()):
    """(cmd, env, skipped dims): the edits applied to a plan, minus the dimensions in `locked` (the user's flags win)."""
    cmd, env, skipped = list(cmd), list(env), []
    for e in edits:
        if e["dim"] in locked:
            skipped.append(e["dim"])
            continue
        if "env" in e:
            env = set_env(env, e["env"], e["value"])
        elif e["flag"] == "--n-cpu-moe":
            cur = flag_value(cmd, "--n-cpu-moe", "-ncmoe")
            if cur is not None and str(cur).isdigit():
                cmd = set_flag(cmd, "--n-cpu-moe", max(0, int(cur) + int(e["delta"])), also=("-ncmoe",))
        else:
            cmd = set_flag(cmd, e["flag"], e["value"], also=tuple(e.get("also", ())))
    return cmd, env, sorted(set(skipped))


def locked_dims(a, argv, environ, windows=False, agent=False, project=False, engine="plugin"):
    """The dimensions the tuner must leave alone: what the user gave on the command line (before or after `--`) or in the environment, plus what does not apply here.
    Returns {dim: reason}."""
    import re
    user = " ".join(argv)
    has = lambda *names: any(re.search(r"(^| )" + re.escape(n) + r"( |=|$)", user) for n in names)
    out = {}
    if getattr(a, "ub", "auto") != "auto" or has("-ub", "--ubatch-size", "-b", "--batch-size"):
        out["ub"] = "your -ub / -b"
    else:
        try:
            import moe_cache_approx as ax          # LAUNCHER-1464: the -ub candidate is a token-changing row (tune-ub); its status decides whether it is tried
            if not ax.default_on("tune-ub"):
                out["ub"] = "the tune-ub row of the token-mode table is off"
        except ImportError:
            pass
    kv_env = any(environ.get(n) for n in ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V"))      # DeepSeek c203654e sweep: your environment types too (empty = unset)
    if getattr(a, "exact", False) or has("-ctk", "--cache-type-k", "-ctv", "--cache-type-v") or kv_env:
        out["kv"] = "--exact" if getattr(a, "exact", False) else ("your -ctk / -ctv" if has("-ctk", "--cache-type-k", "-ctv", "--cache-type-v") else "your LLAMA_ARG_CACHE_TYPE_K / _V")
    if (has("-ot", "--override-tensor", "-ngl", "--n-gpu-layers", "--gpu-layers", "--n-cpu-moe", "-ncmoe", "--cpu-moe") or getattr(a, "n_cpu_moe", None) is not None
            or getattr(a, "hybrid", False)):
        out["ncmoe"] = "your --n-cpu-moe / -ngl / -ot"
    if has("-np", "--parallel") or agent or project:
        out["np"] = "your -np" if has("-np", "--parallel") else "agent / project mode keeps its slots"
    elif str(environ.get("MOE_CACHE_TUNE_NP1", "")).strip().lower() not in ("1", "on", "true", "yes"):
        # LAUNCHER-1464 (trap 7): one slot makes a second client wait, which a speed probe with one client cannot see: tried only when asked
        out["np"] = "one slot (-np 1) is tried only with MOE_CACHE_TUNE_NP1=1 (a second client would wait)"
    if getattr(a, "exact", False) or getattr(a, "mtp", None) is not None or has("--spec-type", "--model-draft", "-md", "--mtp", "--no-mtp"):
        out["mtp"] = "--exact" if getattr(a, "exact", False) else "your --mtp / --no-mtp / --spec-type"
    if getattr(a, "leave_room", False) or has("-t", "--threads"):
        out["threads"] = "your -t" if has("-t", "--threads") else "--leave-room keeps its cores free"
    if "MOE_CACHE_RAM_LOCK" in environ or "MOE_CACHE_DROP_READAHEAD" in environ:
        out["ramlock"] = "your MOE_CACHE_RAM_LOCK / DROP_READAHEAD"
    elif windows or engine != "plugin":
        out["ramlock"] = "Linux plugin engine only"
    return out


def walk_start(cmd, locked):
    """The --n-cpu-moe the edge walk starts from (the plan's), or None when the walk does not apply (the user's own placement, no expert layers on the CPU, a GPU cache plan)."""
    n = flag_value(cmd, "--n-cpu-moe", "-ncmoe")
    if "ncmoe" in locked or n is None or not str(n).isdigit() or int(n) < 1 or int(n) >= 999:
        return None
    return int(n)


def walk_candidate(k):
    return Candidate(f"ncmoe-{k}", f"{k} more expert layer{'s' if k > 1 else ''} on the GPU (edge walk)", [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -k}])


def build_candidates(cmd, env, locked, ctx, n_layers=None, walk=False, mtp=False, threads=None):
    """The plan as it is (C0) plus up to 3 candidates built from the unlocked dimensions, best guesses first. Every candidate differs from C0 in one dimension
    (the first two also in a second one only when that is needed to make room: a bigger -ub with more experts on the GPU is not tried together).
    walk: the caller walks --n-cpu-moe down itself (tune(walk=...)): no ncmoe-2 here, and at most 2 others."""
    c0 = Candidate("C0", "the plan as it is", [])
    cands = []
    ncmoe = flag_value(cmd, "--n-cpu-moe", "-ncmoe")
    ub = flag_value(cmd, "-ub", "--ubatch-size")
    byid = {}
    if "ncmoe" not in locked and ncmoe is not None and str(ncmoe).isdigit():
        n = int(ncmoe)
        if n >= 2 and not walk:
            byid["ncmoe-2"] = Candidate("ncmoe-2", "2 more expert layers on the GPU", [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}])
        if n_layers is None or n + 2 <= n_layers:
            byid["ncmoe+2"] = Candidate("ncmoe+2", "2 more expert layers on the CPU (less GPU memory in use)", [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": 2}])
    # LAUNCHER-1043: the probe reads a PROMPT_TOKENS-token prompt, so a micro-batch above that size does the same work as one at that size, and a KV type is judged on
    # a short context. The planner's long-prompt defaults (-ub 4096; before 2026-12-03 with q8_0 KV, measured at 65k) can therefore neither be improved nor be undone by this probe: no KV
    # candidate, and -ub only upward from a small plan (512 -> 1024), never above the prompt length.
    if "ub" not in locked and ub is not None and str(ub).isdigit():
        u = int(ub)
        alt = u * 2
        if alt > PROMPT_TOKENS:
            c0.ub_untested = u
        if alt <= PROMPT_TOKENS:
            byid[f"ub{alt}"] = Candidate(f"ub{alt}", f"-ub {alt} (plan: {u})", [{"dim": "ub", "flag": "-ub", "value": str(alt), "also": ["--ubatch-size"]}])
    if "ramlock" not in locked:
        byid["ramlock"] = Candidate("ramlock", "RAM_LOCK + DROP_READAHEAD", [{"dim": "ramlock", "env": k, "value": v} for k, v in RAMLOCK_ENV])
    if "np" not in locked:
        byid["np1"] = Candidate("np1", "-np 1 (one slot)", [{"dim": "np", "flag": "-np", "value": "1", "also": ["--parallel"]}])
    # LAUNCHER-1169 / LAUNCHER-1225 step 2 (opt-in test switches until a PC A B B A: MOE_CACHE_TUNE_MTP=1, MOE_CACHE_TUNE_THREADS=1, read by the launcher): the model's own MTP
    # drafting measured on this machine instead of a fixed rule (laptop 27B 16k: decode +9 %, prompt -20 %; PC 27B 128k: a loss, on the never-list), and two threads fewer than the
    # plan (decode is bound by memory bandwidth: past a point more threads only wait). Each is one more load, so they come in addition to the usual candidates.
    extra = []
    if mtp and "mtp" not in locked:
        extra.append(Candidate("mtp", "MTP drafting on (--spec-type draft-mtp, 2 draft tokens)",
                               [{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}, {"dim": "mtp", "flag": "--spec-draft-n-max", "value": "2"}]))
    if threads and "threads" not in locked and int(threads) >= 4:
        t = int(threads) - 2
        extra.append(Candidate(f"t{t}", f"-t {t} (plan: {threads} threads)", [{"dim": "threads", "flag": "-t", "value": str(t), "also": ["--threads"]}]))
    # priority: more GPU layers, the batch size, the KV type, then the rest; ncmoe+2 only stands in when a slot is free
    order = ["ncmoe-2"] + [k for k in byid if k.startswith("ub")] + ["ncmoe+2", "ramlock", "np1"]
    out = [byid[k] for k in order if k in byid]
    return [c0] + out[:2 if walk else 3] + extra


def key_parts(model_id, ctx, machine_sig, locked, agent, engine, limits=None, launcher=None, build=None):
    """limits: the memory the user capped (--ram, --vram, --max-ram, --gpu-margin, --leave-room): a pick measured with more memory is not replayed with less.
    launcher: this launcher's version; build: the llama.cpp build (planner/load_record.build_id): a new launcher plans differently and a new llama.cpp has other buffer
    sizes and speeds, so a pick of either is measured again (planner map fix 2)."""
    return {"v": VERSION, "model": model_id, "ctx": int(ctx), "machine": machine_sig, "locked": sorted(locked), "agent": bool(agent), "engine": engine, "limits": limits or {},
            "launcher": launcher or "", "build": build or ""}


def key_of(parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def cache_path(cache_dir, parts):
    return os.path.join(cache_dir, "autotune", key_of(parts) + ".json")


def load(cache_dir, parts):
    try:
        with open(cache_path(cache_dir, parts), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("version") == VERSION and d.get("key") == parts else None
    except (OSError, ValueError):
        return None


def save(cache_dir, parts, result):
    p = cache_path(cache_dir, parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(result, version=VERSION, key=parts), f, indent=1)
    os.replace(tmp, p)
    return p


def mark_bad(cache_dir, parts, why):
    """LAUNCHER-1045: the stored pick did not load: keep the file (so the next start knows and says why) but never apply its pick again; --retune measures anew."""
    d = load(cache_dir, parts)
    if not d:
        return False
    d["bad"] = {"at": time.strftime("%Y-%m-%d %H:%M"), "why": str(why)[:300]}
    save(cache_dir, parts, {k: v for k, v in d.items() if k not in ("version", "key")})
    return True


LOCK_STALE_S = 600.0        # the budget is 180 s plus the loads around it; a lock older than this is a launcher that died


def _pid_alive(pid):
    if os.name == "nt":
        try:            # a crashed launcher no longer locks Windows autotune out for LOCK_STALE_S — OpenProcess + STILL_ACTIVE (the ui.py pattern)
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok) and code.value == 259          # STILL_ACTIVE
        except Exception:
            return True         # cannot ask Windows: only the age counts (as before)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError, ValueError):
        return True


def lock_path(cache_dir):
    return os.path.join(cache_dir, "autotune", "tuning.lock")


def _lock_state(p):
    """((dev, ino), held-json) of the lock file at read time, or ((None, None), None) when it is gone."""
    try:
        st = os.stat(p)
    except OSError:
        return (None, None), None
    try:
        with open(p, encoding="utf-8") as f:
            held = json.load(f)
    except (OSError, ValueError):
        held = {}
    return (st.st_dev, st.st_ino), held


def acquire_lock(cache_dir, now=time.time, alive=_pid_alive, sleep=time.sleep):
    """LAUNCHER-1041: one tuning at a time on this computer (two loads at once double the memory and spoil each other's numbers). -> (True, None) or (False, pid of the
    launcher that holds it). The lock is created with mkstemp + os.link (link is atomic, so a rival either sees our file or we see theirs; O_CREAT|O_EXCL left a
    window where two launchers each held a half-created lock). On a filesystem without hard links (os.link raises something other than FileExistsError) it falls
    back to O_CREAT|O_EXCL. A lock of a dead process or older than LOCK_STALE_S is taken over, but only while it is still the very same file we judged stale: stat,
    read, stat, then unlink; a rival's fresh lock is never unlinked, and each retry waits a beat so the loser of a race sees the winner's fresh lock. An empty or
    unreadable file counts as held (a half-created lock) until its mtime is older than LOCK_STALE_S, then it is stale like any other."""
    p = lock_path(cache_dir)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for _ in range(3):
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), prefix=".moe_autotune_lock_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"pid": os.getpid(), "t": now()}, f)
            try:
                try:
                    os.link(tmp, p)     # atomic: fails with FileExistsError when a rival won the race
                except FileExistsError:
                    raise
                except OSError:         # no hard links on this filesystem (EPERM / ENOTSUP ...): exclusive create instead
                    os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump({"pid": os.getpid(), "t": now()}, f)
                os.unlink(tmp)
                return True, None
            except FileExistsError:
                os.unlink(tmp)      # our candidate is redundant; judge the winner below
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        ident, held = _lock_state(p)
        if held == {}:              # empty or unreadable: a half-created lock is held, but only until it is older than LOCK_STALE_S
            try:
                age = now() - os.stat(p).st_mtime
            except OSError:
                continue            # it vanished: look again
            if age < LOCK_STALE_S:
                return False, None  # nobody's pid to report
        if held and now() - float(held.get("t", 0)) < LOCK_STALE_S and alive(held.get("pid", 0)):
            return False, held.get("pid")
        if ident != (None, None) and _lock_state(p)[0] == ident:
            try:
                os.unlink(p)            # the same stale file we judged: safe to take over (the loop tries once more)
            except OSError:
                return False, (held or {}).get("pid")
        sleep(0.05)                     # the file changed under us, or a rival is creating its own: look again instead of unlinking
    return False, None


def release_lock(cache_dir):
    try:
        with open(lock_path(cache_dir), encoding="utf-8") as f:
            if int(json.load(f).get("pid", -1)) != os.getpid():
                return
        os.unlink(lock_path(cache_dir))
    except (OSError, ValueError):
        pass


def score(row, agent=False, conv=False):
    """Seconds to read a prompt and write DECODE_TOKENS tokens at this row's speeds (lower is better); None without both speeds.
    conv: the time of the standard conversation on fixed work instead (CONV_PROMPT_TOKENS + CONV_DECODE_TOKENS, R23; the MTP layout pick)."""
    pp, dec = row.get("prompt_tps"), row.get("decode_tps")
    if not pp or not dec or pp <= 0 or dec <= 0:
        return None
    if conv:
        return CONV_PROMPT_TOKENS / pp + CONV_DECODE_TOKENS / dec
    return (SCORE_PROMPT_AGENT if agent else SCORE_PROMPT) / pp + DECODE_TOKENS / dec


def layout_candidate(mtp_ncmoe, nomtp_ncmoe):
    """DEFAULTS-1478: the --no-mtp placement with MTP on, as an --n-cpu-moe delta from the MTP plan; None when the two plans place the same layers (or the MTP plan fewer)."""
    try:
        d = int(nomtp_ncmoe) - int(mtp_ncmoe)
    except (TypeError, ValueError):
        return None
    if d >= 0:
        return None
    c = Candidate(LAYOUT_ID, f"the --no-mtp placement with MTP on (--n-cpu-moe {int(nomtp_ncmoe)} instead of the MTP plan's {int(mtp_ncmoe)})",
                  [{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": d}])
    c.first = True          # measured right after the plan as it is, before the edge walk (the walk may be cut by the budget)
    return c


def layout_lines(res, ran=None):
    """The line that says which MTP layout runs and where that came from (DEFAULTS-1478, R19); [] when the tune had no layout choice.
    ran: the --n-cpu-moe this start really runs (after the replay re-based the pick on the plan of the day, or held part of it back); said when it differs from the
    count the pick was measured at (critic 0b9234a7 F1: the line must name what runs)."""
    lay = res.get("mtp_layout")
    if not lay:
        return []
    picked = res.get("picked")
    when = f" on {res.get('tuned_at')}" if res.get("tuned_at") else ""
    rows = {r["id"]: r for r in res.get("rows", []) if r.get("status") == "measured" and r["id"] not in ("C0b", "confirm")}
    a, b = rows.get("C0"), rows.get(LAYOUT_ID)
    nums = (f" (conversation on fixed work, {CONV_PROMPT_TOKENS} prompt + {CONV_DECODE_TOKENS} generated tokens at the probe's speeds: MTP plan {a['score_s']:.1f} s, "
            f"--no-mtp placement {b['score_s']:.1f} s; a forecast from a short probe, not a 64k figure)") if (a and b and a.get("score_s") and b.get("score_s")) else ""
    expect = None
    if picked == LAYOUT_ID:
        expect = lay['nomtp_ncmoe']
        what = f"the --no-mtp placement (--n-cpu-moe {expect}) with MTP on"
    elif picked == "C0" or not str(picked or "").startswith("ncmoe"):
        expect = lay['mtp_ncmoe']
        what = f"the MTP plan (--n-cpu-moe {expect}, room for the draft)"
    else:
        what = f"the auto-tune's own pick {picked} (from the MTP plan's --n-cpu-moe {lay['mtp_ncmoe']})"
    if ran is not None and expect is not None and str(ran) != str(expect):
        what += f"; this start runs --n-cpu-moe {ran} (this start's plan differs from the one the pick was measured on, or part of the pick was held back)"
    if b is None:
        src = "the --no-mtp placement could not be measured (see the rows); the MTP plan stays"
    else:
        src = "measured on this machine by the auto-tune" + when
    return [f"moe-cache: MTP layout: {what}: {src}{nums}. --exact, MOE_CACHE_NO_AUTOTUNE=1 or your own --n-cpu-moe keep the launcher's MTP plan; --retune measures again"]


def aborted_result(rows, cid, why, total, budget_s, agent):
    return {"rows": rows, "total_s": round(total, 1), "budget_s": budget_s, "agent": agent, "prompt_tokens": PROMPT_TOKENS, "decode_tokens": DECODE_TOKENS,
            "tuned_at": time.strftime("%Y-%m-%d %H:%M"), "picked": "C0", "changed": False, "state": "aborted",
            "why": f"the memory guard stopped the probe of {cid} ({str(why)[:160]}): the tuning was aborted, nothing was stored, the plan as it is runs. It is tried again at the next start"}


def tune(cands, runner, agent=False, budget_s=BUDGET_S, clock=time.monotonic, say=lambda t: None, progress=lambda t: None, walk=None, check=None, floor=None, floor_edge=None, conv=False):
    """Measure the candidates in order and pick. runner(cand, left_s, decode_tokens) -> {"ok", "load_s", "prompt_tps", "decode_tps", "decode_n", "error"}.
    C0 (the plan as it is) always runs first with whatever time there is; each later candidate starts only when the time left covers a load and probe like
    C0's. When C0 cannot be measured the result is `too_slow` and nothing is picked. Returns the result dict that is stored.
    walk: the plan's --n-cpu-moe (walk_start): after C0 the edge walk (planner map fix 2) puts one more expert layer on the GPU per step until a load fails, decode
    falls more than MARGIN below the best step so far, the plan has no layer left on the CPU, WALK_MAX steps were made or the budget runs out; then the other candidates.
    check(cand) -> (ok, why): a step the commit check would not start is not loaded and ends the walk.
    floor: the lowest --n-cpu-moe the planner says still fits the GPU with only the user's own margin kept (the walk's fit limit, critic H1): a step below it is not loaded.
    Where a model that does not fit spills into shared memory instead of failing to load (Windows), this is the only stop before the spill.
    floor_edge: the part of `floor` that comes from a recorded failed edge (follow-up 7): a load at floor - 2 ran out of GPU memory in an earlier tune and floor - 1 was
    its edge (loaded, reserve eaten, never picked). Neither is loaded again, and the step at the floor is a normal one (it was picked before), not an edge.
    conv: every row is scored by the standard conversation on fixed work (R23; an MTP start, DEFAULTS-1478). A candidate with .first = True (the MTP layout) runs right after
    C0, before the walk, is not limited by `floor` (it is a plan of the launcher's own; the commit check still passes it first) and needs LAYOUT_MARGIN, not MARGIN."""
    t0 = clock()
    rows, base_cost = [], None
    aborted = lambda rows_, cid, why: aborted_result(rows_, cid, why, clock() - t0, budget_s, agent)
    walk_state = {"k": 0, "done": walk is None, "best_dec": None}

    def walk_next():
        """The next step of the edge walk, or None when the walk has ended."""
        if walk_state["done"] or not rows or rows[0]["status"] != "measured":
            walk_state["done"] = True
            return None
        last = next((r for r in reversed(rows) if r["id"] == "C0" or (r["id"].startswith("ncmoe-") and walk_state["k"] > 0)), rows[-1])     # a .first candidate between C0 and the walk is not a walk step
        if walk_state.get("refining"):
            # the one-layer step back after a failed two-layer step: if it loads, it is the step right before a failed load (the edge); if not, the step before it is
            walk_state["refining"] = False
            walk_state["done"] = True
            if last["status"] == "measured":
                last["edge"] = True
                walk_state["end"] = f"ncmoe-{walk_state['k'] + 1} did not load; {last['id']} is at the edge and is not picked"
            else:
                walk_state["end"] = f"ncmoe-{walk_state['k'] + 1} and {last['id']} did not load or run"
                prev = next((r for r in reversed(rows[:-1]) if r["id"].startswith("ncmoe-") and r["status"] == "measured"), None)
                if prev is not None:
                    prev["edge"] = True
                    walk_state["end"] += f"; {prev['id']} is at the edge and is not picked"
            return None
        if walk_state["k"] > 0:
            if last["status"] != "measured" and walk_state.get("stride") == 2:
                # LAUNCHER-1225: a two-layer step failed: step back one layer once (the edge may be between the two)
                c = walk_candidate(walk_state["k"] - 1)
                if check is None or check(c)[0]:
                    walk_state["k"] -= 1
                    walk_state["n"] = walk_state.get("n", 0) + 1
                    walk_state["refining"], walk_state["stride"] = True, 1
                    return c
            if last["status"] != "measured":
                walk_state["done"], walk_state["end"] = True, f"{last['id']} did not load or run"
                prev = next((r for r in reversed(rows[:-1]) if r["id"].startswith("ncmoe-") and r["status"] == "measured"), None)
                if prev is not None:
                    # the step right before a failed load is at the edge: it loaded, but with less free GPU memory than the reserve keeps (laptop 35B 64k: 425 MiB
                    # free at the edge against a 477 MiB reserve); it is not picked, so the desktop's later growth cannot push the server out of memory or into a spill
                    prev["edge"] = True
                    walk_state["end"] += f"; {prev['id']} is at the edge and is not picked"
                return None
            if walk_state["best_dec"] and last["decode_tps"] < walk_state["best_dec"] * (1 - MARGIN):
                walk_state["done"], walk_state["end"] = True, f"decode fell at {last['id']} ({last['decode_tps']:.1f} against {walk_state['best_dec']:.1f} tok/s)"
                return None
        if last["status"] == "measured":
            walk_state["best_dec"] = max(walk_state["best_dec"] or 0, last["decode_tps"])
        # LAUNCHER-1225 step 2: two layers per load while the planner's fit limit is known and more than WIDE_FROM layers away (the loads are the budget: a 35B load is
        # 15-20 s), then one; a failed two-layer step steps back one layer (above). Without a known limit (Linux, where a load that does not fit fails) one layer per load.
        stride = 2 if (floor is not None and (walk - walk_state["k"]) - floor > WIDE_FROM) else 1
        k = walk_state["k"] + stride
        if walk_state.get("n", 0) + 1 > WALK_MAX or k > walk:
            walk_state["done"], walk_state["end"] = True, "no expert layer left on the CPU" if k > walk else f"{WALK_MAX} steps made"
            return None
        if floor is not None and walk - k < floor:
            known = floor_edge is not None and floor == floor_edge             # the stricter limit is the recorded failed edge, not the planner's figure
            if known:
                walk_state["done"], walk_state["end"] = True, (f"a load at --n-cpu-moe {floor - 2} ran out of GPU memory before (recorded): the walk does not go below {floor}"
                                                               + ("" if k > 1 else (" (the plan is at or below that: no walk here)" if walk <= floor else "")))
            else:
                walk_state["done"], walk_state["end"] = True, (f"--n-cpu-moe {walk - k} is past the planner's fit limit ({floor}) for this GPU" if k > 1 else
                                                               f"the plan is already at the planner's fit limit ({floor}) for this GPU and reserve: no walk here")
            if k > 1 and not known and last["id"] == f"ncmoe-{k - 1}" and last["status"] == "measured":
                last["edge"] = True         # the step at the fit limit keeps no reserve: at the edge like the step before a failed load, not picked
                walk_state["end"] += f"; {last['id']} is at the edge and is not picked"
            return None
        c = walk_candidate(k)
        if check is not None:
            ok, why = check(c)
            if not ok:
                walk_state["done"], walk_state["end"] = True, f"the commit check would not start {c.id} ({str(why)[:100]})"
                return None
        walk_state["k"] = k
        walk_state["n"] = walk_state.get("n", 0) + 1
        walk_state["stride"] = stride
        return c

    queue = [c for c in cands[1:] if not getattr(c, "first", False)]
    first = [c for c in cands[1:] if getattr(c, "first", False)]
    order = cands[:1]
    slow_load = [None]

    def next_cand():
        if not rows:
            return order[0]
        if first and rows[0]["status"] == "measured":
            return first.pop(0)
        w = walk_next()
        if w is not None:
            return w
        return queue.pop(0) if queue else None

    n_planned = len(cands) + (min(walk, WALK_MAX) if walk else 0)
    while True:
        c = next_cand()
        if c is None:
            break
        left = budget_s - (clock() - t0)
        row = {"id": c.id, "label": c.label, "status": "not measured", "edits": c.edits}
        n = DECODE_TOKENS
        if c.id != "C0":
            b0 = rows[0]
            fixed = (base_cost - DECODE_TOKENS / b0["decode_tps"]) * 1.15      # load + prompt part of C0's probe, with a margin
            room = left - fixed
            if room < SHORT_MIN / b0["decode_tps"]:
                row["error"] = f"no time left in the {budget_s:.0f} s budget ({left:.0f} s left, load and prompt alone take about {fixed:.0f} s)"
                rows.append(row)
                if c.id.startswith("ncmoe-") and walk is not None:
                    walk_state["done"], walk_state["end"] = True, "the time budget ran out"
                continue
            n = min(DECODE_TOKENS, int(b0["decode_tps"] * room))
        progress(f"trying plan {len(rows) + 1} of " + (f"{len(cands)}" if walk is None else f"at most {n_planned}") + f": {c.id} ({c.label})")      # LAUNCHER-1041: the control page lists this while the server is still "starting"
        s = clock()
        if c.id == "C0":
            c.load_cap = SLOW_LOAD_S          # critic of 59abd70: a cold load on a slow disk is stopped at 60 s instead of eating the whole budget
        try:
            r = runner(c, left, n) or {}
        except Exception as e:                      # a runner that raises is a failed candidate, never a failed start
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        took = clock() - s
        if r.get("guard_stop"):             # LAUNCHER-1042: the memory guard stopped a probe: no more loads under memory pressure, nothing is stored, the plan as it is runs
            row.update(status="stopped", error=str(r["guard_stop"])[:200])
            rows.append(row)
            say(row_line(row))
            return aborted(rows, c.id, r["guard_stop"])
        row.update({k: r.get(k) for k in ("load_s", "prompt_tps", "decode_tps", "decode_n", "error")})
        row["took_s"] = round(took, 1)
        if r.get("ok") and r.get("prompt_tps") and r.get("decode_tps"):
            row["status"] = "measured"
            row["short_probe"] = bool((r.get("decode_n") or n) < DECODE_TOKENS)
            row["score_s"] = round(score(row, agent, conv), 2)
            if c.id == "C0":
                base_cost = max(took, 1e-3)      # a coarse clock (Windows, ~16 ms) reads 0.0 for an instant fake probe: 0 is falsy and skipped the second baseline run and the confirm run
        else:
            row["status"] = "failed"
        rows.append(row)
        say(row_line(row))
        if c.id == "C0" and r.get("slow_load"):
            slow_load[0] = float(r.get("load_s") or SLOW_LOAD_S)
            break
        if c.id == "C0" and row["status"] != "measured":
            break
        if c.id == "C0" and (row.get("load_s") or 0) > SLOW_LOAD_S:
            slow_load[0] = row["load_s"]
            break
    # the plan as it is, a second time (RULES 4: a screen needs A and A2): C0 ran first, cold, so a later plan can look faster only because the files and clocks were warm
    if rows and rows[0]["status"] == "measured" and base_cost and slow_load[0] is None:
        left = budget_s - (clock() - t0)
        if left >= base_cost * 1.15:
            c0b = {"id": "C0b", "label": "the plan as it is, again (noise check)", "status": "not measured", "edits": []}
            progress("trying the plan as it is a second time (noise check)")
            try:
                r = runner(Candidate("C0", c0b["label"], []), left, DECODE_TOKENS) or {}
            except Exception as e:
                r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            if r.get("guard_stop"):         # the same rule as in the loop: a guard stop anywhere aborts the tune and stores nothing
                c0b.update(status="stopped", error=str(r["guard_stop"])[:200])
                rows.append(c0b)
                say(row_line(c0b))
                return aborted(rows, "C0b", r["guard_stop"])
            c0b.update({k: r.get(k) for k in ("load_s", "prompt_tps", "decode_tps", "decode_n", "error")})
            if r.get("ok") and r.get("prompt_tps") and r.get("decode_tps"):
                c0b.update(status="measured", short_probe=False, score_s=round(score(c0b, agent, conv), 2))
            else:
                c0b["status"] = "failed"
            rows.append(c0b)
            say(row_line(c0b))
    # LAUNCHER-1225 step 2 (interleaved rounds): the leading candidate is loaded and measured a second time after the second run of the plan
    # as it is, so the order is C0, candidates, C0b, best again (A B .. A B). A pick must win with BOTH of its runs against the better baseline run; a lead that came from a
    # warm cache, a cooler GPU or one lucky probe does not survive that. Runs only when the time for one more load is left; a confirm that does not load or run means no pick.
    lead = None
    if rows and rows[0]["status"] == "measured" and base_cost:
        ms = [r for r in rows if r["status"] == "measured" and r["id"] not in ("C0b", "confirm") and not r.get("edge")]
        lead = min(ms, key=lambda r: r["score_s"]) if ms else None
        if lead is not None and lead["id"] != "C0":
            left = budget_s - (clock() - t0)
            if left >= base_cost * 1.15:
                conf = {"id": "confirm", "label": f"{lead['id']} again (confirm run)", "status": "not measured", "edits": lead.get("edits") or [], "of": lead["id"]}
                progress(f"trying {lead['id']} a second time (confirm run)")
                try:
                    r = runner(Candidate(lead["id"], conf["label"], lead.get("edits") or []), left, DECODE_TOKENS) or {}
                except Exception as e:
                    r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                if r.get("guard_stop"):
                    conf.update(status="stopped", error=str(r["guard_stop"])[:200])
                    rows.append(conf)
                    say(row_line(conf))
                    return aborted(rows, "confirm", r["guard_stop"])
                conf.update({k: r.get(k) for k in ("load_s", "prompt_tps", "decode_tps", "decode_n", "error")})
                if r.get("ok") and r.get("prompt_tps") and r.get("decode_tps"):
                    conf.update(status="measured", short_probe=bool((r.get("decode_n") or DECODE_TOKENS) < DECODE_TOKENS), score_s=round(score(conf, agent, conv), 2))
                else:
                    conf["status"] = "failed"
                rows.append(conf)
                say(row_line(conf))
    total = clock() - t0
    base = rows[0] if rows else None
    res = {"rows": rows, "total_s": round(total, 1), "budget_s": budget_s, "agent": agent, "prompt_tokens": PROMPT_TOKENS, "decode_tokens": DECODE_TOKENS,
           "ub_untested": getattr(cands[0], "ub_untested", None) if cands else None,
           "tuned_at": time.strftime("%Y-%m-%d %H:%M"), "picked": "C0", "changed": False, "score_prompt": SCORE_PROMPT_AGENT if agent else SCORE_PROMPT,
           "tune_id": os.urandom(8).hex()}        # LAUNCHER-1466: one tune's identity (tuned_at is per minute)
    if conv:
        res["score"] = {"kind": "conversation", "prompt_tokens": CONV_PROMPT_TOKENS, "decode_tokens": CONV_DECODE_TOKENS}
    if walk is not None:
        res["walk"] = {"from": walk, "steps": walk_state.get("n", 0), "layers": walk_state["k"], "end": walk_state.get("end") or "not started (the plan as it is could not be measured)"}
        if walk_state.get("end") == "the time budget ran out":
            res["walk_cut"] = True          # LAUNCHER-1185: where the walk stopped depended on load times, not on the measurements: the pick is measured again (walk_cut_retry)
    if slow_load[0] is not None:
        # not stored (the launcher skips saving state "slow_load"): the start that follows reads the file into the page cache, so the next start measures again with a warm load
        res.update(state="slow_load", slow_load=round(slow_load[0], 1), why=f"the plan as it is stays: its load took {slow_load[0]:.0f} s or more (the limit for tuning is {SLOW_LOAD_S:.0f} s), so "
                                                                         "no other plan was loaded; nothing is stored, the next start tries again (the file is then in the page cache)")
        return res
    if not base or base["status"] != "measured":
        err = (base or {}).get("error") or "no result"
        if "stopped while loading" in err:       # llama-server crashed: slow loading is not the reason (the Granite 1B abort showed this text for a 6 s crash)
            res.update(state="too_slow", why=f"the plan as it is could not be measured: {err}; nothing was changed. The server start retries on its own where it can; --retune tries the measuring again")
        else:
            res.update(state="too_slow", why=f"the plan as it is could not be measured in {budget_s:.0f} s ({err}); nothing was changed. "
                                             "A model that takes longer than the budget to load is not tuned automatically; --retune tries again")
        return res
    again = next((r for r in rows if r["id"] == "C0b" and r["status"] == "measured"), None)
    noise = ""
    if again:
        spread = max(abs(again["decode_tps"] - base["decode_tps"]) / max(again["decode_tps"], base["decode_tps"]), abs(again["prompt_tps"] - base["prompt_tps"]) / max(again["prompt_tps"], base["prompt_tps"]))
        if again["score_s"] < base["score_s"]:
            base = again                                    # the harder baseline: the better of its two runs
        if spread > MARGIN:
            noise = f" (the plan as it is moved {spread * 100:.0f} % between its two runs: a cold first run or noise, the better run is the baseline)"
        res["baseline_spread"] = round(spread, 3)
    best = min((r for r in rows if r["status"] == "measured" and r["id"] not in ("C0b", "confirm") and not r.get("edge")), key=lambda r: r["score_s"])
    conf = next((r for r in rows if r["id"] == "confirm"), None)
    confirm_note = ""
    best_score = best["score_s"]
    if best["id"] != "C0" and conf is not None and conf.get("of") == best["id"]:
        if conf["status"] == "measured":
            best_score = max(best["score_s"], conf["score_s"])          # the worse of its two runs must still win
            res["confirm_spread"] = round(abs(conf["score_s"] - best["score_s"]) / max(conf["score_s"], best["score_s"]), 3)
            confirm_note = f"; confirmed by a second run (its slower run counts: {best_score:.1f} s against {base['score_s']:.1f} s)"
        else:
            best_score = None                                              # it did not load or run a second time: not picked
            confirm_note = f"; its confirm run {conf['status']} ({str(conf.get('error') or '')[:80]})"
    elif best["id"] != "C0":
        best_score = None             # critic of 59abd70: a one-run leader is not picked (one run can be a lucky one); the plan as it is stays and --retune measures again
        confirm_note = "; not picked: no time was left for its confirm run (one run is not enough)"
    gain = (1 - best_score / base["score_s"] if best_score else 0.0) if best["id"] != "C0" else 0.0
    need = max(LAYOUT_MARGIN if best["id"] == LAYOUT_ID else MARGIN, 2 * res.get("baseline_spread", 0.0))      # LAUNCHER-1045 (margin part): a plan must beat the baseline by more than twice the baseline's own run-to-run spread
    if best["id"] != "C0" and gain >= need:
        res.update(picked=best["id"], changed=True, state="tuned",
                   why=f"{best['id']} ({best['label']}) was {gain * 100:.0f} % faster than the plan as it is for "
                       + (f"a conversation of {CONV_PROMPT_TOKENS} prompt plus {CONV_DECODE_TOKENS} generated tokens (fixed work, R23) " if conv else
                          f"a {SCORE_PROMPT_AGENT if agent else SCORE_PROMPT}-token prompt plus {DECODE_TOKENS} generated tokens ")
                       + f"(prompt {best['prompt_tps']:.0f} vs {base['prompt_tps']:.0f} tok/s, decode {best['decode_tps']:.1f} vs {base['decode_tps']:.1f} tok/s)" + confirm_note + noise)
    else:
        # INKLING-1250 (r3b, 12-11): a lead with no confirm run used to print "at 0 %" after measuring prompt 200 vs 120 tok/s: its one-run figure is said as what it is
        one = (1 - best["score_s"] / base["score_s"]) if best["id"] != "C0" and base.get("score_s") else 0.0
        if best["id"] != "C0" and best_score is None:
            near = (f"; the best other was {best['id']}, {one * 100:.0f} % {'faster' if one >= 0 else 'slower'} in its one run (prompt {best['prompt_tps']:.0f} vs "
                    f"{base['prompt_tps']:.0f} tok/s, decode {best['decode_tps']:.1f} vs {base['decode_tps']:.1f} tok/s){confirm_note}")
            head = (f"the plan as it is stays: {best['id']} was not confirmed" if one >= need else f"the plan as it is stays: no candidate was {need * 100:.0f} % faster")
        else:
            near = f"; the best other was {best['id']} at {gain * 100:.0f} %{confirm_note}" if best["id"] != "C0" else ""
            head = f"the plan as it is stays: no candidate was {need * 100:.0f} % faster"
        res.update(state="tuned", partial=any(r["status"] == "not measured" for r in rows), why=head + near + noise
                                     + ("" if sum(r["status"] == "measured" and r["id"] != "C0b" for r in rows) > 1 else " (only the plan itself could be measured in the time; --retune tries again, e.g. with the model already in the page cache)"))
    return res


def walk_cut_tries(res, prev):
    """LAUNCHER-1185: how many tunes in a row ended with the walk cut by the time budget, counting this one (0 when this one was not cut)."""
    if not res.get("walk_cut"):
        return 0
    return (int(prev.get("walk_cut_tries") or 1) + 1) if (prev and prev.get("walk_cut")) else 1


def same_tune(x, y):
    """LAUNCHER-1466: x and y are the same stored tune (tune_id; results stored before it: tuned_at and total_s)."""
    if not x or not y:
        return False
    if x.get("tune_id") or y.get("tune_id"):
        return x.get("tune_id") == y.get("tune_id")
    return x.get("tuned_at") == y.get("tuned_at") and x.get("total_s") == y.get("total_s")


def walk_cut_retry(stored):
    """LAUNCHER-1185: True when a stored pick came from a walk the time budget cut and fewer than WALK_CUT_TRIES tunes were made: the next real start measures
    again (its loads come from the page cache, so the walk usually reaches its own end), so the pick no longer depends on how fast the first loads were."""
    return bool(stored and stored.get("walk_cut") and not stored.get("bad") and int(stored.get("walk_cut_tries") or 1) < WALK_CUT_TRIES)


def row_line(r):
    if r["status"] == "measured":
        sp = f" (short probe, {r.get('decode_n')} tokens)" if r.get("short_probe") else ""
        return f"{r['id']:<9} {r['label']}: prompt {r['prompt_tps']:.0f} tok/s, decode {r['decode_tps']:.1f} tok/s{sp}, load {r.get('load_s') or 0:.0f} s"
    return f"{r['id']:<9} {r['label']}: {r['status']}" + (f" ({str(r['error'])[:120]})" if r.get("error") else "")


PICK_MAX_AGE_DAYS = 30      # a stored pick was measured on one day's drivers, llama.cpp build and desktop load: after 30 days it is measured again (LAUNCHER-994 review)


def pick_age_days(result, now=None):
    """Days since the stored result was tuned ("tuned_at" is local time, "%Y-%m-%d %H:%M"); None when it has no readable date."""
    import time as _t
    try:
        t = _t.mktime(_t.strptime(result.get("tuned_at") or "", "%Y-%m-%d %H:%M"))
    except (ValueError, OverflowError, TypeError):
        return None
    return ((now if now is not None else _t.time()) - t) / 86400.0


def edits_fit_free_vram(stored, free_now, slack_mib=512):
    """The stored pick may add GPU use only when the free GPU memory now is at least what it was when the pick was measured (minus slack_mib); False when either figure is missing."""
    then = stored.get("free_vram_mib")
    if not then or not free_now:
        return False
    return free_now / 2**20 >= then - slack_mib


def adds_gpu_use(cmd, edits):
    """True when the pick puts more on the GPU than the plan it is applied to: expert layers moved from the CPU (--n-cpu-moe lower) or a bigger micro-batch (-ub: a bigger
    compute buffer). Such a pick was measured with the free GPU memory of that day."""
    for e in edits or []:
        if e.get("flag") == "--n-cpu-moe" and int(e.get("delta", 0) or 0) < 0:
            return True
        if e.get("flag") in ("-ub", "--ubatch-size"):
            try:
                if int(e.get("value")) > int(flag_value(cmd, "-ub", "--ubatch-size") or 0):
                    return True
            except (TypeError, ValueError):
                pass
    return False


def replay_edits(cmd, stored, free_now, slack_mib=512, floor=None):
    """(edits to apply at this start, note or None). A stored pick is applied at every later start. An edit that puts more on the GPU than the plan (--n-cpu-moe lower, a bigger
    -ub) was measured with the free GPU memory of that day: it is left out for this start unless the free memory now is at least that (minus slack_mib); the other edits of the pick
    still apply (partial replay: the idea is from the outside review of 7c3d024). A stored result without the figure, or no reading now, cannot be compared: held back too - except when there is no reading at either time (the GPU's memory cannot be read
    on this machine): then the pick is applied, as it was at the start that measured it."""
    edits = pick_edits(stored, cmd, floor)
    add = [e for e in edits if adds_gpu_use(cmd, [e])]
    if not add or edits_fit_free_vram(stored, free_now, slack_mib):
        return edits, None
    then = stored.get("free_vram_mib")
    if not then and not free_now:
        return edits, None       # no reading then and none now (a GPU whose memory cannot be read): nothing to compare, nothing to protect: applied as at the first start
    what = ", ".join(e.get("flag", "?") + (f" {e['delta']:+d}" if "delta" in e else f" {e.get('value')}") for e in add)
    if then and free_now:
        why = f"{free_now / 2**30:.1f} GiB of GPU memory is free now against {then / 1024:.1f} GiB when it was measured"
    else:
        why = "the free GPU memory cannot be compared with the day it was measured (not recorded, or not readable now)"
    return [e for e in edits if e not in add], f"the stored pick's part that puts more on the GPU ({what}) is not applied at this start: {why} (--retune measures again)"


def pick_edits(result, cmd=None, floor=None):
    """The stored pick's edits ([] for the plan as it is). cmd: the plan they are applied to now. A pick measured on a plan of --n-cpu-moe B ("base_ncmoe") means the
    layer count B + delta; since the plan learns from loads (planner map fix 1), the plan at a later start can differ from B: the delta is then taken from the plan of
    now so the same layer count runs, and dropped when the plan already puts that many or more layers on the GPU (the plan is then at least as far).
    floor: the planner's fit limit at this start (tune's floor): the replayed count never goes below it (a pick near the edge on a day with less free memory, critic M1)."""
    edits = []
    for r in result.get("rows", []):
        if r["id"] == result.get("picked"):
            edits = r.get("edits") or []
            break
    # a stored pick never changes drafting (the plan decides MTP: on by default since DEFAULTS-1613, --no-mtp off; replay_edits goes through here too)
    edits = [e for e in edits if e.get("dim") != "mtp" and e.get("flag") not in ("--spec-type", "--spec-draft-n-max", "-md", "--model-draft", "--spec-draft-model")]
    base = result.get("base_ncmoe")
    cur = flag_value(cmd or [], "--n-cpu-moe", "-ncmoe")
    if base is None or cur is None or not str(cur).isdigit():
        return edits
    out = []
    for e in edits:
        if e.get("flag") == "--n-cpu-moe" and "delta" in e:
            target = max(0, int(base) + int(e["delta"]))
            # DEFAULTS-1478: the --no-mtp placement is a plan of its own, measured; the MTP plan's walk floor does not apply to it. Kept on purpose (main38 12-14, critic
            # 0b9234a7 F3): it is a measured pick, the commit check passes it before it is loaded, and a spill shows as a slow probe and is not picked
            if floor is not None and int(e["delta"]) < 0 and result.get("picked") != LAYOUT_ID:
                target = max(target, min(int(floor) + 1, int(cur)))      # the step at the fit limit keeps no reserve: never replayed (as in the walk)
            d = target - int(cur)
            if d < 0 or (int(e["delta"]) > 0 and d > 0):
                out.append(dict(e, delta=d))
            continue
        out.append(e)
    return out


def summary_lines(result, cached=False, skipped=(), locked=None, ran=None):
    """The lines the launcher prints and the control page shows."""
    head = "moe-cache: auto-tune: " + ("cached result" + (f" from {result.get('tuned_at')}" if result.get("tuned_at") else "") + " for this model, machine and context (--retune measures again)"
                                      if cached else f"measured {len([r for r in result['rows'] if r['status'] == 'measured'])} of {len(result['rows'])} plans in {result['total_s']:.0f} s "
                                      f"(budget {result['budget_s']:.0f} s)")
    out = [head]
    probe = (f"moe-cache: auto-tune probe: a {result.get('prompt_tokens', PROMPT_TOKENS)}-token prompt and {result.get('decode_tokens', DECODE_TOKENS)} generated tokens per plan "
             "(it ranks the plans; it is not a 64k figure)")
    if not cached:
        out.append(probe)
    for r in result["rows"]:
        out.append("moe-cache: auto-tune:   " + row_line(r))
    if result.get("walk") and not cached:
        w = result["walk"]
        out.append(f"moe-cache: auto-tune: edge walk from --n-cpu-moe {w['from']}: {w['steps']} load(s), {w.get('layers', w['steps'])} expert layer(s) moved to the GPU at most; ended: {w['end']}")
    out.append("moe-cache: auto-tune: " + ("picked " + result["picked"] + ": " if result.get("changed") else "") + result.get("why", ""))
    if result.get("changed") and str(result.get("picked", "")).startswith("ub"):
        # LAUNCHER-1464 (trap 7, token-mode row tune-ub): said where it happens, every start that uses the pick
        out.append("moe-cache: auto-tune: this pick changes the micro-batch (-ub), which changes the rounding: answers can differ slightly from the first start's and "
                   "plain llama.cpp's (--exact, MOE_CACHE_NO_AUTOTUNE=1 or your own --ub keeps the plan's -ub)")
    if result.get("ub_untested"):
        # LAUNCHER-1563: the probe reads a short prompt, so a bigger micro-batch cannot be told apart from the plan's; say it instead of looking tuned
        out.append(f"moe-cache: auto-tune: the micro-batch (-ub {result['ub_untested']}) was NOT tuned: the probe prompt has {result.get('prompt_tokens', PROMPT_TOKENS)} tokens, "
                   f"too short to rank -ub {int(result['ub_untested']) * 2}; the plan's own -ub rule stands (--ub N sets it)")
    if locked:
        out.append("moe-cache: auto-tune: left alone (yours or not applicable): " + ", ".join(f"{d} ({w})" for d, w in sorted(locked.items())))
    if skipped:
        out.append("moe-cache: auto-tune: not applied (your flags win): " + ", ".join(skipped))
    out += layout_lines(result, ran)
    return out
