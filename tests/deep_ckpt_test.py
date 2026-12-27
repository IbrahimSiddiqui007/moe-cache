#!/usr/bin/env python3
"""SERVER-1743 (rule 6): deep context checkpoints. llama-server thins its checkpoints by --checkpoint-min-step (8192), so in a conversation of short
requests none survives behind the last ~8k tokens; the launcher passes --ctx-checkpoints N --checkpoint-min-step 0, N sized to the RAM left.
PC 2026-12-26 (n1226p1743, plain llama-server b13565, n=1 screens, forecast): an edit 12 requests back re-read 15,239 instead of 53,119 tokens
(Qwen3.8-27B, 64k) and 29,519 instead of 102,393 (Qwen3.6-35B-A3B, 128k). Header-only GGUFs (the model twins of tests/ckpt_reserve_test.py), fake help
texts, standard library only.   python3 tests/deep_ckpt_test.py"""
import contextlib, io, os, struct, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="deep-ckpt-")
# the header writer and Inkling-2-Mini's keys, copied from tests/ckpt_reserve_test.py (it runs its checks at import)
def string(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b

def u32(v): return 4, struct.pack("<I", v)
def arr_u32(xs): return 9, struct.pack("<IQ", 4, len(xs)) + b"".join(struct.pack("<I", x) for x in xs)
def arr_bool(xs): return 9, struct.pack("<IQ", 7, len(xs)) + b"".join(struct.pack("<B", 1 if x else 0) for x in xs)

def write_header(path, arch, keys):
    kv = [("general.architecture", 8, string(arch))] + [(f"{arch}.{k}", t, v) for k, (t, v) in keys.items()]
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    with open(path, "wb") as f:
        f.write(head + b"\0" * ((-len(head)) % 32))

PAT = [i % 6 != 5 for i in range(24)]          # Inkling-2-Mini: every 6th layer full, the rest a 1024-token window
INKLING = {"block_count": u32(24), "embedding_length": u32(2304), "attention.head_count": arr_u32([24] * 24), "attention.head_count_kv": arr_u32([8] * 24),
           "attention.key_length": u32(128), "attention.value_length": u32(128), "attention.key_length_swa": u32(128), "attention.value_length_swa": u32(128),
           "attention.sliding_window": u32(1024), "attention.sliding_window_pattern": arr_bool(PAT), "loop.start": u32(6), "loop.end": u32(18), "loop.count": u32(3),
           "shortconv.l_cache": u32(4), "expert_count": u32(128), "expert_used_count": u32(8)}
model = os.path.join(tmp, "Inkling-2-Mini-twin.gguf"); write_header(model, "inkling2_loop", INKLING)
HELP = "--ctx-checkpoints N  ...\n--checkpoint-min-step N  minimum spacing ...\n"
OLD_HELP = "--ctx-checkpoints N  ...\n"
GIB = 2**30
one = mc.ckpt_reserve_mib(model, 8192, False, ["--ctx-checkpoints", "1"])
check(bool(one) and one[2] > 0, f"the twin model has checkpoints of a known size ({one})")
each = one[2] if one else 1.0
os.environ.pop("MOE_CACHE_CKPT", None); os.environ.pop("MOE_CACHE_DEEP_CKPT", None)

p = mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, HELP)
check(p and p["n"] == mc.DEEP_CKPT_MAX and p["args"] == ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"], f"the model fits with room: 32, min-step 0 ({p and p['args']})")
check(p and "half the RAM left after the model file" in p["line"] and "--no-deep-checkpoints" in p["line"], "the line names the source and the off flag")
check(mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, OLD_HELP) is None, "a llama-server without --checkpoint-min-step: off (nothing it cannot parse)")
check(mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, None) is None, "no help text: off")
# LAUNCHER-1848 (rule 8, main 12-27): your count alone keeps our min step 0; your step alone keeps our fitted count; both = yours, nothing added
p = mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "4"], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--checkpoint-min-step", "0"] and p["n"] == 4 and p["user"] == "count", f"your --ctx-checkpoints 4: kept, our min step 0 added ({p and p['args']})")
check(p and "4 (yours, --ctx-checkpoints)" in p["line"] and "min step 0 (ours" in p["line"] and "8192" in p["line"] and "kept free" not in p["line"]
      and "WARNING" not in p["line"], f"its line names the count (yours) and the step (ours), no RAM claim (the reserve stage says it) ({p and p['line']})")
p = mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "1000"], 2 * GIB, 24 * GIB, HELP)
check(p and p["n"] == 1000 and "WARNING: 1000 checkpoints could take up to" in p["line"], f"your count is not clamped, but a huge one warns ({p and p['line'][-160:]})")
p = mc.deep_ckpt_plan(model, 8192, ["-ctxcp", "4"], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--checkpoint-min-step", "0"], "your -ctxcp 4: the same")
p = mc.deep_ckpt_plan(model, 8192, ["--checkpoint-min-step", "4096"], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--ctx-checkpoints", "32"] and p["user"] == "step" and "min step 4096 (yours" in p["line"] and "32 (ours" in p["line"],
      f"your --checkpoint-min-step 4096: kept, our fitted 32 added ({p and p['args']})")
check(mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "4", "--checkpoint-min-step", "4096"], 2 * GIB, 24 * GIB, HELP) is None, "both yours: nothing added")
check(mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "0"], 2 * GIB, 24 * GIB, HELP) is None, "your --ctx-checkpoints 0 (checkpoints off): nothing added")
check(mc.deep_ckpt_plan(model, 8192, ["--ctx-checkpoints", "4"], 2 * GIB, 24 * GIB, OLD_HELP) is None, "your count on a server without --checkpoint-min-step: nothing added")
os.environ["MOE_CACHE_CKPT"] = "8"
p = mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, HELP)
check(p and p["args"] == ["--ctx-checkpoints", "8", "--checkpoint-min-step", "0"] and "8 (yours, MOE_CACHE_CKPT)" in p["line"],
      f"MOE_CACHE_CKPT=8: its count in every mode, our min step 0 ({p and p['args']})")
os.environ.pop("MOE_CACHE_CKPT")
check(mc.deep_ckpt_plan(model, 8192, [], 2 * GIB, 24 * GIB, HELP, off="--exact") is None, "off: none")

# critic 1767f5d9 F1: a model that fits leaves a margin: at most half of (avail - size - 1.5 GB), so the server keeps room for its KV, buffers, prompt cache
for size_g, avail_g in ((17, 24), (10, 24), (20, 24), (2, 24)):
    p = mc.deep_ckpt_plan(model, 8192, [], size_g * GIB, avail_g * GIB, HELP)
    used = p["mib"] if p else 0
    left = avail_g * 1024 - size_g * 1024 - used
    check(left >= (avail_g - size_g) * 1024 / 2 - 1 or (p and "1/16" in p["source"] and used <= avail_g * 1024 / 16 + 1),
          f"model {size_g} GiB in {avail_g} GiB: {used} MiB of checkpoints leaves {left:.0f} MiB ({p and p['source']})")
# the model does not fit: 1/16 of the server's memory, never more than the room
avail = int(each * 20 * mc.DEEP_CKPT_SHARE * 2**20)          # 1/16 of it holds 20 checkpoints
p = mc.deep_ckpt_plan(model, 8192, [], avail * 2, avail, HELP)
check(p and p["n"] == 20 and "1/16 of the server's memory" in p["source"], f"model bigger than the memory: 1/16 of it, 20 checkpoints ({p and p['n']})")
small = int(each * (mc.DEEP_CKPT_MIN - 1) * mc.DEEP_CKPT_SHARE * 2**20)
check(mc.deep_ckpt_plan(model, 8192, [], small * 2, small, HELP) is None, f"fewer than {mc.DEEP_CKPT_MIN} fit: the old plan stays")
spare = int((mc.DEEP_CKPT_MIN + 3) * each * 2**20)
p = mc.deep_ckpt_plan(model, 8192, [], 100 * GIB, 100 * GIB + spare, HELP)
check(p and p["n"] >= mc.DEEP_CKPT_MIN and p["mib"] <= (100 * GIB + spare) / 2**20 / mc.DEEP_CKPT_SHARE + 1, f"never more than the larger room ({p and p['n']})")

# the stage: extra grows in place, a.deep_ckpt is set, off switches say so
def stage(opts=None, env=None, extra=None, help_text=HELP):
    a = types.SimpleNamespace(**{"agent": False, "exact": False, "stock": False, "no_deep_ckpt": False, **(opts or {})})
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    real = mc.ls_help
    mc.ls_help = lambda ls, run=None: help_text
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            ex = list(extra or [])
            mc.deep_ckpt_stage(a, ex, model, 8192, "llama-server", None, 2 * GIB, 24 * GIB)
    finally:
        mc.ls_help = real
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return a, ex, out.getvalue()

a, ex, txt = stage()
check(ex[-4:] == ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"] and a.deep_ckpt and a.deep_ckpt["n"] == 32, f"stage: the flags go in ({ex})")
check("32 kept deep" in txt, "stage: one start line")
check(a.deep_ckpt_row and a.deep_ckpt_row[0] == 32 and a.deep_ckpt_row[1] == "probe", f"stage: the plan-file row ({a.deep_ckpt_row})")
for opts, env, word in (({"no_deep_ckpt": True}, None, "--no-deep-checkpoints"), (None, {"MOE_CACHE_DEEP_CKPT": "0"}, "MOE_CACHE_DEEP_CKPT=0"),
                        ({"exact": True}, None, "--exact")):
    a, ex, txt = stage(opts, env)
    check(ex == [] and a.deep_ckpt is None and f"deep checkpoints off ({word})" in txt, f"{word}: off, said in one line")
    check(a.deep_ckpt_row and a.deep_ckpt_row[0] == 0 and a.deep_ckpt_row[1] == "user" and word in a.deep_ckpt_row[2], f"{word}: the row says off and why")
a, ex, txt = stage({"stock": True})
check(ex == [] and a.deep_ckpt is None and "deep checkpoints" not in txt, "--stock (the comparison arm): off, no line")
a, ex, txt = stage(extra=["--ctx-checkpoints", "0"])
check(ex == ["--ctx-checkpoints", "0"] and a.deep_ckpt is None, "a -ctxcp 0 already there (the AMD + Windows + qwen4exp rule) is kept")
a, ex, txt = stage(extra=["--ctx-checkpoints", "8"])
check(ex == ["--ctx-checkpoints", "8", "--checkpoint-min-step", "0"] and a.deep_ckpt_row == (8, "user", "8 (yours), min step 0 (ours)"),
      f"stage, your --ctx-checkpoints 8 (n1228ckpt1848's C8): our min step 0 joins it, the row says whose is which ({ex}, {a.deep_ckpt_row})")
check("8 (yours, --ctx-checkpoints), min step 0 (ours" in txt, "stage: its start line")
a, ex, txt = stage({"agent": True}, extra=["--ctx-checkpoints", "8"])
check(hasattr(mc, "agent_stage"), "agent_stage is reachable from the test"); a.no_warm, a.project = True, None; mc.agent_stage(a, ex, model)
check(ex.count("--ctx-checkpoints") == 1 and mc.arg_after(ex, "--ctx-checkpoints") == "8" and mc.arg_after(ex, "--checkpoint-min-step") == "0",
      f"agent mode with your count: one --ctx-checkpoints (yours), min step 0 ({ex})")
for extra_, env_, want in ((["--ctx-checkpoints", "abc"], None, "your --ctx-checkpoints abc"),
                           (["--ctx-checkpoints", "4", "--checkpoint-min-step", "64"], None, "count and spacing (both yours)")):
    a, ex, txt = stage(env=env_, extra=extra_)
    check(a.deep_ckpt is None and a.deep_ckpt_row and want in a.deep_ckpt_row[2], f"row text for {extra_ or env_}: its own cause ({a.deep_ckpt_row})")
a, ex, txt = stage(extra=["--ctx-checkpoints", "0"])
check(a.deep_ckpt is None and a.deep_ckpt_row is None and ex == ["--ctx-checkpoints", "0"], "your --ctx-checkpoints 0: checkpoints off, nothing added, no row")
for opts_ in (None, {"agent": True}):
    a, ex, txt = stage(opts_, env={"MOE_CACHE_CKPT": "0"})
    check(ex == ["--ctx-checkpoints", "0"] and a.deep_ckpt is None and a.deep_ckpt_row == (0, "user", "MOE_CACHE_CKPT=0: checkpoints off")
          and "context checkpoints: off (MOE_CACHE_CKPT=0)" in txt, f"MOE_CACHE_CKPT=0 ({'agent' if opts_ else 'not agent'} mode): --ctx-checkpoints 0 passed, said ({ex}, {a.deep_ckpt_row})")
for opts_ in ({"exact": True}, {"stock": True}, {"no_deep_ckpt": True}):
    a, ex, txt = stage(opts_, env={"MOE_CACHE_CKPT": "0"})
    check(ex == ["--ctx-checkpoints", "0"] and a.deep_ckpt_row == (0, "user", "MOE_CACHE_CKPT=0: checkpoints off") and "context checkpoints: off (MOE_CACHE_CKPT=0)" in txt,
          f"MOE_CACHE_CKPT=0 with {list(opts_)[0]}: still passed and said (critic 3d0b951a; {ex})")
a, ex, txt = stage({"exact": True}, env={"MOE_CACHE_CKPT": "0"}, extra=["--ctx-checkpoints", "4"])
check(ex == ["--ctx-checkpoints", "4"], f"MOE_CACHE_CKPT=0 with your own --ctx-checkpoints 4 and --exact: yours wins, nothing added ({ex})")
a, ex, txt = stage({"agent": True}, env={"MOE_CACHE_CKPT": "0"})
a.no_warm, a.project = True, None
os.environ["MOE_CACHE_CKPT"] = "0"
try:
    mc.agent_stage(a, ex, model)
finally:
    os.environ.pop("MOE_CACHE_CKPT")
check(ex.count("--ctx-checkpoints") == 1 and mc.arg_after(ex, "--ctx-checkpoints") == "0", f"agent mode with MOE_CACHE_CKPT=0: one count, 0 ({ex})")
a, ex, txt = stage(help_text=OLD_HELP, extra=["--ctx-checkpoints", "4"])
check(a.deep_ckpt_row and "no --checkpoint-min-step" in a.deep_ckpt_row[2], f"row text for an old server: its own cause ({a.deep_ckpt_row})")
a, ex, txt = stage({"agent": True}, env={"MOE_CACHE_CKPT": "4"})
a.no_warm, a.project = True, None
saved = os.environ.get("MOE_CACHE_CKPT"); os.environ["MOE_CACHE_CKPT"] = "4"
try:
    mc.agent_stage(a, ex, model)
finally:
    os.environ.pop("MOE_CACHE_CKPT") if saved is None else os.environ.__setitem__("MOE_CACHE_CKPT", saved)
check(ex.count("--ctx-checkpoints") == 1 and mc.arg_after(ex, "--ctx-checkpoints") == "4" and mc.arg_after(ex, "--checkpoint-min-step") == "0",
      f"agent mode with MOE_CACHE_CKPT=4: one count (4), min step 0 ({ex})")
a, ex, txt = stage({"agent": True})
check(a.deep_ckpt and mc.arg_after(ex, "--ctx-checkpoints") == "32", "agent mode: deep too (agent_stage then keeps it instead of its 8)")

# the reserve: ckpt_reserve_mib reads the deep N from extra
r = mc.ckpt_reserve_mib(model, 8192, False, ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"])
check(r and r[1] == 32 and abs(r[0] - 32 * each) < 2, f"the reserve counts the deep checkpoints ({r})")
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
check("ck = ckpt[0] if (ckpt and (a.agent or deep) and not ck_off) else 0" in src, "the reserve applies in every mode when deep is on (the line this test mirrors)")
check(src.count("    deep_ckpt_stage(a, extra, model, ctx, ls, machine, size, avail)      # SERVER-1743") == 1
      and src.index("deep_ckpt_stage(a, extra, model, ctx") < src.index("alias, slotdir = agent_stage(a, extra, model)"), "the stage runs before agent_stage")
help_src = open(os.path.join(HERE, "..", "bin", "mcinc_planobj.py")).read()
check('"--no-deep-checkpoints", dest="no_deep_ckpt"' in help_src and "--no-deep-checkpoints  keep llama-server's own" in help_src, "the off flag and its help line")

print("deep ckpt test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
