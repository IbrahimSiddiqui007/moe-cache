#!/usr/bin/env python3
"""LAUNCHER-1676 (q4kv pair, PC 12-24): your own KV type sizes the engine check and its line, and a first start with a new KV type reuses the compute
buffer of a load measured with another KV type (plus a margin) instead of our larger table.

1. The "nearly fits the GPU" line names the expert layers the command really keeps on the CPU, with q4_0 KV as with f16 (the line used to be sized with f16).
2. planner/load_record.lookup: a stored f16 load gives a q4_0 plan its compute buffer + max(10 %, 128 MiB), labelled; not across engine, flash attention, MTP,
   build, context or -ub; a load with the plan's own KV type wins.
3. The plan row gpu_compute_mib says "measured with KV type f16/f16" through the real launch path."""
import json, os, re, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp
import load_record as lr

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

Q4 = ["-ctk", "q4_0", "-ctv", "q4_0"]

# 1. the nearly-fits line against the command, through the real launch path
tmp = tempfile.mkdtemp()
model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
for vram in ("19", "20"):
    for kv in ([], Q4):
        r = lp.run_case("win", ["--ctx", "65536", "--vram", vram], kv, model, tmp)
        out = r["stdout"] + r["stderr"]
        nf = [l for l in out.splitlines() if "nearly fits the GPU" in l]
        cmd = next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
        n = re.search(r"--n-cpu-moe (\d+)", cmd)
        said = re.search(r"(?:stock llama-server keeps|plain llama.cpp's) (\d+)", nf[0]) if nf else None
        label = f"--vram {vram} {'q4_0' if kv else 'f16'}"
        check(bool(nf) and bool(n) and bool(said), f"1 {label}: a nearly-fits line and a command ({len(nf)} line(s), command {'found' if n else 'missing'})")
        if nf and n and said:
            # LAUNCHER-1728 fix 1: the plugin may keep the long-prompt block's room on top of llama.cpp's placement (the floor line names it, in layers), never more
            fl = re.search(r"floor: .*?layers (\d+) vs (\d+) on the CPU", out)
            room = re.search(r"the long-prompt block's room \((\d+) layers", out)
            k = int(room.group(1)) if room else 0
            ns, nc = int(said.group(1)), int(n.group(1))
            check(bool(fl) and int(fl.group(2)) == ns and int(fl.group(1)) == nc and ns <= nc <= ns + k and (nc == ns or k > 0),
                  f"1 {label}: the line's stock count {ns} = the floor line's; the command's --n-cpu-moe {nc} is that plus at most the block's room ({k} layers)")

# 2. lookup with a stored load of another KV type
def store(entries):
    d = tempfile.mkdtemp()
    data = {"schema": lr.SCHEMA, **{k: {} for k in lr.KINDS}}
    for key, e in entries:
        data["buffers"][lr._key(*key)] = e
    with open(lr.store_path(d), "w", encoding="utf-8") as f:
        json.dump(data, f)
    return d

F16 = ("pc", "b1", "m", 65536, 2048, "f16/f16")
E = {"compute_mib": 632.0, "context_mib": 1222.0, "engine": "stock", "mtp": False, "fa": "on", "at": "2026-12-24T12:43"}
def look(d, kv="q4_0", engine="stock", fa="on", mtp=False, build="b1", ctx=65536, ub=2048):
    return lr.lookup(d, "pc", build, "m", ctx, ub, kv, engine, mtp, fa=fa)

d = store([(F16, E)])
m = look(d)
check(m.get("compute_mib") == 632.0 + 128.0, f"2 q4_0 plan, f16 load: compute 632 + 128 MiB margin (got {m.get('compute_mib')})")
check((m.get("compute_from_kv") or {}).get("kv") == "f16/f16", f"2 the source is labelled f16/f16 ({m.get('compute_from_kv')})")
check("context_mib" not in m, "2 the KV cache size is NOT taken from another KV type")
check(lr.kv_other_margin(5000) == 500.0, "2 margin is 10 % above 1280 MiB")
for what, kw in (("engine", {"engine": "plugin"}), ("flash attention", {"fa": "off"}), ("MTP", {"mtp": True}), ("build", {"build": "b2"}),
                 ("context", {"ctx": 32768}), ("micro-batch", {"ub": 4096}), ("no fa given", {"fa": None})):
    check("compute_mib" not in look(d, **kw), f"2 not reused across {what}")
d2 = store([(F16, E), (("pc", "b1", "m", 65536, 2048, "q4_0/q4_0"), dict(E, compute_mib=700.0))])
m2 = look(d2)
check(m2.get("compute_mib") == 700.0 and "compute_from_kv" not in m2, f"2 a load with the plan's own KV type wins ({m2.get('compute_mib')})")
check(look(d, kv=False).get("compute_mib") == 632.0, "2 the f16 plan still reads its own load")

# 3. the plan row through measured_loads -> tune
import gguf_plan
inp = {"non_expert_mib": 1597.0, "buffers": {2048: {"compute_mib": 760.0, "from_kv": {"kv": "f16/f16", "at": "2026-12-24T12:43", "raw_mib": 632.0, "margin_mib": 128.0}}}}
t = gguf_plan.tune(model, 65536, free=19 * 2**30, kv_q8="q4_0", want_cache=False, plugin=False, ub=2048, measured=inp)
txt = json.dumps(t, default=str)
check("measured with KV type f16/f16" in txt, "3 the gpu_compute_mib row says 'measured with KV type f16/f16'")

print("\nkv_plan_fit_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
