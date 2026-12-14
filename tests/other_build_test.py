#!/usr/bin/env python3
"""LAUNCHER-1521 (PC 2026-12-14, kit 0f6ccfc7): the first start of a new kit planned Qwen3.6-35B-A3B with the compute-buffer table (1750 MiB, "a stored load ... was skipped:
another llama.cpp build") and put 25 expert layers on the CPU; the next start, from its own load, 21. Checks of the fix (planner/load_record.py lookup base=):
  1. a load of another build of the SAME llama.cpp base tag (PATCHES-moe-cache.txt) sizes the compute buffer, plus max(10 %, 256 MiB); the plan row names the build, the date
     and the margin, and the --n-cpu-moe equals the plan made from that figure;
  2. another base tag: the table, and the row says the stored load was skipped;
  3. no tag on either side (older record, official build): the table, as before;
  4. this build's own load wins over another build's; the newest other-build load wins among several;
  5. the margin is max(10 %, 256 MiB).
Model-free (a header twin, fake llama-server files)."""
import atexit
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan            # noqa: E402
import load_record as lr    # noqa: E402

MIB = 1048576
fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


if os.name == "nt":
    print("other build checks: run on Linux and macOS only")
    sys.exit(0)

from twin35b import make_twin   # noqa: E402
tmp = tempfile.mkdtemp(prefix="lr1521-")
atexit.register(shutil.rmtree, tmp, True)
TWIN = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(TWIN)
lay = gguf_plan.model_layout(TWIN)
import moe_cache as mc   # noqa: E402
mc.say = lambda *a, **k: None

with open(os.path.join(HERE, "tests", "data", "load_logs", "laptop_35b_32k_lv4.txt"), encoding="utf-8", errors="replace") as f:
    lv4 = lr.parse_log(f.read().splitlines())            # compute 660.02 MiB at -ub 2048, 32k
GID = "listdev:AMD Radeon RX 9070 XT:16304;driver 32.0.21025.1"
MID = lr.model_id(TWIN)


class _M:
    def gpu_identity(self): return GID


A = types.SimpleNamespace(vram=None, vram_user=None)


def kit(name, tag, body):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    p = os.path.join(d, "llama-server")
    open(p, "w").write(body)
    if tag:
        open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(f"llama.cpp {tag} + moe-cache patches 0004,0020 built in, switches all off\n")
    return p


def rows(measured):
    t = gguf_plan.tune(TWIN, 32768, free=8161 * MIB, want_cache=False, kv_q8=False, plugin=True, measured=measured, free_source="room", mtp=False)
    return {r["setting"]: r for r in t["inputs"]}, t


def store(ls, tag, at="2026-12-14T12:39:00", scale=1.0):
    ent = lr.entries(lv4, 32768, 2048, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
    ent["buffers"] = dict(ent["buffers"], at=at, compute_mib=ent["buffers"]["compute_mib"] * scale)
    lr.save(CACHE, GID, lr.build_id(ls), MID, 32768, 2048, ("f16", "f16"), "plugin", False, ent, free_source="room", base=tag)


def fresh():
    global CACHE
    CACHE = tempfile.mkdtemp(prefix="lr1521-cache-", dir=tmp)
    mc.CACHE_DIR = CACHE


def ml(ls):
    return mc.measured_loads(A, ls, TWIN, 32768, False, _M(), True, False, None, "room")


KA = kit("kit-a", "b12969", "build a")
KB = kit("kit-b", "b12969", "build b")
KC = kit("kit-c", "b13000", "build c")
KN = kit("kit-n", None, "build n")
check(len({lr.build_id(k) for k in (KA, KB, KC, KN)}) == 4, "four different build ids")
check(mc.llama_base_tag(KA) == "b12969" and mc.llama_base_tag(KN) == "", "the base tag comes from PATCHES-moe-cache.txt ('' without it)")

# 1
fresh()
store(KA, "b12969")
raw = 660.02
want = raw + max(raw * 0.10, 256.0)
m = ml(KB)
got = m.get("buffers", {}).get(2048, {}).get("compute_mib")
check(got is not None and abs(got - want) < 0.05, f"build B (same tag) plans from build A's compute buffer + max(10 %, 256 MiB): {got} vs {want:.2f}")
r, t = rows(m)
row = r["gpu_compute_mib"]
check(row["source"] == "measured" and "measured on build" in row["why"] and lr.build_id(KA)[:8] in row["why"] and "2026-12-14" in row["why"] and "+256 MiB margin" in row["why"],
      f"the plan row names the build, the date and the margin ({row['why']})")
fresh()
own = lr.entries(lv4, 32768, 2048, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
own["buffers"] = dict(own["buffers"], compute_mib=want)
lr.save(CACHE, GID, lr.build_id(KB), MID, 32768, 2048, ("f16", "f16"), "plugin", False, own, free_source="room")
r_own, t_own = rows(ml(KB))
check(t["n_cpu_moe"] == t_own["n_cpu_moe"], f"--n-cpu-moe of the fallback plan ({t['n_cpu_moe']}) equals the plan from a load of build B's own at that figure ({t_own['n_cpu_moe']})")
r_tab, t_tab = rows({"miss": "x"})
check(t["n_cpu_moe"] <= t_tab["n_cpu_moe"], f"...and is not more careful than the table's plan ({t_tab['n_cpu_moe']})")

# 2
fresh()
store(KA, "b12969")
m2 = ml(KC)
r2, _ = rows(m2)
check("buffers" not in m2 and r2["gpu_compute_mib"]["source"] == "constant" and "another llama.cpp build" in r2["gpu_compute_mib"]["why"],
      f"another base tag: the table, and the row says the stored load was skipped ({r2['gpu_compute_mib']['why'][:120]})")

# 3
fresh()
store(KA, None)
check("buffers" not in ml(KB), "a record with no tag is not used by another build")
fresh()
store(KA, "b12969")
check("buffers" not in ml(KN), "a build with no tag does not borrow another build's load")

# 4
fresh()
store(KA, "b12969", at="2026-12-13T10:00:00", scale=2.0)
store(KC, "b12969", at="2026-12-14T09:00:00", scale=1.0)           # the same tag under another build id: the newest of the two
mw = ml(KB)
check(abs(mw["buffers"][2048]["compute_mib"] - want) < 0.05, f"the newest other-build load wins ({mw['buffers'][2048]['compute_mib']:.1f})")
store(KB, "b12969", at="2026-12-14T11:00:00", scale=1.5)
mo = ml(KB)
check(abs(mo["buffers"][2048]["compute_mib"] - 660.02 * 1.5) < 0.05 and "from_build" not in mo["buffers"][2048], "this build's own load wins, with no margin and no 'measured on build' note")

# 5
check(lr.other_build_margin(100) == 256.0 and abs(lr.other_build_margin(4000) - 400.0) < 1e-9, "the margin is max(10 %, 256 MiB)")

print("\nother build checks: " + ("FAILED: " + "; ".join(fails) if fails else "all passed"))
sys.exit(1 if fails else 0)
