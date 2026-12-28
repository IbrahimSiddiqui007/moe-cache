#!/usr/bin/env python3
"""LAUNCHER-1592 B' (owner box E-176, plan_1592_firststart.md v3, R21 review F/H1-H4, L2, M1-M4): the FIRST start of a new kit sizes the compute buffer from another build's real load
of the same llama.cpp base tag. Before: plus max(10 %, 256 MiB). Now: when the donor's load has a llama-fit-params figure stored beside it and THIS kit's own fit-params (same recipe, same
context / -ub / KV / -fa) gives the same figure within 1 %, the donor's real load is used as it is (margin 0); a ratio within 0.8-1.25 scales it (never below x 0.99); anything else,
and every missing piece, keeps today's margin and says why. The fit figure is a bias-cancelling probe, never a size (it reads 1.9-3.1x the real buffer): stored in its own fields, never a
buffer, a donor figure or an input of anything but this rule. Model-free (a header twin, fake llama-server files, a stubbed probe).
Forecast only: one model class on our PC (Qwen4-35B-A3B, kits of one llama commit); across different llama commits untested."""
import atexit
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import os, time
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
    print("SKIP other build fit checks: run on Linux and macOS only (the header twin is a sparse file)")
    sys.exit(0)

# ---- the rule itself (pure) ----
R1 = "r3|dev=|pin="
m, t = lr.fit_rule(1000.0, 5000.0, 5020.0, R1, R1)
check(m == 0.0 and "same figure" in t, f"equal within 1 % (5000 vs 5020): margin 0 ({t})")
m, t = lr.fit_rule(1000.0, 5000.0, 5100.0, R1, R1)
check(m is not None and abs(m - 20.0) < 0.01 and "scaled" in t, f"+2 %: the donor's load is scaled by the ratio: margin {m}")
m, t = lr.fit_rule(1000.0, 5000.0, 4900.0, R1, R1)
check(m is not None and abs(m - (-10.0)) < 0.01, f"-2 %: scaled down but never below x 0.99 of the donor's load: margin {m}")
m, t = lr.fit_rule(1000.0, 5000.0, 3500.0, R1, R1)
check(m is None and "outside" in t, f"-30 %: outside the band, today's margin stays ({t})")
m, t = lr.fit_rule(1000.0, 5000.0, 7000.0, R1, R1)
check(m is None and "outside" in t, f"+40 %: outside the band ({t})")
check(lr.fit_rule(1000.0, None, 5000.0, R1, R1)[0] is None and "no fit figure stored" in lr.fit_rule(1000.0, None, 5000.0, R1, R1)[1], "no figure stored beside the donor's load: no verdict, says why")
check(lr.fit_rule(1000.0, 5000.0, None, R1, R1)[0] is None and "gave no figure" in lr.fit_rule(1000.0, 5000.0, None, R1, R1)[1], "this build's tool gave no figure (missing, hung, unparsed): no verdict")
check(lr.fit_rule(1000.0, 5000.0, 5000.0, "r0", R1)[0] is None, "a figure stored with another probe recipe is not compared")
check(lr.fit_rule(1000.0, 0, 5000.0, R1, R1)[0] is None and lr.fit_rule(1000.0, True, 5000.0, R1, R1)[0] is None, "zero and bool figures are refused")

# ---- through the store and the lookup ----
from twin35b import make_twin   # noqa: E402
tmp = tempfile.mkdtemp(prefix="lr1592-")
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
RAW = 660.02


class _M:
    def gpu_identity(self): return GID


A = types.SimpleNamespace(vram=None, vram_user=None, exact=False)


def kit(name, tag):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    p = os.path.join(d, "llama-server")
    open(p, "w").write("build " + name)
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(f"llama.cpp {tag} + moe-cache patches 0004,0020 built in, switches all off\n")
    return p


def fresh():
    global CACHE
    CACHE = tempfile.mkdtemp(prefix="lr1592-cache-", dir=tmp)
    mc.CACHE_DIR = CACHE


def store(ls, tag, fit=None, ctx=32768, ub=2048, kv=("f16", "f16"), fa="on", engine="plugin"):
    ent = lr.entries(lv4, ctx, ub, kv, engine, False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
    ent["buffers"] = dict(ent["buffers"], at="2026-12-14T12:39:00")
    ent["at_ub"], ent["at_kv"] = ub, lr.kv_name(kv)
    lr.save(CACHE, GID, lr.build_id(ls), MID, ctx, ub, kv, engine, False, ent, free_source="room", base=tag, fa=fa, fit=fit)


def lookup(ls, fit_now, ub=2048, fa="on", patches=None):
    return lr.lookup(CACHE, GID, lr.build_id(ls), MID, 32768, ub, False, "plugin", False, "room", base="b12969", fa=fa, patches=patches, fit_now=fit_now)


KA, KB = kit("kit-a", "b12969"), kit("kit-b", "b12969")
OLD_MARGIN = max(RAW * 0.10, 256.0)

fresh()
store(KA, "b12969", fit=(5000.0, R1))
buf = lr._read(CACHE)["buffers"]
e = [v for v in buf.values() if isinstance(v, dict)][0]
check(e.get("fit_mib") == 5000.0 and e.get("fit_recipe") == R1 and abs(e["compute_mib"] - RAW) < 0.1, "the fit figure is stored beside the load in its own fields; compute_mib is still the real one")
calls = []
m = lookup(KB, lambda: (calls.append(1), (5030.0, R1))[1])
check(abs(m["compute_mib"] - RAW) < 0.1 and m["compute_from"]["margin_mib"] == 0.0 and "same figure" in m["compute_from"]["fit_text"] and len(calls) == 1,
      f"equal fit figures: the donor's REAL load, margin 0 ({m['compute_mib']:.1f} MiB), the probe ran once")
check("fit_mib" not in m and all(k != "fit_mib" for k in m.get("compute_from", {})), "the stored fit figure never reaches the lookup's sizes or the donor record")
m = lookup(KB, lambda: (5200.0, R1))
check(abs(m["compute_mib"] - RAW * 1.04) < 0.2 and "scaled" in m["compute_from"]["fit_text"], f"+4 %: scaled by the ratio ({m['compute_mib']:.1f} vs {RAW * 1.04:.1f})")
m = lookup(KB, lambda: (9000.0, R1))
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1 and "not used" in m["compute_from"]["fit_text"] and "outside" in m["compute_from"]["fit_text"], "ratio outside the band: today's margin, the reason in the plan")
m = lookup(KB, lambda: None)
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1 and "gave no figure" in m["compute_from"]["fit_text"], "probe returned nothing: today's margin, reason printed")
m = lookup(KB, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1, "a probe that raises: today's margin (the start is never lost)")
m = lookup(KB, None)
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1 and "fit_text" not in m["compute_from"], "no probe given (tool missing / --exact): today's margin, as before")
os.environ["MOE_CACHE_OTHER_BUILD_FIT"] = "0"
try:
    calls.clear()
    m = lookup(KB, lambda: (calls.append(1), (5000.0, R1))[1])
finally:
    del os.environ["MOE_CACHE_OTHER_BUILD_FIT"]
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1 and not calls, "MOE_CACHE_OTHER_BUILD_FIT=0: today's margin, the tool is not even run")
m = lookup(KB, lambda: (5000.0, "r0"))
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1, "another probe recipe on this side: today's margin")

fresh()
store(KA, "b12969")                     # an older record: no fit figure
m = lookup(KB, lambda: (5000.0, R1))
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1 and "no fit figure stored" in m["compute_from"]["fit_text"], "an older record without a fit figure: today's margin, says why")

# this build's own load always wins, the probe is not run for it
fresh()
store(KA, "b12969", fit=(5000.0, R1))
store(KB, "b12969", fit=(5000.0, R1))
calls.clear()
m = lookup(KB, lambda: (calls.append(1), (1.0, R1))[1])
check("compute_from" not in m and not calls, "a build with its own load: no donor, no probe")
# the margin the neutral-patch exemption already removed stays untouched by the probe
fresh()
store(KA, "b12969", fit=(5000.0, R1))
calls.clear()
m = lookup(KB, lambda: (calls.append(1), (5000.0, R1))[1], ub=4096)
check("compute_from" not in m and not calls, "another micro-batch with no record: nothing to scale, the probe is not run")

# ---- the launch side: the tool next to the server (M1), the probe's recipe, --exact ----
pt = []
real_probe = gguf_plan.fit_probe_mib
gguf_plan.fit_probe_mib = lambda fp, path, ctx, ub, kv, fa=None, timeout=6, device=None, pin=None: (pt.append((fp, ctx, ub, kv, fa)), 5000.0)[1]
fpa = os.path.join(os.path.dirname(KB), "llama-fit-params")
open(fpa, "w").write("tool")
os.chmod(fpa, 0o755)
check(mc.fit_probe_tool(KB) == fpa, "llama-fit-params next to the server is the tool")
other = os.path.join(tmp, "elsewhere")
os.makedirs(other)
open(os.path.join(other, "llama-fit-params"), "w").write("tool")
os.chmod(os.path.join(other, "llama-fit-params"), 0o755)
KX = kit("kit-x", "b12969")
old_path = os.environ.get("PATH", "")
os.environ["PATH"] = other + os.pathsep + old_path
try:
    check(mc.fit_probe_tool(KX) is None, "a llama-fit-params found only on PATH (maybe another build) is refused")
finally:
    os.environ["PATH"] = old_path
fresh()
store(KA, "b12969", fit=(5000.0, R1))
mm = mc.measured_loads(A, KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on")
cf = (mm.get("buffers", {}).get(2048) or {}).get("from_build") or {}
check(cf.get("margin_mib") == 0.0 and pt and pt[0][0] == fpa and pt[0][1:3] == (32768, 2048) and pt[0][4] == "on",
      f"measured_loads: the new kit's tool runs with the plan's context, -ub and -fa, margin 0 ({cf.get('margin_mib')}, probe {pt[:1]})")
rows_, _t = (lambda t: ({r["setting"]: r for r in t["inputs"]}, t))(gguf_plan.tune(TWIN, 32768, free=8161 * MIB, want_cache=False, kv_q8=False, plugin=True, measured=mm, free_source="room", mtp=False))
why = rows_["gpu_compute_mib"]["why"]
check("+0 MiB margin" in why and "same figure" in why and "compute buffer only" in why and "forecast" in why, f"the plan row says it: {why[:230]}")
pt.clear()
A2 = types.SimpleNamespace(vram=None, vram_user=None, exact=True)
mm2 = mc.measured_loads(A2, KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on")
cf2 = (mm2.get("buffers", {}).get(2048) or {}).get("from_build") or {}
check(abs(cf2.get("margin_mib", 0) - OLD_MARGIN) < 0.1 and not pt, "--exact: today's margin, the tool is not run")
gguf_plan.fit_probe_mib = real_probe

# the recorder stores this kit's own figure after a load (never blocks the start: the probe is called in finish())
fresh()
log = open(os.path.join(HERE, "tests", "data", "load_logs", "laptop_35b_32k_lv4.txt"), encoding="utf-8", errors="replace").read().splitlines()
seen = []
said = []
rc = lr.Recorder({"cache_dir": CACHE, "machine": GID, "build": lr.build_id(KB), "base": "b12969", "patches": ["0004", "0020"], "fa": "on", "model": MID, "ctx": 32768, "ub": 2048,
                  "kv": ("f16", "f16"), "engine": "plugin", "mtp": False, "gpu_expert_mib": gguf_plan.gpu_expert_bytes(lay, 27) / MIB, "n_cpu_moe": 27,
                  "fit_probe": lambda ub: (seen.append(ub), time.sleep(0.4), (4321.0, R1))[2], "fit_recipe": R1, "say": said.append})
for ln in log:
    rc.feed(ln)
t0 = time.time()
rc.finish()
check(time.time() - t0 < 0.3, f"critic-opus-25 H1: finish() does not wait for the probe ({time.time() - t0:.2f} s; the probe takes 0.4 s)")
rc._fit_thread.join(5)
ee = [v for v in lr._read(CACHE)["buffers"].values() if isinstance(v, dict)]
check(ee and ee[0].get("fit_mib") == 4321.0 and ee[0].get("fit_recipe") == R1 and seen and seen[0] == 2048, f"Recorder.finish stores the probe's figure beside the load ({ee[0] if ee else None})")
check(len(said) == 1 and "fit-params probe" in said[0] and " s," in said[0], f"the probe's seconds are said once ({said})")
# a second load / the exit table of the same build and plan: the stored figure is carried over, the tool is not run again (H1: two loads = one probe)
rc3 = lr.Recorder(dict(rc.ctx, fit_probe=lambda ub: (seen.append(("again", ub)), (9999.0, R1))[1]))
for ln in log:
    rc3.feed(ln)
rc3.finish()
check(not getattr(rc3, "_fit_thread", None) and seen == [2048], f"two loads of one build and plan run the probe once (calls {seen})")
ee3 = [v for v in lr._read(CACHE)["buffers"].values() if isinstance(v, dict)]
check(ee3 and ee3[0].get("fit_mib") == 4321.0, "the second load keeps the first figure")
# the same build and plan under another recipe (another --device or pin): probed again
rc4 = lr.Recorder(dict(rc.ctx, fit_probe=lambda ub: (seen.append(("r", ub)), (777.0, "r3|dev=Vulkan0|pin=1"))[1], fit_recipe="r3|dev=Vulkan0|pin=1"))
for ln in log:
    rc4.feed(ln)
rc4.finish()
rc4._fit_thread.join(5)
ee4 = [v for v in lr._read(CACHE)["buffers"].values() if isinstance(v, dict)]
check(("r", 2048) in seen and ee4[0].get("fit_mib") == 777.0 and ee4[0].get("fit_recipe") == "r3|dev=Vulkan0|pin=1", "another probe recipe is a new probe and replaces the figure")
rc2 = lr.Recorder(dict(rc.ctx, fit_probe=lambda ub: (_ for _ in ()).throw(RuntimeError("x")), fit_recipe="r3|dev=other|pin="))
for ln in log:
    rc2.feed(ln)
rc2.finish()
rc2._fit_thread.join(5)
check(rc2.saved == 1, "a probe that raises never loses the load record")


# ---- the real probe function with a fake tool: flags, parse, cache, failure, timeout ----
tool = os.path.join(tmp, "fake-fit")
argsf = os.path.join(tmp, "fit_args.txt")
open(tool, "w").write("#!/bin/sh\necho \"$@\" >> " + argsf + "\necho 'Vulkan1 2441 918 1494'\necho 'Host 30536 0 4459'\n")
os.chmod(tool, 0o755)
gguf_plan._PROBE_CACHE.clear()
v = gguf_plan.fit_probe_mib(tool, TWIN, 65536, 4096, ("q8_0", "q8_0"), "on")
a1 = open(argsf).read()
check(v == 1494.0 and "-c 65536" in a1 and "-ub 4096" in a1 and "-fa on" in a1 and "-ctk q8_0 -ctv q8_0" in a1 and "--fit-print on" in a1, f"probe: the plan's context, -ub, -fa and KV go to the tool, the largest GPU compute figure is read ({v}; {a1.strip()[:120]})")
v2 = gguf_plan.fit_probe_mib(tool, TWIN, 65536, 4096, True, "on")
check(v2 == 1494.0 and open(argsf).read() == a1, "(q8_0, q8_0) and True are the same probe: cached, the tool is not run again")
hang = os.path.join(tmp, "hang-fit")
open(hang, "w").write("#!/bin/sh\nsleep 5\n")
os.chmod(hang, 0o755)
import time as _t
t0 = _t.time()
vh = gguf_plan.fit_probe_mib(hang, TWIN, 65536, 4096, True, "on", timeout=1)
check(vh is None and _t.time() - t0 < 4, "a hung tool: None after the timeout")
check(gguf_plan.fit_probe_mib(os.path.join(tmp, "nope"), TWIN, 65536, 4096, True, "on") is None, "a missing tool: None")

# ---- critic-opus-25 M1: the device and the pin go to the tool and into the recipe; M2: one budget for the start ----
gguf_plan._PROBE_CACHE.clear()
envf = os.path.join(tmp, "fit_env.txt")
open(tool, "w").write("#!/bin/sh\necho \"$@\" >> " + argsf + "\necho \"VK=$GGML_VK_VISIBLE_DEVICES\" >> " + envf + "\necho 'Vulkan1 2441 918 1494'\n")
open(argsf, "w").close()
vd = gguf_plan.fit_probe_mib(tool, TWIN, 65536, 4096, True, "on", device="Vulkan0", pin="1")
a2 = open(argsf).read()
check(vd == 1494.0 and "--device Vulkan0" in a2 and "VK=1" in open(envf).read(), f"two devices: the server's --device and its Vulkan pin reach the tool ({a2.strip()[-60:]})")
check(gguf_plan.fit_recipe_tag("Vulkan0", "1") != gguf_plan.fit_recipe_tag(None, None) and gguf_plan.FIT_RECIPE == "r3", "the recipe tag names the device and the pin (FIT_RECIPE r2)")
open(argsf, "w").close()
vn = gguf_plan.fit_probe_mib(tool, TWIN, 65536, 4096, True, "on")
check("--device" not in open(argsf).read(), "no device given: no --device flag")
gguf_plan._PROBE_CACHE.clear()
gguf_plan.fit_probe_mib = lambda fp, path, ctx, ub, kv, fa=None, timeout=6, device=None, pin=None: (pt.append(timeout), time.sleep(0.25), 5000.0)[2]
pt.clear()
bud = [0.8]
fn_ = mc.fit_probe_for(KB, TWIN, 32768, False, "on", budget=bud)
r1_, r2_, r3_ = fn_(512), fn_(1024), fn_(2048)
check(r1_ and r2_ and r3_ and r3_[0] is None and "budget" in r3_[2] and len(pt) == 2 and pt[1] < 0.6 and bud[0] < 0.5, f"one shared budget: the third probe is not run once it is spent (timeouts {pt}, left {bud[0]:.2f})")
gguf_plan.fit_probe_mib = real_probe

# ---- critic-opus-25 N1: an iGPU + discrete card machine: store and plan make the same recipe, so the rule applies (hand-over off AND on) ----
for lab, ho_on in (("hand-over off", False), ("hand-over on", True)):
    fresh()
    AG = types.SimpleNamespace(vram=None, vram_user=None, exact=False, ho_ag=("Vulkan1", "AMD Radeon RX 9070 XT", ["Vulkan0 iGPU", "Vulkan1 9070"]), vk_visible="1" if ho_on else None)
    rcp = mc.fit_recipe_now(mc.fit_device_for(AG), None)
    store(KA, "b12969", fit=(5000.0, rcp))
    gguf_plan.fit_probe_mib = lambda fp, path, ctx, ub, kv, fa=None, timeout=6, device=None, pin=None: 5000.0
    mmg = mc.measured_loads(AG, KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on")
    cfg = (mmg.get("buffers", {}).get(2048) or {}).get("from_build") or {}
    check(rcp == "r3|dev=Vulkan1|pin=" and cfg.get("margin_mib") == 0.0, f"iGPU + 9070 listing, {lab}: store and plan share one recipe and equal figures give margin 0 ({rcp}, margin {cfg.get('margin_mib')})")
    gguf_plan.fit_probe_mib = real_probe
# N2: the auto-tune's recorders carry no probe; N4: the probe child is stopped at exit; N3: the spent budget is named
import inspect
check(inspect.signature(mc.load_recorder_for).parameters["fit_probe"].default is True, "load_recorder_for: the real start probes by default")
check("recorder = load_recorder_for(a, cmd, machine, ls, model, ctx, engine, fit_probe=False)" in launcher_src.read_launcher_src(), "the auto-tune's recorder is built with fit_probe=False (N2)")
check(not gguf_plan._PROBE_PROCS, "no probe child is left running")
fresh()
store(KA, "b12969", fit=(5000.0, R1))
gguf_plan.fit_probe_mib = lambda *a_, **k_: 5000.0
A3 = types.SimpleNamespace(vram=None, vram_user=None, exact=False)
real_budget = mc.FIT_START_BUDGET_S
mc.FIT_START_BUDGET_S = 0.0
mm3 = mc.measured_loads(A3, KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on")
mc.FIT_START_BUDGET_S = real_budget
gguf_plan.fit_probe_mib = real_probe
w3 = ((mm3.get("buffers", {}).get(2048) or {}).get("from_build") or {}).get("fit_text") or ""
check("budget" in w3 and "spent" in w3, f"the spent budget is named in the reason ({w3[:120]})")

# ---- critic-opus-25 R1: one budget per start across measured_loads calls; R2: the engine check runs no probe; R3: an auto-tune save keeps the figure ----
fresh()
store(KA, "b12969", fit=(5000.0, R1))
AB = types.SimpleNamespace(vram=None, vram_user=None, exact=False)
spent = []
gguf_plan.fit_probe_mib = lambda fp, path, ctx, ub, kv, fa=None, timeout=6, device=None, pin=None: (spent.append(timeout), time.sleep(0.3), 5000.0)[2]
mc.measured_loads(AB, KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on")
left1 = AB.fit_budget[0]
gguf_plan._PROBE_CACHE.clear()          # critic-opus-25 S2: the second call must really run the tool and spend from the same budget
mc.measured_loads(AB, KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on")
import copy as _copy
check(_copy.deepcopy(AB).fit_budget is AB.fit_budget, "S1: a deepcopy of the launch args shares the budget")
check(AB.fit_budget is mc.fit_budget_for(AB) and AB.fit_budget[0] < left1 - 0.2, f"two measured_loads calls of one start spend one budget ({left1:.2f} then {AB.fit_budget[0]:.2f})")
spent.clear()
mc.measured_loads(types.SimpleNamespace(vram=None, vram_user=None, exact=False), KB, TWIN, 32768, False, _M(), True, False, None, "room", fa="on", fit_probe=False)
check(not spent, "fit_probe=False (the stock-or-plugin engine check): the tool is not run")
gguf_plan.fit_probe_mib = real_probe
fresh()
log2 = open(os.path.join(HERE, "tests", "data", "load_logs", "laptop_35b_32k_lv4.txt"), encoding="utf-8", errors="replace").read().splitlines()
ctxr = {"cache_dir": CACHE, "machine": GID, "build": lr.build_id(KB), "base": "b12969", "patches": ["0004", "0020"], "fa": "on", "model": MID, "ctx": 32768, "ub": 2048,
        "kv": ("f16", "f16"), "engine": "plugin", "mtp": False, "gpu_expert_mib": gguf_plan.gpu_expert_bytes(lay, 27) / MIB, "n_cpu_moe": 27}
ra = lr.Recorder(dict(ctxr, fit_probe=lambda ub: (4321.0, R1), fit_recipe=R1))
for ln in log2:
    ra.feed(ln)
ra.finish(); ra._fit_thread.join(5)
rb = lr.Recorder(dict(ctxr, fit_probe=None))        # the auto-tune's recorder: no probe
for ln in log2:
    rb.feed(ln)
rb.finish()
eb = [v for v in lr._read(CACHE)["buffers"].values() if isinstance(v, dict)]
check(eb and eb[0].get("fit_mib") == 4321.0 and eb[0].get("fit_recipe") == R1, f"an auto-tune save of the same build and plan keeps the stored fit figure ({eb[0].get('fit_mib') if eb else None})")

print("other build fit checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
