#!/usr/bin/env python3
"""LAUNCHER-1480 (PC 2026-12-11, kit a1eafe40): Qwen4-35B-A3B at 64k was planned with the compute-buffer table (4660 MiB, "no load of this model was recorded here
yet") although the same model had loaded on that kit earlier the same day (64k, `-- -ub 4096`, --mtp). The user's -ub 4096 with no -b ran at -ub 2048 (llama.cpp caps
-ub at -b), and the recorder dropped the load's buffers without a word because the log's micro-batch was not the command's. These checks hold the fix:
  1. a load recorded with MTP on is used by a plan with MTP off (and the other way round) for the buffers; the weights, which do differ (the MTP layer), say why;
  2. a load of another llama.cpp build (another plugin API means another llama-server) is skipped and the plan row says so; the engine (plugin / stock) is no key;
  3. a missing load: the plan row says no load of this model was recorded;
  4. the micro-batch llama-server really ran: stored under it, said at load time; the launcher adds -b for your own -ub above 2048;
  5. the room input: the GPU room line is said whenever the room replaces the driver's figure.
Model-free: nothing is loaded, no GPU is used (a header twin, a fake llama-server that prints a saved log)."""
import atexit
import json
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


def lines(name):
    with open(os.path.join(HERE, "tests", "data", "load_logs", name), encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


if os.name == "nt":                       # the twin is a 13 GB sparse file (see placement_test.py): Linux / macOS only
    print("load record match checks: run on Linux and macOS only")
    sys.exit(0)

from twin35b import make_twin   # noqa: E402
tmp = tempfile.mkdtemp(prefix="lr1480-")
atexit.register(shutil.rmtree, tmp, True)
TWIN = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(TWIN)
lay = gguf_plan.model_layout(TWIN)

import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
said = []
mc.say = lambda *a, **k: said.append(" ".join(str(x) for x in a))

L = lines("laptop_35b_32k_lv4.txt")                 # a real lv4 load: n_ctx 32768, n_ubatch 2048, compute 660.02 MiB
lv4 = lr.parse_log(L)
GID = "listdev:AMD Radeon RX 9070 XT:16304;driver 32.0.21025.1"
MID = lr.model_id(TWIN)
lsdir = os.path.join(tmp, "kit-a")
os.makedirs(lsdir)
LS = os.path.join(lsdir, "llama-server")
open(LS, "w").write("build a")
BUILD = lr.build_id(LS)


class _M:
    def gpu_identity(self): return GID


A = types.SimpleNamespace(vram=None, vram_user=None)
UB_LADDER = {512, 1024, 2048, 4096} | set(mc.LOOP_UBS)


def rows(measured, mtp=False, ctx=32768):
    t = gguf_plan.tune(TWIN, ctx, free=8161 * MIB, want_cache=False, kv_q8=False, plugin=True, measured=measured, free_source="room", mtp=mtp)
    return {r["setting"]: r for r in t["inputs"]}, t


def fresh_cache():
    c = tempfile.mkdtemp(prefix="lr1480-cache-", dir=tmp)
    mc.CACHE_DIR = c
    return c


# ---- 1. MTP on or off: the buffers match, the weights say why they do not ----
DRAFT = ["0.02.600.000 I common_speculative_init_result: creating MTP draft context against the target model 'x.gguf'",
         "0.02.600.100 I llama_context: n_ctx                 = 32768", "0.02.600.101 I llama_context: n_ubatch              = 2048",
         "0.02.600.200 I llama_kv_cache:      CUDA0 KV buffer size =    64.00 MiB", "0.02.600.400 I sched_reserve:      CUDA0 compute buffer size =   150.00 MiB"]
i_comp = next(i for i, l in enumerate(L) if "CUDA0 compute buffer size" in l)
LM = L[:i_comp + 2] + DRAFT + L[i_comp + 2:]
c1 = fresh_cache()
ent_mtp = lr.entries(lr.parse_log(LM), 32768, 2048, ("f16", "f16"), "plugin", True, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
check("buffers" in ent_mtp and "why_not" not in ent_mtp, f"an MTP load with its draft marker stores the target's buffers ({sorted(ent_mtp)})")
lr.save(c1, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", True, ent_mtp, free_source="room")
m_off = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room")
check(m_off.get("buffers", {}).get(2048, {}).get("compute_mib") == 660.0, f"a plan with MTP OFF uses the compute buffer of the load recorded with MTP ON ({m_off.get('buffers')})")
r_off, t_off = rows(m_off)
check(r_off["gpu_compute_mib"]["source"] == "measured", f"...its plan row gpu_compute_mib is 'measured' ({r_off['gpu_compute_mib']})")
check(r_off["gpu_weights_mib"]["source"] == "probe" and "MTP on (this plan: MTP off" in r_off["gpu_weights_mib"]["why"],
      f"...and the weights row says the stored load ran with MTP on, which loads the MTP layer ({r_off['gpu_weights_mib']['why']})")
check("record_miss" not in t_off, "...no record miss for the buffers")
c1b = fresh_cache()
ent_plain = lr.entries(lv4, 32768, 2048, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
lr.save(c1b, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False, ent_plain, free_source="room")
m_on = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, True, None, "room")
r_on, _ = rows(m_on, mtp=True)
check(r_on["gpu_compute_mib"]["source"] == "measured" and "MTP off (this plan: MTP on" in r_on["gpu_weights_mib"]["why"],
      f"a plan with MTP ON uses the compute buffer of a load without MTP; its weights row names the MTP difference ({r_on['gpu_weights_mib']['why']})")

# ---- 2. another plugin API = another llama-server = another build: skipped and said; the engine is no key ----
ls_b = os.path.join(tmp, "kit-b")
os.makedirs(ls_b)
LS_B = os.path.join(ls_b, "llama-server")
open(LS_B, "w").write("build b (plugin API 4)")
check(lr.build_id(LS_B) != BUILD, "a llama-server of another plugin API has another build id")
m_b = mc.measured_loads(A, LS_B, TWIN, 32768, False, _M(), True, False, None, "room")
r_b, t_b = rows(m_b)
check("buffers" not in m_b and r_b["gpu_compute_mib"]["source"] == "constant" and "another llama.cpp build" in r_b["gpu_compute_mib"]["why"]
      and "was skipped" in r_b["gpu_compute_mib"]["why"], f"a load of another build is skipped and the compute row says so ({r_b['gpu_compute_mib']['why']})")
check("another llama.cpp build" in t_b.get("record_miss", ""), "...and the plan carries the reason for the plan file")
m_st = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), False, False, None, "room")      # the stock engine, same build: the plugin load's buffers match
_b = m_st.get("buffers", {}).get(2048, {})
check(_b.get("compute_mib") == 660.0 + 660.0 * 0.8 and (_b.get("buffer_forecast") or {}).get("raw_mib") == 660.0,
      f"the same build with the stock engine finds the plugin load's buffers (the engine is no key), but as a forecast: 660 + max(80 %, 450 MiB) (LAUNCHER-1784: another engine's compute is not this one's) ({_b.get('compute_mib')})")

# ---- 3. a missing load ----
c3 = fresh_cache()
m3n = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room")
check("buffers" not in m3n and m3n.get("miss") == lr.NO_LOAD_YET, f"no load file at all: nothing measured, and the reason is no load yet ({m3n})")
r3, t3 = rows(m3n)
check(r3["gpu_compute_mib"]["source"] == "constant" and "no load of this model" in r3["gpu_compute_mib"]["why"], f"...the compute row says no load was recorded ({r3['gpu_compute_mib']['why']})")
lr.save(c3, GID, BUILD, "other.gguf:1:abc", 32768, 2048, ("f16", "f16"), "plugin", False, ent_plain)
m3 = mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room")
r3b, _ = rows(m3)
check("buffers" not in m3 and "no load of this model was recorded on this machine yet" in r3b["gpu_compute_mib"]["why"],
      f"only another model recorded: the row says no load of THIS model was recorded ({r3b['gpu_compute_mib']['why']})")
c3c = fresh_cache()
lr.save(c3c, GID, BUILD, MID, 65536, 2048, ("q8_0", "q8_0"), "plugin", False, ent_plain)
r3c, _ = rows(mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room"))
check("context 65536 (this plan: 32768)" in r3c["gpu_compute_mib"]["why"] and "KV type q8_0/q8_0 (this plan: f16/f16)" in r3c["gpu_compute_mib"]["why"],
      f"a load of another context and KV type: both named ({r3c['gpu_compute_mib']['why']})")

# ---- 4. the micro-batch that really ran ----
ent_ub = lr.entries(lv4, 32768, 4096, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
check(ent_ub.get("at_ub") == 2048 and ent_ub.get("buffers", {}).get("compute_mib") == 660.0 and "micro-batch 2048, not the -ub 4096" in ent_ub.get("why_not", ""),
      f"a command with -ub 4096 whose log ran n_ubatch 2048: stored for -ub 2048, with the reason ({ent_ub.get('why_not')})")
c4 = fresh_cache()
lr.save(c4, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False, ent_ub, free_source="room")
check(lr.lookup(c4, GID, BUILD, MID, 32768, 2048, False, "plugin", False).get("compute_mib") == 660.0 and
      "compute_mib" not in lr.lookup(c4, GID, BUILD, MID, 32768, 4096, False, "plugin", False), "...found at -ub 2048, not at -ub 4096")
ent_no = lr.entries(lv4, 32768, 0, ("f16", "f16"), "plugin", False, None, None, "room")
check(ent_no.get("at_ub") == 2048 and "why_not" not in ent_no and ent_no.get("buffers", {}).get("compute_mib") == 660.0,
      f"a command with no -ub: stored under the micro-batch llama.cpp ran (2048), nothing to warn about ({sorted(ent_no)})")
# the same through the launcher's real child runner: a fake llama-server prints the log; the launcher says the load-record line at 'model loaded'
fake = os.path.join(tmp, "fake-server.py")
logf = os.path.join(tmp, "fake.log")
open(logf, "w").write("\n".join(L + ["0.09.000.000 I srv  main: model loaded"]))
open(fake, "w").write("import sys\nfor l in open(%r).read().splitlines():\n    sys.stderr.write(l + '\\n')\nsys.stderr.flush()\n" % logf)
c4b = fresh_cache()
mc._LOAD_RECORDER[0] = lambda cmd: lr.Recorder({"cache_dir": c4b, "machine": GID, "build": BUILD, "model": MID, "ctx": 32768, "ub": 4096, "kv": ("f16", "f16"),
                                                "engine": "plugin", "mtp": False, "gpu_expert_mib": gguf_plan.gpu_expert_bytes(lay, 27) / MIB, "n_cpu_moe": 27})
said.clear()
_stderr = sys.stderr
sys.stderr = open(os.devnull, "w")
try:
    rc, _seen = mc.run_child_once([sys.executable, fake], dict(os.environ), allow_sleep=True)
finally:
    sys.stderr.close()
    sys.stderr = _stderr
mc._LOAD_RECORDER[0] = None
check(rc == 0 and sum("load record: llama-server ran at micro-batch 2048, not the -ub 4096" in s for s in said) == 1,
      f"the launcher says at load time which micro-batch the record was stored for ({[s for s in said if 'load record' in s]})")
check(lr.lookup(c4b, GID, BUILD, MID, 32768, 2048, False, "plugin", False).get("compute_mib") == 660.0, "...and the real runner stored it under -ub 2048")
# your own -ub above llama.cpp's default batch: -b added and said
os.environ.pop("LLAMA_ARG_BATCH", None)
said.clear()
ex = ["--alias", "x", "-ub", "4096"]
mc.user_batch_stage(ex)
check(ex[-2:] == ["-b", "4096"] and any("-b 4096 added" in s for s in said), f"your -ub 4096 with no -b: -b 4096 is added and said ({ex}; {said})")
said.clear()
ex = ["-ub", "4096", "-b", "2048"]
mc.user_batch_stage(ex)
check(ex == ["-ub", "4096", "-b", "2048"] and any("WARNING" in s and "runs -ub 2048" in s for s in said), f"your own smaller -b is kept, with a warning ({said})")
said.clear()
ex = ["-ub", "2048"]
mc.user_batch_stage(ex)
check(ex == ["-ub", "2048"] and not said, "-ub 2048 needs no -b: nothing added, nothing said")
os.environ["LLAMA_ARG_BATCH"] = "4096"
ex = ["-ub", "4096"]
mc.user_batch_stage(ex)
check(ex == ["-ub", "4096"], "LLAMA_ARG_BATCH 4096 of yours: no -b added")
del os.environ["LLAMA_ARG_BATCH"]
said.clear()
A6 = types.SimpleNamespace(ub="auto", fast=None, vram=None, gpu_margin=None, ram=None)
ex = ["-ub", "4096"]
ub_, n_, _ = mc.layers_stage(A6, ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, None)
check(mc.arg_after(ex, "-b") == "4096" and mc.arg_after(ex, "-ub") == "4096", f"layers_stage adds the -b for your own -ub ({ex})")
# LAUNCHER-1182 (b): the plan-time q8_0 hint (fast_kv_hint) takes the same free figure as the plan: plan_vram_bytes (exact MiB) minus the projector's share
import gguf_plan as _gp
_seen = []
_real_hint = _gp.fast_kv_hint
_gp.fast_kv_hint = lambda path, ctx, free=None, **kw: (_seen.append(free), None)[1]
try:
    for _mm in (0, 3 * 2**30):
        _A = types.SimpleNamespace(ub="auto", fast=None, vram="15.04", vram_mib=15400, gpu_margin=None, ram=None, room_gib=None)
        _MH = types.SimpleNamespace(free_vram_bytes=lambda: 9 * 2**30)
        mc.layers_stage(_A, [], TWIN, 262144, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, _MH, mm_bytes=_mm)
finally:
    _gp.fast_kv_hint = _real_hint
check(len(_seen) == 2 and _seen[0] == 15400 * 2**20, f"fast_kv_hint free = the plan's exact figure, 15400 MiB ({_seen[:1]})")
check(len(_seen) == 2 and _seen[0] - _seen[1] == 3 * 2**30 + mc.MMPROJ_VRAM_HEADROOM, f"fast_kv_hint: the vision projector's weights + headroom come off like the plan's ({_seen})")

# ---- 5. the room input ----
TOTAL, DRIVER = 16304.0, 15421.0        # RX 9070 XT: --list-devices total and free (15.06 GiB)


def room_for(others_mib):
    fresh_cache()
    a = types.SimpleNamespace()
    said.clear()
    text = "" if others_mib is None else "\\\\pc\\gpu process memory(pid_4_luid_0x0_0x1_phys_0)\\dedicated usage|%d" % (others_mib * MIB)
    mc.real_room_stage(a, (0, "Vulkan1", DRIVER, TOTAL), types.SimpleNamespace(gpu_process_text=lambda: text))
    return getattr(a, "room_gib", None), list(said)


rg, s1 = room_for(1024)
check(rg and abs(rg - (DRIVER - 1024 - 300) / 1024) < 0.01 and any("GPU room: planning with" in s and "15.06 GiB" in s for s in s1),
      f"desktop holds 1 GiB: room {rg:.2f} GiB = driver - 1 GiB - 300 MiB reserve, and the line says so ({s1})")
rg, s2 = room_for(400)
check(rg and rg < DRIVER / 1024 and any("GPU room: planning with" in s for s in s2), f"under 1 GiB held by others: the room still replaces the driver's figure and is now said ({s2})")
rg, s3 = room_for(None)
check(rg is None and any("could not be read" in s for s in s3), f"the counters unreadable: the driver's figure, said ({s3})")

# ---- 6. the plan file's n_cpu_moe line: "no load recorded" only when none was; a skipped load points at the gpu_* rows ----
import moe_cache_planfile as pf   # noqa: E402


def pf_row(tuned):
    a = types.SimpleNamespace(stock=False, ub="auto", ctx=None, vram=None, ram=None, mtp=None, leave_room=False, dense_kv=False, lp_kv=False, fast=None, approx_spec=False)
    st = types.SimpleNamespace(a=a, cmd=["llama-server", "--n-cpu-moe", "35", "-ub", "4096", "-c", "65536"], env=[], plan_env=[], argv_in=[], user_flags={}, user_extra=[],
                               commit_changed={}, autotune=None, tuned=tuned, planner_info={"free_vram_GiB": 15.06}, ncmoe_user=None, engine="plugin", model="m.gguf", port=8080,
                               ctx=65536, avail=None)
    return next(r for r in pf.build(st)["settings"] if r["setting"] == "n_cpu_moe")["why"]


check("another llama.cpp build" in pf_row(t_b) and "no load of this model was recorded" not in pf_row(t_b),
      f"plan file: a skipped load of another build is not called 'no load recorded' ({pf_row(t_b)})")
check("no load of this model was recorded on this machine yet" in pf_row(t3), "plan file: with no record at all the line says so")
check("partly measured" in pf_row(t_off), "plan file: the MTP-on load's buffers make the MTP-off plan 'partly measured'")


# ---- 7. Codex d061ace4 findings (LAUNCHER-1480 round 2) ----
# M: batch_plan / ran_ub: what llama.cpp runs; your own -b is never replaced; every form of the flags
NS = types.SimpleNamespace
bp = mc.batch_plan(NS(ub="auto"), ["-ub", "4096", "-b", "2048"], 65536)
check(bp["asked"] == 4096 and bp["eff"] == 2048 and bp["cap"] == "-b" and not bp["add_b"], f"-ub 4096 -b 2048: llama.cpp runs 2048, capped by your -b, no -b added ({bp})")
bp = mc.batch_plan(NS(ub="auto"), ["--ubatch-size=4096", "--batch-size=1024"], 65536)
check(bp["asked"] == 4096 and bp["eff"] == 1024 and bp["user_b"] == 1024, f"the =N forms are read ({bp})")
bp = mc.batch_plan(NS(ub="auto"), ["-ub", "4096"], 2048)
check(bp["eff"] == 2048 and bp["cap"] == "the context size" and bp["add_b"], f"a 2048 context caps the batch too ({bp})")
check(mc.ub_of_cmd(["x", "-ub", "4096", "-c", "65536"]) == 2048 and mc.ub_of_cmd(["x", "-ub", "4096", "-b", "4096", "-c", "65536"]) == 4096 and mc.ub_of_cmd(["x"]) is None,
      "ub_of_cmd: the micro-batch a command runs (no -b: 2048; -b 4096: 4096; no -ub: None)")
said.clear()
ex = ["--ubatch-size=4096"]
mc.user_batch_stage(ex, NS(ub="auto"), 65536)
check(ex[-2:] == ["-b", "4096"] and any("can run -ub 4096" in x and "really" not in x for x in said), f"--ubatch-size=4096 gets its -b too; the line does not promise more than llama.cpp does ({said})")
said.clear()
ex = ["-ub", "4096"]
mc.user_batch_stage(ex, NS(ub="auto"), 2048)
check(any("context size" in x and "runs -ub 2048" in x for x in said), f"the line names the context cap when it applies ({said})")
said.clear()
ex = ["-ub", "1024"]
mc.user_batch_stage(ex, NS(ub="auto"), 65536)
check(ex == ["-ub", "1024"] and not said, "-b is only added where it is needed (-ub 1024: nothing)")
# M: launcher --ub with your own -b after --: the launcher's -b is not appended
said.clear()
ex = ["-b", "2048"]
ub_, n_, _ = mc.layers_stage(NS(ub="4096", fast=None, vram=None, gpu_margin=None, ram=None), ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 4096, "why": ["x"]}, None, None)
check(ex == ["-b", "2048", "-ub", "4096"] and any("runs -ub 2048" in x and "-b 2048" in x for x in said), f"--ub 4096 with your -b 2048: your -b stays the only one, the line says 2048 runs ({ex}; {said})")
ex = ["-ub", "4096", "-b", "2048"]
ub_, n_, _ = mc.layers_stage(NS(ub="auto", fast=None, vram=None, gpu_margin=None, ram=None), ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, None)
check(ex == ["-ub", "4096", "-b", "2048"] and ub_ == "", f"your -ub and -b after --: nothing added ({ex})")
ex = ["--ubatch-size=4096"]
ub_, n_, _ = mc.layers_stage(NS(ub="auto", fast=None, vram=None, gpu_margin=None, ram=None), ex, TWIN, 65536, "30", None, "off", False, {"n_cpu_moe": 30, "ub": 2048, "why": ["x"]}, None, None)
check(ex == ["--ubatch-size=4096", "-b", "4096"] and ub_ == "", f"--ubatch-size=4096 is your -ub: the launcher adds no -ub of its own ({ex})")

# B1: a warm launch of `-- -ub 4096 -b 2048` is sized at 2048 and uses the record of its own (capped) load
import launch_plan_test as lpt   # noqa: E402
synth = os.path.join(tmp, "synthetic-moe.gguf")
lpt.make_synthetic_model(synth)
fdir = os.path.join(tmp, "fake")
os.makedirs(fdir)
for f in ("llama-server", "libggml-moe-cache.so"):
    open(os.path.join(fdir, f), "w").write(f)


class _FM(lpt.FakeMachine):
    def gpu_identity(self): return GID


saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp, "cache-b1")
mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
mc.WINDOWS = False
mc.default_llama_server = lambda refresh=False: os.path.join(fdir, "llama-server")
try:
    fls = os.path.join(fdir, "llama-server")
    lr.save(mc.CACHE_DIR, GID, lr.build_id(fls), lr.model_id(synth), 65536, 4096, ("f16", "f16"), "plugin", False,
            {"at_ub": 2048, "buffers": {"compute_mib": 333.0, "context_mib": 400.0, "at": "2026-12-11 11:00"}})
    plans = {}
    for name, ex in (("capped", ["-ub", "4096", "-b", "2048"]), ("uncapped", ["-ub", "4096", "-b", "4096"])):
        a_, extra_, argv_ = mc.parse_server([synth, "--llama-server", fls, "--ram", "12", "--no-pin", "--always-plugin", "--ctx", "65536", "--plan-json", "--"] + ex)
        out = __import__("io").StringIO()
        with __import__("contextlib").redirect_stdout(out), __import__("contextlib").redirect_stderr(out):
            plans[name] = mc.launch_plan(a_, extra_, argv_, machine=_FM(fdir, 8188, 7600), quiet=True)
    pc = plans["capped"]
    rc_ = {r["setting"]: r for r in (pc.tuned or {}).get("inputs", [])}
    check(rc_.get("gpu_compute_mib", {}).get("source") == "measured" and rc_["gpu_compute_mib"]["value"] == 333 and pc.tuned["ub"] == 2048,
          f"B1: `-- -ub 4096 -b 2048` is sized at -ub 2048 and uses the record of that load ({rc_.get('gpu_compute_mib')}, ub {pc.tuned and pc.tuned.get('ub')})")
    check(mc.arg_after(pc.cmd, "-b") == "2048" and pc.cmd.count("-b") == 1, f"...your -b 2048 is the command's only -b ({[x for x in pc.cmd if x in ('-b', '-ub')]})")
    ru = {r["setting"]: r for r in (plans["uncapped"].tuned or {}).get("inputs", [])}
    check(ru.get("gpu_compute_mib", {}).get("source") != "measured" and "micro-batch -ub 2048 (this plan: -ub 4096" in ru["gpu_compute_mib"]["why"],
          f"M: the same model at -ub 4096 has only a 2048 record: the compute row names it, even though another -ub has one ({ru.get('gpu_compute_mib', {}).get('why')})")
    import moe_cache_planfile as pf2   # noqa: E402
    pfr = {r["setting"]: r for r in pf2.build(pc)["settings"]}
    check(pfr.get("ub_runs", {}).get("value") == 2048 and pfr["ub_runs"]["source"] == "llama", f"m: the plan file pins the micro-batch that runs ({pfr.get('ub_runs')})")
    check(any(l.split()[:1] == ["ub_runs"] for l in pf2.summary(pf2.build(pc))), "...and the start summary prints it")
finally:
    mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved

# B2: --multi-gpu with your -ub after --: the split is sized at the -ub the command runs; its own over-full result keeps the warning
import multigpu   # noqa: E402
seen_ub = []
_orig_la = multigpu.launch_args
multigpu.launch_args = lambda cards, path, ctx, kv_q8=False, ub=None, **kw: (seen_ub.append(ub), {"n_cpu_moe": 5, "args": ["--device", "A,B", "-ts", "1,1"], "line": "x",
                                                                                                    "plan": {"ub": ub, "ub_over": {"over_mib": 10}}})[1]
try:
    a_mg = NS(ub="auto", gpu_margin=None, hybrid=False, multi_gpu=True)
    mg = {"cards": [{"dev": "V0", "free_mib": 8000}, {"dev": "V1", "free_mib": 8000}], "vram_user": None, "ls": None}
    nc, ex2 = mc.multi_gpu_apply(mg, a_mg, ["-ub", "4096", "-b", "4096"], TWIN, 65536, False, "", "off", "30", None, {"n_cpu_moe": 30}, _M(), False)
    check(seen_ub == [4096] and a_mg.mg_ub_over, f"B2: the split planner gets -ub 4096 (not None) and its over-full result is kept ({seen_ub}, {getattr(a_mg, 'mg_ub_over', None)})")
    seen_ub.clear()
    mc.multi_gpu_apply(mg, a_mg, ["-ub", "4096", "-b", "2048"], TWIN, 65536, False, "", "off", "30", None, {"n_cpu_moe": 30}, _M(), False)
    check(seen_ub == [2048], f"...and with -b 2048 it gets the 2048 that runs ({seen_ub})")
finally:
    multigpu.launch_args = _orig_la

# M: the record keys every entry by what ran: failed edges and their clearing, the draft's own micro-batch, the KV type
c7 = fresh_cache()
oom = {"oom": True, "failed_compute_mib": 900.0, "n_ctx": 32768, "n_ubatch": 2048}
e_oom = lr.entries(oom, 32768, 4096, ("f16", "f16"), "plugin", False, None, None, "room", n_cpu_moe=20, free_now_mib=7000)
lr.save(c7, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False, e_oom)
check(lr.lookup_edge(c7, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False) == 20 and lr.lookup_edge(c7, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False) is None,
      "a capped load's failed edge is filed at the -ub that ran (2048), never against an uncapped 4096 plan")
ok_ld = dict(lv4)
e_ok = lr.entries(ok_ld, 32768, 4096, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 20) / MIB, None, "room", n_cpu_moe=20)
lr.save(c7, GID, BUILD, MID, 32768, 4096, ("f16", "f16"), "plugin", False, e_ok)
check(lr.lookup_edge(c7, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False) is None, "...and a later capped load that came up clears that edge at the same -ub")
LD = L[:i_comp + 2] + [x for x in DRAFT if "n_ubatch" not in x] + L[i_comp + 2:]
e_nd = lr.entries(lr.parse_log(LD), 32768, 2048, ("f16", "f16"), "plugin", True, None, None, "room")
check("drafts" not in e_nd and "no n_ubatch line for the MTP draft" in e_nd.get("why_not", ""), f"a draft whose micro-batch the log does not give is not stored, and said ({e_nd.get('why_not')})")
LD2 = L[:i_comp + 2] + [x.replace("= 2048", "= 512") for x in DRAFT] + L[i_comp + 2:]
e_d5 = lr.entries(lr.parse_log(LD2), 32768, 2048, ("f16", "f16"), "plugin", True, None, None, "room")
check(e_d5.get("drafts", {}).get("draft_ub") == 512, f"the draft's size is stamped with the draft's own micro-batch (512), not the target's ({e_d5.get('drafts')})")
kvlog = [l.replace("K (f16)", "K (q8_0)").replace("V (f16)", "V (q8_0)") for l in L]
e_kv = lr.entries(lr.parse_log(kvlog), 32768, 2048, ("f16", "f16"), "plugin", False, None, None, "room")
check(e_kv.get("at_kv") == "q8_0/q8_0" and "q8_0/q8_0" in e_kv.get("why_not", ""), f"a log whose KV type is not the key's is stored for the KV type that ran, and said ({e_kv.get('why_not')})")
c7b = fresh_cache()
lr.save(c7b, GID, BUILD, MID, 32768, 2048, ("f16", "f16"), "plugin", False, e_kv)
check(lr.lookup(c7b, GID, BUILD, MID, 32768, 2048, True, "plugin", False).get("compute_mib") == 660.0 and "compute_mib" not in lr.lookup(c7b, GID, BUILD, MID, 32768, 2048, False, "plugin", False),
      "...found under q8_0, not under f16")
e_nub = lr.entries({k: v for k, v in lv4.items() if k != "n_ubatch"}, 32768, 2048, ("f16", "f16"), "plugin", False, None, None, "room")
check("buffers" in e_nub and "no n_ubatch line" in e_nub.get("why_not", ""), "a log without n_ubatch: stored by llama.cpp's rule for the command, and said (not silently)")

# M: the plan file line for a record that is off or bypassed
r_off2, t_off2 = rows(mc.measured_loads(NS(vram="8", vram_user="8"), LS, TWIN, 32768, False, _M(), True, False, None, "room"))
check("--vram" in pf_row(t_off2) and "no load of this model was recorded" not in pf_row(t_off2), f"plan file: --vram says the records are bypassed, not that none exist ({pf_row(t_off2)})")
os.environ["MOE_CACHE_LOAD_RECORD"] = "0"
r_off3, t_off3 = rows(mc.measured_loads(A, LS, TWIN, 32768, False, _M(), True, False, None, "room"))
del os.environ["MOE_CACHE_LOAD_RECORD"]
check("MOE_CACHE_LOAD_RECORD=0" in pf_row(t_off3), f"plan file: the record switched off says so ({pf_row(t_off3)})")

print("load record match checks: " + (f"{len(fails)} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
