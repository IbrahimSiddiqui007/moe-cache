#!/usr/bin/env python3
"""LAUNCHER-1433: an MTP plan at or below a recorded out-of-memory --n-cpu-moe takes one layer more (mtp_served_edge_stage). Model-free.
   python3 tests/mtp_served_edge_test.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

said = []
mc.say = lambda s, err=False: said.append(s)
edge = [40]
real_known_failed_edge = mc.known_failed_edge
mc.known_failed_edge = lambda a, machine, ls, model, ctx, cmd, engine: edge[0]
sys.path.insert(0, os.path.join(ROOT, "planner"))
import gguf_plan  # noqa: E402
heads = [0]
gguf_plan.mtp_layers = lambda model: (heads[0], heads[0])
mc.planner_path = lambda: None
MTP = ["llama-server", "-m", "x.gguf", "--n-cpu-moe", "40", "--spec-type", "draft-mtp"]
st = lambda cmd, user=(), n=40, layers=41: mc.mtp_served_edge_stage(None, list(cmd), str(n), list(user), None, "ls", "x.gguf", 32768, "plugin", layers)
cmd, n = st(MTP)
check(n == "41" and mc.arg_after(cmd, "--n-cpu-moe") == "41" and "ran out of GPU memory here at 40" in said[-1], f"failed at 40, plan 40 -> 41 and says why [{n} {said[-1:]}]")
cmd, n = st(MTP[:4] + ["38"] + MTP[5:], n=38)
check(n == "41", f"plan below the failed value also goes to failed + 1 [{n}]")
cmd, n = st(MTP[:4] + ["41"] + MTP[5:], n=41)
check(n == "41" and mc.arg_after(cmd, "--n-cpu-moe") == "41", "plan above the failed value: unchanged")
cmd, n = st(MTP, user=["--n-cpu-moe", "40"])
check(n == "40", "the user's own --n-cpu-moe is left as given")
cmd, n = st([x for x in MTP if x not in ("--spec-type", "draft-mtp")])
check(n == "40", "no MTP: unchanged")
# critic 58d40489 F3: MTP from the environment or a comma list counts as MTP, as the planner reads it
_NOSPEC = [x for x in MTP if x not in ("--spec-type", "draft-mtp")]
os.environ["LLAMA_ARG_SPEC_TYPE"] = "draft-mtp"
try:
    cmd, n = st(_NOSPEC)
    check(n == "41", f"F3: MTP from LLAMA_ARG_SPEC_TYPE alone takes the recorded edge [{n}]")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_TYPE")
cmd, n = st(MTP[:-1] + ["draft-mtp,ngram-simple"])
check(n == "41", f"F3: a comma list (draft-mtp,ngram-simple) is MTP too [{n}]")
edge[0] = None
cmd, n = st(MTP)
check(n == "40", "nothing recorded: unchanged")
edge[0] = 41
cmd, n = st(MTP, layers=41)
check(n == "41", f"failed at 41 of 41 layers, plan 40 -> 41 (capped at the layer count) [{n}]")
cmd, n = st(MTP[:4] + ["41"] + MTP[5:], n=41, layers=41)
check(n == "41", f"already every layer on the CPU: unchanged [{n}]")
edge[0] = 40
cmd, n = st(MTP, user=["--n-cpu-moe=40"])
check(n == "40", "the user's --n-cpu-moe=N form is left as given too")
# the real line from the laptop run (handover drafting-1 files/abba/r1/mtp_2.server.log)
REAL = b"1.05.072.851 E ggml_vulkan: graph compute failed (vk::Device::allocateMemory: ErrorOutOfDeviceMemory); returning status -1\n"
check(mc.served_oom_line(REAL) and mc.served_oom_line(REAL.decode()), "served_oom_line: the real Vulkan line (bytes and text)")
check(not mc.served_oom_line(b"ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n") and not mc.served_oom_line(b"graph compute failed: aborted\n"),
      "served_oom_line: neither half alone")
# a 40-layer model with its MTP block inside (Qwen4): the block counts, so 40 -> 41 is allowed (the laptop dry run stayed at 40 before this)
heads[0] = 1
edge[0] = 40
cmd, n = st(MTP, layers=40)
check(n == "41", f"40 expert layers + 1 MTP block: failed at 40 -> 41 [{n}]")
cmd, n = st(MTP + ["-md", "head.gguf"], layers=40)
check(n == "40", f"a separate head file adds no block to the model: capped at 40 [{n}]")
heads[0] = 0
# critic b0566eb2 #1: the real chain, recorder factory -> Recorder.served_oom -> known_failed_edge, with the same command (only machine, build and model ids stubbed)
import tempfile, types  # noqa: E402
import load_record as lr  # noqa: E402
mc.known_failed_edge = real_known_failed_edge
mc.CACHE_DIR = tempfile.mkdtemp(prefix="served-e2e-")
mc.load_record_on = lambda: True
lr.build_id = lambda ls: "build1"
lr.model_id = lambda model: "model1"
gguf_plan.model_layout = lambda model: {"n_layers": 40}
gguf_plan.gpu_expert_bytes = lambda lay, n: 0
mach = types.SimpleNamespace(gpu_identity=lambda: "gpu1", free_vram_bytes=lambda: None)
A = types.SimpleNamespace(vram=None, vram_user=None, plan_free_mib=None, plan_free_source=None, plan_gpu_ident="gpu1")
def chain(dub_args, look_args=None):
    lr_dir = tempfile.mkdtemp(prefix="served-e2e-"); mc.CACHE_DIR = lr_dir
    run = ["llama-server", "-m", "x.gguf", "--n-cpu-moe", "40", "-c", "32768", "-ub", "2048", "--spec-type", "draft-mtp"] + dub_args
    make = mc.load_recorder_for(A, run, mach, "ls", "x.gguf", 32768, "plugin")
    rec = make(run)
    rec.feed("srv  load_model: model loaded")
    stored = rec.served_oom()
    look = run if look_args is None else run[:-len(dub_args)] + look_args if dub_args else run + look_args
    return stored, mc.known_failed_edge(A, mach, "ls", "x.gguf", 32768, look, "plugin")
check(chain(["--spec-draft-n-ubatch", "512"]) == (True, 40), f"e2e: stored at draft 512, found again for the same command [{chain(['--spec-draft-n-ubatch', '512'])}]")
check(chain(["--spec-draft-n-ubatch=512"]) == (True, 40), "e2e: the =N form is read the same on both sides")
check(chain(["--spec-draft-n-ubatch", "2048"], ["--spec-draft-n-ubatch", "512"])[1] is None, "e2e: a failure at draft 2048 is not found for a 512-draft plan")
check(chain(["--spec-draft-n-ubatch", "x"])[0] is True, "e2e: a non-number draft value still records (draft taken as the target's)")
check(mc.draft_ub_of(["--spec-draft-n-ubatch", "x"]) is None and mc.draft_ub_of(["--spec-draft-n-ubatch=256"]) == 256, "draft_ub_of: number, =N, garbage")
# critic 58d40489 L2: through the live log hook of run_child_once (a fake server that becomes healthy, then prints llama-server's Vulkan graph-compute OOM line)
import subprocess, tempfile as _tf
_fake = os.path.join(_tf.mkdtemp(), "fake_srv.py")
open(_fake, "w").write("import sys, time\ntime.sleep(1.2)\nsys.stderr.write('ggml_vulkan: Device memory allocation failed\\n')\n"
                       "sys.stderr.write('srv  process_single_task: graph compute failed: ErrorOutOfDeviceMemory\\n'); sys.stderr.flush()\ntime.sleep(0.8)\n")
class _Rec:
    calls = 0
    def feed(self, line): pass
    def served_oom(self): _Rec.calls += 1; return True
    note = None
def live(extra, env_type=None, added=None, text=False):
    _Rec.calls = 0
    _old = (mc._LOAD_RECORDER[0], mc.healthy, os.environ.get("LLAMA_ARG_SPEC_TYPE"))
    mc._LOAD_RECORDER[0] = lambda cmd: _Rec(); mc.healthy = lambda port: True
    if env_type: os.environ["LLAMA_ARG_SPEC_TYPE"] = env_type
    out = []; _say = mc.say; mc.say = lambda t, err=False: out.append(t)
    try:
        mc.run_child_once([sys.executable, _fake] + extra, dict(os.environ), port=65000, mtp_added=added)
    finally:
        mc.say = _say; mc._LOAD_RECORDER[0], mc.healthy = _old[0], _old[1]
        os.environ.pop("LLAMA_ARG_SPEC_TYPE", None)
        if _old[2] is not None: os.environ["LLAMA_ARG_SPEC_TYPE"] = _old[2]
    if text: return " ".join(out)
    return _Rec.calls, any("ran out of GPU memory while serving" in t for t in out)
check(live(["--spec-type", "draft-mtp"]) == (1, True), "L2: the live hook stores and says it for an MTP server (argv)")
check(live(["--spec-type", "draft-mtp,ngram-simple"]) == (1, True), "L2: ... and for a comma list")
check(live([], env_type="draft-mtp") == (1, True), "L2: ... and for MTP set only by LLAMA_ARG_SPEC_TYPE")
check(live([]) == (0, False), "L2: no MTP: the hook stays silent")
# critic 60aa879e F1/F2: the plan's own answer reaches the served-OOM advice through run_child_once(mtp_added=...)
_t = live(["--spec-type", "draft-mtp"], added=True, text=True)
check("Restart with --no-mtp" in _t and "also set by" not in _t.split("Restart with --no-mtp")[0], f"F2: mtp_added=True (launcher put the flags) says --no-mtp [{_t[-160:]}]")
_t = live(["--spec-type", "draft-mtp"], added=False, text=True)
check("--no-mtp does not" in _t, f"F2: mtp_added=False: the --spec-type is named as yours [{_t[-200:]}]")
# the wiring from the plan: run_launch_plan hands plan.mtp_added to run_child
import inspect
_src = inspect.getsource(mc.run_launch_plan)
check('mtp_added=bool(getattr(plan, "mtp_added", False))' in _src, "F2: run_launch_plan passes plan.mtp_added to run_child")
check("LAUNCHER_ADDED_MTP" not in _src and not hasattr(mc, "LAUNCHER_ADDED_MTP"), "F2: no process-global")
# critic 175180b3 finding 1: a served OOM with an unchecked (uncached) -hfd draft: said without the MTP claim, no layer stored; a cached repo with no file picked stays silent
_hc2 = _tf.mkdtemp(); os.environ["HF_HUB_CACHE"] = _hc2
try:
    _calls, _said = live(["-hfd", "org/nope"])
    _t = live(["-hfd", "org/nope"], text=True)
    check(_calls == 0 and "with a draft model (-hfd org/nope) that was not checked for an MTP head" in _t and "MTP ran out of GPU memory" not in _t and "not found in the launcher's HF cache" in _t, f"unchecked -hfd: worded without the MTP claim, nothing stored [{_t[:260]}]")
    _snap = os.path.join(_hc2, "models--org--cached", "snapshots", "abc"); os.makedirs(_snap); open(os.path.join(_snap, "plain.gguf"), "wb").write(b"x")
    _t = live(["-hfd", "org/cached"], text=True)
    check("ran out of GPU memory" not in _t and "not checked" not in _t, "a cached -hfd repo (no MTP file picked): silent, not 'unchecked'")
    _sub = os.path.join(_hc2, "models--org--subonly", "snapshots", "abc", "sub"); os.makedirs(_sub); open(os.path.join(_sub, "mtp-head.gguf"), "wb").write(b"x")
    _t = live(["-hfd", "org/subonly"], text=True)
    check("ran out of GPU memory" not in _t and "not checked" not in _t, "a cached -hfd repo whose only sidecar is in a subfolder (no file picked, the server skips it too): silent through the served branch")
finally:
    os.environ.pop("HF_HUB_CACHE", None)
print("FAILED: " + "; ".join(fails) if fails else "mtp_served_edge_test: all passed")
sys.exit(1 if fails else 0)
