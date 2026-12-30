#!/usr/bin/env python3
"""launch_flow_test suite (20 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/launch_flow_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: launch_stage_test ====
#!/usr/bin/env python3
"""ENGINE-029: refusals of the launch plan that no golden case reaches (the goldens are dry runs, which do not need llama-server). No model weights, no server.
   python3 tests/launch_stage_test.py"""
import contextlib, io, os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="moe-stage-")
model = os.path.join(tmp, "m.gguf"); lpt.make_synthetic_model(model)
saved = mc.WINDOWS, mc.CACHE_DIR, mc.KEY_FILE
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
try:
    for win in (False, True):
        class M(lpt.FakeMachine):
            windows = win
        mc.WINDOWS = win
        a, ex, argv = mc.parse_server([model, "--llama-server", os.path.join(tmp, "missing-llama-server"), "--ram", "12"])
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                mc.launch_plan(a, ex, argv, machine=M(tmp), quiet=True)
            msg = None
        except SystemExit as e:
            msg = str(e.code)
        name = "Windows" if win else "Linux"
        check(msg is not None and "llama-server not found" in msg and "--llama-server PATH" in msg and ("setx LLAMA_SERVER" in msg) == win,
              f"{name}: a launch with no llama-server is refused with the {'setx' if win else 'LLAMA_SERVER'} advice ({(msg or '')[:60]})")
    # the plugin library that does not exist
    mc.WINDOWS = False
    ls = os.path.join(tmp, "llama-server"); open(ls, "w").close()
    class M2(lpt.FakeMachine):
        def lib_exists(self, lib): return False
    a, ex, argv = mc.parse_server([model, "--llama-server", ls, "--ram", "12", "--always-plugin", "--dry-run"])
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mc.launch_plan(a, ex, argv, machine=M2(tmp), quiet=True)
        msg = None
    except SystemExit as e:
        msg = str(e.code)
    check(msg is not None and "plugin not built" in msg, f"no plugin library: refused with 'plugin not built' ({(msg or '')[:60]})")
finally:
    mc.WINDOWS, mc.CACHE_DIR, mc.KEY_FILE = saved
sys.exit(1 if fails else 0)
# ==== end: launch_stage_test ====
# ==== case: launch_state_test ====
#!/usr/bin/env python3
"""LAUNCHER-003: launch_plan() must not change process-wide state that control-page threads share (NJAE_MAX_RAM_GB, notes, umask).
No model, nothing started: launch_plan is replaced by a stub for _launch_plan.   python3 tests/launch_state_test.py"""
import os, sys, threading, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

class Plan: pass
class A:
    def __init__(self, max_ram=None): self.max_ram = max_ram

os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
seen = {}
def fake(a, extra, argv, machine):
    if a.max_ram:
        mc._TL.max_ram = a.max_ram                  # what _launch_plan does
    mc.say("hello " + (a.max_ram or "-"))
    seen[a.max_ram] = mc.mem_cap()
    time.sleep(0.05)
    seen[(a.max_ram, "after")] = mc.mem_cap()
    return Plan()
mc._launch_plan = fake

# 1. --max-ram is local to the plan: the environment is not touched, the cap is the plan's own, it is gone afterwards
p = mc.launch_plan(A("7"), [], [], machine=object(), quiet=True)
check("MOE_CACHE_MAX_RAM_GB" not in os.environ, "launch_plan does not set NJAE_MAX_RAM_GB in the environment")
check(seen["7"] == 7e9, "while planning, mem_cap() is the plan's --max-ram (7 GB)")
check(getattr(mc._TL, "max_ram", None) is None, "after planning, the plan's cap is gone")
check(p.notes == [("hello 7", False)], "the plan's notes hold its lines")

# 2. two threads plan at once: each sees its own cap and its own notes
res = {}
def run(n):
    res[n] = mc.launch_plan(A(n), [], [], machine=object(), quiet=True)
ts = [threading.Thread(target=run, args=(n,)) for n in ("5", "9")]
[t.start() for t in ts]; [t.join() for t in ts]
check(seen["5"] == 5e9 and seen[("5", "after")] == 5e9 and seen["9"] == 9e9 and seen[("9", "after")] == 9e9, "two threads: 5 GB and 9 GB caps stay apart")
check(res["5"].notes == [("hello 5", False)] and res["9"].notes == [("hello 9", False)], "two threads: each plan has only its own lines")

# 3. quiet is per thread: a quiet plan in one thread does not silence another thread's say()
import io, contextlib
quiet_in = threading.Event(); out_done = threading.Event()
def slow(a, extra, argv, machine):
    quiet_in.set(); out_done.wait(2); return Plan()
mc._launch_plan = slow
t = threading.Thread(target=lambda: mc.launch_plan(A(), [], [], machine=object(), quiet=True)); t.start(); quiet_in.wait(2)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    mc.say("loud")
out_done.set(); t.join()
check("loud" in buf.getvalue(), "a quiet plan in another thread does not silence this thread")

# 4. umask: two quiet plans in turn leave the caller's umask alone, even when they overlap
if os.name != "nt":
    mc._launch_plan = lambda a, e, v, m: (os.umask(0o077), time.sleep(0.05), Plan())[2]
    old = os.umask(0o022); os.umask(old)
    os.umask(0o022)
    ts = [threading.Thread(target=lambda: mc.launch_plan(A(), [], [], machine=object(), quiet=True)) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    now = os.umask(0o022)
    check(now == 0o022, f"four overlapping quiet plans restore the umask (0o{now:03o})")
    os.umask(old)

# ENGINE-029: the figures the page shows come from the plan alone
lp = mc.LaunchPlan()
lp.planner_info, lp.tuned, lp.n_cpu_moe, lp.ub, lp.kv_q8 = None, None, "20", "1024", False
check(lp.numbers() is None, "numbers(): no planner answer, no numbers")
pl = {"arch": "qwen3moe", "layers": 48, "experts": 128, "used": 8, "n_cpu_moe": 40, "cache_GiB": 6.0, "cpu_experts_GiB": 18.0, "free_vram_GiB": 7.5, "note": ""}
lp.planner_info = pl
n = lp.numbers()
check(n["n_cpu_moe"] == 20 and n["gpu_expert_layers"] == 28 and n["layers"] == 48 and n["ub"] == 1024 and n["kv_cache"] == "f16" and n["cache_GiB"] == 6.0, "numbers(): the launcher's n_cpu_moe and -ub, the planner's model sizes")
lp.n_cpu_moe, lp.ub, lp.tuned, lp.kv_q8 = "auto", "", {"ub": 2048}, True
n = lp.numbers()
check(n["n_cpu_moe"] == 40 and n["gpu_expert_layers"] == 8 and n["ub"] == 2048 and n["kv_cache"] == "q8_0", "numbers(): a non-numeric n_cpu_moe falls back to the planner's, -ub to the tuner's, KV q8_0")
lp.n_cpu_moe = "999"
check(lp.numbers()["gpu_expert_layers"] == 0 and lp.numbers()["n_cpu_moe"] == 999, "numbers(): more CPU layers than layers: no GPU layers")
sys.exit(1 if fails else 0)
# ==== end: launch_state_test ====
# ==== case: loop_stage_tensor_test ====
#!/usr/bin/env python3
"""LAUNCHER-1303 (a): op-offload's staging room is sized from the largest expert tensor of the layers on the CPU (x LOOP_STAGE_MARGIN), not the largest once-used layer. A laptop that holds the
real Inkling 2 Mini UD-IQ4_XS header (CI does not: skipped). The synthetic parts are in tests/inkling_loop_test.py.
   python3 tests/loop_stage_tensor_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan  # noqa: E402

REAL = os.path.expanduser("~/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
if not os.path.exists(REAL):
    print("loop_stage_tensor_test: skipped (the Inkling 2 Mini UD-IQ4_XS file is not on this machine)")
    sys.exit(0)
fails = []
kw = dict(free=13.58 * 1024 ** 3, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False, loop_compact_fit=True)
for ctx in (4096, 8192):
    o = gguf_plan.tune(REAL, ctx, loop_stage_mib=668, **kw)
    n = gguf_plan.tune(REAL, ctx, loop_stage_mib=668, loop_stage_by_tensor=True, **kw)
    ok = int(n["n_cpu_moe"]) == int(o["n_cpu_moe"]) - 1 and abs((o["compute_mib"] - n["compute_mib"]) - (668 - 364.5 * gguf_plan.LOOP_STAGE_MARGIN)) < 3
    print(("  ok   " if ok else "  FAIL ") + f"{ctx}: staging by tensor keeps one more layer on the GPU ({o['n_cpu_moe']} -> {n['n_cpu_moe']} CPU layers), compute {o['compute_mib']:.0f} -> {n['compute_mib']:.0f} MiB")
    if not ok:
        fails.append(ctx)
n16 = gguf_plan.tune(REAL, 16384, loop_stage_mib=668, loop_stage_by_tensor=True, **kw)["n_cpu_moe"]
o16 = gguf_plan.tune(REAL, 16384, loop_stage_mib=668, **kw)["n_cpu_moe"]
print(("  ok   " if int(n16) <= int(o16) else "  FAIL ") + f"16k: never more CPU layers than before ({o16} -> {n16})")
if int(n16) > int(o16):
    fails.append(16384)
print("loop_stage_tensor_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
# ==== end: loop_stage_tensor_test ====
# ==== case: plan_rule_test ====
#!/usr/bin/env python3
"""NJAE_PLAN_RULE helpers and the GPU memory log parsers (no model, no GPU): the rule's reserve never falls when -ub or the context grows,
llama-fit-params output and Windows GPU Process Memory counters are parsed, the log is off unless its switch is set."""
import os, re, sys
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan as gp  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


lay = {"n_layers": 48, "expert_bytes_per_layer": 704 * 2**20, "other_bytes": 4 * 2**30}
ctxs = (8192, 32768, 65536, 131072, 262144)
check(all(gp.rule_buffer_mib("/none", lay, c, u2)[0] >= gp.rule_buffer_mib("/none", lay, c, u1)[0] for c in ctxs for u1, u2 in zip(gp.PLAN_UBS, gp.PLAN_UBS[1:])),
      "plan rule: reserve non-decreasing in -ub")
check(all(gp.formula_buffer_mib(c2, u) >= gp.formula_buffer_mib(c1, u) for u in gp.PLAN_UBS for c1, c2 in zip(ctxs, ctxs[1:])), "plan rule: formula non-decreasing in context")
old = [gp.compute_buffer_guess_mib(65536, u) for u in (1024, 2048, 3072, 4096)]
check(old == sorted(old), f"the table grows with the micro-batch at 64k (fixed 2026-11-02): {old}")
check(gp.parse_fit_params_compute_mib("CUDA0 3664 1840 1309 \nHost 68651 0 222 \n") == 1309.0 and gp.parse_fit_params_compute_mib("junk") is None,
      "llama-fit-params output parsed (Host line skipped, no figure -> None)")
cl = ("\\\\PC\\gpu process memory(pid_42_luid_0x0_phys_0)\\dedicated usage|1073741824;\\\\PC\\gpu process memory(pid_42_luid_0x0_phys_0)\\shared usage|2097152;"
      "\\\\PC\\gpu process memory(pid_7_luid_0x0_phys_0)\\shared usage|99999999")
check(gp.parse_gpu_process_counters(cl, 42) == (1024.0, 2.0) and gp.parse_gpu_process_counters("", 42) == (None, None),
      f"Windows GPU Process Memory counters parsed per process ({gp.parse_gpu_process_counters(cl, 42)})")
check(gp.start_gpu_mem_log(1, print, False, {}) is None, "GPU memory log is off unless NJAE_GPU_MEM_LOG is set")
os.environ.pop("MOE_CACHE_PLAN_RULE", None)
check(not gp.plan_rule_on(), "plan rule is off by default")
check(gp.plan_rule_active("/x/llama-fit-params") is False, "plan_rule_active: off by default even when llama-fit-params is found (LAUNCHER-1236)")
_saved_default = gp.PLAN_RULE_DEFAULT_ON
gp.PLAN_RULE_DEFAULT_ON = True
check(gp.plan_rule_active("/x/f") is True, "plan_rule_active: default on with llama-fit-params when PLAN_RULE_DEFAULT_ON")
check(gp.plan_rule_active(None) is False, "plan_rule_active: default on without llama-fit-params stays off")
os.environ["MOE_CACHE_PLAN_RULE"] = "0"
check(gp.plan_rule_active("/x/f") is False, "NJAE_PLAN_RULE=0 forces the old table even with the default on")
gp.PLAN_RULE_DEFAULT_ON = _saved_default
os.environ["MOE_CACHE_PLAN_RULE"] = "1"
check(gp.plan_rule_active(None) is True, "NJAE_PLAN_RULE=1 turns the rule on even without llama-fit-params")
os.environ.pop("MOE_CACHE_PLAN_RULE", None)
check("2.5 %" in gp.plan_table_lines([], 8192)[-1], "plan_table_lines footer names the decode cost per layer (2.5 %)")

# LAUNCHER-1236 follow-up: every tune() call takes the plan's fit_params, so the stock-vs-plugin choice, the fast-kv hint and the retunes
# use the same compute-buffer rule as the plan (rule off -> None -> the table, as before)
import inspect
check("fit_params" in inspect.signature(gp.fast_kv_hint).parameters, "fast_kv_hint takes fit_params")
src = launcher_src.read_launcher_src().splitlines()
tune_stmts = ["\n".join(src[i:i + 3]) for i, l in enumerate(src) if re.search(r"\btune\(model, ctx", l)]
with_fp = sum(1 for s in tune_stmts if "fit_params" in s)
check(with_fp >= 4, f"tune(model, ctx calls carrying fit_params: {with_fp} (the two plugin_for_partial_offload calls and the two oom retunes; the main plan ones pass it via **kw/**fkw)")

# AUD-031 / AUD-038: plan.py takes --vram-gib 0 as a value (not "not given": a fake nvidia-smi that reports 24 GB free must be ignored) and a header with
# head_count 0 ends with a message instead of a ZeroDivisionError traceback; gguf_plan.kv_bytes answers None for it
import json, stat, struct, subprocess, tempfile
def _s(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b
def _u32(k, v): return _s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
def _mini(path, heads):
    kvs = [_s("general.architecture") + struct.pack("<I", 8) + _s("x"), _u32("x.block_count", 2), _u32("x.expert_count", 4), _u32("x.expert_used_count", 2),
           _u32("x.attention.head_count", heads), _u32("x.attention.head_count_kv", heads), _u32("x.embedding_length", 64)]
    tens = [("blk.0.ffn_up_exps.weight", 0), ("blk.1.ffn_up_exps.weight", 4096), ("blk.0.attn_q.weight", 8192)]
    t = b"".join(_s(n) + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<I", 0) + struct.pack("<Q", o) for n, o in tens)
    h = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(kvs)) + b"".join(kvs) + t
    h += b"\0" * (-len(h) % 32)
    open(path, "wb").write(h + b"\0" * 12288)
if os.name != "nt":
    d = tempfile.mkdtemp(prefix="plan-zero-")
    fake = os.path.join(d, "nvidia-smi")
    open(fake, "w").write("#!/bin/sh\necho 24000\n"); os.chmod(fake, 0o755)
    env = dict(os.environ, PATH=d + os.pathsep + os.environ.get("PATH", ""), MOE_PLAN_MINI="1")
    m = os.path.join(d, "ok.gguf"); _mini(m, 4)
    r = subprocess.run([sys.executable, os.path.join(HERE, "planner", "plan.py"), m, "--ctx", "1024", "--vram-gib", "0", "--ram-gib", "16", "--json"],
                       capture_output=True, text=True, env=env, timeout=60)
    try:
        info = json.loads(r.stdout)
        check(info["n_cpu_moe"] == 2 and info["free_vram_GiB"] == 0, f"plan.py --vram-gib 0 keeps every expert on the CPU (n_cpu_moe {info['n_cpu_moe']}, free {info['free_vram_GiB']})")
    except Exception as e:
        check(False, f"plan.py --vram-gib 0: {e} {r.stderr[-200:]}")
    z = os.path.join(d, "zero.gguf"); _mini(z, 0)
    r = subprocess.run([sys.executable, os.path.join(HERE, "planner", "plan.py"), z, "--vram-gib", "8", "--ram-gib", "16", "--json"],
                       capture_output=True, text=True, env=env, timeout=60)
    check(r.returncode != 0 and "ZeroDivisionError" not in r.stderr and "head_count" in r.stderr, f"plan.py: head_count 0 -> a message, no traceback ({r.stderr[-120:]!r})")
    check(gp.kv_bytes(z, 1024) is None, "gguf_plan.kv_bytes: head_count 0 -> None")
# LAUNCHER-1236 critic: tune() itself obeys the switch. The measured buffer (llama-fit-params) is stubbed, so no GPU and no binary: with the rule off the stub is never
# asked and the table decides; with MOE_CACHE_PLAN_RULE=1 (or the default flipped on) the stub's number decides, a bigger reserve leaves fewer expert layers on the GPU;
# =0 beats the default flag; the default flag without a fit_params binary changes nothing.
_MIB = 1 << 20
_rd = tempfile.mkdtemp(prefix="plan-rule-tune-")
_rm = os.path.join(_rd, "rule.gguf")
def _rs(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b
_rt = [("token_embd.weight", 300 * _MIB)] + [(f"blk.{i}.ffn_{k}_exps.weight", 240 * _MIB) for i in range(40) for k in ("gate", "up", "down")] + [(f"blk.{i}.attn_q.weight", 4 * _MIB) for i in range(40)]
_rk = [_rs("general.architecture") + struct.pack("<I", 8) + _rs("tst")]
_ro, _rtot = [], 0
for _n, _sz in _rt:
    _ro.append(_rtot); _rtot += _sz
_rh = b"GGUF" + struct.pack("<IQQ", 3, len(_rt), len(_rk)) + b"".join(_rk) + b"".join(_rs(n) + struct.pack("<IQIQ", 1, 8, 0, o) for (n, _), o in zip(_rt, _ro))
with open(_rm, "wb") as _f:
    _f.write(_rh + b"\0" * (-len(_rh) % 32)); sparsefile.truncate(_f, len(_rh) + (-len(_rh) % 32) + _rtot)       # sparse
_asked = []
_stub = {"mib": 100.0}
_orig_fp, _orig_pf = gp.fit_params_buffer_mib, gp.prefetch_fit_params
gp.fit_params_buffer_mib = lambda fp, path, ctx, ub, kv_q8=False, timeout=90: (_asked.append((fp, ub)), _stub["mib"])[1]
gp.prefetch_fit_params = lambda *a, **k: None
def _tune(fp="/x/llama-fit-params"):
    _asked.clear()
    return gp.tune(_rm, 8192, free=14 * 2**30, want_cache=False, fit_params=fp)
try:
    os.environ.pop("MOE_CACHE_PLAN_RULE", None)
    r_off = _tune()
    check(not _asked, f"tune: rule off by default, fit_params given -> llama-fit-params never asked ({len(_asked)} asks)")
    _stub["mib"] = 100.0; os.environ["MOE_CACHE_PLAN_RULE"] = "1"
    r_small = _tune()
    check(_asked and all(a[0] == "/x/llama-fit-params" for a in _asked), f"tune: NJAE_PLAN_RULE=1 asks the fit_params stub ({len(_asked)} asks)")
    _stub["mib"] = 6000.0
    r_big = _tune()
    check(r_big["n_cpu_moe"] > r_small["n_cpu_moe"], f"tune: a 6000 MiB measured reserve puts more layers on the CPU than 100 MiB ({r_big['n_cpu_moe']} vs {r_small['n_cpu_moe']})")
    os.environ["MOE_CACHE_PLAN_RULE"] = "0"; _stub["mib"] = 6000.0
    r_zero = _tune()
    check(not _asked and r_zero["n_cpu_moe"] == r_off["n_cpu_moe"], "tune: NJAE_PLAN_RULE=0 = the table (same answer as the default, stub not asked)")
    os.environ.pop("MOE_CACHE_PLAN_RULE", None)
    gp.PLAN_RULE_DEFAULT_ON = True
    r_def = _tune()
    check(_asked and r_def["n_cpu_moe"] == r_big["n_cpu_moe"], "tune: PLAN_RULE_DEFAULT_ON with fit_params -> the rule decides, as with =1")
    r_nofp = _tune(None)
    check(not _asked and r_nofp["n_cpu_moe"] == r_off["n_cpu_moe"], "tune: PLAN_RULE_DEFAULT_ON without fit_params -> the table, nothing asked")
finally:
    gp.fit_params_buffer_mib, gp.prefetch_fit_params = _orig_fp, _orig_pf
    gp.PLAN_RULE_DEFAULT_ON = _saved_default
    os.environ.pop("MOE_CACHE_PLAN_RULE", None)
    import shutil; shutil.rmtree(_rd, ignore_errors=True)      # the sparse model is ~28 GiB of apparent size
print(f"plan_rule_test: {len(fails)} failed")
sys.exit(1 if fails else 0)
# ==== end: plan_rule_test ====
# ==== case: plan_shell_test ====
#!/usr/bin/env python3
"""CLEANUP-017: planner/plan.py prints its environment lines in the syntax of the shell in use (bash export, fish set -x, PowerShell $env:). Header-only synthetic model.
   python3 tests/plan_shell_test.py"""
import os, shlex, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TMP = tempfile.mkdtemp(prefix="moe-shell-test-")
model = os.path.join(TMP, "my model's.gguf")
lpt.make_synthetic_model(model)

def plan(*args, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("SHELL", "FISH_VERSION")}
    e.update(env)
    r = subprocess.run([sys.executable, os.path.join(HERE, "planner", "plan.py"), model, "--vram-gib", "8", "--ram-gib", "16", *args], capture_output=True, text=True, env=e)
    return r.returncode, r.stdout

rc, out = plan("--shell", "bash")
gg = [l for l in out.splitlines() if l.startswith("export MOE_CACHE_GGUF=")]
check(rc == 0 and "export MOE_CACHE_STATS=1" in out and "export MOE_CACHE_RAM_GIB=16.0" in out, "bash: simple values stay as they were (export K=V)")
check(gg and shlex.split(gg[0][len("export "):]) == ["MOE_CACHE_GGUF=" + model], "bash: a path with a space and a quote survives a shell round trip")
rc, out = plan("--shell", "fish")
check("set -x MOE_CACHE_STATS '1'" in out and "export " not in out, "fish: set -x NAME 'value', no export")
check("set -x MOE_CACHE_GGUF '" + model.replace("\\", "\\\\").replace("'", "\\'") + "'" in out, "fish: quote inside the path is escaped with a backslash")
rc, out = plan("--shell", "powershell")
check("$env:MOE_CACHE_STATS = '1'" in out and "$env:MOE_CACHE_GGUF = '" + model.replace("'", "''") + "'" in out, "PowerShell: $env:NAME = 'value', quote doubled")
check("export " in plan(SHELL="/usr/bin/zsh")[1], "auto: zsh gets export lines")
check("set -x MOE_CACHE_STATS" in plan(SHELL="/usr/bin/fish")[1], "auto: $SHELL ending in fish gets set -x")
check("set -x MOE_CACHE_STATS" in plan(FISH_VERSION="4.0.0")[1], "auto: FISH_VERSION gets set -x")
rc, out = plan("--json", "--shell", "fish")
check(rc == 0 and out.lstrip().startswith("{"), "--json is unchanged by --shell")
sys.exit(1 if fails else 0)
# ==== end: plan_shell_test ====
# ==== case: preset_test ====
#!/usr/bin/env python3
"""LAUNCHER-1770: --preset exact|fast|max. exact and fast change nothing, max picks per class the strongest mode with a passing gate record for this model and says what is left out,
and every max plan it builds is accepted by ax.resolve. Gate records are built here as lists of dicts, no model, no GPU.
   python3 tests/preset_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_approx as ax  # noqa: E402
import moe_cache_preset as pr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def rec(**modes):
    """One gate record matching testmodel; modes are given as pass flags."""
    return {"match": "testmodel", "modes": {k: {"pass": v} for k, v in modes.items()}}

MODEL = "testmodel-q4.gguf"          # matches no name list in ax.MODES: the records decide everything

def mx(records, model=MODEL, dense=False):
    return pr.preset_settings("max", model, records=records, dense=dense)

def resolves(r, records, model=MODEL, dense=False):
    """Rule 5: a max result with an approx tier must be accepted by ax.resolve with the same records."""
    if r["approx"] is None:
        return True
    try:
        ax.resolve(r["approx"], model, off=r["approx_off"], records=records, dense=dense)
        return True
    except ax.ApproxError:
        return False

# --- exact and fast: nothing approximate, nothing left out ---
r = pr.preset_settings("exact", MODEL, records=[])
check((r["preset"], r["exact"], r["approx"], r["approx_off"], r["left_out"]) == ("exact", True, None, [], []), "exact: exact=True, no approx, nothing off, nothing left out")
check(r["lines"] == ["njae: --preset exact: every speed feature off; the output is the same as plain llama.cpp (= --exact)"], "exact: the one line says the output equals stock")
r = pr.preset_settings("fast", MODEL, records=[])
check((r["preset"], r["exact"], r["approx"], r["approx_off"], r["left_out"]) == ("fast", False, None, [], []), "fast: exact=False, no approx, nothing off, nothing left out")
check(r["lines"] == ["njae: --preset fast: the default plan (every built speed feature that passed its check)"], "fast: the one line says it is the default plan")

# --- unknown name refuses with ApproxError ---
try:
    pr.preset_settings("bogus", MODEL, records=[]); check(False, "an unknown preset name is refused")
except ax.ApproxError as e:
    check("unknown preset" in str(e) and "bogus" in str(e), "an unknown preset name is refused with ApproxError")

# --- all of kv8, fast1, fast2 verified -> aggressive; fast1 left out as the weaker expert ---
r = mx([rec(kv8=True, fast1=True, fast2=True)])
check(r["approx"] == "aggressive" and r["approx_off"] == [], "all verified: aggressive tier, nothing off")
check(r["left_out"] == [("fast1", "a stronger expert mode is used")], "all verified: only fast1 is left out, as the weaker expert")
check(r["lines"][0] == "njae: --preset max: aggressive tier (fast2, spec-exact)", "all verified: the first line names the tier and its modes")
check(r["lines"][1] == "njae: --preset max: fast1 left out: a stronger expert mode is used", "all verified: the left-out line says fast1's reason")
check(resolves(r, [rec(kv8=True, fast1=True, fast2=True)]), "all verified: ax.resolve accepts the aggressive plan")

# --- fast2 failed, fast1 + kv8 verified -> careful; fast2 left out as FAILED ---
r = mx([rec(kv8=True, fast1=True, fast2=False)])
check(r["approx"] == "careful" and r["approx_off"] == [], "fast2 failed: careful tier, nothing off")
check(r["left_out"] == [("fast2", "its gate record FAILED for this model")], "fast2 failed: left out with the FAILED reason")
check(resolves(r, [rec(kv8=True, fast1=True, fast2=False)]), "fast2 failed: ax.resolve accepts the careful plan")

# --- kv8 unverified, fast1 + fast2 verified -> safe with kv8 off; the experts need kv8 ---
r = mx([rec(fast1=True, fast2=True)])
check(r["approx"] == "safe" and r["approx_off"] == ["kv8"], "kv8 unverified: safe tier, kv8 off")
check(r["left_out"] == [("fast2", "needs kv8 (8-bit KV cache), which has no passing gate record for this model"),
                        ("fast1", "needs kv8 (8-bit KV cache), which has no passing gate record for this model"),
                        ("kv8", "no gate record for this model")], "kv8 unverified: both experts left out as needing kv8, kv8 as unrecorded")
check(r["lines"][0] == "njae: --preset max: safe tier (spec-exact)", "kv8 unverified: only spec-exact stays on")
check(resolves(r, [rec(fast1=True, fast2=True)]), "kv8 unverified: ax.resolve accepts safe with kv8 off")

# --- only kv8 verified -> safe; both experts left out as unrecorded ---
r = mx([rec(kv8=True)])
check(r["approx"] == "safe" and r["approx_off"] == [], "only kv8: safe tier, nothing off")
check(r["left_out"] == [("fast2", "no gate record for this model"), ("fast1", "no gate record for this model")],
      "only kv8: both experts left out with the no-record reason")
check(resolves(r, [rec(kv8=True)]), "only kv8: ax.resolve accepts the safe plan")

# --- (review addition) nothing passes: spec-exact FAILED and no other record -> nothing approximate, the default plan, all four said ---
recs = [rec(**{"spec-exact": False})]
r = mx(recs)
check(r["approx"] is None and r["approx_off"] == [] and not r["exact"], "nothing passes: no tier, nothing off (the default plan)")
check(r["lines"][0] == "njae: --preset max: no accelerator has a passing gate record for this model; the plan is the default (fast)", "nothing passes: the first line says so")
check(r["left_out"] == [("fast2", "no gate record for this model"), ("fast1", "no gate record for this model"), ("kv8", "no gate record for this model"),
                        ("spec-exact", "its gate record FAILED for this model")], "nothing passes: all four modes left out with their reasons")

# --- (review addition) spec-exact FAILED next to a verified expert: aggressive without drafting ---
recs = [rec(kv8=True, fast2=True, **{"spec-exact": False})]
r = mx(recs)
check(r["approx"] == "aggressive" and r["approx_off"] == ["spec-exact"], "spec-exact failed: aggressive tier with spec-exact off")
check(r["left_out"] == [("fast1", "no gate record for this model"), ("spec-exact", "its gate record FAILED for this model")], "spec-exact failed: fast1 and spec-exact left out")
check(resolves(r, recs), "spec-exact failed: ax.resolve accepts aggressive with spec-exact off")

# --- dense=True on a dense file of a verified MoE family: the lists do not count, safe with kv8 off ---
DENSE = "qwen3.6-27b-q4.gguf"
r = pr.preset_settings("max", DENSE, records=[], dense=True)
check(r["approx"] == "safe" and r["approx_off"] == ["kv8"], "dense file: safe tier with kv8 off (the name lists are MoE-only)")
check([m for m, _ in r["left_out"]] == ["fast2", "fast1", "kv8"] and all(why == "no gate record for this model" for _, why in r["left_out"]),
      "dense file: kv8 and both experts left out as unrecorded, spec-exact is used")
check(resolves(r, [], model=DENSE, dense=True), "dense file: ax.resolve accepts safe with kv8 off")

# --- a model in the MODES lists, no records, dense False: whatever mode_status says, resolve takes it ---
LISTED = "Qwen3.6-35B-A3B-Q4.gguf"
r = pr.preset_settings("max", LISTED, records=[], dense=False)
try:
    if r["approx"] is not None:
        ax.resolve(r["approx"], LISTED, off=r["approx_off"], records=[], dense=False)
    check(True, "listed model: ax.resolve accepts the plan mode_status picked")
except ax.ApproxError:
    check(False, "listed model: ax.resolve accepts the plan mode_status picked")
check(r["lines"][0].startswith("njae: --preset max:"), "listed model: the first line is a --preset max line")

# --- the launcher's parse step (bin/moe_cache.py parse_server): --preset exact is --exact; a preset next to the switches it sets is refused ---
import moe_cache as mc  # noqa: E402
a, _, _ = mc.parse_server(["m.gguf", "--preset", "exact"])
check(a.exact is True and a.preset == "exact", "parse: --preset exact sets --exact")
a, _, _ = mc.parse_server(["m.gguf", "--preset", "fast"])
check(not a.exact and a.approx is None, "parse: --preset fast changes nothing")
for extra, what in ((["--exact"], "--exact"), (["--approx", "safe"], "--approx"), (["--approx-off", "kv8"], "--approx-off"), (["--approx-unverified"], "--approx-unverified")):
    try:
        mc.parse_server(["m.gguf", "--preset", "max", *extra]); check(False, f"parse: --preset max with {what} is refused")
    except SystemExit as e:
        check("--preset max does not go with" in str(e), f"parse: --preset max with {what} is refused ({e})")
a, _, _ = mc.parse_server(["m.gguf", "--preset", "exact", "--exact"])
check(a.exact is True, "parse: --preset exact with --exact is the same thing, not refused")

# --- P3 helpers: the stock diff and the canary step-down argv ---
check(pr.without_preset(["m.gguf", "--preset", "max", "--ram", "12", "--preset=fast"]) == ["m.gguf", "--ram", "12"], "without_preset drops both forms")
check(pr.flag_map(["ls", "-m", "x", "-ub", "2048", "--no-warmup", "-ot", "a", "-ot", "b", "--n-gpu-layers", "-1"]) ==
      {"-m": "x", "-ub": "2048", "--no-warmup": None, "-ot": "a b", "--n-gpu-layers": "-1"}, "flag_map: values, bare flags, repeats, a negative number is a value")
rows = [{"setting": "ub", "source": "probe", "why": "room for 2048"}, {"setting": "engine", "source": "probe", "why": "does not fit"}]
d = pr.diff_lines("max", ["ls", "-m", "x", "--port", "1", "-ub", "2048", "-fa", "on", "--no-warmup"], ["ls", "-m", "y", "--port", "2", "-ub", "512", "-fa", "on"], rows, "plugin", "stock")
check(d[0].startswith("njae: --preset max vs stock") and "  engine: plugin (stock: stock)  [probe: does not fit]" in d, "diff: the engine line with its source")
check("  -ub 2048 (stock: 512)  [probe: room for 2048]" in d and "  --no-warmup on (stock: (not set))  [source not recorded for this flag]" in d, "diff: a changed value with its source, a flag stock does not set")
check(not any(x.startswith("  -m ") or x.startswith("  --port ") or x.startswith("  -fa ") for x in d), "diff: the model, the port and equal flags are not listed")
check(pr.diff_lines("fast", ["ls", "-ub", "512"], ["ls", "-ub", "512"], [])[1:] == ["  none: the same llama-server flags as stock"], "diff: no difference is said")
TI = {"safe": {"modes": ["kv8", "spec-exact"]}, "careful": {"modes": ["fast1", "spec-exact"]}}
check(pr.canary_argv(["m.gguf", "--preset", "max", "--ram", "12"], "safe", ["kv8", "fast2"], TI) == ["m.gguf", "--ram", "12", "--approx-off", "kv8", "--approx=safe"],
      "canary_argv: the preset becomes --approx TIER (last) with the preset's --approx-off for that tier only")

# --- Codex cfc5c2fa #10: the "--" separator: launcher words go before it, forwarded words stay as they are ---
SEP = ["m.gguf", "--preset", "max", "--ram", "12", "--", "-t", "8", "--preset", "x"]
check(pr.without_preset(SEP) == ["m.gguf", "--ram", "12", "--", "-t", "8", "--preset", "x"], "#10: without_preset leaves the forwarded words after -- alone")
ca = pr.canary_argv(SEP, "safe", ["kv8"], TI)
check(ca == ["m.gguf", "--ram", "12", "--approx-off", "kv8", "--approx=safe", "--", "-t", "8", "--preset", "x"], f"#10: canary_argv puts the tier before -- ({ca})")
check(pr.approx_index(ca) == 5 and pr.approx_index(["m.gguf", "--", "--approx=safe"]) is None, "#10: approx_index finds the launcher's --approx only, never a forwarded one")
a, ex, _ = mc.parse_server(pr.canary_argv(["m.gguf", "--preset", "max", "--", "-t", "8"], "safe", ["kv8"], TI))
check(a.approx == "safe" and "--approx=safe" not in ex and "-t" in ex, f"#10: the step-down argv with -- parses: --approx safe for the launcher, -t 8 forwarded ({ex})")
st = pr.with_launcher_args(pr.without_preset(["m.gguf", "--preset", "max", "--", "-t", "8"]), ["--stock"])
check(st == ["m.gguf", "--stock", "--", "-t", "8"], f"#10: the stock comparison puts --stock before -- ({st})")
a, ex, _ = mc.parse_server(st)
check(a.stock and "--stock" not in ex and "-t" in ex, f"#10: the stock argv with -- parses: --stock for the launcher ({ex})")
check(pr.with_launcher_args(["m.gguf"], ["--stock"]) == ["m.gguf", "--stock"], "#10: no separator: the words are added at the end as before")
# the caller (mcinc_planobj) uses approx_index, not the old last-word rewrite
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "mcinc_planobj.py")).read()
check("i = len(argv_full) - 1" not in _src and "mp_.approx_index(argv_full)" in _src, "#10: the step-down caller finds --approx before --, not the last word")

# --- critic a184d6ea fixes ---
import moe_cache_approx as ax_  # noqa: E402
ca = pr.canary_argv(["m.gguf", "--preset", "max"], "exact", ["kv8"], ax_.TIERS)
check(ca == ["m.gguf", "--approx=exact"], f"F1: every tier failed its canary: --approx=exact, no KeyError ({ca})")
a, _, _ = mc.parse_server(ca)
check(a.approx == "exact" and a.preset is None, "F1: the step-down argv parses (the launcher's own --approx exact)")
REC = {}
ps = pr.preset_settings("max", "x.gguf", records=REC, no_mtp=True)
check(("spec-exact", "your --no-mtp turns it off") in ps["left_out"], f"N6: --no-mtp: spec-exact left out as the user's off ({ps['left_out']})")
check(not any("spec-exact" in l and "tier (" in l for l in ps["lines"]), "N6: --no-mtp: the tier line does not name spec-exact as on")
try:
    mc.parse_server(["m.gguf", "--preset", "max", "--stock"]); check(False, "N4: --preset max --stock refused")
except SystemExit as e:
    check("--stock" in str(e) and "--approx" not in str(e), f"N4: --preset max --stock refused naming --stock ({e})")
try:
    res = ax_.resolve("safe", "Qwen3.8-Flash-Next-IQ3_XXS.gguf", off=["kv8"], records=[])
    txt = " ".join(str(x) for x in (res.get("lines") if isinstance(res, dict) else getattr(res, "lines", [res])))
except ax_.ApproxError as e:
    txt = str(e)
first = [l for l in txt.split("njae:") if "--approx safe:" in l][:1]
check(first and "8-bit KV cache" not in first[0] and "only spec-exact runs (kv8 taken out by --approx-off)" in first[0], f"N3: the --approx line with kv8 off does not say 8-bit KV cache ({first[0][:160] if first else txt[:160]})")

# --- critic a68a5b7b N1 / a184d6ea N1 follow-up ---
res = ax_.resolve("safe", "Qwen3.8-Flash-Next-IQ3_XXS.gguf", off=["kv8", "spec-exact"], records=[])
check(any("nothing of this tier runs" in l for l in res["lines"]) and not any("only  runs" in l for l in res["lines"]), "every mode of the tier taken out: said plainly, no empty list")
d = pr.diff_lines("max", ["ls", "--top-k", "20"], ["ls"], [], notes=["njae: sampling from the Qwen3.6 model card (thinking ...)"])
check("  --top-k 20 (stock: (not set))  [the launcher's sampling defaults: sampling from the Qwen3.6 model card]" in d, f"a sampling flag names the launcher's sampling line as its source ({d[1:]})")
d = pr.diff_lines("max", ["ls", "--top-k", "20"], ["ls"], [], notes=[])
check("  --top-k 20 (stock: (not set))  [source not recorded for this flag]" in d, "with no sampling line, the source is still said to be unrecorded")

print("preset tests: all passed" if not fails else f"preset tests: {len(fails)} FAILED")
sys.exit(1 if fails else 0)
# ==== end: preset_test ====
# ==== case: print_systemd_test ====
#!/usr/bin/env python3
"""SERVER-005: `njae-server MODEL --print-systemd` fills docs/reference/moe-cache-server.service with the user's paths and memory limits. No model, nothing started.
   python3 tests/print_systemd_test.py"""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TMP = tempfile.mkdtemp(prefix="moe-systemd-")
ls = os.path.join(TMP, "my llama", "llama-server"); os.makedirs(os.path.dirname(ls)); open(ls, "w").close()
model = os.path.join(TMP, "Model 100%$.gguf"); open(model, "w").close()

def unit(*args):
    a, extra, argv = mc.parse_server([model, "--llama-server", ls, *args])
    return mc.systemd_unit(a, extra, argv)

text, notes = unit("--agent", "--ram", "20", "--print-systemd")
ex = [l for l in text.splitlines() if l.startswith("ExecStart=")]
check(len(ex) == 1 and os.path.join(HERE, "bin", "moe-cache-server") in ex[0], "ExecStart names this kit's launcher by absolute path")
check('"' + model.replace("%", "%%").replace("$", "$$") + '"' in ex[0], "the model path is quoted, % and $ doubled (systemd expands both)")
check('"' + ls + '"' in ex[0] and "--agent" in ex[0] and "--ram 20" in ex[0] and "--print-systemd" not in ex[0], "llama-server (path with a space), --agent and --ram kept; --print-systemd dropped")
check("MemoryMax=19G" in text and "MemoryHigh=17G" in text, "--ram 20 GB (18.6 GiB): MemoryMax 19G, MemoryHigh 17G (92 %, rounded down)")
check(text.count("MemoryMax=") == 1 and text.count("MemoryHigh=") == 1 and "[Install]" in text and "WantedBy=default.target" in text, "the rest of the template is kept, each limit once")
check("EDIT 1:" not in text and "Generated by njae-server --print-systemd" in text, "the edit-me comment for ExecStart says the line is generated")

text, notes = unit("--api-key", "SECRET-KEY-123", "--print-systemd")
check("SECRET-KEY-123" not in text and any("--api-key left out" in n for n in notes), "--api-key VALUE never reaches the unit; a note says what to do")
text, notes = unit("--api-key=SECRET-KEY-123", "--print-systemd")
check("SECRET-KEY-123" not in text and any("--api-key left out" in n for n in notes), "--api-key=VALUE too")

text, _ = unit("--print-systemd", "--", "--metrics", "-c", "8192")
check("--" in [w for w in re.split(r"\s+", [l for l in text.splitlines() if l.startswith("ExecStart=")][0])] and "--metrics" in text, "options after -- stay after --")

# the word quoting
check(mc.unit_word("plain") == "plain" and mc.unit_word("a b") == '"a b"' and mc.unit_word('a"b') == '"a\\"b"' and mc.unit_word("100%") == "100%%" and mc.unit_word("$HOME") == "$$HOME", "unit_word: quotes spaces and quotes, doubles % and $")

# the command: stdout is the unit only, notes go to stderr
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", model, "--llama-server", ls, "--ram", "20", "--print-systemd"], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.startswith("# Always-on") and "MemoryMax=19G" in r.stdout and "njae: MemoryMax=19G" in r.stderr and "ExecStart=" not in r.stderr, "the command prints only the unit on stdout (redirect it into the unit file), the note on stderr")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", "--print-systemd"], capture_output=True, text=True)
check(r.returncode != 0 and "needs the model" in (r.stderr + r.stdout), "no model: a clear refusal")
sys.exit(1 if fails else 0)
# ==== end: print_systemd_test ====
# ==== case: exact_defaults_test ====
#!/usr/bin/env python3
"""LAUNCHER-1244 (R19): --exact turns off the model-card sampling defaults and the chat-template fix too, not only the token-changing modes.
Model-free: a 35B header twin (sparse file), fake machine, dry-runs only. The template stage is replaced by a stub that returns a fix file, so the check is
"does --exact keep the launcher from adding it" (the real fix is tested in chat_template_fix_test.py). Linux / macOS only (sparse file)."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp   # noqa: E402
import moe_cache as mc          # noqa: E402
from twin35b import make_twin   # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


if os.name == "nt":
    print("exact-defaults checks: sparse header twin, Linux / macOS only")
    sys.exit(0)

with tempfile.TemporaryDirectory() as tmp:
    twin = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
    make_twin(twin)

    def plan(opts, extra=()):
        real = mc.template_stage
        state = {}

        def patch():
            def stub(a, extra_, model, dry=False):
                return [] if mc.arg_after(extra_, "--chat-template-file") else ["--chat-template-file", "FIXED.jinja", "--jinja"]
            mc.template_stage = stub
        try:
            r = lp.run_case("linux", ["--ctx", "65536", "--vram", "15"] + opts, list(extra), twin, tmp, call=patch)
        finally:
            mc.template_stage = real
        out = r["stdout"] + r["stderr"]
        cmd = next((ln for ln in out.splitlines() if "llama-server -m" in ln), "")
        return out, cmd

    out, cmd = plan([])
    # the twin carries the real file's general.sampling.* keys (top_k 20, top_p 0.95, temp 1.0), so like the real file those values come from the GGUF, not as flags
    check(("--top-k 20" in cmd or "top-k from the GGUF" in out) and "--temp" not in cmd and "--min-p 0" in cmd and "sampling from the" in out,
          "default: the model-card values both modes share are set (top-k from the GGUF); temp is not (LAUNCHER-1464: thinking is decided per request)")
    out, cmd = plan([], ["--reasoning", "on"])
    check(("--temp 1" in cmd or "temp, top-p, top-k from the GGUF" in out) and "--min-p 0" in cmd and "sampling from the" in out, "--reasoning on: the card's thinking values are set (temp from the GGUF)")
    check("--presence-penalty" not in cmd, "default: no presence penalty as a server default (LAUNCHER-1462: a temperature-0 request would inherit it)")
    out, cmd = plan([], ["--presence-penalty", "1.5", "--reasoning", "on"])
    check("--presence-penalty 1.5" in cmd and cmd.count("--presence-penalty") == 1 and "--min-p 0" in cmd and "presence penalty" not in out,
          "your own --presence-penalty after -- reaches llama-server once, next to the card's other values, with no note (LAUNCHER-1462)")
    check("--chat-template-file FIXED.jinja" in cmd, "default: the chat-template fix is added (stubbed stage)")
    out, cmd = plan(["--exact"])
    check(cmd != "" and "--temp" not in cmd and "--top-p" not in cmd and "--top-k" not in cmd and "--presence-penalty" not in cmd and "sampling from the" not in out,
          "--exact --dry-run sets no model-card sampling defaults")
    check(cmd != "" and "--chat-template-file" not in cmd and "--jinja" not in cmd, "--exact --dry-run adds no chat-template fix")
    # LAUNCHER-1464 (trap 2): --stock is the comparison arm: no card sampling and no template fix either
    out, cmd = plan(["--stock"], ["--reasoning", "on"])
    check(cmd != "" and "--temp" not in cmd and "--top-k" not in cmd and "sampling from the" not in out, "--stock --dry-run sets no model-card sampling defaults")
    check(cmd != "" and "--chat-template-file" not in cmd, "--stock --dry-run adds no chat-template fix")
    out, cmd = plan(["--exact"], ["--temp", "0.2"])
    check("--temp 0.2" in cmd, "--exact with your own --temp after --: yours stays")
    out, cmd = plan([], ["--chat-template-file", "MINE.jinja"])
    check("MINE.jinja" in cmd and "FIXED.jinja" not in cmd, "your own --chat-template-file still wins without --exact")

    # LAUNCHER-1303/1236 (critic 2026-11-25): below 32k the default cuts the long-prompt block room and caps the plugin's block; --exact keeps the full room, no cap
    import re

    def ncm_cap(opts):
        r = lp.run_case("linux", opts, [], twin, tmp)
        out = r["stdout"] + r["stderr"]
        n = re.findall(r"--n-cpu-moe (\d+)", out)
        off = "MOE_CACHE_GPU_MIN_TOKENS=0" in out and "long-prompt GPU block off" in out      # critic d76e9601 B1: a cap under the plugin's headroom is a block switched off
        return (n[-1] if n else None), (re.findall(r"MOE_CACHE_GPU_BLOCK_CAP_MIB=(\d+)", out) or (["off"] if off else []))
    (dn, dcap), (en, ecap) = ncm_cap(["--ctx", "8192"]), ncm_cap(["--exact", "--ctx", "8192"])
    check(dn is not None and dcap and int(dn) < int(en or 0), f"default at 8k: the cut frees a layer and caps the block, or switches it off under the headroom (--n-cpu-moe {dn}, cap {dcap})")
    check(en is not None and not ecap, f"--exact at 8k: the full block room as before, no NJAE_GPU_BLOCK_CAP_MIB (--n-cpu-moe {en})")

print("exact-defaults checks: " + (f"{len(fails)} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: exact_defaults_test ====
# ==== case: switch_conflict_test ====
#!/usr/bin/env python3
"""LAUNCHER-1813 (rule 8): a switch given both on and off (--ngram ... --no-ngram, --mtp ... --no-mtp) is kept by argparse as the last one, silently.
The launcher now says which one wins. A test spec appended --no-ngram after --ngram and two PC arms ran with n-gram off (DEFAULTS-1761 VOID, 12-26).
   python3 tests/switch_conflict_test.py"""
import contextlib, io, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

c = mc.switch_conflicts
check(c(["m.gguf", "--ngram", "--no-ngram"]) == ["njae: both --ngram and --no-ngram given: the last one (--no-ngram) wins, so n-gram drafting is off"], "--ngram then --no-ngram: off wins, said")
check(c(["--no-ngram", "m.gguf", "--ngram"]) == ["njae: both --ngram and --no-ngram given: the last one (--ngram) wins, so n-gram drafting is on"], "--no-ngram then --ngram: on wins, said")
check(c(["--mtp", "--no-mtp"]) == ["njae: both --mtp and --no-mtp given: the last one (--no-mtp) wins, so MTP drafting is off"], "--mtp then --no-mtp: said")
check(len(c(["--mtp", "--no-mtp", "--no-ngram", "--ngram"])) == 2, "both pairs: two lines")
check(c(["--no-mtp", "--no-ngram", "--no-mtp"]) == [], "no conflict (an off switch twice): no line")
check(c(["--ngram"]) == [] and c([]) == [], "one switch: no line")

# the real parse path: the value follows the last switch, parse_server prints nothing itself (critic 2baa32c4 F1/F2: the re-plans parse again), and
# a.switch_conflicts holds the line that server() prints once for the user's own command line
d = tempfile.mkdtemp()
model = os.path.join(d, "m.gguf"); open(model, "wb").write(b"GGUF")
LS = ["--llama-server", os.path.join(d, "llama-server")]
def parsed(args):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a, ex, argv = mc.parse_server(args)
    return a, err.getvalue()
for order, want in ((["--ngram", "--no-ngram"], False), (["--no-ngram", "--ngram"], True)):
    a, err = parsed([model] + LS + order)
    check(a.ngram is want, "parse_server %s: ngram=%s" % (" ".join(order), want))
    check(any("the last one (%s) wins" % order[-1] in x for x in a.switch_conflicts), "parse_server %s: the line is in a.switch_conflicts" % " ".join(order))
    check("both --" not in err, "parse_server %s: prints nothing itself (two parses never print twice)" % " ".join(order))
a, err = parsed([model] + LS + ["--ngram", "--", "--no-ngram"])
check(a.switch_conflicts == [], "a llama-server argument after -- is not counted")
a, err = parsed(mc._with_no_mtp([model] + LS + ["--mtp"]))
check("both --mtp" not in err, "the MTP re-plan (_with_no_mtp adds --no-mtp) prints nothing for a user who gave only --mtp")
a, err = parsed([model] + LS + ["--mtp"])
check(a.switch_conflicts == [], "--mtp alone: no line")
a, err = parsed([model] + LS + ["--ngr", "--no-ngram"])      # N1: an abbreviation, as argparse reads it
check(a.ngram is False and any("both --ngram and --no-ngram" in x for x in a.switch_conflicts), "--ngr (abbreviated) with --no-ngram: the line too")
# N2: pairs with separate dests and a fixed rule: the line names the rule, whatever the order
check(c(["--no-auto-fit", "--auto-fit"]) == ["njae: both --auto-fit and --no-auto-fit given: --auto-fit wins (whatever the order), so auto-fit for a dense model is on"], "--auto-fit pair: rule named")
check(c(["--no-long-prompt", "--long-prompt"]) == ["njae: both --long-prompt and --no-long-prompt given: --no-long-prompt wins (whatever the order), so long-prompt mode is off"], "--long-prompt pair: rule named")
check(c(["--no-share-ram", "--share-ram"]) == ["njae: both --share-ram and --no-share-ram given: --no-share-ram wins (whatever the order), so the other-servers RAM check is off"], "--share-ram pair: rule named")
# server() prints a.switch_conflicts right after its first parse, and parse_server itself never prints them
src = launcher_src.read_launcher_src()
i = src.index("def server(argv):")
check('for line in getattr(a, "switch_conflicts", []):' in src[i:i + 400], "server() prints the lines after its first parse")
j = src.index("def parse_server(argv):"); k = src.index("\ndef ", j + 10)
check("print(line" not in src[j:k], "parse_server prints no conflict line")
print("switch conflict test: %d problem(s)" % len(fails))
sys.exit(1 if fails else 0)
# ==== end: switch_conflict_test ====
# ==== case: launch_plan_parallel_test ====
#!/usr/bin/env python3
"""TEST-1468: two launch_plan_test runs at the same time must not delete each other's temp folders. A decoy `launch-plan-xxxx` folder with a file in it stands
for a second run's folder; the whole launch_plan_test runs as a child process and must leave the decoy alone and pass.
   python3 tests/launch_plan_parallel_test.py"""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

decoy = tempfile.mkdtemp(prefix="launch-plan-")
keep = os.path.join(decoy, "llama-server")
try:
    open(keep, "w").close()
    try:
        r = subprocess.run([sys.executable, os.path.join("tests", "launch_plan_test.py")], cwd=HERE, capture_output=True,
                           text=True, timeout=600)          # the same python3 that runs this test
        rc = r.returncode
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    except subprocess.TimeoutExpired:
        rc, tail = None, ["timeout after 600 s"]
    check(os.path.isdir(decoy), f"another run's folder is left in place ({os.path.basename(decoy)})")
    check(os.path.isfile(keep), "the file in another run's folder is left in place")
    check(rc == 0, "launch_plan_test passes beside it" + ("" if rc == 0 else f"   exit {rc}: {tail}"))
finally:
    shutil.rmtree(decoy, ignore_errors=True)
sys.exit(1 if fails else 0)
# ==== end: launch_plan_parallel_test ====
# ==== case: launcher_audit_rows_test ====
#!/usr/bin/env python3
"""launcher_audit_rows_test: LAUNCHER-1234 rows 14 (sampling/template failures are said, not silent) and 25 (check --ram takes a number; no bare O_DIRECT). Fake inputs, no model."""
import contextlib, io, os, re, sys
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


err = io.StringIO()
with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
    r = mc.sampling_args(False, False, "/nonexistent/model.gguf", [])
check(r == [] and "sampling defaults" in err.getvalue(), "row 14: unreadable model: no sampling args and one line says so")
err = io.StringIO()
with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
    r = mc.template_stage(types_ns := type("A", (), {})(), [], "/nonexistent/model.gguf", dry=True)
check(r == [] and ("chat template" in err.getvalue() or err.getvalue() == ""), "row 14: unreadable model: no template flags (a line when the fix could not run)")
src = launcher_src.read_launcher_src()
check(not re.search(r"os\.O_RDONLY \| os\.O_DIRECT", src), "row 25: no bare os.O_DIRECT")
_sub = open(os.path.join(HERE, "..", "bin", "moe_cache_subcmds.py"), encoding="utf-8").read()      # CLEANUP-812: `check` lives there, launcher names as _mc.NAME
check('add_argument("model", nargs="?"); ap.add_argument("--llama-server", default=_mc.default_llama_server()); ap.add_argument("--ram", type=_mc.gb_arg)' in _sub, "row 25: check --ram is typed")
r = mc.fit_line(5.0, 6.0)
check(r and r[0] and "5.0 GB + 1.5 GB headroom = 6.5 GB is over the 6.0 GB" in r[1], "row 9: 5 GB model, 6 GB limit: over (model + headroom), text states the sum")
r = mc.fit_line(4.0, 6.0)
check(r and not r[0] and "fits in 6.0 GB" in r[1], "row 9: 4 GB model, 6 GB limit: fits")
check(mc.fit_line(4.0, None) is None, "row 9: no limit: no line")
# row 28 (source check, not a run: the lambda lives inside plan_launch): the auto-tune's commit check gets the same argv as the real one (argv + the user's own flags after --)
check("commit_fits(a, c_cmd, c_env, list(argv) + user_extra," in src, "row 28: auto-tune fits() passes argv + user_extra to the commit check (source check)")
sys.exit(1 if FAILS else 0)
# ==== end: launcher_audit_rows_test ====
# ==== case: launcher_fixes_1213_test ====
#!/usr/bin/env python3
"""Launcher bug batch 2026-12-13 (R22): one section per ledger row, model-free (fake runners, temp folders).
   python3 tests/launcher_fixes_1213_test.py"""
import contextlib, io, os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

TMP = tempfile.mkdtemp(prefix="moe-fixes1213-")
mc.CACHE_DIR = os.path.join(TMP, "cache")
bad = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        bad.append(what)
def quiet(fn, *a, **k):
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        r = fn(*a, **k)
    return r, o.getvalue() + e.getvalue()

# ---- LAUNCHER-1471: a --list-devices probe that crashes at exit after listing its devices ----
DEVS = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7001 MiB free)\n"
def fake_run(rc, text=DEVS):
    return lambda cmd, **kw: types.SimpleNamespace(returncode=rc, stdout=text, stderr="")
saved = mc.subprocess.run
try:
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear()
    mc.subprocess.run = fake_run(-11)
    t, out = quiet(mc.list_devices, "/x/llama-server")
    check("Vulkan0" in t and "crashed while exiting (signal 11)" in out and "list is complete and is used" in out, "1471: a probe killed by SIGSEGV after the list: the list is used and one line says why")
    mc._LIST_DEVICES_CACHE.clear()
    t, out = quiet(mc.list_devices, "/x/llama-server")
    check("crashed while exiting" not in out, "1471: the line is printed once per llama-server, not at every stage")
    for rc in (0, 1):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471: exit code {rc} is not a crash")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(3221225477)
    t, out = quiet(mc.list_devices, "/x/ls")
    check("exit code 0xC0000005" in out, "1471: a Windows access violation code is named in hex")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-11, "ggml_vulkan: no devices\n")
    t, out = quiet(mc.list_devices, "/x/ls")
    check("crashed" not in out, "1471: a crash with no device line printed is a different problem: no claim that the list is complete")
    for rc in (3221225786, -1073741510):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471 L1: {rc} is STATUS_CONTROL_C_EXIT (Ctrl-C), not a crash")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-1073741819)
    t, out = quiet(mc.list_devices, "/x/ls")
    check("0xC0000005" in out and "signal" not in out, "1471 L1: a signed NTSTATUS code is labelled in hex, never as a signal number")
    for rc in (-2, -9):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471 round 2 L4: {rc} (Ctrl-C / kill) is not a driver crash")
    for txt in ("warning: failed to load something\n", "error: vkCreateInstance failed\n", "Note: x\n", "Available devices:\n"):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-11, txt)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("listed the devices" not in out, f"1471 M1: a crash after only {txt.strip()!r} is no complete device list (no claim)")
finally:
    mc.subprocess.run = saved

# ---- critic c4ea6270 M2: the draft model's own memory reads the same draft model as the MTP decision (config.ini, environment, command line) ----
sys.path.insert(0, os.path.join(HERE, "tests"))
D = os.path.join(TMP, "draft.gguf"); open(D, "wb").write(b"GGUF")
A = types.SimpleNamespace(mtp=None)
saved_env = {k: os.environ.get(k) for k in ("LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO", "HOME", "USERPROFILE", "XDG_CONFIG_HOME", "APPDATA", "LLAMA_CACHE", "HF_HOME", "HF_HUB_CACHE")}
for k in ("LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_CACHE", "HF_HOME", "HF_HUB_CACHE"):
    os.environ.pop(k, None)
for k in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
    os.environ[k] = os.path.join(TMP, "h-" + k)
old_cfg = mc.LLAMA_SYSTEM_CONFIG; mc.LLAMA_SYSTEM_CONFIG = os.path.join(TMP, "none.ini")
try:
    os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"] = D
    sp = mc.user_draft_spec(A, [], "/m/model.gguf")
    check(sp and sp["path"] == D, "M2: a draft model given only by LLAMA_ARG_SPEC_DRAFT_MODEL is sized")
    sp = mc.user_draft_spec(A, ["-md", os.path.join(TMP, "cli.gguf")], "/m/model.gguf")
    check(sp and sp["path"].endswith("cli.gguf"), "M2: the command line replaces the environment")
    del os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"]
    check(mc.user_draft_spec(A, [], "/m/model.gguf") is None, "M2: no draft anywhere: none")
    cfgp = mc.llama_config_ini_paths(os.environ)[-1]; os.makedirs(os.path.dirname(cfgp), exist_ok=True)
    open(cfgp, "w").write("[*]\nmd = " + D + "\n")
    sp = mc.user_draft_spec(A, [], "/m/model.gguf")
    check(sp and sp["path"] == D, "M2: a draft model from config.ini is sized")
    os.remove(cfgp)
    snap = os.path.join(mc.hf_cache_base(os.environ), "models--acme--dr", "snapshots", "abc"); os.makedirs(snap)
    open(os.path.join(snap, "dr-Q4_K_M.gguf"), "wb").write(b"GGUF")
    sp = mc.user_draft_spec(A, ["-hfd", "acme/dr:Q4_K_M"], "/m/model.gguf")
    check(sp and sp["path"].endswith("dr-Q4_K_M.gguf"), "M2: a downloaded -hfd draft is sized from its cached file")
    check(mc.user_draft_spec(A, ["-hfd", "acme/other"], "/m/model.gguf") is None, "M2: a draft repo not downloaded yet cannot be sized: none")
    # critic 1b730f7e M1: the file llama-server picks from a cached draft repo (download.cpp find_best_model / find_best_sibling), not the first by name
    def mkrepo(name, files):
        sn = os.path.join(mc.hf_cache_base(os.environ), "models--" + name.replace("/", "--"), "snapshots", "abc")
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(sn, f)), exist_ok=True); open(os.path.join(sn, f), "wb").write(b"GGUF")
        return sn
    def pick(spec, md=None, types=()):
        path, kind = mc.hf_draft_cached(spec, os.environ, md, types)
        return [os.path.relpath(path, mc.hf_cache_base(os.environ)).split("snapshots/abc/")[-1] if path else None, kind]
    mkrepo("a/b", ["B-BF16.gguf", "B-Q4_K_M.gguf"])
    check(pick("a/b")[0] == "B-Q4_K_M.gguf", "M1: no tag: Q4_K_M before the first name (the server loads Q4_K_M, not BF16)")
    mkrepo("a/c", ["C-Q4_K_M.gguf", "C-Q8_0.gguf"])
    check(pick("a/c:Q4_K")[0] is None, "M1: a tag is a whole token: Q4_K does not match Q4_K_M")
    check(pick("a/c:q8_0")[0] == "C-Q8_0.gguf", "M1: the tag matches in any case")
    mkrepo("a/d", ["D-Q4_K_M.gguf", "mtp-D-Q8_0.gguf"])
    check(pick("a/d") == ["mtp-D-Q8_0.gguf", "mtp"], "M1: a repo with an mtp- sidecar resolves to the sidecar when no type is given")
    check(pick("a/d", None, ["draft-mtp"])[1] == "mtp" and pick("a/d", None, ["draft-dflash"]) == ["D-Q4_K_M.gguf", ""], "M1: a sidecar only when its type is asked (or no type at all)")
    check(pick("a/d", "D-Q4_K_M.gguf")[0] == "D-Q4_K_M.gguf" and pick("a/d", "D-Q4_K_M.gguf")[1] == "", "M1: -md names the file: no sidecar resolution")
    mkrepo("a/e", ["E-imatrix.gguf", "E-F16.gguf", "E-Q8_0-00002-of-00002.gguf", "E-Q8_0-00001-of-00002.gguf"])
    check(pick("a/e")[0] == "E-Q8_0-00001-of-00002.gguf", "M1: imatrix is no model; Q8_0 after Q4_K_M; a split model resolves to part 1")
    mkrepo("a/f", ["z-F16.gguf", "a-F32.gguf"])
    check(pick("a/f")[0] == "a-F32.gguf", "M1: no Q4_K_M or Q8_0: the first model file")
    # the MTP decision uses the same pick
    mkrepo("a/g", ["G-Q4_K_M.gguf"])
    check(mc.mtp_in_args(["-hfd", "a/d"], dict(os.environ)) is True and mc.mtp_in_args(["-hfd", "a/d", "--spec-type", "draft-dflash"], dict(os.environ)) is False,
          "M1: mtp_in_args: an mtp- sidecar in the draft repo means MTP; an explicit other type does not")
    # L2: -md names the exact repo path (download.cpp: f.path == hf_file)
    mkrepo("acme/dr", ["sub/x.gguf", "other/x.gguf"])
    check(pick("acme/dr", "sub/x.gguf")[0] == "sub/x.gguf" and pick("acme/dr", "x.gguf")[0] is None, "L2: -md must be the exact repo path; a bare name at the wrong depth does not match")
    # L1 / L3: a draft that cannot be sized is said; the line names the missing file of a downloaded repo
    mc._MTP_NOTE_SHOWN.clear()
    _, msg = quiet(mc.mtp_in_args, ["--spec-type", "draft-simple", "-hfd", "acme/nothere"])
    check("not downloaded yet" in msg, "L1: a --spec-type does not hide that a -hfd repo is not downloaded")
    mc._MTP_NOTE_SHOWN.clear()
    _, msg = quiet(mc.user_draft_spec, A, ["-hfd", "acme/nothere2"], "/m/model.gguf")
    check("not downloaded yet" in msg, "L1: user_draft_spec says it too")
    mc._MTP_NOTE_SHOWN.clear()
    _, msg = quiet(mc.mtp_in_args, ["-hfd", "acme/dr", "-md", "missing.gguf"])
    check("file missing.gguf of draft repo acme/dr is not in the cache" in msg and "not downloaded yet" not in msg, "L3 (round 1): the line names the missing file of a downloaded repo")
    # L3 (round 2): an empty LLAMA_ARG_SPEC_DRAFT_MODEL= replaces a config.ini draft
    open(cfgp, "w").write("md = " + D + "\n")
    check(mc.user_draft_spec(A, [], "/m/model.gguf")["path"] == D, "config.ini draft is read")
    os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"] = ""
    check(mc.user_draft_spec(A, [], "/m/model.gguf") is None, "L3: the variable set but empty replaces the config.ini draft, as on the server")
    del os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"]; os.remove(cfgp)
    # L4: blanks after "[" are skipped, as the server does
    ini = mc.parse_llama_ini("[ default]\nspec-type = draft-mtp\n")
    check(ini.get("default", {}).get("spec-type") == "draft-mtp", "L4: '[ default]' is the default section")
finally:
    mc.LLAMA_SYSTEM_CONFIG = old_cfg
    for k, v in saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

print("FAIL" if bad else "ok")
sys.exit(1 if bad else 0)
# ==== end: launcher_fixes_1213_test ====
# ==== case: launcher_traps_test ====
#!/usr/bin/env python3
"""LAUNCHER-1464 (owner R22: silent defaults are bugs): the launcher says what it sets where plain llama-server would do otherwise.
  trap 13: a LLAMA_ARG_* variable that a launcher flag overrides, or that the plan does not count, gets a WARNING; every flag of a default command is
           mapped to its LLAMA_ARG_* name or listed as having none (so the mapping cannot rot when a flag is added).
  trap 14: the default context (8192, 65536 with --agent) and -fa on are said at start; a context of yours is not repeated as a default.
  trap 15: agent configs say "reasoning" from the model's template and the output cap is said.
Model-free: the synthetic GGUF and fake machines of launch_plan_test, dry-runs only."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp   # noqa: E402
import moe_cache as mc          # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def cmd_of(r):
    return next((l for l in (r["stdout"] + r["stderr"]).split("\n") if " -m " in l and "llama-server" in l), "")


# --- trap 13: the line builder ---
lines = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "-c", "8192", "-ctk", "f16"],
                               {"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_REPACK": "1", "LLAMA_ARG_HOST": "0.0.0.0", "PATH": "/bin"})
check(len(lines) == 2 and "LLAMA_ARG_CACHE_TYPE_K=q8_0" in lines[0] and "-ctk f16" in lines[0] and "NOT used" in lines[0],
      "an env setting a launcher flag overrides: named with the flag that wins")
check("LLAMA_ARG_REPACK=1" in lines[1] and "do not count it" in lines[1], "an env setting the plan does not see: said")
check(mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {"LLAMA_ARG_HOST": "0.0.0.0", "LLAMA_ARG_LOG_VERBOSITY": "3"}) == [], "host and logging settings: no warning")
check(mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {}) == [], "nothing set: no line")
check(mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {"LLAMA_ARG_TOP_P": "0.9", "LLAMA_ARG_REASONING": "on"}) == [],
      "third critic 1: sampling / thinking variables are read by the launcher (sampling_args): no warning")
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "--jinja", "-fa", "on"], {"LLAMA_ARG_JINJA": "0"})
check(len(_l) == 1 and _l[0].endswith("-- --jinja)") and "VALUE" not in _l[0], f"third critic 2: a switch gets no VALUE in the advice [{_l}]")
# llama.cpp reads LLAMA_ARG_NO_<X> only for a switch with a --no- twin (common/arg.cpp get_value_from_env): --jinja yes; -fa and --host no
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "--jinja"], {"LLAMA_ARG_NO_JINJA": "1"})
check(len(_l) == 1 and "LLAMA_ARG_NO_JINJA=1" in _l[0] and "--jinja" in _l[0] and "NOT used" in _l[0], f"critic 12: LLAMA_ARG_NO_JINJA is matched to the --jinja the launcher passes [{_l}]")
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "--host", "0.0.0.0"], {"LLAMA_ARG_NO_HOST": "1"})
check(len(_l) == 1 and "NOT used" not in _l[0] and "do not count it" in _l[0], f"2nd critic 1: LLAMA_ARG_NO_HOST is --no-host's own variable, not a negated --host [{_l}]")
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "-fa", "on"], {"LLAMA_ARG_NO_FLASH_ATTN": "1"})
check(len(_l) == 1 and "NOT used" not in _l[0], f"2nd critic 1: -fa has no negated variable: LLAMA_ARG_NO_FLASH_ATTN is not tied to -fa [{_l}]")

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf")
    lp.make_synthetic_model(m)

    # every flag of the default commands is mapped (or listed as having no environment name)
    known = {f for fl in mc.LLAMA_ARG_ENV for f in fl} | mc.LLAMA_ARG_NO_ENV
    for opts in (["--ctx", "65536"], ["--ctx", "8192"], ["--agent"], ["--ctx", "65536", "--exact"], ["--ctx", "65536", "--stock"]):
        r = lp.run_case("linux", ["--ram", "12"] + opts, [], m, t)
        toks = cmd_of(r).split()
        flags = {x.split("=", 1)[0] for x in toks if x.startswith("-") and not x.lstrip("-").replace(".", "").isdigit()}
        missing = sorted(flags - known)
        check(r["rc"] == 0 and toks and not missing, f"{' '.join(opts)}: every flag of the command has a LLAMA_ARG_* name or is listed without one (missing: {missing})")

    # LAUNCHER-1464 follow-up (R22): every flag of the launcher's own commands that is followed by a value is in LLAMA_VALUE_FLAGS (llama-server
    # has no positional words), so arg_after's flag/value split cannot rot when a flag is added
    for opts in (["--ctx", "65536"], ["--agent"], ["--ctx", "65536", "--exact"], ["--ctx", "65536", "--stock"]):
        toks = cmd_of(lp.run_case("linux", ["--ram", "12"] + opts, [], m, t)).split()
        toks = toks[next((k for k, x in enumerate(toks) if x.endswith("llama-server")), 0) + 1:]
        bad = sorted({x for k, x in enumerate(toks[:-1]) if x.startswith("-") and not x.lstrip("-").replace(".", "").isdigit()
                      and not (toks[k + 1].startswith("-") and not toks[k + 1].lstrip("-").replace(".", "").isdigit()) and x not in mc.LLAMA_VALUE_FLAGS})
        check(toks and not bad, f"{' '.join(opts)}: every flag with a value is in LLAMA_VALUE_FLAGS (missing: {bad})")
    r = lp.run_case("linux", ["--ram", "12"], ["--alias", "-c", "-c", "4096"], m, t)
    check("--alias -c" in cmd_of(r) and "-c 4096" in cmd_of(r) and "context 4096 from the flags" in r["stdout"] + r["stderr"],
          "follow-up: --alias -c -c 4096: the alias '-c' is kept and the real -c 4096 is adopted")

    # a setting in the environment that the launcher overrides is said, at the real start path's dry run
    os_env = dict(os.environ)
    try:
        os.environ["LLAMA_ARG_CTX_SIZE"] = "4096"
        r = lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], [], m, t, call=lambda: os.environ.__setitem__("LLAMA_ARG_CTX_SIZE", "4096"))
        out = r["stdout"] + r["stderr"]
        check("LLAMA_ARG_CTX_SIZE=4096 is set" in out and "NOT used" in out, "LLAMA_ARG_CTX_SIZE set: the dry run warns that -c wins")
    finally:
        os.environ.clear(); os.environ.update(os_env)

    # --- trap 14: the default context and -fa are said ---
    r = lp.run_case("linux", ["--ram", "12"], [], m, t)
    out = r["stdout"] + r["stderr"]
    check("context 8192 tokens (the launcher's default;" in out, "no --ctx: the 8192 default is said")
    check("flash attention on (-fa on;" in out, "-fa on is said")
    r = lp.run_case("linux", ["--ram", "12", "--agent"], [], m, t)
    check("context 65536 tokens (the launcher's default for --agent" in r["stdout"] + r["stderr"], "--agent without --ctx: the 65536 default is said")
    r = lp.run_case("linux", ["--ram", "12", "--ctx", "16384"], [], m, t)
    check("the launcher's default" not in r["stdout"] + r["stderr"], "your own --ctx: not called a default")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "0"], m, t)
    _own = mc.model_train_ctx(m)
    check("the launcher's default" not in r["stdout"] + r["stderr"], "2nd critic 3: your -c 0 (the model's own context): not called the launcher's default")
    check(_own and f"-c 0 = the model's own context: {_own} tokens" in r["stdout"] + r["stderr"] and f"-c {_own}" in cmd_of(r) and " -c 0" not in cmd_of(r),
          f"third critic 4: -c 0 is planned and passed at the GGUF's own context ({_own})")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "0", "-c", "8192"], m, t)
    check("own context" not in r["stdout"] + r["stderr"] and "-c 8192" in cmd_of(r) and " -c 0" not in cmd_of(r) and f"-c {_own}" not in cmd_of(r),
          "fourth critic F1: -c 0 -c 8192 is 8192 (llama-server takes the last -c)")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "8192", "-c", "0"], m, t)
    check(f"-c {_own}" in cmd_of(r) and "-c 8192" not in cmd_of(r) and "from the flags after '--'" not in r["stdout"] + r["stderr"],
          "fourth critic F1/F2: -c 8192 -c 0 is the model's own context, said once")
    _mtc = mc.model_train_ctx
    try:
        mc.model_train_ctx = lambda model: None
        r = lp.run_case("linux", ["--ram", "12"], ["-c", "0"], m, t)
    finally:
        mc.model_train_ctx = _mtc
    check("WARNING: -c 0 asks for the model's own context, which could not be read" in r["stdout"] + r["stderr"], "fourth critic gap: unreadable context -> WARNING")
    try:
        mc.model_train_ctx = lambda model: None
        r = lp.run_case("linux", ["--ram", "12"], ["-c", "4096", "-c", "0"], m, t)
    finally:
        mc.model_train_ctx = _mtc
    _o = r["stdout"] + r["stderr"]
    check("the memory plan uses 8192 tokens" in _o and "context 4096 from the flags" not in _o and "-c 8192" in cmd_of(r),
          "fifth critic F1: -c 4096 -c 0 with an unreadable context: the earlier 4096 is not planned, the WARNING names the plan's number")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "00"], m, t)
    check(f"-c {_own}" in cmd_of(r) and "-c 00 = the model's own context" in r["stdout"] + r["stderr"], "fifth critic F2: -c 00 is 0 (as llama.cpp's stoi reads it)")
    for _z in ("+0", "-0"):
        r = lp.run_case("linux", ["--ram", "12"], ["-c", _z], m, t)
        check(f"-c {_own}" in cmd_of(r) and f"-c {_z} = the model's own context" in r["stdout"] + r["stderr"], f"sixth critic F1: -c {_z} is 0")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "foo", "-c", "8192"], m, t)
    check("-c foo" in cmd_of(r), "sixth critic F3: an earlier -c foo stays for llama-server to refuse (it would not start without the launcher either)")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "8192", "-c"], m, t)
    _t = cmd_of(r).split(); _i = [k for k, x in enumerate(_t) if x == "-c"]
    check(len(_i) == 2 and _t[_i[0] + 1] == "8192" and (_i[1] + 1 == len(_t) or not _t[_i[1] + 1].lstrip("+-").isdigit()), "fifth critic F4: a trailing -c with no value is kept for llama-server to report")
    r = lp.run_case("linux", ["--ram", "12", "--ctx", "8192"], ["-nopo"], m, t)
    check(r["rc"] == 0 and "-nopo" not in cmd_of(r).split() and "--no-op-offload" in cmd_of(r) and "-nopo is not a llama.cpp flag" in r["stdout"] + r["stderr"],
          "2nd critic 2: -nopo (not a llama.cpp flag) is passed as --no-op-offload and said")
    r = lp.run_case("linux", ["--ram", "12", "--ctx", "16384"], ["-fa", "off"], m, t)
    check("flash attention on" not in r["stdout"] + r["stderr"] and "-fa off" in cmd_of(r), "your own -fa off: kept, and no -fa on line")

# --- LAUNCHER-1464 follow-up (R22): a flag that is another flag's value ---
check(mc.arg_after(["--alias", "-c", "8192"], "-c") is None and mc.arg_after(["--alias", "x", "-c", "8192"], "-c") == "8192", "arg_after: --alias -c is a value, not -c")
check(mc.arg_after(["--alias", "--alias", "-c", "5"], "-c") == "5", "arg_after: --alias --alias -c 5: the second --alias is the value, -c is a flag")
check(mc.adopt_user_flags(["--alias", "-c", "8192"]) == ({}, ["--alias", "-c", "8192"]), "adopt_user_flags: --alias -c 8192 is not a context")
check(mc.flag_positions(["--jinja", "-c", "1"]) == {0, 1}, "flag_positions: a switch (--jinja) takes no value")

# --- trap 15: agent configs ---
rows = mc.model_rows("http://127.0.0.1:8080/v1", ["m"], 65536, "k", reasoning=True)
check(rows["models"][0]["reasoning"] is True and rows["models"][0]["maxTokens"] == 16384, "a thinking model: reasoning true; the cap is a quarter of the context")
check(mc.model_rows("u", ["m"], 65536, "k")["models"][0]["reasoning"] is False, "default (template unknown or not thinking): reasoning false")
ln = mc.agent_limits_line(65536)
check("16384 tokens" in ln and "57344-token window" in ln and "is cut" in ln, f"the limits line names the cap and the window [{ln[:80]}...]")
_http = mc.http
try:
    mc.http = lambda url, api_key=None, **k: (200, '{"chat_template": "{% if enable_thinking %}<think>{% endif %}"}')
    check(mc.server_thinks("http://x") is True, "a template with enable_thinking: thinks")
    mc.http = lambda url, api_key=None, **k: (200, '{"chat_template": "{{ messages }}"}')
    check(mc.server_thinks("http://x") is False, "a plain template: does not think")
    mc.http = lambda url, api_key=None, **k: (500, "")
    check(mc.server_thinks("http://x") is None, "no /props: unknown")
finally:
    mc.http = _http

print(f"\n{len(fails)} failed" if fails else "\nlauncher traps: all passed")
sys.exit(1 if fails else 0)
# ==== end: launcher_traps_test ====
# ==== case: review_fixes_test ====
#!/usr/bin/env python3
"""Fixes from the outside review of 2026-11-18 (its file is kept outside this repository): findings 1-2 (`--flag=value` after `--`), 8 (KV undo),
21 (--max-ram edge cases), 22 (--port range), 23 (--override-tensor). No model, no llama-server.   python3 tests/review_fixes_test.py"""
import argparse, os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# findings 1-2: one reading of the flags after `--`
sp = mc.split_equals_flags
check(sp(["--host=0.0.0.0", "--cache-ram=512", "-ngl=1", "--alias", "a=b", "-ot", "x=CPU"]) == ["--host", "0.0.0.0", "--cache-ram", "512", "-ngl=1", "--alias", "a=b", "-ot", "x=CPU"],
      "split_equals_flags: long flags split, short flags and plain values (with =) untouched")
check(sp(["--chat-template-kwargs={\"a\":1}", "--override-kv=x=int:3"]) == ["--chat-template-kwargs", "{\"a\":1}", "--override-kv", "x=int:3"], "split_equals_flags: only the first = splits; JSON values survive")
check(sp(sp(["--host=1"])) == ["--host", "1"] and sp([]) == [], "split_equals_flags: idempotent, empty ok")
ex = sp(["--cache-ram=512", "--api-key=KEY", "-ngl", "0", "--n-gpu-layers=7"])
check(mc.arg_after(ex, "--cache-ram", "-cram") == "512" and mc.arg_after(ex, "--n-gpu-layers") == "7", "arg_after sees the equals form after the split (cache-ram, n-gpu-layers)")
check(mc.take_api_key_from_args(ex) == "KEY" and "KEY" not in ex and "--api-key" not in ex, "take_api_key_from_args: the key leaves the argument list")
a, extra, argv = mc.parse_server(["m.gguf", "--", "--host=0.0.0.0", "-c", "4096"])
check(extra == ["--host", "0.0.0.0", "-c", "4096"], "parse_server hands the flags after -- over in the split form")

# finding 21: --max-ram
p = lambda *v: mc.parse_server(["m.gguf", *v])[0].max_ram
check(p("--max-ram", "0") == "0" and p("--max-ram", "0.0") == "0" and p("--max-ram", "0.00") == "0" and p("--max-ram", "20") == "20", "--max-ram: 0, 0.0, 0.00 all mean no cap")
for bad in ("inf", "nan", "-1"):
    try:
        p("--max-ram", bad); check(False, f"--max-ram {bad} refused")
    except SystemExit:
        check(True, f"--max-ram {bad} refused")
mc._TL.max_ram = "inf"
os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
os.environ.pop("LLAMA_ARG_HOST", None)       # SECURITY-1231: the launcher reads it now
mc.mem_cap.warned = True
m_inf = mc.mem_cap()
mc._TL.max_ram = None
check(m_inf is None or m_inf != float("inf"), "mem_cap: inf never becomes an infinite cap (default cap used)")

# finding 22: --port
for ok in ("1", "8080", "65535"):
    check(mc.parse_server(["m.gguf", "--port", ok])[0].port == int(ok), f"--port {ok} accepted")
for bad in ("0", "70000", "-5", "http"):
    try:
        mc.parse_server(["m.gguf", "--port", bad]); check(False, f"--port {bad} refused")
    except SystemExit:
        check(True, f"--port {bad} refused")

# finding 23: --override-tensor is a custom RAM layout like -ot
class M:
    windows = False
    def mem_for_server(self, r): return 64e9
    def mem_total(self): return 64e9
    def mem_cap(self): return None
a_ = types.SimpleNamespace(exact=False, stock=False, ram=None)
import tempfile
mp = os.path.join(tempfile.mkdtemp(prefix="moe-rf-"), "m.gguf"); open(mp, "wb").write(b"x")
check(mc.load_mode_cache_none(a_, ["ls", "-ot", "x=CPU"], [], M(), mp, 0) is None and mc.load_mode_cache_none(a_, ["ls", "--override-tensor", "x=CPU"], [], M(), mp, 0) is None,
      "load_mode_cache_none: -ot and --override-tensor both keep the user's layout (None)")

# finding 8: the long-prompt fallback removes the KV pair the launcher added, whatever its types
def lp(types_):
    a = types.SimpleNamespace(long_prompt=True, lp_explicit=False, lp_kv=True, ub="auto", approx_kv=False, lp_with_fast=False, fast="kv", dense_kv_types=types_)
    extra = ["-t", "8", "-ctk", types_[0] if types_ else "q8_0", "-ctv", types_[1] if types_ else "q8_0"]
    old = mc.tune_launch
    mc.tune_launch = lambda *args, **kw: ({"ub": 2048}, {}, None)
    try:
        mc.long_prompt_stage(a, extra, "ls", "m", 65536, None, None, None, True, 0, {"ub": 2048}, {}, None)
    finally:
        mc.tune_launch = old
    return extra
check(lp(None) == ["-t", "8", "-ctk", "q8_0", "-ctv", "q8_0"], "long-prompt fallback (LAUNCHER-1354): the stage no longer adds a KV pair, so it leaves the command's -ctk/-ctv alone (the old undo of q8_0/q8_0 is gone)")
check(lp(("q8_0", "q4_0")) == ["-t", "8", "-ctk", "q8_0", "-ctv", "q4_0"], "long-prompt fallback: a dense K q8_0 / V q4_0 pair stays too (finding 8 is moot: nothing is undone)")

import moe_cache_launch as mcl  # noqa: E402
# launch --port gets the same range check as server --port
for ok in ("1", "8080", "65535"):
    check(mcl.parse(["--port", ok]).port == int(ok), f"launch --port {ok} accepted")
for bad in ("0", "70000", "-5", "http"):
    try:
        mcl.parse(["--port", bad]); check(False, f"launch --port {bad} refused")
    except SystemExit:
        check(True, f"launch --port {bad} refused")

import moe_cache_on_demand as od  # noqa: E402
check(od.model_alias("/m/big.gguf", ["x", "--", "--alias=foo"]) == "foo" and od.model_alias("/m/big.gguf", ["x", "--", "--alias", "foo"]) == "foo", "on-demand routes by --alias=foo like --alias foo")

# --- further fixes ---
import time  # noqa: E402
import moe_cache_bench as _bench  # noqa: E402
import moe_cache_ui as ui  # noqa: E402

# a server that dies right after /health answers is reported, not waved through
class _DeadP:
    def poll(self): return 0
old_healthy = mc.healthy
mc.healthy = lambda port: True
try:
    err = _bench._wait_ready(_DeadP(), ["llama-server listening"], 59999, time.time(), 30)
finally:
    mc.healthy = old_healthy
check(bool(err) and "stopped" in err, f"a server that dies right after /health is an error, not a green light ({err!r})")

# stop() on a lock that stays held raises, so the HTTP caller answers 503 and the swap can restart
class _BusyLock:
    def acquire(self, timeout=None, blocking=True): return False
    def release(self): pass
b = od.Backend.__new__(od.Backend)
b.lock, b.state, b.p, b.stop_asked = _BusyLock(), "stopping", None, False
b.log = lambda m: None
try:
    b.stop("test")
    check(False, "stop() returns while the lock is held — the raise is missing")
except RuntimeError:
    check(True, "stop() raises when the lock stays held past 30 s (the HTTP caller answers 503; the swap does not hang)")

# ttl=0 re-spawns --list-devices — an OOM-retry site must not read the plan-time memo
_calls = []
class _FakeOut:
    stdout = "Vulkan0: Foo (8192 MiB, 4096 MiB free)\n"
    stderr = ""
_old_run = mc.subprocess.run
mc.subprocess.run = lambda cmd, **kw: _calls.append(cmd) or _FakeOut()
try:
    d1, d2 = mc.list_devices("ls-fake"), mc.list_devices("ls-fake")
    check(len(_calls) == 1 and d1 == d2, "list_devices memo: the second call inside the ttl does not spawn again")
    d3 = mc.list_devices("ls-fake", ttl=0)
    check(len(_calls) == 2 and d3 == d1, "list_devices ttl=0: the OOM-retry sites re-spawn --list-devices instead of reading the stale memo")
finally:
    mc.subprocess.run = _old_run

# the chat-lock dict does not grow past its cap
for i in range(ui._CHAT_LOCKS_MAX + 50):
    ui._chat_lock(f"/chat/{i}.json")
check(len(ui._CHAT_LOCKS) <= ui._CHAT_LOCKS_MAX, f"the chat-lock dict is capped ({len(ui._CHAT_LOCKS)} <= {ui._CHAT_LOCKS_MAX}); a deleted chat does not leak a lock")

# a failed stock probe leaves stock_line empty — the probe's error text must not become the record's stock plan
tmp4 = tempfile.mkdtemp(prefix="moe-rf3-")
mdl = os.path.join(tmp4, "m.gguf"); open(mdl, "wb").write(b"x")
_captured = {}
_orig_br = _bench.build_record
def _cap_build_record(*a, **k):
    _captured["stock_line"] = a[7]
    return _orig_br(*a, **k)
_saved4 = (_bench.launcher_plan, _bench.doctor_facts, _bench.server_info, _bench.order, mc.port_busy, _bench.rec.conditions_now, _bench.build_record)
_bench.launcher_plan = lambda *a, **k: ("plugin", "llama-server -m m -ngl 99") if "--stock" not in (a[4] or []) else (None, "the launch probe failed: BoomError: 1")
_bench.doctor_facts = lambda *a, **k: (False, {}, [])
_saved_others = _bench.mc.other_llama_servers
_bench.mc.other_llama_servers = lambda: []       # a real llama-server on the test machine would make bench-report refuse (MULTIMODEL-003 N8)
_bench.server_info = lambda *a, **k: ({}, {})
_bench.order = lambda n: []
mc.port_busy = lambda port: False
_bench.rec.conditions_now = lambda **k: {"cold": "warm"}
_bench.build_record = _cap_build_record
try:
    rc = _bench.bench_report([mdl, "--llama-server", "/bin/true", "--out", tmp4])
finally:
    _bench.launcher_plan, _bench.doctor_facts, _bench.server_info, _bench.order, mc.port_busy, _bench.rec.conditions_now, _bench.build_record = _saved4
    _bench.mc.other_llama_servers = _saved_others
check(rc == 0 and _captured.get("stock_line") == "", f"a failed stock probe gives stock_line \"\" in the record, not the error text (rc={rc}, stock_line={_captured.get('stock_line')!r})")

# Pool.stop: one backend that cannot stop does not leave the others running
import threading  # noqa: E402
import moe_cache_on_demand as _od  # noqa: E402
_stopped = []
class _FakeBackend:
    def __init__(self, name, fail=False): self.name, self.fail, self.key = name, fail, "k"
    def stop(self, reason):
        if self.fail:
            raise RuntimeError(f"could not stop ({reason})")
        _stopped.append(self.name)
_pool = _od.Pool([_FakeBackend("a", fail=True), _FakeBackend("b")])
try:
    _pool.stop("test")
    _raised = None
except RuntimeError as e:
    _raised = str(e)
check(_stopped == ["b"] and _raised and "could not stop" in _raised, f"Pool.stop: the second backend is stopped although the first failed, and the failure is still reported ({_stopped}, {_raised!r})")
# LAUNCHER-1861 (b): the worst case grew by the settle wait (_settle_child holds the lock while it waits for llama-server to end, Windows only there)
_worst_stop = 60 + ((30 + mc.ROOM_SETTLE_S) if _od.WINDOWS else 0) + 5      # p.wait(60); on Windows also the usage-profile save and ROOM_SETTLE_S; a beat
check(_od.STOP_WORST_S >= _worst_stop, f"Backend.stop waits at least a normal stop's worst case for the server lock, the settle wait included ({_od.STOP_WORST_S} s >= {_worst_stop} s)")

# the page's chat locks: eviction never drops a lock that is held
import moe_cache_ui as _ui  # noqa: E402
_ui._CHAT_LOCKS.clear()
_held = _ui._chat_lock("held")
_held.acquire()
for _i in range(_ui._CHAT_LOCKS_MAX + 10):
    _ui._chat_lock(f"c{_i}")
check(_ui._CHAT_LOCKS.get("held") is _held and _held.locked(), "chat locks: a held lock survives eviction")
check(len(_ui._CHAT_LOCKS) <= _ui._CHAT_LOCKS_MAX, f"chat locks: the table stays at its cap while locks are free ({len(_ui._CHAT_LOCKS)})")
_held.release()
_ui._CHAT_LOCKS.clear()

print("PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
# ==== end: review_fixes_test ====
# ==== case: track3_fixes_test ====
#!/usr/bin/env python3
"""track3_fixes_test (PREFILL-1640 L1 / L3, ENGINE-1639): three small fixes of track 3, CPU only, no model, no GPU.
  3a  a deliberate short-prompt skip (NJAE_GPU_MIN_EXPERT_REUSE) is not a GPU fallback: source checks of the plugin (the code needs a GPU build to run);
  3b  NJAE_PREFILL_NO_LAYER_LOSS=1 never sets block_cap_mib to 0 (0 = uncapped): synthetic header twin of Qwen3.6-35B-A3B, a sweep of free GPU room;
  3c  NJAE_INKLING_PLUGIN_UB is gone from the launcher (its branch could never be reached)."""
import os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "planner"), os.path.join(HERE, "tests"), os.path.join(HERE, "bin")]
import gguf_plan  # noqa: E402
from twin35b import make_twin  # noqa: E402

fails = []
GiB = 1 << 30


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def src(*p):
    return open(os.path.join(HERE, *p), encoding="utf-8").read()


# ---- 3a: the skip is not a fallback
be, co, io_ = src("src", "mc_backend.inl"), src("src", "mc_compute.inl"), src("src", "mc_state_io.inl")
i = be.index("s.gpu_low_reuse_skips++;")
check("c->seg_skip = true;" in be[i:i + 400] and "return false;" in be[i:i + 600], "3a: the skip site marks c->seg_skip before it returns false")
# critic eb637984 B1: the skip leaked the block's graph context. From ctx_new(c, ip) to the end of that function, every `return false;` of the function itself
# (not of a lambda inside it) frees ctx between the opening brace of its own block and the return
k = be.index("ggml_context * ctx = ctx_new(c, ip);")
body = be[k:be.find("\n}\n", k)].split("\n")
def path_frees(ix):
    """(frees, in_lambda): walking back from the return, a ctx_free(c, ctx) counts only on the return's own path: directly in its block or an enclosing one,
    never inside a block that already closed before the return (a sibling branch). in_lambda: an enclosing block up to the function is a lambda."""
    depth, frees, in_lambda = 0, False, False
    for j in range(ix - 1, -1, -1):
        code = re.sub(r"//.*", "", body[j])
        if depth == 0 and "ctx_free(c, ctx)" in code:
            frees = True
        depth += code.count("}") - code.count("{")
        if depth < 0:                          # an opening brace still open at the return: one level out
            in_lambda = in_lambda or "[&]" in code or "[=]" in code
            depth = 0
    return frees, in_lambda
rets = [ix for ix, ln in enumerate(body) if ln.strip() == "return false;"]
leaks, own = [], 0
for ix in rets:
    frees, in_lambda = path_frees(ix)
    if in_lambda:
        continue
    own += 1
    if not frees:
        leaks.append(be[:k].count("\n") + 1 + ix)
check(own >= 3 and not leaks, f"3a/B1: every `return false;` of the block function after its ctx_new frees the context first ({own} returns, lines without ctx_free: {leaks})")
check("ctx_free(c, ctx);" in be[i:i + 600].split("return false;")[0], "3a/B1: the low-reuse skip frees the graph context before it returns")
check(re.search(r"bool\s+seg_skip\s*=\s*false;", be) is not None, "3a: seg_skip is a member of the backend context")
check("} else if (!c->seg_skip) {" in co and co.count("c->seg_skip = false;") == 2, "3a: the call site notes a fallback only when the block was not skipped on purpose; the flag is reset before both tries")
j = co.index("} else if (!c->seg_skip) {")
check("note_gpu_fallback(s, c->seg_why);" in co[j:j + 300], "3a: note_gpu_fallback (count + 'slow path' line) stays for every other failure")
check("gpu_low_reuse_skips" in io_ and '\\"gpu_low_reuse_skips\\":' in io_ and "if (gpu_low_reuse_skips)" in io_, "3a: print_snapshot() prints gpu_low_reuse_skips when it is non-zero")

# ---- 3b: no uncapped block under MOE_CACHE_PREFILL_NO_LAYER_LOSS=1
twin = os.path.join(tempfile.mkdtemp(prefix="track3-"), "twin.gguf")
make_twin(twin)
os.environ["MOE_CACHE_PREFILL_NO_LAYER_LOSS"] = "1"
seen = low = no_cut = 0
try:
    for q in range(24, 80):
        for ub in (512, 2048):
            t = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub)
            line = next((w for w in t["why"] if "no-layer-loss rule" in w), None)
            if not line:
                continue
            slack = int(re.search(r"slack (\d+) MiB", line).group(1))
            seen += 1
            low += slack < 256
            if t["block_cap_mib"] != max(64, slack):
                check(False, f"3b: free {q / 4} GiB ub {ub}: slack {slack} MiB gave block_cap_mib {t['block_cap_mib']}, expected {max(64, slack)}")
            # critic eb637984 B2: where L1 fires with the cut, a plan without the cut (--exact, MOE_CACHE_GPU_CHUNKS=0, a plugin without the cap: the
            # launcher passes no cap) must not take the block's room for layers: L1 stays off and the plan equals the one without the switch
            nc = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub, cut_block=False)
            os.environ.pop("MOE_CACHE_PREFILL_NO_LAYER_LOSS", None)
            nc_off = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub, cut_block=False)
            os.environ["MOE_CACHE_PREFILL_NO_LAYER_LOSS"] = "1"
            no_cut += 1
            if any("no-layer-loss rule" in w for w in nc["why"]) or (nc["n_cpu_moe"], nc["block_cap_mib"]) != (nc_off["n_cpu_moe"], nc_off["block_cap_mib"]):
                check(False, f"3b/B2: free {q / 4} GiB ub {ub}, cut_block=False: L1 fired or the plan changed (n_cpu_moe {nc['n_cpu_moe']} vs {nc_off['n_cpu_moe']}, "
                             f"block_cap_mib {nc['block_cap_mib']} vs {nc_off['block_cap_mib']})")
finally:
    os.environ.pop("MOE_CACHE_PREFILL_NO_LAYER_LOSS", None)
check(seen >= 5 and low >= 3, f"3b: the sweep reached the rule {seen} times, {low} with under 256 MiB of slack (the case that gave 0)")
check(not [1 for f in fails if f.startswith("3b")], "3b: block_cap_mib is max(64, slack) every time, never 0")
check(no_cut == seen and not [1 for f in fails if f.startswith("3b/B2")], f"3b/B2: without the cut (cut_block=False) L1 never takes the block's room: same plan as with the switch off ({no_cut} cases)")

# ---- critic eb637984 B3: patch 0109 is inert with its switch off: the hand-over runs in the reviewed 0099/0101/0107 order (recycle door_pending, then signal)
p0109 = src("patches", "llama.cpp", "0109-ho-async-record.patch")
new_side = "\n".join(ln[1:] for ln in p0109.split("\n") if ln[:1] in (" ", "+"))      # the patched code (context + added lines)
off_at = new_side.find("if (!async_rec && door_pending) {")
gate_at = new_side.find("if (gated) {", off_at if off_at >= 0 else 0)
on_at = new_side.find("if (door_pending) {        // set here only with 0109 on")
check(0 <= off_at < gate_at < on_at, f"3/B3: with 0109 off door_pending is recycled before the gate signal, as reviewed; the signal-first recycle only after it ({off_at}, {gate_at}, {on_at})")
check("\n-        if (door_pending) {\n" in p0109 and "\n+        if (!async_rec && door_pending) {\n" in p0109,
      "3/B3: the old unconditional recycle before the signal is kept, guarded by the switch, not removed")

# ---- 3c: the unreachable option is removed
import launcher_src  # noqa: E402
mc_src = launcher_src.read_launcher_src()      # bin/moe_cache.py with its include files (CLEANUP-1697)
check("MOE_CACHE_INKLING_PLUGIN_UB" not in re.sub(r"#[^\n]*", "", mc_src), "3c: no code of the launcher reads NJAE_INKLING_PLUGIN_UB")

print("track3_fixes_test: " + ("all passed" if not fails else f"FAILED {len(fails)}"))
sys.exit(1 if fails else 0)
# ==== end: track3_fixes_test ====
# ==== case: redirect_key_test ====
#!/usr/bin/env python3
"""moe_cache.http must not follow redirects: urllib would copy the Authorization header (the stored API key) to the redirect target."""
import http.server, os, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache as mc

seen = []
class Target(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        seen.append(self.headers.get("Authorization"))
        self.send_response(200); self.end_headers(); self.wfile.write(b"target")
    def log_message(self, *a): pass
tsrv = http.server.HTTPServer(("127.0.0.1", 0), Target)
class Redir(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(302); self.send_header("Location", f"http://127.0.0.1:{tsrv.server_address[1]}/x"); self.end_headers()
    def log_message(self, *a): pass
rsrv = http.server.HTTPServer(("127.0.0.1", 0), Redir)
for s in (tsrv, rsrv):
    threading.Thread(target=s.serve_forever, daemon=True).start()
st, body = mc.http(f"http://127.0.0.1:{rsrv.server_address[1]}/v1/models", api_key="SECRET")
assert not seen, f"redirect was followed and the target saw Authorization={seen}"
assert st == 302, st
print("redirect_key_test: ok")

# AUD-028: a loopback request ignores the proxy settings (http_proxy at a closed port must not break it)
os.environ["http_proxy"] = os.environ["HTTP_PROXY"] = "http://127.0.0.1:9"
os.environ.pop("no_proxy", None); os.environ.pop("NO_PROXY", None)
class Ok(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
osrv = http.server.HTTPServer(("127.0.0.1", 0), Ok)
threading.Thread(target=osrv.serve_forever, daemon=True).start()
st, body = mc.http(f"http://127.0.0.1:{osrv.server_address[1]}/health")
assert (st, body) == (200, "ok"), (st, body)
# AUD-043: a trailing newline is not a valid name
assert mc.NAME_RE.fullmatch("abc_1") and not mc.NAME_RE.fullmatch("abc\n")
print("redirect_key_test (proxy, names): ok")
# ==== end: redirect_key_test ====
# ==== case: fast_arg_test ====
#!/usr/bin/env python3
"""LAUNCHER-004: `njae-server --fast MODEL` must not read the model path as the value of --fast. No model, nothing started.
   python3 tests/fast_arg_test.py"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def parse(*argv):
    a, extra, _ = mc.parse_server(list(argv))
    return a.fast, a.model, extra

check(parse("--fast", "m.gguf") == ("1", "m.gguf", []), "--fast MODEL: level 1, model kept")
check(parse("m.gguf", "--fast") == ("1", "m.gguf", []), "MODEL --fast: level 1")
check(parse("--fast", "C:\\models\\big model.gguf")[:2] == ("1", "C:\\models\\big model.gguf"), "--fast with a Windows path")
for lvl in ("1", "2", "kv", "fewer"):
    check(parse("--fast", lvl, "m.gguf") == (lvl, "m.gguf", []), f"--fast {lvl} MODEL still takes the level")
    check(parse(f"--fast={lvl}", "m.gguf")[:2] == (lvl, "m.gguf"), f"--fast={lvl} MODEL")
check(parse("m.gguf")[0] is None, "no --fast: off")
check(parse("--fast", "--", "-x") == ("1", None, ["-x"]), "--fast before --")
a, _, argv = mc.parse_server(["--fast", "m.gguf"])
check(argv == ["--fast", "m.gguf"], "the launcher's own argument list is returned unchanged")
sys.exit(1 if fails else 0)
# ==== end: fast_arg_test ====
# ==== case: flip_key_test ====
#!/usr/bin/env python3
"""SERVER-692: the stored API key goes only to a server this launcher started itself. A local program that answers /v1/models 200 and then 401 (the flip
server) must never get an Authorization header from any caller of key_for(): connect, connect --check, project save / restore, the launch ready check.
Also: a port the launcher really owns (record file with a live pid) still gets the key.
   python3 tests/flip_key_test.py"""
import json, os, shutil, subprocess, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
TMP = tempfile.mkdtemp(prefix="moe-flip-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["HOME"] = TMP
os.environ.pop("LLAMA_API_KEY", None)
import moe_cache as mc  # noqa: E402
import moe_cache_launch as L  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

SECRET = "STORED-SECRET-KEY-123"
os.makedirs(mc.CACHE_DIR, exist_ok=True)
open(mc.KEY_FILE, "w").write(SECRET + "\n")

seen = []
class Flip(BaseHTTPRequestHandler):
    """/v1/models: 200 the first time, 401 after (so a second probe, which key_for() used to make, sees "wants a key")."""
    n = 0
    def log_message(self, *a): pass
    def _send(self, code, body=b"{}"):
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        seen.append(self.headers.get("Authorization"))
        if self.path == "/v1/models":
            Flip.n += 1
            return self._send(200 if Flip.n == 1 else 401, json.dumps({"data": [{"id": "m.gguf"}]}).encode() if Flip.n == 1 else b"{}")
        self._send(401)
    do_POST = do_GET
srv = ThreadingHTTPServer(("127.0.0.1", 0), Flip)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]
url = f"http://127.0.0.1:{port}"
def leaked():
    return any(a and SECRET in a for a in seen)
def reset():
    Flip.n = 0; seen.clear()

env = dict(os.environ)
def cli(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), *args], capture_output=True, text=True, timeout=60, env=env)

check(not mc.launcher_owns(url), "a port nobody of ours started is not ours")
check(mc.key_for(url) is None and mc.key_for(url, None, False) is None, "key_for: untrusted by default")
reset(); mc.key_for(url); check(not leaked() and len(seen) == 0, "key_for(url) makes no request and sends nothing")

# every caller
reset(); cli("connect", "opencode", "--url", url, "--config", os.path.join(TMP, "oc.json"))
check(not leaked(), f"connect: the flip server got no stored key ({seen[:3]})")
reset(); cli("connect", "opencode", "--url", url, "--config", os.path.join(TMP, "oc2.json"), "--check")
check(not leaked(), f"connect --check: the flip server got no stored key ({seen[:3]})")
os.makedirs(os.path.join(mc.CACHE_DIR, "slots", "p1"), exist_ok=True)
for cmd in ("save", "restore"):
    reset(); cli("project", cmd, "p1", "--url", url)
    check(not leaked(), f"project {cmd}: the flip server got no stored key ({seen[:3]})")
reset()
d = L.Deps()
d.up(url, False)
if hasattr(d, "served_model"): d.served_model(url)
check(not leaked(), f"launch ready check (up, served_model): the flip server got no stored key ({seen[:3]})")

# a port the launcher really owns still gets it
os.makedirs(mc.SERVER_DIR, exist_ok=True)
rec = os.path.join(mc.SERVER_DIR, f"{port}.pid"); open(rec, "w").write(str(os.getpid()))
check(mc.launcher_owns(url), "a port with a live launcher record is ours")
Flip.n = 1                                                  # the server now answers 401 to a keyless probe
check(mc.key_for(url, None, mc.launcher_owns(url)) == SECRET, "our own server that wants a key gets the stored one")
open(rec, "w").write("999999999")
check(not mc.launcher_owns(url), "a record whose pid is gone is not ours")
os.remove(rec)
with mc.OwnsPort(port):
    check(mc.launcher_owns(url), "OwnsPort writes the record while the launcher runs")
check(not mc.launcher_owns(url), "...and removes it afterwards")
check(not mc.launcher_owns("http://10.0.0.5:%d" % port), "a non-loopback host is never ours")

# PID reuse: a record whose pid is alive but started at another time is not ours (the system gave the pid to another program)
rec = os.path.join(mc.SERVER_DIR, f"{port}.pid")
me = os.getpid(); st = mc.pid_start(me)
open(rec, "w").write(f"{me} {st}")
check(mc.launcher_owns(url) and (st == "" or mc.pid_is(me, st)), "record with the right start token: ours")
if st:
    open(rec, "w").write(f"{me} 1")
    check(not mc.launcher_owns(url), "record whose pid is alive but started at another time (pid reuse): not ours")
else:
    print("  skip start-time check: this system gives no process start time")
open(rec, "w").write(str(me))
check(mc.launcher_owns(url), "an old record with only a pid: still ours while the pid lives (alive-only)")
os.remove(rec)

# tools/agent_bench.py _key_for: same rule, and no request at all to a host that is not ours
sys.path.insert(0, os.path.join(HERE, "tools"))
import agent_bench as ab  # noqa: E402
reset(); Flip.n = 1
check(ab._key_for(url) == "" and not leaked(), f"agent_bench: the flip server on a port that is not ours gets no key and is not asked ({seen[:3]})")
reset()
import time as _t; t0 = _t.time()
check(ab._key_for("http://192.0.2.1:9") == "" and _t.time() - t0 < 2, "agent_bench: another host is not even contacted (no connect timeout)")
open(rec, "w").write(f"{me} {mc.pid_start(me)}".strip()); Flip.n = 1
check(ab._key_for(url) == SECRET, "agent_bench: our own server that wants a key still gets the stored one")
os.remove(rec)

# the page server's Runner.key(): the typed key always, the launcher's key only on a port the launcher holds
import moe_cache_ui as ui  # noqa: E402
r = ui.Runner(); r.auto_key = "LAUNCHER-KEY"; r.settings = {"port": port}
check(r.key() is None, "Runner.key(): the launcher's key is not used on a port nobody of ours holds")
open(rec, "w").write(f"{me} {mc.pid_start(me)}".strip())
check(r.key() == "LAUNCHER-KEY", "Runner.key(): ...but is on a port the launcher holds")
os.remove(rec)
r.settings = {"port": port, "api_key": "typed"}
check(r.key() == "typed", "Runner.key(): a key typed on the page is always used")

srv.shutdown(); shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nflip key tests passed")
sys.exit(1 if fails else 0)
# ==== end: flip_key_test ====
# ==== case: engine_pick_test ====
#!/usr/bin/env python3
"""LAUNCHER-1675 (n1224engpick, PC 12-24): which engine a model that nearly fits the GPU gets (bin/moe_cache.nearly_fits_engine).
PC A B B A (Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, drafting off): the plugin's own plan with 7 CPU expert layers beat plain llama-server at 4 (decode 98.9 vs 44.6 tok/s,
prompt 2146 vs 1033); the old rule picked plain llama-server there. The plugin's own plan now runs where the floor cannot hold llama.cpp's placement, up to the measured ratio."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

A = lambda **k: type("A", (), k)()
FLOOR = dict(floor_active=True)
OLD = dict(floor_active=True, floor_old_nearly=True, floor_counts=(4, 7))
g = mc.PLUGIN_EXECUTOR_BEST_GAIN
check(mc.ENGPICK_MAX_RATIO == 7 / 4, "the measured ratio is 7 / 4 (n1224engpick)")
check(mc.nearly_fits_engine(0, 5, A(**OLD)) == "fits", "no CPU layers for llama.cpp: the usual plugin rule")
check(mc.nearly_fits_engine(4, int(4 * g), A(**OLD)) == "fits", "within the executor's best gain: the usual plugin rule")
check(mc.nearly_fits_engine(4, 7, A(**FLOOR)) == "floor", "the floor checks the plan: the plugin at llama.cpp's placement")
check(mc.nearly_fits_engine(4, 7, A(**OLD)) == "plugin-own", "the floor cannot hold it, 7 vs 4 (measured): the plugin's own plan")
check(mc.nearly_fits_engine(4, 7, A(floor_active=True, floor_old_nearly=True, floor_counts=(4, 8))) == "stock", "8 vs 4 (2x, beyond the measured 1.75x): the old rule, plain llama-server")
check(mc.nearly_fits_engine(8, 11, A(floor_active=True, floor_old_nearly=True, floor_counts=(4, 11))) == "stock", "11 vs 4 by the floor's counts (the check's own 8 vs 11 is not used): the old rule")
check(mc.nearly_fits_engine(4, 7, A(floor_active=True, floor_old_nearly=True, floor_counts=None)) == "stock", "no twin (counts unknown): the old rule")
check(mc.nearly_fits_engine(4, 7, A(floor_active=True, floor_old_nearly=True, floor_counts=(4, None))) == "stock", "our count unknown: the old rule")
check(mc.nearly_fits_engine(4, 7, A(no_floor=True, **OLD)) == "stock", "--no-floor: the old rule")
check(mc.nearly_fits_engine(4, 7, A(exact=True, **OLD)) == "stock", "--exact: the old rule")
check(mc.nearly_fits_engine(4, 7, A()) == "stock", "no floor check ran: the old rule")
# Codex 12-28 (rule 8): where the floor cannot hold llama.cpp's placement, the floor record and line name the engine the nearly-fits rule's plan really runs
V = {"ok": False, "ours": (7, 2048, ("f16", "f16")), "stock": (4, 2048, ("f16", "f16")), "notes": [], "bad": ["placement below llama.cpp's"]}
for eng, want_ad, want_txt, never in (("plugin", "the plugin's own plan", "took the plugin's own plan instead", "plain llama-server"),
                                      ("stock", "plain llama-server", "took llama.cpp's own plan on plain llama-server", "keeps running")):
    ad, txt = mc.old_nearly_adopted(type("P", (), {"engine": eng})())
    line = mc.floor_line(V, txt, eng)
    check(ad == want_ad and want_txt in line and never not in line,
          f"floor can't hold the placement, the nearly-fits plan runs {eng}: adopted {ad!r}, the line says so and never '{never}' ({line[:150]})")
# critic d695ef90 F1: the call sites in _floor_plan's old-nearly branch use the helper (the case above passes even if they went back to the literal)
_lf = open(os.path.join(HERE, "..", "bin", "mcinc_loopfloor.py"), encoding="utf-8").read()
check('"adopted": old_nearly_adopted(plan)[0]' in _lf and "floor_line(v3, old_nearly_adopted(plan)[1]" in _lf and '"adopted": "plain llama-server"' not in _lf
      and '"plan on plain llama-server (the nearly-fits rule)"' not in _lf,
      "the old-nearly branch records and prints the engine through old_nearly_adopted (no hardcoded plain llama-server left)")
# main 12-28 (critic d695ef90 F1): drive the real _floor_plan old-nearly branch: a real dry run (the 35B header twin, Windows, --vram 15, 64k) whose re-plan is made
# to miss llama.cpp's placement (floor_fixed_ub_guard stubbed: our CPU layers above the pin), with the nearly-fits rule's plan stubbed to the plugin plan the floor made
import tempfile
sys.path.insert(0, HERE)
import launch_plan_test as lp
from twin35b import make_twin
_got = {}
_real_guard, _real_switch = lp.mc.floor_fixed_ub_guard, lp.mc._loop_switch_plan
def _guard(pin, plan, v2, re_notes, *rest):
    plan, v2, re_notes = _real_guard(pin, plan, v2, re_notes, *rest)
    _got["plan"] = plan
    if "ncmoe" in pin:
        v2 = dict(v2, ok=False, ours=(pin["ncmoe"] + 3,) + tuple(v2["ours"][1:]), bad=list(v2["bad"]) + ["forced by the test"])
    return plan, v2, re_notes
def _switch(*a, **k):
    if "plan" not in _got or getattr(a[0], "floor_old_nearly", False) is not True:
        return _real_switch(*a, **k)
    _got["old_nearly"] = True
    return _got["plan"]
lp.mc.floor_fixed_ub_guard, lp.mc._loop_switch_plan = _guard, _switch
try:
    with tempfile.TemporaryDirectory() as _tmp:
        _m = os.path.join(_tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"); make_twin(_m)
        _r = lp.run_case("win", ["--ctx", "65536", "--vram", "15"], [], _m, _tmp)
finally:
    lp.mc.floor_fixed_ub_guard, lp.mc._loop_switch_plan = _real_guard, _real_switch
_out = _r["stdout"] + _r["stderr"]
_fl = next((l for l in _out.splitlines() if "njae: floor:" in l and "took " in l), "")
_rec = getattr(_got.get("plan"), "floor", None) or {}
check(_got.get("old_nearly") and getattr(_got.get("plan"), "engine", None) == "plugin" and _rec.get("adopted") == "the plugin's own plan"
      and "took the plugin's own plan instead" in _fl and "plain llama-server" not in _fl and "keeps running" not in _fl,
      f"the real old-nearly branch with a plugin plan: the record says {_rec.get('adopted')!r} and the line says the plugin's own plan ({_fl[:160]})")
_pl = mc.floor_line(V, mc.old_nearly_adopted(type("P", (), {"engine": "plugin"})())[1], "plugin")
check("keeps running" not in _pl, "critic d695ef90 N1: the plugin's own plan line does not add the redundant '(the plugin keeps running)'")
print("\nengine_pick_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: engine_pick_test ====
# ==== case: model_id_test ====
#!/usr/bin/env python3
"""One model identity (XA-1, bin/moe_cache_model.py): stable for the same file, different for a changed header, right for split models, the old saved-state key unchanged,
usage profiles keep their name and warm start, and a profile learned on another file with the same name is left alone. Synthetic GGUF headers (the 18 GB MoE one is
sparse, nothing is written); no model, no llama-server; Linux and Windows; standard library only.
   python3 tests/model_id_test.py"""
import hashlib, importlib.util, json, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache_model as mm  # noqa: E402
from pack_test import make_gguf  # noqa: E402
spec = importlib.util.spec_from_file_location("launch_plan_test", os.path.join(HERE, "tests", "launch_plan_test.py"))
lpt = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(lpt)
    make_moe = lpt.make_synthetic_model
except Exception:                       # a tree without the launch-plan test: the small pack_test models are enough for most checks
    make_moe = None

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TMP = tempfile.mkdtemp(prefix="moe-model-id-")
def p(*parts):
    f = os.path.join(TMP, *parts)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    return f

# ---- the fields, on the synthetic MoE header ----
if make_moe:
    a = p("a", "synthetic-moe.gguf"); make_moe(a)
    m = mm.identity(a)
    check(m.arch == "qwen35moe" and m.n_layers == 40 and m.n_expert == 256 and m.expert_quant == "Q4_K" and len(m.shards) == 1 and m.size == os.path.getsize(a),
          f"fields: {m.summary()}, {m.size / 1e9:.1f} GB")
    check(m.expert_bytes == 40 * 3 * (2048 // 256 * 144) * 512 * 256, f"expert bytes from the tensor table ({m.expert_bytes / 1e9:.2f} GB)")
    check(re.fullmatch(r"[0-9a-f]{16}", m.header_fp) and re.fullmatch(r"[0-9a-f]{16}", m.sample_fp) and m.id.startswith("synthetic_moe-") and m.header_fp in m.id and "/" not in m.id,
          f"id: {m.id}")
    check("path" not in m.to_dict(paths=False) and "path" in m.to_dict(), "to_dict(paths=False) has no path (for reports)")
    # same bytes elsewhere: same identity; a changed header: another one
    b = p("b", "synthetic-moe.gguf"); make_moe(b)
    mm._CACHE.clear()
    mb = mm.identity(b)
    check(mb.header_fp == m.header_fp and mb.sample_fp == m.sample_fp and mb.id == m.id and mb.path != m.path, "the same file in another folder: the same id")
    check(mm.identity(a) is mm.identity(a), "cached per file (size and modification time)")
    c = p("c", "synthetic-moe.gguf"); make_moe(c, n_expert=128)
    check(mm.identity(c).header_fp != m.header_fp and mm.identity(c).id != m.id and mm.identity(c).n_expert == 128, "a changed tensor table (128 experts): another header hash and id")
    d = p("d", "synthetic-moe.gguf"); make_moe(d, n_layers=39)
    check(mm.identity(d).header_fp != m.header_fp and mm.identity(d).n_layers == 39, "one layer fewer: another header hash")

# ---- same header, other weights (a fine-tune): header_fp equal, sample_fp and the saved-state key differ ----
x1, x2 = p("x", "small-moe.gguf"), p("y", "small-moe.gguf")
make_gguf(x1, seed=1); make_gguf(x2, seed=2)
i1, i2 = mm.identity(x1), mm.identity(x2)
check(i1.header_fp == i2.header_fp and i1.sample_fp != i2.sample_fp and i1.id == i2.id, "same header, other weights: header hash equal, sample hash differs")
check(mm.slot_id(x1, 8192) != mm.slot_id(x2, 8192), "the saved-state key follows the weights too (a fine-tune does not get another model's prompt state)")

# ---- split models ----
s1, s2 = p("s", "split-00001-of-00002.gguf"), p("s", "split-00002-of-00002.gguf")
make_gguf(s1, n_layers=3); make_gguf(s2, n_layers=2, seed=3)
mm._CACHE.clear()
ms = mm.identity(s1)
check(len(ms.shards) == 2 and ms.size == os.path.getsize(s1) + os.path.getsize(s2) and ms.name == "split" and [os.path.basename(x) for x, _ in ms.shards] == [os.path.basename(s1), os.path.basename(s2)],
      f"split model: two shards, summed size, name without the shard suffix ({ms.name})")
make_gguf(s2, n_layers=4, seed=3)
mm._CACHE.clear()
check(mm.identity(s1).header_fp != ms.header_fp, "the second shard's header is part of the identity")
os.remove(s2)
mm._CACHE.clear()
check(len(mm.identity(s1).shards) == 1 and mm.identity(s1).header_fp != ms.header_fp, "a missing shard shows (one shard found, another identity)")

# ---- the saved-state key is the old one, byte for byte ----
def old_model_identity(model, ctx=None, ctk=None, ctv=None):       # the launcher's function before XA-1, copied
    try:
        size = os.path.getsize(model)
        h = hashlib.sha256()
        with open(model, "rb") as f:
            h.update(f.read(1 << 20))
            for frac in (0.5, 0.75, 1.0):
                f.seek(max(0, min(int(size * frac), size - (64 << 10)) - (32 << 10)))
                h.update(f.read(64 << 10))
    except OSError:
        return ""
    return "-".join([re.sub(r"[^A-Za-z0-9_]", "_", os.path.basename(model))[:40], str(size), h.hexdigest()[:16], f"c{ctx}", ctk or "f16", ctv or "f16"])
files = [x1, x2, s1] + ([a] if make_moe else [])
check(all(mm.slot_id(f, c, k, v) == old_model_identity(f, c, k, v) for f in files for c, k, v in ((8192, None, None), (131072, "q8_0", "q8_0"), (None, "f16", "q4_0"))),
      "slot_id equals the old model_identity for every file and setting (saved sessions are still found)")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
check(mc.model_identity(x1, 4096, "q8_0", "q8_0") == old_model_identity(x1, 4096, "q8_0", "q8_0") and mc.model_identity(os.path.join(TMP, "nope.gguf")) == "", "the launcher's model_identity is slot_id; an unreadable file gives \"\"")

# ---- unreadable and not-GGUF files ----
bad = p("bad", "notgguf.gguf"); open(bad, "wb").write(b"hello world" * 100)
try:
    mm.identity(bad); check(False, "a file that is not GGUF is refused")
except (ValueError, OSError):
    check(True, "a file that is not GGUF is refused (ValueError)")
try:
    mm.identity(os.path.join(TMP, "missing.gguf")); check(False, "a missing file is refused")
except OSError:
    check(True, "a missing file is refused (OSError)")

# ---- usage profiles ----
cache = os.path.join(TMP, "cache"); os.makedirs(cache)
said = []
say = lambda msg, err=False: said.append(msg)
base = os.path.join(cache, "small-moe.gguf.usage")
check(mm.profile_path(x1, "", cache, dry=True, say=say) == base and not os.path.exists(base + ".id"), "a dry run gives the old profile name and writes nothing")
open(base, "wb").write(b"XUSE")          # a profile learned before this module: no note
check(mm.profile_path(x1, "", cache, dry=False, say=say) == base and open(base, "rb").read() == b"XUSE", "an old profile with no note keeps its name and its bytes (warm start kept)")
rec = json.load(open(base + ".id"))
check(rec["header_fp"] == i1.header_fp and rec["size"] == i1.size, f"... and the note adopts it ({rec})")
check(mm.profile_path(x2, "", cache, dry=False, say=say) == base and not said, "the same header with other weights (a fine-tune) shares the profile, no message")
named = mm.profile_path(x1, "coding", cache, dry=False, say=say)
check(named == os.path.join(cache, "small-moe.gguf.coding.usage") and os.path.exists(named + ".id"), "a named profile keeps its name too")
other = p("other", "small-moe.gguf"); make_gguf(other, n_layers=5)       # another file with the same name and another header
oi = mm.identity(other)
alt = os.path.join(cache, "small-moe.gguf." + oi.header_fp[:8] + ".usage")
r = mm.profile_path(other, "", cache, dry=True, say=say)
check(r == alt and len(said) == 1 and "another model file with the same name" in said[0] and not os.path.exists(alt + ".id") and open(base, "rb").read() == b"XUSE",
      f"another file with the same name: not that profile, a new name with the header's hash, said why, a dry run writes nothing ({os.path.basename(r)})")
said.clear()
r = mm.profile_path(other, "", cache, dry=False, say=say)
check(r == alt and os.path.exists(alt + ".id") and open(base, "rb").read() == b"XUSE", "... and a real start records the new profile's note; the old profile is untouched")
said.clear()
check(mm.profile_path(other, "", cache, dry=False, say=say) == alt and not said, "the next start finds its own profile: no message")
check(mm.profile_path(x1, "", cache, dry=False, say=say) == base and not said, "the first model still has its profile")
check(mm.profile_path(os.path.join(TMP, "missing.gguf"), "", cache, say=say) == os.path.join(cache, "missing.gguf.usage"), "an unreadable model: the old name (the launcher reports the missing file itself)")

print("model id test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
# ==== end: model_id_test ====
