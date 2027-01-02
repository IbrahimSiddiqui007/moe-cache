#!/usr/bin/env python3
"""launch_flow_test suite (41 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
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
    # LAUNCHER-1987 (critic b796c90b): a probe that does not answer in time is said once, never an empty list in silence
    def hung(cmd, **kw):
        raise mc.subprocess.TimeoutExpired(cmd, 60)
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_TIMEOUT_SHOWN.clear(); mc.subprocess.run = hung
    t, out = quiet(mc.list_devices, "/x/llama-server")
    t2, out2 = quiet(mc.list_devices, "/x/llama-server")
    check(t == "" and out.strip() == "njae: llama-server --list-devices did not answer in 60 s; the GPU list is unknown" and out2 == "",
          f"1987: a --list-devices probe that times out says so once, naming the tool and the limit ({out!r}, {out2!r})")
    # a llama-server that is found but cannot be started: its path and the OS error, once
    def cannot(cmd, **kw):
        raise PermissionError(13, "Permission denied")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_TIMEOUT_SHOWN.clear(); mc.subprocess.run = cannot
    t, out = quiet(mc.list_devices, "/x/llama-server")
    t2, out2 = quiet(mc.list_devices, "/x/llama-server")
    check(t == "" and "llama-server --list-devices could not be started (OS error 13); the GPU list is unknown" in out and out2 == "",
          f"1987: a llama-server that cannot be started is said once with its path and the OS error number ({out!r}, {out2!r})")
    # nvidia-smi that does not answer in 5 s: one line on stderr per process, the answer is unknown
    import gguf_plan as _gp
    def smi_hung(cmd, **kw):
        raise _gp.subprocess.TimeoutExpired(cmd, 5)
    real_smi_run = _gp.subprocess.run
    _gp.subprocess.run = smi_hung
    try:
        _gp.smi_forget(); _gp._SMI_TIMEOUT_SAID.clear()
        r1, o1 = quiet(_gp.smi_rows)
        r2, o2 = quiet(_gp.smi_rows)
    finally:
        _gp.subprocess.run = real_smi_run; _gp.smi_forget()
    check(r1 is None and r2 is None and o1.count("nvidia-smi did not answer in 5 s; the GPU memory is unknown") == 1 and "did not answer" not in o2,
          f"1987: a nvidia-smi that times out is said once per process ({o1!r}, {o2!r})")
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
import contextlib as _cl, io as _io
_e = _io.StringIO()
with _cl.redirect_stderr(_e):
    _id1 = mm.identity(s1)
check(len(_id1.shards) == 1 and _id1.header_fp != ms.header_fp, "a missing shard shows (one shard found, another identity)")
check("njae: " in _e.getvalue() and os.path.basename(s2) in _e.getvalue() and "not found next to it" in _e.getvalue(), f"a missing shard is said too (no silent drop): {_e.getvalue()[:100]!r}")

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
files = [x1, x2] + ([a] if make_moe else [])
check(all(mm.slot_id(f, c, k, v) == old_model_identity(f, c, k, v) for f in files for c, k, v in ((8192, None, None), (131072, "q8_0", "q8_0"), (None, "f16", "q4_0"))),
      "slot_id equals the old model_identity for every single file and setting (saved sessions are still found)")
# a one-shard split name keeps the old key; a split model with a missing later shard keys as that one file (the launch fails on the missing part anyway)
o1 = p("o", "one-00001-of-00001.gguf"); make_gguf(o1, seed=5)
check(mm.slot_id(o1, 8192) == old_model_identity(o1, 8192) and mm.legacy_slot_id(o1, 8192) == "", "a -00001-of-00001 name is one file: the old key, no legacy key")
m1 = p("m", "miss-00001-of-00002.gguf"); make_gguf(m1, seed=6)
check(mm.slot_id(m1, 8192) == old_model_identity(m1, 8192), "a split model with a missing later shard keys as one file")
t1, t2 = p("t", "two-00001-of-00002.gguf"), p("t", "two-00002-of-00002.gguf")
make_gguf(t1, n_layers=3); make_gguf(t2, n_layers=2, seed=3)
check(mm.legacy_slot_id(t1, 8192) == old_model_identity(t1, 8192) and mm.slot_id(t1, 8192) != mm.legacy_slot_id(t1, 8192), "a split model's legacy key is the first-shard-only key")
# critic c303efb9 F3: a same-size rewrite of a sampled region with the modification time put back is not served from the cache (change time and inode are in its key)
r1 = p("r", "rewrite.gguf"); make_gguf(r1, seed=7)
k_r1 = mm.slot_id(r1, 8192)
st_r = os.stat(r1)
with open(r1, "r+b") as fh:
    fh.seek(st_r.st_size // 2); b0 = fh.read(1); fh.seek(st_r.st_size // 2); fh.write(bytes([b0[0] ^ 0xFF]))
os.utime(r1, ns=(st_r.st_atime_ns, st_r.st_mtime_ns))
check(os.stat(r1).st_mtime_ns == st_r.st_mtime_ns and os.path.getsize(r1) == st_r.st_size and mm.slot_id(r1, 8192) != k_r1,
      "a sampled byte rewritten with the same size and the old modification time gives another key (the cache does not return the old fingerprint)")
# LAUNCHER-1981: a split model's key covers the later shards: another second file of the same name and size gives another key; the same bytes the same key
k_a = mm.slot_id(t1, 8192)
mm._CACHE.clear(); sf_a = mm.identity(t1).sample_fp
make_gguf(t2, n_layers=2, seed=4)            # another second shard: same header shape, same name and size, other weights
mm._CACHE.clear()
check(os.path.getsize(t2) == os.path.getsize(p("t", "two-00002-of-00002.gguf")) and k_a != mm.slot_id(t1, 8192) and sf_a != mm.identity(t1).sample_fp,
      "split model: a later shard with other weights (same name, size and header shape) gives another saved-state key and sample hash (LAUNCHER-1981)")
make_gguf(t2, n_layers=2, seed=3)
mm._CACHE.clear()
check(k_a == mm.slot_id(t1, 8192) and sf_a == mm.identity(t1).sample_fp and "s" in k_a.split("-")[-4] and mm.slot_id(t1, 8192) != old_model_identity(t1, 8192),
      "split model: the same shard bytes give the same key again; the key differs from the first-shard-only key (old states of a split model are not reused)")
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
# ==== case: fallback_lines_test ====
#!/usr/bin/env python3
"""LAUNCHER-1158: a fallback (an auto value replaced by a guess) says so in one plain line. Model-free unit checks of the Python-side ones:
core count unreadable, implausible GPU room figure (see launch plan golden for the rest), fixed drives unreadable, paging watch giving up."""
import os, sys, io, contextlib, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402
import real_room as rr   # noqa: E402
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += 0 if ok else 1

def capture(fn):
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        r = fn()
    return r, err.getvalue()

# 1. physical_cores: /proc/cpuinfo unreadable -> half the logical CPUs, said once
real_open = open
def no_cpuinfo(p, *a, **k):
    if str(p) == "/proc/cpuinfo": raise OSError("none")
    return real_open(p, *a, **k)
mc.WINDOWS = False
mc._SAID_ONCE.clear()
import builtins
builtins.open = no_cpuinfo
try:
    n, e1 = capture(mc.physical_cores)
    n2, e2 = capture(mc.physical_cores)
finally:
    builtins.open = real_open
check(n == max(1, (os.cpu_count() or 2) // 2) and "core count could not be read" in e1 and "assuming" in e1, f"physical_cores fallback says so ({e1.strip()[:80]})")
check(e2 == "", "...once per run, not at every call")

# 2. fixed_drives (Windows): the API raises -> C and D, said once
import moe_cache_pick as pk   # noqa: E402
if os.name == "nt":
    print("skip fixed_drives check: ctypes.windll works on Windows"); d, e = ["C", "D"], "fixed drives"
else:
  mc.WINDOWS = True; pk.WINDOWS = True
  mc._SAID_ONCE.clear()
  d, e = capture(pk.fixed_drives)
  mc.WINDOWS = False; pk.WINDOWS = False
check(d == ["C", "D"] and "fixed drives" in e, f"fixed_drives fallback says so (got {d}, {e.strip()[:70]})")

# 3. paging watch gives up after three misses without a counter, and says so
msgs = []
alive_n = [0]
def alive():
    alive_n[0] += 1
    return alive_n[0] < 60
rr.watch_room(1, "dev", "/nonexistent-cache", msgs.append, alive, lambda: True, sampler=lambda pid: "", sleep=lambda s: None)
check(any("paging watch" in m and "stops" in m for m in msgs), f"watch_room: a counter that never answers is announced ({msgs[:1]})")

# 4. the room figure that is not plausible (source check: the line is next to the fallback)
src = launcher_src.read_launcher_src()
check('say_once("room_implausible"' in src and src.index('say_once("room_implausible"') > src.index("room = real_room_mib(min(by_card, by_driver), 0.0)"), "GPU room: the implausible-figure fallback has its line")
# 5. LAUNCHER-1158 (critic): the >64-CPU Windows case is not "could not be read"; plan.py says moe-cache:; run as a script there is ONE moe_cache module
mc.WINDOWS = True
orig_wc, orig_groups = mc.win_cores, getattr(mc.win_cores, "groups", 1)
def fake_wc():
    fake_wc.groups = 2
    return []
mc.win_cores = fake_wc
mc._SAID_ONCE.clear()
n3, e3 = capture(mc.physical_cores)
mc.win_cores, mc.WINDOWS = orig_wc, False
check("more than 64 logical CPUs" in e3 and "could not be read" not in e3, f"more than 64 CPUs: its own line, not 'could not be read' ({e3.strip()[:70]})")
check('"plan.py:' not in open(os.path.join(HERE, "planner", "plan.py"), encoding="utf-8").read(), "plan.py fallback lines start with njae:")
import tempfile, shutil, subprocess
tmp = tempfile.mkdtemp()
try:
    for d in ("bin", "planner"):
        shutil.copytree(os.path.join(HERE, d), os.path.join(tmp, d))
    shutil.copy(os.path.join(HERE, "models.json"), tmp)
    if os.path.isdir(os.path.join(HERE, "profiles")):
        shutil.copytree(os.path.join(HERE, "profiles"), os.path.join(tmp, "profiles"))
    f = os.path.join(tmp, "bin", "moe_cache.py")
    s2 = open(f, encoding="utf-8").read()
    tail = "            rc = exit_status(main())"          # LAUNCHER-1710: main's call sits in run_cli (the BrokenPipe/SystemExit guard)
    assert tail in s2
    open(f, "w", encoding="utf-8").write(s2.replace(tail, '            import moe_cache_pick as pk; print("SAME-MODULE", pk.mc is sys.modules["__main__"]); sys.exit(0)'))
    out = subprocess.run([sys.executable, f, "--version"], capture_output=True, text=True, timeout=60)
    check("SAME-MODULE True" in out.stdout, f"run as a script, moe_cache_pick sees the running module, not a second copy ({(out.stdout + out.stderr).strip()[-80:]})")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("fallback lines: " + (f"{fails} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: fallback_lines_test ====
# ==== case: launcher1537_rocm_test ====
#!/usr/bin/env python3
"""LAUNCHER-1537 (rocm-1, 2026-12-15): a HIP / ROCm build must give the launcher a GPU memory figure, so the plan puts expert layers on the GPU.
Laptop only. The device line is BUILT from the PC's own ROCm server log (chain31 records rocm_1214: `llama_prepare_model_devices: using device ROCm1 (AMD Radeon RX 9070 XT) - 16152 MiB free`
and `common_memory_breakdown_print: ROCm1 (RX 9070 XT) | 16304 = 16140 + ...`) in llama.cpp's --list-devices row format; no raw `--list-devices` capture of a ROCm build exists in the PC records
(R9: the format is the one the Vulkan rows of the same build print and the one tests/hip_hint_test.py uses; a raw capture is still missing. Staged (not run) PC spec, outside this repo: the chainkit spec n1215rocmid.yaml and its generator; binary C:\\dl\\hip_b12969\\bin\\llama-server.exe (official b12969 HIP). Capture command, owner's PC yes first (R1), PC idle: `C:\\dl\\hip_b12969\\bin\\llama-server.exe --list-devices > rocm_list_devices.txt`; the file replaces LIST here. Spec pass criteria: plugin log + ROCm1 and no Vulkan device; greedy B == A and A == A2; A != A2 is inconclusive (WINDOWS-1529), never a plugin pass). Checks: Windows and Linux pick the
discrete card (ROCm1) over the iGPU (ROCm0), the figure is the FREE column, the plan line names the source, the planner puts experts on the GPU with that figure (not all on the CPU), a missing
figure plans on the CPU and says why."""
import contextlib, io, os, struct, sys, tempfile, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "planner"), os.path.join(R, "bin"), os.path.join(R, "tests")]
import gguf_plan
import moe_cache as mc
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import sparsefile                       # the big fake GGUF stays sparse on Windows too
bad = 0
MiB = 1 << 20
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)

LIST = ("Available devices:\n  ROCm0: AMD Radeon(TM) Graphics (2048 MiB, 2000 MiB free)\n"
        "  ROCm1: AMD Radeon RX 9070 XT (16304 MiB, 16152 MiB free)\n")
said = []
mc.say = lambda x, *k, **kw: said.append(x)

class M(mc.Machine):
    def __init__(self, listing, win, free=None):
        self.l, self._w, self.f = listing, win, free
    @property
    def windows(self): return self._w
    def list_devices(self, ls): return self.l
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20, "AMD Radeon(TM) Graphics": 512 << 20}
    def free_vram_bytes(self): return self.f
    def free_vram_source(self): return None
    def gpu_process_text(self): return ""

def stage(machine, win, extra=()):
    said.clear()
    a = types.SimpleNamespace(vram=None, cpu_only=False)
    mc.gpu_stage(a, "llama-server", win, machine, list(extra)) if not win else mc.gpu_stage(a, "llama-server", win, machine)
    return a, list(said)

# the row itself
g = mc.pick_gpu_full(LIST)
check(g == ("ROCm1", "AMD Radeon RX 9070 XT", 16152, 16304), f"pick_gpu_full: the discrete ROCm1 card, FREE 16152 MiB of 16304 (got {g})")
check(mc.pick_gpu_full(LIST.replace("ROCm", "HIP"))[0] == "HIP1", "the older HIP prefix is read the same way")
check(mc.cpu_only_decision(False, [], LIST) == (False, None), "a ROCm list is a GPU list: not switched to CPU-only")
check(mc.auto_gpu_device([], LIST, False, False) is not None and "ROCm1" in mc.auto_gpu_device([], LIST, False, False)[0], f"auto device leaves the iGPU out: {mc.auto_gpu_device([], LIST, False, False)}")
# Windows and Linux (no nvidia-smi, no sysfs figure)
a, s = stage(M(LIST, True), True)
check(a.vram == "15.77" and any("ROCm1" in x and "15.77 GiB free" in x and "--list-devices" in x for x in s), f"Windows: {a.vram} GiB from the list; plan line: {s[:1]}")
a, s = stage(M(LIST, False), False)
check(a.vram == "15.77" and any("ROCm1" in x and "read from the server's --list-devices" in x for x in s), f"Linux without sysfs: {a.vram} GiB from the list, source named: {s[:1]}")
a, s = stage(M("Available devices:\n  ROCm1: AMD Radeon RX 9070 XT\n", True), True)
check(a.vram is None, "a ROCm row with no memory figures: no figure (plans without GPU memory, does not invent one)")
a, s = stage(M("Available devices:\n  ROCm1: AMD Radeon RX 9070 XT\n", False), False)
check(a.vram is None and any("planning without GPU memory" in x for x in s), f"Linux, row with no memory figures: the printed reason says planning without GPU memory ({s[:1]})")

# the plan uses the figure: 40 layers, ~13.7 GB experts file class (as launcher1323_1519_test): not all experts on the CPU
def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off + 64)
meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 40, "qwen35moe.nextn_predict_layers": 0, "qwen35moe.context_length": 262144,
        "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 256,
        "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512,
        "qwen35moe.full_attention_interval": 4}
t = [("token_embd.weight", 250 * MiB), ("output.weight", 300 * MiB)]
for b in range(40):
    t += [(f"blk.{b}.attn_q.weight", 12 * MiB)] + [(f"blk.{b}.ffn_{n}_exps.weight", 100 * MiB) for n in ("gate", "up", "down")]
_tmpdir = tempfile.TemporaryDirectory()          # Codex a69f7901 (low): removed at exit, with the fake server
p = os.path.join(_tmpdir.name, "q36.gguf"); write_gguf(p, meta, t)
mc.CACHE_DIR = os.path.join(_tmpdir.name, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")   # the launch below must not read this machine's own load records
gguf_plan.free_vram_bytes = lambda: None    # nor this machine's own nvidia-smi: tune(free=None) reads it itself (a laptop's RTX 4060 gave 26 layers instead of 40; CI has no GPU)
free = g[2] * MiB
with_fig = gguf_plan.tune(p, ctx=65536, free=free, want_cache=True, ub=2048, plugin=False, free_source="test")
no_fig = gguf_plan.tune(p, ctx=65536, free=0, want_cache=True, ub=2048, plugin=False, free_source="test")
nc = lambda r: r["static_n_cpu_moe"]
check(nc(with_fig) is not None and nc(no_fig) is not None and nc(with_fig) == 1 and nc(no_fig) == 40,
      f"planner: with the 16152 MiB figure {nc(with_fig)} layers keep experts on the CPU; with no figure {nc(no_fig)} (all 40): the bug, now avoided")

# the normal launch path (parse_server + launch_plan, Linux, no nvidia-smi / sysfs): the detected figure reaches the placement
import launch_plan_test as lpt
mc.say = lambda x, *k, **kw: said.append(x)
class Rocm(lpt.FakeMachine):
    def __init__(self, tmp, listing):
        super().__init__(tmp); self.lst = listing
    def nvidia_reports(self): return False
    def free_vram_bytes(self): return None
    def free_vram_source(self): return None
    def gpu_total_free_bytes(self): return None
    def list_devices(self, ls): return self.lst
    def list_devices_stdout(self, ls): return self.lst
fs = os.path.join(os.path.dirname(p), "ls12969"); open(fs, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\n"); os.chmod(fs, 0o755)
def launch(listing):
    mc._LS_BUILD.clear(); mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_RC.clear(); said.clear()
    a_, ex_, argv_ = mc.parse_server([p, "--llama-server", fs, "--ctx", "65536", "--ram", "24"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        pl = mc.launch_plan(a_, ex_, argv_, machine=Rocm(os.path.dirname(p), listing), quiet=True)
    return a_, pl, list(said)
a_, pl, s = launch(LIST)
n = int(pl.cmd[pl.cmd.index("--n-cpu-moe") + 1]) if "--n-cpu-moe" in pl.cmd else None
check(a_.vram == "15.77" and getattr(a_, "vram_from_list", False) and any("ROCm1" in x and "read from the server's --list-devices" in x for x in s), f"launch_plan: the figure {a_.vram} GiB comes from the ROCm list and its source is printed")
check(n == 0, f"launch_plan on the ROCm list: --n-cpu-moe {n} (synthetic 40-layer header on 24 GB RAM, forecast)")
a2, pl2, s2 = launch("Available devices:\n  ROCm1: AMD Radeon RX 9070 XT\n")
n2 = int(pl2.cmd[pl2.cmd.index("--n-cpu-moe") + 1]) if "--n-cpu-moe" in pl2.cmd else None
check(a2.vram is None and any("planning without GPU memory" in x for x in s2) and n2 in (40, 999),
      f"launch_plan on a row with no figure: reason printed, --n-cpu-moe {n2} = every expert layer on the CPU (40, or the launcher's 999 for all), given on the command (Codex a69f7901: all of them, not 'missing or >= 38')")
print("ALL PASSED" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)
# ==== end: launcher1537_rocm_test ====
# ==== case: launcher_small_test ====
#!/usr/bin/env python3
"""LAUNCHER-005: the small launcher fixes of the third audit that are still open, each on its own (A3-17, 20, 21, 22, 23, 25, 26, 27, 28). No model, no server.
   python3 tests/launcher_small_test.py"""
import json, os, sys, tempfile, time, types
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-small-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# A3-21: exit status of a signalled server
if os.name != "nt":
    check(mc.exit_status(-9) == 137 and mc.exit_status(-15) == 143 and mc.exit_status(0) == 0 and mc.exit_status(3) == 3 and mc.exit_status(None) is None,
          "exit status: -9 -> 137, -15 -> 143, others unchanged")

# A3-22 / LAUNCHER-005: MOE_CACHE_MAX_RAM_GB is read like the plugin's mcargs::parse_number (whole text, finite decimal, 0..1e9)
check(mc.leading_number("\v20\f") == "20" and mc.leading_number(" 1.5e1 ") == "1.5e1" and mc.leading_number(".5") == ".5" and mc.leading_number("20") == "20", "max-ram number: 1.5e1, .5, 20 are numbers")
for bad in ("GB", "", "0x10", "inf", "nan", "abc20", "20GB", "1e999", "-1", "1_0", "2e9", "\uff12\uff10", "\u0663"):
    try:
        mc.leading_number(bad); ok = False
    except ValueError:
        ok = True
    check(ok, f"max-ram number: {bad!r} is a typo (default cap), as in the plugin")
os.environ["MOE_CACHE_MAX_RAM_GB"] = "20"
check(mc.mem_cap() == 20e9, "mem_cap(): NJAE_MAX_RAM_GB=20 is 20 GB")
os.environ["MOE_CACHE_MAX_RAM_GB"] = "20GB"
check(mc.mem_cap() != 20e9, "mem_cap(): NJAE_MAX_RAM_GB=20GB is a typo and keeps the default cap, as in the plugin")
os.environ["MOE_CACHE_MAX_RAM_GB"] = "0.0"
check(mc.mem_cap() is None, "mem_cap(): 0 means no cap")
os.environ.pop("MOE_CACHE_MAX_RAM_GB")

# A3-23: the folder above the kit is not searched
for win in (False, True):
    mc.WINDOWS = win
    d = mc.llama_search_dirs()
    check(mc.HERE in d and os.path.dirname(mc.HERE) not in d, f"search folders ({'Windows' if win else 'Linux'}): the kit, not the folder above it")
mc.WINDOWS = os.name == "nt"

# A3-20: job handles of ended children are closed
class Child:
    def __init__(self, alive): self.alive = alive
    def poll(self): return None if self.alive else 0
jobs, closed = [(11, Child(False)), (12, Child(True)), (13, Child(False))], []
n = mc.prune_jobs(jobs, closed.append)
check(n == 2 and closed == [11, 13] and [j for j, _ in jobs] == [12], "jobs: handles of ended children are closed, the running one stays")
def boom(h): raise OSError("x")
jobs = [(1, Child(False))]
check(mc.prune_jobs(jobs, boom) == 1 and jobs == [], "jobs: a handle that cannot be closed is dropped without an error")

# A3-26: notes are written all at once
f = os.path.join(TMP, "server.id")
mc.write_text_atomic(f, "abc\n")
check(open(f).read() == "abc\n" and not [x for x in os.listdir(TMP) if x.endswith(".tmp")], "atomic note: written, no temp file left")
try:
    mc.write_text_atomic(os.path.join(TMP, "no-such-folder", "x"), "1")
    ok = False
except OSError:
    ok = True
check(ok and not [x for x in os.listdir(TMP) if x.endswith(".tmp")], "atomic note: a failing write raises and leaves no temp file")

# A3-27: expert_count read as a key
import launch_plan_test as lpt  # noqa: E402
m = os.path.join(TMP, "moe.gguf"); lpt.make_synthetic_model(m)
check(mc.header_has_experts(m), "check: a MoE header has expert_count (read as keys)")
open(os.path.join(TMP, "dense.gguf"), "wb").write(b"GGUF" + b"\0" * 64)
check(not mc.header_has_experts(os.path.join(TMP, "dense.gguf")) and not mc.header_has_experts(os.path.join(TMP, "missing.gguf")), "check: no experts / unreadable: False, no error")

# A3-28: stale .new.bin files
sd = os.path.join(TMP, "slots"); os.makedirs(sd)
old, new, keep = (os.path.join(sd, n) for n in ("t-s0.new.bin", "t-s1.new.bin", "t-s0.bin"))
for p_ in (old, new, keep):
    open(p_, "w").write("x")
os.utime(old, (time.time() - 600, time.time() - 600))
check(mc.clean_stale_saves(sd, "t") == 1 and not os.path.exists(old) and os.path.exists(new) and os.path.exists(keep),
      "stale saves: the old .new.bin goes; a recent one (a save in progress) and the real file stay")

# A3-25: learn does not start with a fixed 20 GB on a small machine
mc.mem_for_server = lambda ram: 9.3e9
check(mc.learn_default_ram() == "9.3", "learn: default --ram is what the machine can give (9.3 GB), not 20")
mc.mem_for_server = lambda ram: 64e9
check(mc.learn_default_ram() == "20.0", "learn: at most 20 GB")
mc.mem_for_server = lambda ram: None
check(mc.learn_default_ram() == "20", "learn: unknown memory keeps 20")

# A3-17: --leave-room says only what it did
import contextlib, io  # noqa: E402
class M(lpt.FakeMachine):
    def physical_cores(self): return 8
tmp2 = tempfile.mkdtemp(prefix="moe-lr-")
for f_ in ("llama-server", "libggml-moe-cache.so"):
    open(os.path.join(tmp2, f_), "w").close()
mc.CACHE_DIR = os.path.join(tmp2, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False
mc.default_llama_server = lambda refresh=False: os.path.join(tmp2, "llama-server")
def notes(*extra_args):
    a, ex, argv = mc.parse_server([m, "--llama-server", os.path.join(tmp2, "llama-server"), "--leave-room", "--no-pin", "--always-plugin", "--plan-json", *extra_args])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return [t for t, _ in mc.launch_plan(a, ex, argv, machine=M(tmp2), quiet=True).notes if "--leave-room" in t]
n1 = notes()
check(bool(n1) and "keeps 2 GB of GPU" not in n1[0] and "leaves 2 CPU cores free" not in n1[0], "leave-room: the first line no longer claims GPU memory and cores before they are decided")
check(any("CPU cores left free" in t for t in n1), f"leave-room: cores are reported when -t was set ({n1})")
def plan_env(*extra_args):
    a, ex, argv = mc.parse_server([m, "--llama-server", os.path.join(tmp2, "llama-server"), "--no-pin", "--always-plugin", "--plan-json", *extra_args])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return dict(mc.launch_plan(a, ex, argv, machine=M(tmp2), quiet=True).env)
check("MOE_CACHE_SCHED_TUNING" not in plan_env(), "the scheduling tuning is gone: nothing is set by default")
def refused(*extra_args):
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            a, ex, argv = mc.parse_server([m, "--llama-server", os.path.join(tmp2, "llama-server"), *extra_args])
        return "--no-sched-tuning" not in (ex or []) and "--no-sched-tuning" not in (argv or [])
    except SystemExit:
        return True
check(refused("--no-sched-tuning"), "WINDOWS-888: --no-sched-tuning is no longer an option of the launcher (not accepted silently)")
n2 = notes("--", "-t", "4")
check(not any("CPU cores left free" in t for t in n2), "leave-room: with your own -t no cores claim")
# CACHE-181: the loading line names the size and a seconds range; a missing file still gives a line
lf = os.path.join(tmp2, "m.gguf")
with open(lf, "wb") as fh:
    sparsefile.truncate(fh, 6_000_000_000)
ll = mc.loading_line(lf)
check("loading 6.0 GB" in ll and "about 2-12 s" in ll and "assumed 0.5-3 GB/s, not measured" in ll, f"loading line: size and range, labelled assumed ({ll})")
check("size unknown" in mc.loading_line(os.path.join(tmp2, "none.gguf")), "loading line: missing file gives a line, no crash")
# LAUNCHER-1758: a hard disk gets its own range; SSD / unknown keep today's text; a share or a memory-served figure is no drive figure
lh = mc.loading_line(lf, "HDD")
check("hard disk" in lh and "about 30-75 s" in lh and "assumed 0.08-0.2 GB/s, not measured" in lh, f"loading line: hard disk range, labelled assumed ({lh})")
_ls = mc.loading_line(lf, "SSD")
check("about 2-12 s" in _ls and "not known" not in _ls and "about 2-12 s" in ll and "the range assumes an SSD" in ll, "loading line: SSD keeps the range; an unknown kind says the range assumes an SSD")
_lp = mc.loading_line(lf, None, "share")
check("network share" in _lp and "no estimate" in _lp and " s on a cold start" not in _lp, f"loading line: a share gets no SSD range ({_lp})")
_lm = mc.loading_line(lf, None, "memory")
check("about 2-12 s" in _lm and "assumes an SSD" not in _lm, "loading line: a file in memory keeps the range and does not say it assumes an SSD")
check(mc.drive_fs_class("/dev/shm/x", "tmpfs /dev/shm tmpfs rw 0 0\n")[0] == "memory" and mc.drive_fs_class("/mnt/n/x", "s:/m /mnt/n nfs4 rw 0 0\n")[0] == "share" if not mc.WINDOWS else True, "drive_fs_class: tmpfs is memory, NFS is a share")
check(mc.drive_fs_class("R:\\x", remote="a RAM disk (memory)")[0] == "memory" and mc.drive_fs_class("D:\\x", remote="a network share")[0] == "share", "drive_fs_class: Windows RAM disk and network drive")
if not mc.WINDOWS:          # realpath puts a drive letter in front on Windows; the Windows side is tests/drive_fs_win_test.py
    _mt = "/dev/nvme0n1p2 / ext4 rw 0 0\nserver:/m /mnt/nas nfs4 rw 0 0\n/dev/sdb1 /mnt/my\\040disk ext4 rw 0 0\ntmpfs /dev/shm tmpfs rw 0 0\n"
    check(mc.fstype_of("/mnt/nas/models/x.gguf", _mt) == "nfs4" and mc.fstype_of("/home/a/x.gguf", _mt) == "ext4", "fstype_of: the longest mount holds the path")
    import moe_cache_pick as _pk
    check(_pk.mount_source("/mnt/nas/m/x.gguf", _mt) == ("server:/m", "/mnt/nas") and not _pk.mount_source("/mnt/nas/m/x.gguf", _mt)[0].startswith("/dev/"),
          "mount_source: an NFS file is on the NFS mount (so disk_kind says unknown), not on the root drive")
    _mt4 = "/dev/nvme0n1p2 / ext4 rw 0 0\n/home/a/.Private /home/a ecryptfs rw 0 0\nserver:/m /mnt/nas nfs4 rw 0 0\n"
    check(_pk.device_for("/mnt/nas/x", _mt4) is None, "device_for: an NFS file has no drive (not the root drive)")
    check(_pk.device_for("/home/a/x", _mt4) == "/dev/nvme0n1p2", "device_for: an ecryptfs home still resolves to the drive under it (no regression)")
    check(_pk.device_for("/srv/x", _mt4) == "/dev/nvme0n1p2" and _pk.device_for("/dev/shm/x", "tmpfs /dev/shm tmpfs rw 0 0\n") is None, "device_for: a plain path, and memory")
    check(_pk.mount_source("/home/a/x", _mt) == ("/dev/nvme0n1p2", "/") and _pk.mount_source("/mnt/my disk/x", _mt) == ("/dev/sdb1", "/mnt/my disk"), "mount_source: a drive path gets its own /dev source")
    check(mc.fstype_of("/mnt/my disk/x.gguf", _mt) == "ext4", "fstype_of: a space in the mount point (\\040) is read")
    _mt2 = "/dev/sdc1 /mnt/a\\134b ext4 rw 0 0\n/dev/sdd1 /mnt/t\\011ab xfs rw 0 0\n"
    check(mc.fstype_of("/mnt/a\\b/x", _mt2) == "ext4" and mc.fstype_of("/mnt/t\tab/x", _mt2) == "xfs", "fstype_of: backslash and tab escapes in a mount point are read")
    _mt3 = "systemd-1 /mnt/nas autofs rw 0 0\nserver:/m /mnt/nas nfs4 rw 0 0\n"
    check(mc.fstype_of("/mnt/nas/x", _mt3) == "nfs4", "fstype_of: an automount line before the real mount: the real one wins")
    check("network share" in (mc.drive_fs_problem("/mnt/nas/x.gguf", mounts_text=_mt) or ""), "drive_fs_problem: an NFS file is no drive (no read needed)")
    check("automount" in (mc.drive_fs_problem("/mnt/nas/x.gguf", mounts_text="systemd-1 /mnt/nas autofs rw 0 0\n") or ""), "drive_fs_problem: a mount that is still an automount point")
    check(mc.drive_fs_problem("/home/a/x.gguf", 3.2, mounts_text=_mt) is None, "drive_fs_problem: a normal drive figure passes")
    check("memory" in (mc.drive_fs_problem("/home/a/x.gguf", 40.0, mounts_text=_mt) or ""), "drive_fs_problem: 40 GB/s is taken as memory (assumed bar)")
    check("memory" in (mc.drive_fs_problem("/dev/shm/x.gguf", mounts_text=_mt) or ""), "drive_fs_problem: tmpfs")
check("network share" in (mc.drive_fs_problem("D:\\m.gguf", 1.0, remote="a network share") or ""), "drive_fs_problem: a Windows network drive")
check("in memory" in (mc.drive_fs_problem("R:\\m.gguf", 1.0, remote="a RAM disk (memory)") or ""), "drive_fs_problem: a Windows RAM disk")
# LAUNCHER-1760 / critic 2febfc85 L6: a corrupt drive-kind.json (a huge integer timestamp) is a cache miss that is rewritten, not a None for ever
import ntpath, json as _json
import moe_cache_pick as _pk          # also on Windows, where the Linux-only block above does not run (critic c5a14244 L1)
_w, _sd, _cd, _dk0, _ab = mc.WINDOWS, mc.os.path.splitdrive, mc.CACHE_DIR, _pk.disk_kind, mc.os.path.abspath
try:
    mc.WINDOWS, mc.os.path.splitdrive, mc.CACHE_DIR, mc.os.path.abspath = True, ntpath.splitdrive, os.path.join(tmp2, "dk-cache"), (lambda p: p)      # a Windows path on Linux: abspath would add the cwd
    os.makedirs(mc.CACHE_DIR, exist_ok=True)
    open(os.path.join(mc.CACHE_DIR, "drive-kind.json"), "w").write('{"C": {"kind": "SSD", "t": ' + "9" * 400 + '}}')
    _pk.disk_kind = lambda p: "HDD"
    check(mc.cached_disk_kind("C:\\m.gguf") == "HDD", "cached_disk_kind: an OverflowError timestamp is a miss, the found kind is returned")
    check(_json.load(open(os.path.join(mc.CACHE_DIR, "drive-kind.json")))["C"]["kind"] == "HDD", "cached_disk_kind: the corrupt entry is rewritten")
    open(os.path.join(mc.CACHE_DIR, "drive-kind.json"), "w").write("[" * 100000)          # critic c5a14244 L2: json raises RecursionError
    check(mc.cached_disk_kind("C:\\m.gguf") == "HDD" and _json.load(open(os.path.join(mc.CACHE_DIR, "drive-kind.json")))["C"]["kind"] == "HDD", "cached_disk_kind: a deeply nested cache file is a miss, rewritten")
finally:
    mc.WINDOWS, mc.os.path.splitdrive, mc.CACHE_DIR, _pk.disk_kind, mc.os.path.abspath = _w, _sd, _cd, _dk0, _ab
# critic c5a14244 L3: a share has no block device: disk_kind says None and never looks for queue/rotational in the current folder
if not mc.WINDOWS and os.path.isdir("/dev/shm"):
    _qd = os.path.join(tmp2, "qcwd"); os.makedirs(os.path.join(_qd, "queue"), exist_ok=True)
    open(os.path.join(_qd, "queue", "rotational"), "w").write("1")
    _shm = os.path.join("/dev/shm", f"moe-dk-{os.getpid()}.gguf"); open(_shm, "w").close()
    _cwd0, _dv0 = os.getcwd(), _pk.device_for
    try:
        os.chdir(_qd); _pk.device_for = lambda p, t: None
        check(_pk.disk_kind(_shm) is None, "disk_kind: no block device (a share) gives None, not the kind of a queue/ folder in the current directory")
    finally:
        os.chdir(_cwd0); _pk.device_for = _dv0; os.remove(_shm)
check(mc.drive_fs_problem("/x.gguf", None, mounts_text="") is None, "drive_fs_problem: unknown mounts and no figure give None")
# DOCS-047: the --fast help gives the PC figure beside the laptop figure
check("0.0120 on our test PC" in mc.SERVER_HELP, "--fast help quotes the PC KL value")
# DOCS-058 item 19: the registry name and the listed name need not match exactly
D = {"AMD Radeon(TM) RX 9070 XT": 16 << 30, "AMD Radeon(TM) Graphics": 512 << 20}
check(mc.dedicated_for("AMD Radeon(TM) RX 9070 XT", D) == 16 << 30, "dedicated VRAM: exact name")
check(mc.dedicated_for("AMD Radeon RX 9070 XT (RADV GFX1201)", D) == 16 << 30, "dedicated VRAM: listed name has no (TM) and a driver suffix")
check(mc.dedicated_for("NVIDIA GeForce RTX 4090", D) == -1, "dedicated VRAM: unknown adapter -1")
# LAUNCHER-2012: a contained name is the same adapter only when the words left over are no model words; another card of the family is never used
def _ded(name, d):
    mc._SAID_ONCE.clear()
    with contextlib.redirect_stderr(io.StringIO()) as e:
        return mc.dedicated_for(name, d), e.getvalue()
PC_REG = {"NVIDIA GeForce RTX 4060 Laptop GPU": 8585740288, "AMD Radeon(TM) Graphics": 536870912, "AMD Radeon RX 9070 XT": 17095983104}
for nm, want, line in (("AMD Radeon RX 9070 XT (RADV GFX1201)", 17095983104, ""), ("AMD Radeon Graphics", 536870912, ""), ("NVIDIA GeForce RTX 4060", -1, "only other cards (NVIDIA GeForce RTX 4060 Laptop GPU)"),
                       ("NVIDIA GeForce RTX 4060 Laptop GPU", 8585740288, ""),
                       ("AMD Radeon RX 9070", -1, "only other cards (AMD Radeon RX 9070 XT)")):
    got, said = _ded(nm, PC_REG)
    check(got == want and (line in said if line else said == ""), f"dedicated VRAM on the PC's registry (a stale RTX 4060 Laptop GPU entry): {nm!r} -> {got}, {said!r}")
for nm, d, want, line, why in (("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Ti": 16 << 30}, -1, "only other cards", "a Ti entry is another card (was 16 GiB)"),
                               ("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Ti": 16 << 30, "NVIDIA GeForce RTX 4060": 8 << 30}, 8 << 30, "", "the exact name beside a Ti"),
                               ("NVIDIA GeForce RTX 3060", {"NVIDIA GeForce RTX 3060 8GB": 8 << 30}, -1, "only other cards", "a size word is another card"),
                               ("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Laptop GPU": 8 << 30, "NVIDIA GeForce RTX 4060 Max-Q": 6 << 30}, -1,
                                "only other cards", "laptop entries never answer for a desktop listing (LAUNCHER-2015)"),
                               ("NVIDIA GeForce RTX 3080", {"NVIDIA GeForce RTX 3080 Laptop GPU": 16 << 30}, -1, "only other cards",
                                "a stale laptop entry is not the desktop card (LAUNCHER-2015; was 16 GiB for a 10 GiB card)"),
                               ("NVIDIA GeForce RTX 3080 Laptop GPU", {"NVIDIA GeForce RTX 3080": 10 << 30}, -1, "only other cards",
                                "a desktop entry is not the laptop card (LAUNCHER-2015; an 8 GiB laptop 3080 read 10)"),
                               ("NVIDIA GeForce RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop": 8 << 30}, 8 << 30, "", "both laptop parts: the same adapter"),
                               ("Intel Arc 140V", {"Intel Arc 140V GPU (16GB)": 16 << 30}, 16 << 30, "", "a GPU word on one side only (critic-2 on 2015)"),
                               ("Intel Arc 140V GPU (16GB)", {"Intel Arc 140V": 16 << 30}, 16 << 30, "", "a GPU word on one side only, the other way"),
                               ("Qualcomm Adreno 750", {"Qualcomm Adreno(TM) 750 GPU": 4 << 30}, 4 << 30, "", "a GPU word on one side only (critic-2 on 2015)"),
                               ("Qualcomm Adreno(TM) 750 GPU", {"Qualcomm Adreno 750": 4 << 30}, 4 << 30, "", "a GPU word on one side only, the other way"),
                               ("Qualcomm Snapdragon X1-85", {"Qualcomm Snapdragon X1-85 GPU": 4 << 30}, 4 << 30, "", "a GPU word on one side only (critic-2 on 2015)"),
                               ("Qualcomm Snapdragon X1-85 GPU", {"Qualcomm Snapdragon X1-85": 4 << 30}, 4 << 30, "", "a GPU word on one side only, the other way"),
                               ("AMD Radeon RX 7900 XTX", {"AMD Radeon RX 7900 XTX GPU": 24 << 30}, 24 << 30, "", "a GPU word on one side only (critic-2 on 2015)"),
                               ("AMD Radeon RX 7900 XTX GPU", {"AMD Radeon RX 7900 XTX": 24 << 30}, 24 << 30, "", "a GPU word on one side only, the other way"),
                               ("Adreno (TM) 750", {"Qualcomm(R) Adreno(TM) 750 GPU": 4 << 30}, 4 << 30, "", "a Qualcomm word on one side only (critic-2 on 2015)"),
                               ("Qualcomm(R) Adreno(TM) 750 GPU", {"Adreno (TM) 750": 4 << 30}, 4 << 30, "", "a Qualcomm word on one side only, the other way"),
                               ("NVIDIA GeForce RTX 4060", {"Microsoft Basic Render Driver": 0}, -1, "", "the software adapter never answers for a real card (LAUNCHER-2018)"),
                               ("AMD Radeon Graphics", {"Microsoft Basic Render Driver": 0}, -1, "", "the software adapter never answers for an iGPU (LAUNCHER-2018)"),
                               ("NVIDIA GeForce RTX 4060", {"Microsoft Basic Render Driver": 0, "NVIDIA GeForce RTX 4060": 8 << 30}, 8 << 30, "", "the real entry beside the software adapter (LAUNCHER-2018)"),
                               ("Apple M2", {"Apple M2 GPU": 4 << 30}, 4 << 30, "", "an Apple vendor word (LAUNCHER-2018)"),
                               ("RTX 4060", {"NVIDIA GeForce RTX 4060": 8 << 30, "GeForce RTX 4060": 6 << 30}, 8 << 30, "", "two stale spellings of one card read the larger (decided) (LAUNCHER-2018)"),
                               ("RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop GPU": 8 << 30, "GeForce RTX 4060 Laptop GPU": 6 << 30}, 8 << 30, "", "two stale spellings of one laptop card read the larger (decided) (LAUNCHER-2018)"),
                               ("NVIDIA GeForce RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop GPU Max-Q": 8 << 30, "NVIDIA GeForce RTX 4060 Laptop GPU Mobile": 6 << 30}, -1,
                                "laptop entries with different sizes", "a laptop listing with two laptop entries of different sizes"),
                               ("NVIDIA GeForce RTX 4060 Super", {"NVIDIA GeForce RTX 4060": 8 << 30}, -1, "only other cards", "the listed name has the model word"),
                               ("Intel® Arc™ A770", {"Intel(R) Arc(TM) A770 Graphics": 16 << 30}, 16 << 30, "", "a Graphics suffix is the same adapter"),
                               ("AMD Radeon RX 7900 XT", {"AMD Radeon RX 7900 XTX": 24 << 30}, -1, "only other cards", "XT is not a part of XTX (whole words; was 24 GiB)"),
                               ("AMD Radeon RX 7900 XTX", {"AMD Radeon RX 7900 XT": 20 << 30}, -1, "only other cards", "XTX is not XT plus a letter (was 20 GiB)"),
                               ("AMD Radeon RX 6800", {"AMD Radeon RX 6800M": 12 << 30}, -1, "only other cards", "6800 is not a part of 6800M (was 12 GiB)"),
                               ("AMD Radeon RX 6800M", {"AMD Radeon RX 6800": 16 << 30}, -1, "only other cards", "6800M is not 6800 plus a letter (was 16 GiB)"),
                               ("NVIDIA GeForce RTX 4070", {"NVIDIA GeForce RTX 4070S": 12 << 30}, -1, "only other cards", "a model letter glued to the number is another card"),
                               ("NVIDIA GeForce RTX 4070S", {"NVIDIA GeForce RTX 4070": 12 << 30}, -1, "only other cards", "the listed name has the glued letter"),
                               ("NVIDIA RTX 4000", {"NVIDIA RTX 4000 Ada": 20 << 30}, -1, "only other cards", "an Ada entry is another card (LAUNCHER-2014; was 20 GiB)"),
                               ("NVIDIA RTX 4000 Ada", {"NVIDIA RTX 4000": 8 << 30}, -1, "only other cards", "the listed Ada card against the older RTX 4000"),
                               ("NVIDIA RTX 6000", {"NVIDIA RTX 6000 Ada Generation": 48 << 30}, -1, "only other cards", "an Ada Generation entry (was 48 GiB)"),
                               ("NVIDIA RTX 6000 Ada Generation", {"NVIDIA RTX 6000": 24 << 30}, -1, "only other cards", "the listed Ada Generation card"),
                               ("NVIDIA RTX PRO 4000 Blackwell", {"NVIDIA RTX PRO 4000": 24 << 30}, -1, "only other cards", "a Blackwell word"),
                               ("AMD Radeon RX 7600", {"AMD Radeon RX 7600 Series": 8 << 30}, 8 << 30, "", "a Series suffix is the same adapter"),
                               ("Radeon RX 7800 XT", {"AMD Radeon RX 7800 XT": 16 << 30}, 16 << 30, "", "a vendor word one name leaves out (critic-2 on 2014)"),
                               ("AMD Radeon RX 7800 XT", {"Radeon RX 7800 XT": 16 << 30}, 16 << 30, "", "a vendor word one name leaves out, the other way"),
                               ("GeForce RTX 4090", {"NVIDIA GeForce RTX 4090": 24 << 30}, 24 << 30, "", "a vendor word one name leaves out (critic-2 on 2014)"),
                               ("NVIDIA GeForce RTX 4090", {"GeForce RTX 4090": 24 << 30}, 24 << 30, "", "a vendor word one name leaves out, the other way"),
                               ("RTX A4000", {"NVIDIA RTX A4000": 16 << 30}, 16 << 30, "", "a vendor word one name leaves out (critic-2 on 2014)"),
                               ("NVIDIA RTX A4000", {"RTX A4000": 16 << 30}, 16 << 30, "", "a vendor word one name leaves out, the other way")):
    got, said = _ded(nm, d)
    check(got == want and (line in said if line else said == ""), f"dedicated VRAM: {why}: {got}, {said!r}")
lst = "Available devices:\n  Vulkan0: AMD Radeon Graphics (2048 MiB, 2000 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
mc.win_dedicated_vram = lambda: D
check(mc.pick_gpu_full(lst)[1] == "AMD Radeon RX 9070 XT", "the discrete card wins although the registry spells its name differently")
check(mc.dedicated_vram_of("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", D) == 512 << 20 and mc.dedicated_vram_of("NVIDIA GeForce RTX 4090", D) is None and mc.dedicated_vram_of("x", None) is None,
      "dedicated_vram_of: the fuzzy match, None when the adapter is not in the registry list")
# the launcher's GPU stage (LAUNCHER-991 review): an integrated GPU listed under a name the registry spells differently is planned without VRAM, not with its shared RAM
class _M:
    windows = True
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (16000 MiB, 15000 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", 15000, 16000)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon(TM) Graphics": 512 << 20}
import types as _t
_a = _t.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None)
_said = []; _sv = mc.say; mc.say = lambda t, err=False: _said.append(t)
try:
    mc.gpu_stage(_a, "llama-server", True, _M())
finally:
    mc.say = _sv
check(_a.vram is None and any("is integrated" in x for x in _said), f"gpu_stage: the iGPU under a different adapter name is recognised: planned without VRAM (a.vram {_a.vram!r})")
# ENGINE-029 (critic BR-16): two threads asking for a plan at once load planner/plan.py once (a lock around the module cache)
import threading
_pd = os.path.join(TMP, "fakehere"); os.makedirs(os.path.join(_pd, "planner"))
open(os.path.join(_pd, "planner", "plan.py"), "w").write("import time, builtins\nbuiltins._PLAN_LOADS = getattr(builtins, '_PLAN_LOADS', 0) + 1\ntime.sleep(0.3)\ndef plan_info(model, ctx=None, ram_gib=None, vram_gib=None):\n    return {'ok': 1}\n")
_oh, _om = mc.HERE, list(mc._PLAN_MODULE)
mc.HERE = _pd; del mc._PLAN_MODULE[:]
try:
    _ts = [threading.Thread(target=mc.planner_answer, args=("m", 4096)) for _ in range(6)]
    [t_.start() for t_ in _ts]; [t_.join() for t_ in _ts]
    import builtins
    _loads = getattr(builtins, "_PLAN_LOADS", 0)
finally:
    mc.HERE = _oh; mc._PLAN_MODULE[:] = _om
check(_loads == 1, f"ENGINE-029: six threads asking for a plan at once load plan.py once (loads {_loads})")
# WINDOWS-023: QuickEdit off (a fake kernel32: the mode word is read, QuickEdit cleared, EXTENDED_FLAGS set)
import ctypes
class _K:
    def __init__(self, mode, console=True): self.mode, self.console, self.set = mode, console, None
    def GetStdHandle(self, n): return 7
    def GetConsoleMode(self, h, ref):
        if not self.console: return 0
        ctypes.cast(ref, ctypes.POINTER(ctypes.c_uint32))[0] = self.mode; return 1
    def SetConsoleMode(self, h, m): self.set = m; return 1
_k = _K(0x01F7); _r = mc.win_console_no_quickedit(_k)
check(_r is True and _k.set is not None and not _k.set & 0x0040 and _k.set & 0x0080 and (_k.set & 0x0137) == (0x01F7 & 0x0137), f"WINDOWS-023: QuickEdit is cleared and EXTENDED_FLAGS set, the other bits stay ({hex(_k.set or 0)})")
_u = mc._QE_UNDO.pop(); _u()
check(_k.set == 0x01F7, f"WINDOWS-023: the old console mode is put back when njae ends ({hex(_k.set or 0)})")
_k = _K(0x01F7); os.environ["MOE_CACHE_QUICKEDIT"] = "1"
check(mc.win_console_no_quickedit(_k) is False and _k.set is None, "WINDOWS-023: NJAE_QUICKEDIT=1 leaves the console mode alone")
del os.environ["MOE_CACHE_QUICKEDIT"]
_k = _K(0x0137); check(mc.win_console_no_quickedit(_k) is False and _k.set is None, "WINDOWS-023: already off: nothing written")
_k = _K(0x01F7, console=False); check(mc.win_console_no_quickedit(_k) is False and _k.set is None, "WINDOWS-023: input is not a console (service, pipe): nothing written")
sys.exit(1 if fails else 0)
# ==== end: launcher_small_test ====
# ==== case: switch_wiring_test ====
#!/usr/bin/env python3
"""TEST-698 (bugrows, 2026-12-13): wiring test for the off-by-default switches that had no test at all, and for the Windows crash reporter.
Like tests/guard_wiring_test.py it reads the real sources, so it cannot run the Windows handler or a GPU fault; what it proves is that
  1. each of these 15 switches is read through mcenv::env_on(), the plugin's one switch parser (unset, blank, 0 / off / false / no = off; LAUNCHER-1464), never through a bare
     getenv(...) != nullptr, which would turn MOE_CACHE_X=0 ON, and that configuration.md lists it as off by default;
  2. MOE_CACHE_TRACE_IDS (a file path: read only through plat::env_utf8, off when unset) and MOE_CACHE_FAULT_EVERY only fires for N > 0 (atoi; unset, 0 and text are off) and the injected failure sits at the read path's one job point;
  3. the Windows crash reporter is installed only when the cache is on, passes every exception on unchanged (the vectored handler returns EXCEPTION_CONTINUE_SEARCH, the unhandled
     filter chains the previous filter), is taken down with the state (WINDOWS-081), writes with WriteFile (no stdio in a crashing thread) and reports only the first crash;
  4. MOE_CACHE_POLICY=classlru is read once, defaults to the plain LRU and the class lists are used only when it is on.
Each check is proved able to fail: the same deletion is applied to an in-memory copy and must be reported.
   python3 tests/switch_wiring_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()
def code(t):
    return re.sub(r"//[^\n]*", "", t)

SWITCHES = ["E1_TIMES", "EXEC_FUSE_ANY", "EXEC_TIMES", "GPU_BALANCE", "GPU_ENSURE_STATS", "GPU_EVENTS", "GPU_INTERLEAVE", "GPU_OVERLAP", "GPU_RES_FIRST",
            "GPU_SHARE_UP", "GPU_SPLIT_ADAPT", "HYBRID_COMPACT", "TRACE", "TRACE_PROMPT", "VRAM_LINE"]

def src_all():
    out = {}
    for d in ("src",):
        for f in sorted(os.listdir(os.path.join(HERE, d))):
            if f.endswith((".inl", ".h", ".cpp")):
                out[f"{d}/{f}"] = code(read(f"{d}/{f}"))
    return out

def check_switches(srcs, doc):
    p = []
    for n in SWITCHES:
        name = f"MOE_CACHE_{n}"
        reads = [(f, m.start()) for f, t in srcs.items() for m in re.finditer(r'"%s"' % name, t)]
        if not reads:
            p.append(f"{name} is not read anywhere any more")
            continue
        for f, i in reads:
            line = srcs[f][srcs[f].rfind("\n", 0, i) + 1: srcs[f].find("\n", i)]
            if "env_on(" not in line and "{ \"%s\"" % name not in line:          # the table row in mc_exec.inl lists the name with its default (false)
                p.append(f"{name} in {f} is not read through mcenv::env_on: {line.strip()[:100]}")
        if not re.search(r"\|\s*`%s(=[^`]*)?`[^|]*\|[^|]*\|\s*(off|0)\b" % name.replace("MOE_CACHE_", "NJAE_"), doc):      # the doc names it NJAE_X (RELEASE-1853); the code still reads MOE_CACHE_X
            p.append(f"{name}: docs/reference/configuration.md does not list it as off by default")
    return p

def check_rb_rows(srcs, doc):
    """ENGINE-2062 (agy Codex #12): NJAE_GPU_RB_ROWS takes 1 | auto now, so it is parsed by hand, but its on words still go through
    mcenv::flag_value (0 / off / false / no = off, never a bare getenv != nullptr) and the docs list it as off by default"""
    p = []
    t = srcs.get("src/mc_backend.inl", "")
    i = t.find('njae_getenv("MOE_CACHE_GPU_RB_ROWS")')
    blk = t[i:i + 700] if i >= 0 else ""
    if i < 0:
        p.append("NJAE_GPU_RB_ROWS is not read in src/mc_backend.inl any more")
    elif 'mcenv::flag_value(' not in blk or 's == "auto"' not in blk or "if (!v || !*v) { return 0; }" not in blk:
        p.append("NJAE_GPU_RB_ROWS: unset / blank is not off, or its on words do not go through mcenv::flag_value")
    if not re.search(r"\|\s*`NJAE_GPU_RB_ROWS(=[^`]*)?`[^|]*\|[^|]*\|\s*(off|0)\b", doc):
        p.append("NJAE_GPU_RB_ROWS: docs/reference/configuration.md does not list it as off by default")
    return p

def check_fault_every(state, io):
    p = []
    if not re.search(r'if \(plat::env_utf8\("MOE_CACHE_TRACE_IDS", trace_path\)\)', state):
        p.append("NJAE_TRACE_IDS is no longer read only when set (plat::env_utf8)")
    if not re.search(r'njae_getenv\("MOE_CACHE_FAULT_EVERY"\)\)\s*\{\s*fault_every = atoi\(v\);', state):
        p.append("NJAE_FAULT_EVERY is no longer read as fault_every = atoi(v)")
    if "fault_every > 0 &&" not in io or "% (uint64_t) fault_every" not in io:
        p.append("the read path no longer fires only for fault_every > 0, every Nth read")
    return p

def check_crash(state):
    p = []
    c = code(state)
    if not re.search(r"if \(cache_on\) \{\s*install_crash_report\(this\);", c):
        p.append("install_crash_report is no longer called only when the cache is on")
    veh = re.search(r"LONG WINAPI crash_veh\(.*?\n\}", c, re.S)
    if not veh or "crash_report(ep, true)" not in veh.group(0) or "return EXCEPTION_CONTINUE_SEARCH;" not in veh.group(0):
        p.append("the vectored handler no longer reports (experts only) and passes the exception on")
    flt = re.search(r"LONG WINAPI crash_filter\(.*?\n\}", c, re.S)
    if not flt or "crash_report(ep, false)" not in flt.group(0) or "g_prev_filter(ep)" not in flt.group(0):
        p.append("the unhandled-exception filter no longer chains the previous filter")
    rem = re.search(r"void remove_crash_report\(\) \{.*?\n\}", c, re.S)
    if not rem or "g_crash_state = nullptr" not in rem.group(0) or "RemoveVectoredExceptionHandler" not in rem.group(0) or "SetUnhandledExceptionFilter(g_prev_filter)" not in rem.group(0):
        p.append("remove_crash_report no longer takes the handlers down with the state (WINDOWS-081)")
    rep = re.search(r"bool crash_report\(.*?\n\}", c, re.S)
    if not rep or "g_crash_said.exchange(1)" not in rep.group(0) or "WriteFile(GetStdHandle(STD_ERROR_HANDLE)" not in rep.group(0) or "njae: crash: access violation" not in rep.group(0):
        p.append("crash_report no longer says only the first crash, with WriteFile, in the documented words")
    if "remove_crash_report();" not in c:
        p.append("remove_crash_report is never called")
    return p

def check_classlru(state_all):
    p = []
    pol, lru = state_all["src/mc_state_policy.h"], state_all["src/mc_state_lru.inl"]
    if not re.search(r"bool\s+classlru\s*=\s*false;", pol):
        p.append("classlru no longer defaults to false (the plain LRU)")
    if "if (classlru) {" not in lru:
        p.append("the class lists are no longer used only when classlru is on")
    if not any('"MOE_CACHE_POLICY"' in t for t in state_all.values()):
        p.append("NJAE_POLICY is not read any more")
    return p

srcs = src_all()
doc = read("docs/reference/configuration.md")
fails = 0
def expect_ok(name, problems):
    global fails
    if problems:
        fails += 1
        print("FAIL:", name, problems)
    else:
        print("  ok  ", name)
def expect_fail(name, problems):
    global fails
    if not problems:
        fails += 1
        print("FAIL (the check cannot fail):", name)
    else:
        print("  ok  ", name, "- fails when broken")

expect_ok("15 switches: read through env_on and documented off", check_switches(srcs, doc))
expect_ok("GPU_RB_ROWS (1 | auto): blank is off, on words through mcenv::flag_value, documented off", check_rb_rows(srcs, doc))
_rb = dict(srcs); _rb["src/mc_backend.inl"] = srcs["src/mc_backend.inl"].replace("mcenv::flag_value(s.c_str(), false)", "(v != nullptr)")
expect_fail("GPU_RB_ROWS on words by a bare pointer check", check_rb_rows(_rb, doc))
expect_ok("MOE_CACHE_FAULT_EVERY", check_fault_every(srcs["src/mc_state.inl"], srcs["src/mc_state_io.inl"]))
expect_ok("Windows crash reporter", check_crash(read("src/mc_state.inl")))
expect_ok("MOE_CACHE_POLICY=classlru", check_classlru(srcs))

# the same checks on broken copies must complain
bad = dict(srcs); bad["src/mc_backend.inl"] = srcs["src/mc_backend.inl"].replace('mcenv::env_on("MOE_CACHE_GPU_BALANCE")', 'getenv("MOE_CACHE_GPU_BALANCE") != nullptr')
expect_fail("GPU_BALANCE read by a bare getenv", check_switches(bad, doc))
expect_fail("a switch documented as on", check_switches(srcs, doc.replace("`NJAE_GPU_EVENTS`", "`NJAE_GPU_EVENTS_X`")))
expect_fail("FAULT_EVERY fires for any value", check_fault_every(srcs["src/mc_state.inl"], srcs["src/mc_state_io.inl"].replace("fault_every > 0 &&", "")))
st = read("src/mc_state.inl")
expect_fail("crash veh swallows the exception", check_crash(st.replace("crash_report(ep, true);\n    return EXCEPTION_CONTINUE_SEARCH;", "crash_report(ep, true);\n    return EXCEPTION_CONTINUE_EXECUTION;")))
expect_fail("crash filter drops the previous filter", check_crash(st.replace("return g_prev_filter ? g_prev_filter(ep) : EXCEPTION_CONTINUE_SEARCH;", "return EXCEPTION_CONTINUE_SEARCH;")))
expect_fail("crash handlers stay after unload", check_crash(st.replace("RemoveVectoredExceptionHandler(g_crash_veh);", "")))
expect_fail("crash reporter installed without the cache", check_crash(st.replace("if (cache_on) {\n            install_crash_report(this);", "if (true) {\n            install_crash_report(this);")))
bad2 = dict(srcs); bad2["src/mc_state_policy.h"] = srcs["src/mc_state_policy.h"].replace("bool   classlru = false;", "bool   classlru = true;")
expect_fail("classlru on by default", check_classlru(bad2))

print("switch_wiring_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
# ==== end: switch_wiring_test ====
# ==== case: window_wiring_test ====
#!/usr/bin/env python3
"""PROMPT-1406: ordering in the split long-prompt block of src/mc_backend.inl (model-free, source level). With NJAE_GPU_STAGE / _OVERLAP the compute is handed over
with graph_compute_async, the result copy is queued behind it, the next part is prepared (next_window), and only then does sync_result() wait. The blocking
ggml_backend_graph_compute stays the path when the switches are off. The decision itself is tests/window_test.cpp."""
import os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
b = open(os.path.join(R, "src", "mc_backend.inl"), encoding="utf-8").read()
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
i = b.index("const bool async_c = ")
body = b[i:i + 9000]
check("(stage_env || overlap_env) && mcwin::async_compute(" in body[:300], "the async compute needs a switch AND the window decision (default path unchanged)")
t = body.index("async_c ? ggml_backend_graph_compute_async(c->gpu, g) : ggml_backend_graph_compute(c->gpu, g)")
check(t > 0, "one call site: async when the window exists, the blocking compute otherwise")
# in both read-back branches: the copy is queued, then the next part is prepared, then the wait
for name, start in (("rows branch", body.index("for (const auto & r : runs) {")), ("whole-result branch", body.index("ggml_backend_tensor_get_async(c->gpu, gout, rb, 0, out_bytes);"))):
    seg = body[start:start + 400]
    check(seg.index("next_window(ch)") < seg.index("sync_result()"), f"{name}: next_window(ch) runs before sync_result()")
g = body.index("ggml_backend_tensor_get_async(c->gpu, gout, rb, 0, out_bytes);")
check(body.index("ggml_backend_graph_compute_async") < g < body.index("next_window(ch);", g) < body.index("sync_result();", g), "compute handed over, then the result copy queued, then the next part prepared, then the wait")
check("if (!rb || seg_times) {\n            ggml_backend_synchronize(c->gpu);" in body, "no extra synchronize after the compute when the read-back is on (it is queued behind it)")
check("no overlap window for a split block" in body, "a switch that cannot apply says so once")
check("mcwin::backend_async(njae_getenv(\"GGML_VK_DISABLE_ASYNC\")" in b and ", async_be)" in body, "the window is off where the Vulkan backend runs graphs synchronously (GGML_VK_DISABLE_ASYNC, DG1)")
check("static const bool async_be" not in b, "the Vulkan async answer is asked per device, not cached from the first card (NJAE_GPU_DEV2)")
print(f"window wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: window_wiring_test ====
# ==== case: route_prune_weights_wiring_test ====
#!/usr/bin/env python3
"""ENGINE-2062 (the owner's 65931bc4 fix, rule 8): NJAE_ROUTE_PRUNE_* reads the router weights of a MoE group from the MUL that scales THAT group's
down-projection output (or its one bias step), in a host buffer; never from any F32 MUL of the right shape nearby. Source level, model-free; proved able to fail."""
import os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(R, "src", "mc_compute.inl"), encoding="utf-8").read()
def problems(t):
    p = []
    i = t.find("const ggml_tensor * w_tens = nullptr;")
    blk = t[i:i + 2600] if i >= 0 else ""
    if not blk:
        p.append("the router-weight search (w_tens) is gone")
        return p
    if "const ggml_tensor * grp_out = ggml_graph_node(cg, last_j);" not in blk:
        p.append("the search does not know the group's own down-projection output")
    if "nk->op == GGML_OP_MUL && from_group(nk->src[0])" not in blk:
        p.append("a MUL is taken without checking that it scales this group's output")
    if "x->src[0] == grp_out" not in blk:
        p.append("the one bias step (ADD / ADD_ID of the down output) is not followed")
    if "ggml_backend_buffer_is_host(nk->src[1]->buffer)" not in blk:
        p.append("a weight tensor outside a host buffer could be read on the CPU")
    return p
bad = 0
def expect(name, got, want_ok):
    global bad
    ok = (not got) if want_ok else bool(got)
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f" (got {got})")); bad += (not ok)
expect("route-prune weights come from this group's own MUL (host buffer)", problems(src), True)
expect("a MUL taken without the group check is reported", problems(src.replace("nk->op == GGML_OP_MUL && from_group(nk->src[0])", "nk->op == GGML_OP_MUL")), False)
expect("a lost bias step is reported", problems(src.replace("x->src[0] == grp_out", "false")), False)
print(f"route-prune weights wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: route_prune_weights_wiring_test ====
# ==== case: do_reads_serial_wiring_test ====
#!/usr/bin/env python3
"""ENGINE-2062 (critic-commit-1 on ba3205f2): do_reads() keeps per-call state (the thread-local io_uring ring, done_mask, the reader pool's run_parallel), so
two calls must never overlap. Its only callers are state_t::preload() (warm start) and flush_reads(), which only prepare_group() calls; both hold state_t::mu
for the whole call (preload: lock_guard; prepare_group: unique_lock, never unlocked). Source level, model-free; proved able to fail."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def src(n): return open(os.path.join(R, "src", n), encoding="utf-8").read()
def body(t, head):
    i = t.find(head)
    if i < 0: return ""
    j = t.find("\n    }\n", i)          # the member function ends at its 4-space closing brace
    return t[i:j]
def problems(files):
    p = []
    callers = sorted({(f, m.start()) for f, t in files.items() for m in re.finditer(r"(?<!void )\b(do_reads|flush_reads)\(", t)})
    names = {}
    for f, at in callers:
        t = files[f]
        fn = re.findall(r"\n    [\w:<>*& ]+? (\w+)\([^;{]*\)\s*\{", t[:at])
        names.setdefault(fn[-1] if fn else "?", []).append(f)
    if set(names) != {"preload", "flush_reads", "prepare_group"}:
        p.append("do_reads / flush_reads called from %s (only preload, flush_reads -> do_reads, prepare_group expected)" % sorted(names))
    pre = body(files["mc_state_profile.inl"], "void preload() {")
    if "std::lock_guard<std::mutex> lk(mu);" not in pre[:200]:
        p.append("preload() does not take state_t::mu first")
    pg = body(files["mc_state_lru.inl"], "size_t prepare_group(")
    if "std::unique_lock<std::mutex> lk(mu);" not in pg[:400]:
        p.append("prepare_group() does not take state_t::mu first")
    if re.search(r"\blk\.unlock\(\)", pg):
        p.append("prepare_group() unlocks state_t::mu, so a flush_reads inside it could overlap another do_reads")
    return p
files = {n: src(n) for n in ("mc_state_profile.inl", "mc_state_lru.inl", "mc_state_io.inl", "mc_compute.inl")}
bad = 0
def expect(name, got, want_ok):
    global bad
    ok = (not got) if want_ok else bool(got)
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f" (got {got})")); bad += (not ok)
expect("do_reads runs only under state_t::mu (preload, prepare_group -> flush_reads)", problems(files), True)
m = dict(files); m["mc_state_lru.inl"] = m["mc_state_lru.inl"].replace("        std::unique_lock<std::mutex> lk(mu);\n", "        std::unique_lock<std::mutex> lk(mu);\n        lk.unlock();\n", 1)
expect("an unlock inside prepare_group is reported", problems(m), False)
m = dict(files); m["mc_compute.inl"] = m["mc_compute.inl"] + "\n    void other_path() {\n        s.do_reads(jobs);\n    }\n"
expect("a new do_reads caller is reported", problems(m), False)
print(f"do_reads serial wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: do_reads_serial_wiring_test ====
# ==== case: registry_env_test ====
#!/usr/bin/env python3
"""DOCS-031 (bugrows, 2026-12-13): moe_cache.win_registry_env, the registry lookup of LLAMA_SERVER on Windows (user environment first, then the machine's, REG_EXPAND_SZ
expanded). llama_search_test replaces the function; this one runs the real function against a fake winreg module, so it also runs on Linux (WINDOWS is set for the test)."""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1; print("FAIL:", what)

STORE = {}
class K:
    def __init__(self, v): self.v = v
    def __enter__(self): return self
    def __exit__(self, *a): return False
fake = types.ModuleType("winreg"); fake.HKEY_CURRENT_USER = "HKCU"; fake.HKEY_LOCAL_MACHINE = "HKLM"
def OpenKey(root, sub):
    if (root, sub) not in STORE:
        raise OSError("no key")
    return K(STORE[(root, sub)])
def QueryValueEx(k, name):
    if name not in k.v:
        raise FileNotFoundError(name)
    return (k.v[name], 1)
fake.OpenKey, fake.QueryValueEx = OpenKey, QueryValueEx
sys.modules["winreg"] = fake
USER = ("HKCU", "Environment"); MACH = ("HKLM", r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")

mc.WINDOWS = False
check(mc.win_registry_env("LLAMA_SERVER") == [], "off Windows: nothing")
mc.WINDOWS = True
os.environ["SYSTEMDRIVE_FOR_TEST"] = "C:"
STORE[USER] = {"LLAMA_SERVER": r"%SYSTEMDRIVE_FOR_TEST%\llama\llama-server.exe"}
STORE[MACH] = {"LLAMA_SERVER": r"D:\machine\llama-server.exe", "EMPTY": "   "}
r = mc.win_registry_env("LLAMA_SERVER")
check([w for w, _ in r] == ["the user environment (registry)", "the machine environment (registry)"], f"user first, then machine: {r}")
check(r[0][1] == r"C:\llama\llama-server.exe", f"REG_EXPAND_SZ expanded from the process environment: {r[0][1]}")
check(mc.win_registry_env("EMPTY") == [] and mc.win_registry_env("NOT_THERE") == [], "a blank value and a missing name give nothing")
del STORE[USER]
check(mc.win_registry_env("LLAMA_SERVER") == [("the machine environment (registry)", r"D:\machine\llama-server.exe")], "a missing user key (OSError) is skipped, the machine's still read")
check(mc.expand_win_vars(r"%NOPE_NOT_SET%\x") == r"%NOPE_NOT_SET%\x", "an unknown %NAME% stays as it is")
del sys.modules["winreg"]
real_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else None
print("registry_env_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
# ==== end: registry_env_test ====
# ==== case: prefill622_wiring_test ====
#!/usr/bin/env python3
"""PREFILL-622 (rule 8, wiring test on the REAL sources; gpu_fallback_test.cpp only simulates the loop): after a caught GPU throw
  (1) the group loop of be_compute_run asks gpu_failed / gpu_blocks_off / gpu_retry_at BEFORE every gpu_segment_guarded call (no second try, no second log line,
      no second throw per group),
  (2) gpu_failed_cleanup synchronises the GPU and THEN frees every context in c->inflight and clears it (no context leaks per throw),
  (3) every graph context of a GPU block comes from ctx_new (it is tracked in c->inflight) and is released through ctx_free / ctx_keep; the only other
      ggml_init sites are the two documented non-block ones (the hybrid bank context, the held-upload context),
  (4) ctx_free removes the context from inflight before freeing it (a double free after a later throw is impossible).
The ggml_init scan covers src/mc_backend.inl and src/mc_hybrid.inl only (the layout probe in mc_common.inl:55 is not a GPU block context).
Each check is proven able to fail by applying a deletion to an in-memory copy of the source. NOT covered: a real Vulkan fault (needs a GPU run with NJAE_GPU_CATCH=2).
    python3 tests/prefill622_wiring_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()
def strip_comments(t):
    return re.sub(r"//[^\n]*", "", t)
def body(t, header):
    i = t.find(header)
    if i < 0:
        return ""
    j = t.find("\n}\n", i)
    return t[i:j + 3] if j > 0 else t[i:]

def check(compute, backend, hybrid):
    p = []
    c, b, h = strip_comments(compute), strip_comments(backend), strip_comments(hybrid)
    # (1) the loop that calls gpu_segment_guarded for each group
    k = c.find("gpu_segment_guarded(c, s, cg, gr.first")
    loop_head = c.rfind("for (const auto & gr : groups_found)", 0, k)
    if k < 0 or loop_head < 0:
        p.append("(1) the long-prompt group loop with gpu_segment_guarded(c, s, cg, gr.first ...) was not found")
    else:
        pre = c[loop_head:k]
        if not re.search(r"if \(c->gpu_failed \|\| s\.gpu_blocks_off \|\| s\.graphs\.load\(\) < c->gpu_retry_at\)\s*\{[^}]*continue;", pre, re.S):
            p.append("(1) the group loop no longer skips the GPU for the later groups after a throw (gpu_failed / gpu_blocks_off / gpu_retry_at, then continue)")
    # (2) the cleanup
    cl = body(c, "void gpu_failed_cleanup(")
    m = re.search(r"for \(ggml_context \* x : c->inflight\) \{\s*ggml_free\(x\);\s*\}\s*c->inflight\.clear\(\);", cl)
    if not m:
        p.append("(2) gpu_failed_cleanup no longer frees every context in c->inflight and clears it")
    elif "ggml_backend_synchronize(c->gpu)" not in cl[:m.start()]:
        p.append("(2) gpu_failed_cleanup frees the inflight contexts without synchronising the GPU first")
    # (3) contexts of a GPU block are tracked
    if "c->inflight.push_back(x)" not in body(b, "ggml_context * ctx_new(") :
        p.append("(3) ctx_new no longer tracks the context in c->inflight")
    bad = []
    for name, text in (("mc_backend.inl", b), ("mc_hybrid.inl", h)):
        for mm in re.finditer(r"ggml_init\(", text):
            line = text.count("\n", 0, mm.start()) + 1
            ctx_line = text[text.rfind("\n", 0, mm.start()) + 1:text.find("\n", mm.start())]
            if name == "mc_backend.inl" and "ggml_context * x = ggml_init(ip)" in ctx_line and text.rfind("ggml_context * ctx_new(", 0, mm.start()) > text.rfind("\n}\n", 0, mm.start()):
                continue                                   # inside ctx_new itself (the last function header before this line is ctx_new)
            if name == "mc_hybrid.inl" and "c->hb_ctx = ggml_init(ip)" in ctx_line:
                continue                                   # the hybrid bank's own context (freed by the bank teardown)
            if name == "mc_backend.inl" and "ggml_context * hc = ggml_init(hp)" in ctx_line:
                continue                                   # the held-upload context (kept in c->held, freed there)
            bad.append(f"{name}:{line}")
    if bad:
        p.append("(3) a new ggml_init site outside ctx_new would leak after a throw: " + ", ".join(bad))
    # (4) ctx_free
    cf = body(b, "void ctx_free(")
    kf, ff = cf.find("ctx_keep(c, x)"), cf.find("ggml_free(x)")
    if not cf or kf < 0 or ff < 0 or kf > ff:
        p.append("(4) ctx_free must remove the context from inflight (ctx_keep) before it frees it (both calls must be there, ctx_keep first)")
    return p

def mutate(src, old, new, what, which):
    assert old in src, what
    t = {"compute": read("src/mc_compute.inl"), "backend": read("src/mc_backend.inl"), "hybrid": read("src/mc_hybrid.inl")}
    t[which] = src.replace(old, new, 1)
    return check(t["compute"], t["backend"], t["hybrid"])

compute, backend, hybrid = read("src/mc_compute.inl"), read("src/mc_backend.inl"), read("src/mc_hybrid.inl")
bad = 0
def own(problems, n):
    """a mutant passes only if the check it targets reports it (a problem starting with the expected "(n)"), not just any check"""
    return any(x.startswith("(%s)" % n) for x in problems)

def ok(cond, what):
    global bad
    print(("ok   " if cond else "FAIL ") + what)
    bad += (not cond)

probs = check(compute, backend, hybrid)
ok(not probs, "the real sources pass every check" + ("" if not probs else ": " + "; ".join(probs)))
ok(own(mutate(compute, "if (c->gpu_failed || s.gpu_blocks_off || s.graphs.load() < c->gpu_retry_at) {", "if (false) {", "loop check", "compute"), 1), "mutant: the per-group skip removed -> (1) fails")
ok(own(mutate(compute, "    for (ggml_context * x : c->inflight) {", "    for (ggml_context * x : std::vector<ggml_context *>()) {", "inflight free", "compute"), 2), "mutant: the inflight free removed -> (2) fails")
ok(own(mutate(backend, "    c->inflight.push_back(x);", "    (void) x;", "ctx_new track", "backend"), 3), "mutant: ctx_new stops tracking -> (3) fails")
ok(own(mutate(backend, "    ggml_context * x = ctx_new(c, ip);", "    ggml_context * x = ggml_init(ip);", "untracked init", "backend"), 3), "mutant: a block context made with a bare ggml_init -> (3) fails")
ok(own(mutate(backend, "    ctx_keep(c, x);\n    ggml_free(x);", "    ggml_free(x);\n    ctx_keep(c, x);", "free order", "backend"), 4), "mutant: ctx_free frees before it untracks -> (4) fails")
print("prefill622 wiring: " + ("all passed" if not bad else f"{bad} failed"))
sys.exit(1 if bad else 0)
# ==== end: prefill622_wiring_test ====
# ==== case: mmid_tokens_wiring_test ====
#!/usr/bin/env python3
"""CACHE-1535: the hand-over gate (ho_host_split_ok) and the GPU block decide "GPU batch" with one rule on one count: the gate's whole condition is
mccompact::long_mmid (the ids' ne[1], mccompact::gpu_batch), the block counts ids->ne[1] and uses gpu_batch. tests/compact_shape_test.cpp drives the
helpers just below and at the threshold. Comments are removed before matching, so code kept only in a comment does not count."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def code(*p):
    s = open(os.path.join(R, *p), encoding="utf-8").read()
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)
comp, hdr = code("src", "mc_compute.inl"), code("src", "mc_compact_shape.h")
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
i = comp.index("bool ho_host_split_ok(")
gate = comp[i:comp.index("\n}\n", i)]
check(re.search(r"\bif \(mccompact::long_mmid\(nd, GGML_OP_MUL_MAT_ID, s\.gpu_min_tokens\)\) \{", gate) is not None,
      "the gate's whole condition is long_mmid(nd, GGML_OP_MUL_MAT_ID, s.gpu_min_tokens) (nothing and-ed in front)")
check(re.search(r"why = \"long batch \(at or over the GPU-block token threshold\)\";", gate) is not None, "a long batch sets the refusal reason (a threshold check)")
check("ne[2]" not in gate.split("long_mmid")[1].split("}")[0], "the gate's loop reads no ne[2]")
# critic d2fab972: which count reaches the decision. The block's scan takes n_tok from the gate's helper, stores exactly it in the group, and every
# decision on a group (run, buffer release) or on the scanned node (pipe) goes through gpu_batch on that count; no other comparison with gpu_min_tokens.
scan = comp[comp.index("struct group_t { int first; int last; int n_tok; };"):comp.index("if (exec_graph) {")]
check(re.search(r"const int64_t n_tok = mccompact::mmid_tokens\(node\);", scan) is not None and "ids->ne[1]" not in scan.split("mmid_tokens(node)")[1].split("groups_found.push_back")[0],
      "the GPU block's scan counts tokens with mmid_tokens(node), the gate's helper")
pb = re.findall(r"groups_found\.push_back\(\{ i, 0, ([^}]*) \}\)", scan)
check(pb == ["(int) n_tok"], f"the group stores exactly that count ({pb})")
check(len(re.findall(r"mccompact::gpu_batch\(gr\.n_tok, s\.gpu_min_tokens\)", comp)) == 2 and len(re.findall(r"mccompact::gpu_batch\(n_tok, s\.gpu_min_tokens\)", comp)) == 1,
      "the run and release decisions use gpu_batch on the stored count, the pipe decision on the scanned one")
check(len(re.findall(r"n_tok\s*(?:>=|>|<|<=)\s*s\.gpu_min_tokens", comp)) == 0, "no other comparison of a token count with gpu_min_tokens")
check(re.search(r"return min_tokens > 0 && n_tok >= min_tokens;", hdr) is not None, "gpu_batch is inclusive and off at 0")
check(re.search(r"return nd && nd->src\[2\] \? nd->src\[2\]->ne\[1\] : 0;", hdr) is not None, "mmid_tokens reads src[2]->ne[1]")
print(f"mmid tokens wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: mmid_tokens_wiring_test ====
# ==== case: tok_slice_wiring_test ====
#!/usr/bin/env python3
"""PREFILL-1786 (critic 9dbef843 N1): the token-slice code keeps MUL_MAT_ID's weight side (src 0, the expert weights; src 3 and 4, their scales) whole
in BOTH places that decide it. tok_slice_test checks the helper mctok::mmid_weight_side alone, so it stays green if a later edit drops the call from one
place. This test reads src/mc_compute.inl and fails when:
  check   tok_slice_end() no longer skips the weight side through mctok::mmid_weight_side (a scale would be refused again: Inkling-2-Mini's blocks to the CPU)
  copy    tok_slice_build() no longer passes the weight side through as the original tensor (a scale would be cut by the token dim it does not have)
  helper  mc_tok_slice.h's mmid_weight_side no longer names 0, 3 and 4
  sentinel tok_slice_end says "cannot slice" with 0 again, or gpu_segment_guarded tests end > 0 (a block that is node 0 alone would never slice)
  alias   tok_slices_run no longer copies the inputs that share memory with the block (tok_slice_copies), no longer hands the copies to tok_slice_build,
          tok_slice_build no longer cuts an input from its copy, or a failed run no longer puts the inputs back (PREFILL-1786 12-28: Inkling-2-Mini PPL 7.9 / 1452)
Each check is also run on an in-memory copy with the call removed, and must complain there.
   python3 tests/tok_slice_wiring_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()
def strip_comments(t):
    return re.sub(r"//[^\n]*", "", t)
def body(t, header):
    i = t.find(header)
    if i < 0:
        return ""
    j = t.find("\n}\n", i)
    return t[i:j + 3] if j > 0 else t[i:]

def check(compute, header):
    p = []
    c = strip_comments(compute)
    end, build = body(c, "static int tok_slice_end("), body(c, "static bool tok_slice_build(")
    if not end:
        p.append("tok_slice_end is gone")
    elif not re.search(r"GGML_OP_MUL_MAT_ID\s*&&\s*mctok::mmid_weight_side\(k\)\)\s*\{\s*continue;", end):
        p.append("check: tok_slice_end no longer skips MUL_MAT_ID's weight side (mctok::mmid_weight_side) before the token-dim test")
    if not build:
        p.append("tok_slice_build is gone")
    elif not re.search(r"GGML_OP_MUL_MAT_ID\s*&&\s*mctok::mmid_weight_side\(k\)\)\s*\{\s*x->src\[k\]\s*=\s*n->src\[k\];", build):
        p.append("copy: tok_slice_build no longer passes MUL_MAT_ID's weight side through as the original tensor")
    if end and re.search(r"\breturn 0;", end):
        p.append("sentinel: tok_slice_end returns 0 for 'cannot slice' again (0 is a real end: Inkling-2-Mini's one-node blocks never sliced)")
    g = body(c, "bool gpu_segment_guarded(")
    if g and ("tok_slice_reset(c, end >= 0)" not in g or ": -1;" not in g):
        p.append("sentinel: gpu_segment_guarded no longer treats end -1 as 'cannot slice' (end >= 0, default -1)")
    run = body(c, "static bool tok_slices_run(")
    if not run:
        p.append("tok_slices_run is gone")
    else:
        if not re.search(r"tok_slice_copies\(cg,\s*first,\s*end,", run):
            p.append("alias: tok_slices_run no longer copies the inputs that share memory with the block (tok_slice_copies)")
        if not re.search(r"tok_slice_build\([^;]*,\s*moved\)", run):
            p.append("alias: tok_slices_run no longer hands the copies to tok_slice_build")
        if not re.search(r"if \(!slices_done\)\s*\{\s*for \(const ggml_tensor \* t : moved_src\)\s*\{\s*memcpy\(t->data,", run) or "slices_done = true;" not in run:
            p.append("alias: a failed slice run no longer puts the copied inputs back before the CPU computes the block")
    if build and not re.search(r"moved\.find\(src\)", build):
        p.append("alias: tok_slice_build no longer cuts an input from its copy (moved)")
    cp = body(c, "static void tok_slice_copies(")
    if not cp or "mctok::inputs_to_copy(" not in cp:
        p.append("alias: tok_slice_copies no longer asks mctok::inputs_to_copy which inputs share memory with the block")
    h = strip_comments(header)
    if not re.search(r"inline bool mmid_weight_side\(int k\)\s*\{\s*return k == 0 \|\| k == 3 \|\| k == 4;", h):
        p.append("helper: mmid_weight_side no longer names src 0, 3 and 4")
    return p

def main():
    compute, header = read("src/mc_compute.inl"), read("src/mc_tok_slice.h")
    fails = 0
    p = check(compute, header)
    for x in p:
        print("FAIL", x)
    fails += len(p)
    if not p:
        print("ok   tok_slice_end and tok_slice_build both keep src 0, 3 and 4 whole")
    # each check must be able to fail
    end_i = compute.find("static int tok_slice_end(")
    build_i = compute.find("static bool tok_slice_build(")
    muts = {
        "check": compute[:end_i] + compute[end_i:].replace("GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)", "GGML_OP_MUL_MAT_ID && false", 1),
        "copy": compute[:build_i] + compute[build_i:].replace("GGML_OP_MUL_MAT_ID && mctok::mmid_weight_side(k)", "GGML_OP_MUL_MAT_ID && k == 0", 1),
    }
    for name, mutated in muts.items():
        got = check(mutated, header)
        if not any(g.startswith(name + ":") for g in got):
            print(f"FAIL the {name} check did not notice its call removed")
            fails += 1
        else:
            print(f"ok   the {name} check fails with its call removed")
    for mut_name, a, b in (("copies dropped", "tok_slice_copies(cg, first, end, keep, moved, moved_src);", ""),
                           ("build without copies", "tok_slice_build(tg, cg, first, end, n_tok, t0, l, moved)", "tok_slice_build(tg, cg, first, end, n_tok, t0, l, {})"),
                           ("no restore", "memcpy(t->data, moved.at(t), ggml_nbytes(t));", "(void) t;"),
                           ("cut ignores copies", "moved.find(src)", "moved.end()")):
        assert a in compute, a
        got = check(compute.replace(a, b, 1), header)
        if not any(g.startswith("alias:") for g in got):
            print(f"FAIL the alias check did not notice: {mut_name}")
            fails += 1
        else:
            print(f"ok   the alias check fails with: {mut_name}")
    got = check(compute[:end_i] + compute[end_i:].replace("return -1;", "return 0;", 1), header)
    if not any(g.startswith("sentinel:") for g in got):
        print("FAIL the sentinel check did not notice a 'return 0;'")
        fails += 1
    else:
        print("ok   the sentinel check fails with 'return 0;' back")
    got = check(compute, header.replace("k == 0 || k == 3 || k == 4", "k == 0", 1))
    if not any(g.startswith("helper:") for g in got):
        print("FAIL the helper check did not notice src 3 and 4 dropped")
        fails += 1
    else:
        print("ok   the helper check fails with src 3 and 4 dropped")
    print(f"tok_slice_wiring_test: {'PASS' if not fails else 'FAIL'} ({fails} failure(s))")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
# ==== end: tok_slice_wiring_test ====
# ==== case: plugin_load_test ====
#!/usr/bin/env python3
"""LAUNCHER-1464 follow-up (R22: no test loaded the compiled plugin). Builds the real plugin (src/moe_cache_plugin.cpp, third_party/ggml headers) as a
shared library and a stub ggml library made from the plugin's own undefined ggml symbols, then loads both with RTLD_NOW in a fresh process per case:
  - the library loads: every symbol resolves and its static constructors run without a model, a GPU or a real ggml;
  - the struct-layout check (ggml_struct_layout_mismatch) passes when ggml's accessors read the fields of the plugin's own headers, and refuses a ggml
    whose accessor reads another slot (a stub with the device field one slot off). What this does NOT show: that a real libggml at the pin has that
    layout (that is checked at start-up against the ggml actually loaded, and by the release smoke run, not here);
  - only the typed stubs are called on these paths: every other ggml symbol is a counting `void * f(void)` stub (ABI-wrong if it were called), and
    the test asserts none of them is;
  - moe_cache_api_tag and ggml_backend_init() carry the backend API the plugin was built for;
  - the LD_PRELOAD constructor registers the backend only when NJAE_PRELOAD is on and NJAE_DISABLE is not
    (the TRAPS-D booleans at run time: DISABLE=false / off no longer disables, PRELOAD=off does not register);
  - a ggml of another backend API (ggml 0.20, API 2) is refused with a line, not registered.
Linux only (dlopen, nm); needs g++ and nm (CI has both). Model-free and GPU-free."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


HOST = r'''
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
int main(int argc, char ** argv) {
    void * stub = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!stub) { printf("STUB_LOAD_FAIL %s\n", dlerror()); return 2; }
    void * pl = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
    if (!pl) { printf("PLUGIN_LOAD_FAIL %s\n", dlerror()); return 3; }
    const char * tag = (const char *) dlsym(pl, "moe_cache_api_tag");
    auto reg_count = (int (*)(void)) dlsym(stub, "stub_registered");
    auto last_reg = (void * (*)(void)) dlsym(stub, "stub_last_reg");
    auto init = (void * (*)(void)) dlsym(pl, "ggml_backend_init");
    auto generic = (int (*)(void)) dlsym(stub, "stub_generic_calls");
    printf("TAG %s\n", tag ? tag : "(none)");
    printf("REGISTERED %d\n", reg_count ? reg_count() : -1);
    void * r = init ? init() : nullptr;
    printf("INIT_API %d\n", r ? *(const int *) r : -1);
    printf("SAME_REG %d\n", (last_reg && last_reg() == r) ? 1 : 0);
    printf("GENERIC %d\n", generic ? generic() : -1);
    return 0;
}
'''


def main():
    if sys.platform != "linux" or not shutil.which("g++") or not shutil.which("nm"):
        print("plugin_load_test: skipped (needs Linux, g++ and nm)")
        if os.environ.get("CI"):
            print("FAIL: CI needs g++ and nm")
            return 1
        return 0
    t = tempfile.mkdtemp(prefix="mc_load_")
    try:
        plugin = os.path.join(t, "libggml-moe-cache.so")
        H = os.path.join(HERE, "third_party", "ggml-v3")      # the backend API 3 headers the current build uses
        r = subprocess.run(["g++", "-std=c++17", "-O0", "-fPIC", "-shared", f"-I{H}/include", f"-I{H}/src",
                            os.path.join(HERE, "src", "moe_cache_plugin.cpp"), "-o", plugin, "-lpthread"], capture_output=True, text=True)
        check(r.returncode == 0, "the plugin builds as a shared library" + ("" if r.returncode == 0 else f": {r.stderr[-400:]}"))
        if r.returncode:
            return 1
        und = subprocess.run(["nm", "-D", "--undefined-only", plugin], capture_output=True, text=True).stdout
        syms = sorted({ln.split()[-1] for ln in und.splitlines() if re.match(r"ggml_|gguf_", ln.split()[-1] if ln.split() else "")})
        check(len(syms) > 10 and "ggml_version" in syms and "ggml_backend_register" in syms, f"the plugin needs ggml ({len(syms)} symbols)")
        # the accessors the plugin's struct-layout check calls read the real fields (as ggml does), from the same headers; the rest return 0
        special = {"ggml_version", "ggml_backend_register", "ggml_backend_buft_get_device", "ggml_backend_get_device", "ggml_backend_dev_backend_reg"}
        acc = ['#include "ggml-backend-impl.h"', '#include <cstdlib>',
               'static int n_reg = 0; static void * last = nullptr;',
               'extern "C" {',
               'const char * ggml_version(void) { const char * v = getenv("STUB_GGML_VERSION"); return v ? v : "1.1.0"; }',
               'void ggml_backend_register(ggml_backend_reg_t r) { n_reg++; last = r; }',
               '#ifdef STUB_MUTANT_LAYOUT      // the device field read one slot later than the plugin\'s headers put it',
               'ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t b) { return ((ggml_backend_dev_t *) &b->device)[1]; }',
               '#else',
               'ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t b) { return b->device; }',
               '#endif',
               'ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t b) { return b->device; }',
               'ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t d) { return d->reg; }',
               'int stub_registered(void) { return n_reg; }',
               'void * stub_last_reg(void) { return last; }',
               '}']
        ac = os.path.join(t, "stub_acc.cpp")
        open(ac, "w").write("\n".join(acc) + "\n")
        sc = os.path.join(t, "stub_rest.c")
        open(sc, "w").write("int n_generic = 0;\nint stub_generic_calls(void) { return n_generic; }\n" +
                            "\n".join(f"void * {s}(void) {{ n_generic++; return 0; }}" for s in syms if s not in special) + "\n")
        stub = os.path.join(t, "libggml_stub.so")
        mutant = os.path.join(t, "libggml_stub_mutant.so")
        r = subprocess.run(["gcc", "-fPIC", "-c", "-fno-builtin", sc, "-o", sc + ".o"], capture_output=True, text=True)
        for out, extra in ((stub, []), (mutant, ["-DSTUB_MUTANT_LAYOUT"])):
            if r.returncode == 0:
                r = subprocess.run(["g++", "-std=c++17", "-fPIC", "-shared", *extra, f"-I{H}/include", f"-I{H}/src", ac, sc + ".o", "-o", out],
                                   capture_output=True, text=True)
        check(r.returncode == 0, "the stub ggml builds" + ("" if r.returncode == 0 else f": {r.stderr[-300:]}"))
        hc = os.path.join(t, "host.cpp")
        open(hc, "w").write(HOST)
        host = os.path.join(t, "host")
        r = subprocess.run(["g++", "-std=c++17", hc, "-o", host, "-ldl"], capture_output=True, text=True)
        check(r.returncode == 0, "the loader builds")
        m_api = re.search(r"#define\s+GGML_BACKEND_API_VERSION\s+(\d+)", open(os.path.join(H, "src", "ggml-backend-impl.h")).read())
        api = int(m_api.group(1)) if m_api else -1

        def run(env, lib=stub):
            e = {k: v for k, v in os.environ.items() if not k.startswith("MOE_CACHE_") and k != "STUB_GGML_VERSION"}
            e.update(env)
            p = subprocess.run([host, lib, plugin], capture_output=True, text=True, env=e, timeout=60)
            got = dict(ln.split(" ", 1) for ln in p.stdout.splitlines() if " " in ln)
            return p.returncode, got, p.stderr

        rc, got, err = run({})
        check(rc == 0 and "plugin not loaded" not in err,
              f"the plugin loads with RTLD_NOW: every symbol resolves, static constructors run, the layout check passes against its own headers [{got} {err[-300:]}]")
        check(got.get("GENERIC") == "0", f"no untyped stub was called (only ggml_version, ggml_backend_register and the three layout accessors) [{got.get('GENERIC')}]")
        check(got.get("TAG", "").startswith("moe-cache-api="), f"moe_cache_api_tag is exported [{got.get('TAG')}]")
        check(got.get("INIT_API") == str(api), f"ggml_backend_init() carries backend API {api} [{got.get('INIT_API')}]")
        check(got.get("REGISTERED") == "0", "no NJAE_PRELOAD: the constructor registers nothing")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1"})
        check(rc == 0 and got.get("REGISTERED") == "1" and got.get("SAME_REG") == "1", f"NJAE_PRELOAD=1: registered once, the same reg ggml_backend_init returns [{got}]")
        for v, want in (("1", "0"), ("on", "0"), ("false", "1"), ("off", "1"), ("0", "1"), ("", "1")):
            rc, got, err = run({"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_DISABLE": v})
            check(rc == 0 and got.get("REGISTERED") == want, f"MOE_CACHE_DISABLE={v!r}: registered {want} (TRAPS-D: off / false / blank do not disable) [{got.get('REGISTERED')}]")
        for v in ("off", "false", "0"):
            rc, got, err = run({"MOE_CACHE_PRELOAD": v})
            check(rc == 0 and got.get("REGISTERED") == "0", f"MOE_CACHE_PRELOAD={v}: not registered")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1"}, mutant)
        check(rc == 0 and "ggml_backend_buffer_type.device" in err and "plugin not loaded" in err and got.get("GENERIC") == "0",
              f"a ggml whose buft accessor reads another slot: the layout check refuses it with a line [{err[-220:]}]")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_DISABLE": "1"})
        check(got.get("GENERIC") == "0", "no untyped stub was called with NJAE_DISABLE=1 either")
        rc, got, err = run({"MOE_CACHE_PRELOAD": "1", "STUB_GGML_VERSION": "0.20.0"})
        check(rc == 0 and got.get("REGISTERED") == "0" and "not loaded" in err, f"ggml 0.20 (backend API 2): refused with a line, not registered [{err[-200:]}]")
    finally:
        shutil.rmtree(t, ignore_errors=True)
    print(f"\n{len(fails)} failed" if fails else "\nplugin load: all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
# ==== end: plugin_load_test ====
# ==== case: launcher_audit_fixes_test ====
#!/usr/bin/env python3
"""launcher_audit_fixes_test: the launcher audit of 2026-12-06 (LAUNCHER-1408, LAUNCHER-1409, rows 6, 8, 9, 10). Model-free: fake files, fake plan, a child that ignores signals."""
import contextlib, io, os, signal, subprocess, sys, tempfile, threading, time, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
from no_core_dump import PRELUDE  # noqa: E402  (fakes that kill themselves write no core dump: tests/no_core_dump.py)
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)

# row 6: integrated-GPU names
for n, want in (("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", True), ("AMD Radeon RX 9070 XT (RADV GFX1201)", False), ("Intel(R) Arc(TM) A770 Graphics", False),
                ("Intel(R) Arc(TM) B580 Graphics", False), ("Intel(R) Arc(TM) Graphics", True), ("Intel(R) Arc(TM) Pro A60 Graphics", False), ("AMD Radeon(TM) Graphics", True), ("AMD Radeon 780M Graphics (RADV PHOENIX)", True), ("Intel(R) UHD Graphics 770", True),
                ("NVIDIA GeForce RTX 4060 Laptop GPU", False)):
    check(mc.is_igpu_name(n) is want, f"is_igpu_name({n!r}) is {want}")
listing = ("ggml_vulkan: Found 2 Vulkan devices:\n  Vulkan0: AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (30000 MiB, 29000 MiB free)\n"
           "  Vulkan1: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 15000 MiB free)\n")
ag = mc.auto_gpu_device([], listing)
check(ag is not None and ag[0] == "Vulkan1", f"Ryzen iGPU with more free MiB than the card: the card is used ({ag and ag[0]})")
pick = mc.pick_gpu_full(listing)
check(pick is not None and pick[0] == "Vulkan1", f"pick_gpu_full takes the discrete card ({pick and pick[:2]})")
arc = "  Vulkan0: Intel(R) Arc(TM) A770 Graphics (16000 MiB, 15000 MiB free)\n"
check(mc.auto_gpu_device([], arc) is None, "an Intel Arc alone is not 'integrated' (nothing is left out)")

# 1408: split GGUF sized by every shard
with tempfile.TemporaryDirectory() as d:
    for i in (1, 2):
        with open(os.path.join(d, f"m-0000{i}-of-00002.gguf"), "wb") as f:
            f.truncate(1000 * i)
    check(mc.model_file_bytes(os.path.join(d, "m-00001-of-00002.gguf")) == 3000, "model_file_bytes sums every shard")
    src = launcher_src.read_launcher_src()
    body = src[src.index("def load_mode_cache_none"):src.index("def load_mode_fit_none")]
    with open(os.path.join(d, "m-00001-of-00003.gguf"), "wb") as f:
        f.truncate(1000)
    try:
        mc.model_file_bytes(os.path.join(d, "m-00001-of-00003.gguf"), strict=True); strict_ok = False
    except OSError:
        strict_ok = True
    check(strict_ok, "strict: a split model with a missing shard is an error, not the first shard's size")
    check(mc.model_file_bytes(os.path.join(d, "m-00001-of-00003.gguf")) == 1000, "non-strict keeps the old fallback for the other callers")
    for nm in ("m-00002-copy-of-00003.gguf",):
        with open(os.path.join(d, nm), "wb") as f:
            f.truncate(1000)
    try:
        mc.model_file_bytes(os.path.join(d, "m-00001-of-00003.gguf"), strict=True); strict2 = False
    except OSError:
        strict2 = True
    check(strict2, "strict: a stray `-copy-of-` file does not stand in for a missing shard")
    check("os.path.getsize(model)" not in body and "model_file_bytes(model, strict=True)" in body, "load_mode_cache_none sizes the model with model_file_bytes")

# LAUNCHER-1431: strict sizing counts regular files only
with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "m-00001-of-00002.gguf"), "wb") as f:
        f.truncate(1000)
    os.mkdir(os.path.join(d, "m-00002-of-00002.gguf"))
    for name, what in (("m-00001-of-00002.gguf", "a folder with a shard's name"), ("m-00001-of-00000.gguf", "a shard count of zero")):
        try:
            mc.model_file_bytes(os.path.join(d, name), strict=True); refused = False
        except OSError:
            refused = True
        check(refused, f"strict: {what} is an error, not a size")

# 1409: --dry-run with a refusal exits non-zero and prints the plan and the refusal
class P:
    def __init__(s, refusal):
        s.a = types.SimpleNamespace(dry_run=True); s.extra = []; s.machine = None
        s.model = "m.gguf"; s.ls = "ls"; s.port = 1; s.ctx = 1; s.host = "h"; s.cmd = ["x"]; s.env = []; s.key_env = None; s.method = "m"; s.win_limit = None
        s.api_key = None; s.alias = None; s.slotdir = None; s.kv_q8 = False; s.ncmoe_user = None; s.commit_refusal = refusal
    def job_limit_note(s): return None
    def command_line(s): return "CMD-LINE"
for refusal, want in (("not enough commit", 1), (None, 0)):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mc.run_launch_plan(P(refusal))
    check(rc == want and "CMD-LINE" in out.getvalue(), f"dry run, refusal={refusal!r}: exit {rc} (want {want}), plan printed")
    if refusal:
        check("REFUSE" in err.getvalue(), "the dry run says on stderr that a real start would refuse (the reason itself is printed once, by the plan)")

# row 8: the busy-programs sample does not block warn_heavy_background
mc_busy, mc_tool, mc_run = mc.busy_programs, mc.win_tool, mc.subprocess.run
try:
    started = threading.Event()
    def slow_busy(timeout=30):
        started.set(); time.sleep(3); return []
    mc.busy_programs = slow_busy
    mc.win_tool = lambda n: n
    mc.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout="", returncode=0)
    t0 = time.monotonic()
    with contextlib.redirect_stderr(io.StringIO()):
        mc.warn_heavy_background()
    dt = time.monotonic() - t0
    check(dt < 1.0, f"warn_heavy_background returns at once while the sample runs ({dt:.2f} s)")
    check(started.wait(2), "the busy sample still runs (in its own thread)")
finally:
    mc.busy_programs, mc.win_tool, mc.subprocess.run = mc_busy, mc_tool, mc_run

# row 9: a server that ignores signals can be stopped
if sys.platform.startswith("linux"):
    child = "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); import os; print('PID', os.getpid(), flush=True); time.sleep(120)"
    drv = ("import sys,os,signal,importlib.util as u; signal.signal(signal.SIGINT, signal.default_int_handler);  s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
           "m.STOP_TERM_S, m.STOP_KILL_S = float(os.environ['T1']), float(os.environ['T2']); "
           "m.run_child_once([sys.executable,'-c',%r], dict(os.environ)); print('LAUNCHER-DONE', flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child)
    def launch(env_extra):
        l = subprocess.Popen([sys.executable, "-c", drv], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, **env_extra))
        l.lines = []
        def pump(l=l):
            for ln in l.stdout:                # a thread reads every line (no select on a buffered stream); the test only looks at the list
                l.lines.append(ln)
        threading.Thread(target=pump, daemon=True).start()
        end = time.monotonic() + 15
        ln = ""
        while time.monotonic() < end and not ln.startswith("PID "):
            ln = next((x for x in list(l.lines) if x.startswith("PID ")), "")
            if not ln:
                time.sleep(0.05)
        if not ln.startswith("PID "):
            l.kill()
            raise SystemExit("launcher_audit_fixes_test: the hung-server child never reported its pid")
        l.child = int(ln.split()[1])          # the hung server's own pid: the assertions and the cleanup name it, nothing else
        return l
    def alive(pid):
        try:
            return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
        except OSError:
            return False
    def stopped(l, label):
        t0 = time.monotonic()
        try:
            l.wait(timeout=8); ok = True
        except subprocess.TimeoutExpired:
            ok = False
        time.sleep(0.5)
        gone = not alive(l.child)
        if alive(l.child):
            os.kill(l.child, 9)
        if l.poll() is None:
            l.kill()
        check(ok and gone, f"{label}: the launcher exits and the hung server (pid {l.child}) is gone ({time.monotonic() - t0:.1f} s)")
    # three Ctrl-C: terminate (ignored), then kill
    l = launch({"T1": "100", "T2": "200"}); time.sleep(0.5)
    for _ in range(3):
        l.send_signal(signal.SIGINT); time.sleep(0.4)
    stopped(l, "three Ctrl-C")
    time.sleep(0.3)
    check(any("LAUNCHER-DONE" in x for x in l.lines), "the launcher itself ran to its end (not a crash)")
    # one Ctrl-C: the time limits act
    l = launch({"T1": "1", "T2": "2"}); time.sleep(0.5)
    l.send_signal(signal.SIGINT)
    stopped(l, "one Ctrl-C, then the 1 s / 2 s limits")
    # LAUNCHER-1431: a Ctrl-C after the spawn but before the wait loop (here: inside the RAM note's setup) is held, not lost with the server left running
    slow = "m.start_ram_note = lambda p, env: (time.sleep(1), print('IN-SETUP', flush=True), time.sleep(1.5)); "
    plain_drv, drv = drv, drv.replace("m.run_child_once(", slow.replace("%", "%%") + "m.run_child_once(").replace("import sys,os,signal,", "import sys,os,signal,time,")
    for presses, label in ((1, "one Ctrl-C during startup"), (3, "three Ctrl-C during startup")):
        l = launch({"T1": "1", "T2": "2"})
        end = time.monotonic() + 10
        while time.monotonic() < end and not any("IN-SETUP" in x for x in list(l.lines)):
            time.sleep(0.05)
        seen = any("IN-SETUP" in x for x in list(l.lines))
        check(seen, f"{label}: the IN-SETUP marker appeared (the Ctrl-C lands inside the setup, not in the normal wait loop)")   # Codex critic 12-15 fix 3
        if seen:
            for _ in range(presses):
                l.send_signal(signal.SIGINT); time.sleep(0.2)
        stopped(l, label)
        time.sleep(0.3)
        check(any("LAUNCHER-DONE" in x for x in l.lines), f"{label}: the launcher ran to its end (no traceback)")
    drv = plain_drv

# SERVER-1375: a signal sent to the launcher's whole process group reaches the server exactly once (a second one makes llama-server exit with code 1)
if sys.platform.startswith("linux"):
    child2 = ("import signal,time,os,sys; n=[0]\n"
              "def h(sig, f):\n n[0]+=1; print('GOT', signal.Signals(sig).name, n[0], flush=True)\n"
              "signal.signal(signal.SIGTERM, h); signal.signal(signal.SIGINT, h); print('PID', os.getpid(), flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20 and n[0] == 0: time.sleep(0.05)\n"
              "time.sleep(1.0)\n"
              "sys.exit(1 if n[0] > 1 else 0)")
    drv2 = ("import sys,os,signal,importlib.util as u; signal.signal(signal.SIGINT, signal.default_int_handler); s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "rc,_=m.run_child_once([sys.executable,'-c',%r], dict(os.environ)); print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child2)
    for sig, label in ((signal.SIGTERM, "a group SIGTERM (service stop, kill -- -PGID)"), (signal.SIGINT, "a group Ctrl-C")):
        l = subprocess.Popen([sys.executable, "-c", drv2], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        lines = []
        threading.Thread(target=lambda l=l, lines=lines: [lines.append(x) for x in l.stdout], daemon=True).start()
        end = time.monotonic() + 15
        while time.monotonic() < end and not any(x.startswith("PID ") for x in lines):
            time.sleep(0.05)
        time.sleep(0.3)
        os.killpg(l.pid, sig)              # the whole group, as systemd or a terminal does
        try:
            l.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(l.pid, 9)
        time.sleep(0.2)
        got = [x for x in lines if x.startswith("GOT ")]
        check(len(got) == 1 and any(x.strip() == "LAUNCHER-RC 0" for x in lines),
              f"SERVER-1375: after {label} the server got the signal once and ended with code 0 ({[x.strip() for x in got]}, {[x.strip() for x in lines if x.startswith('LAUNCHER-RC')]})")

# DeepSeek ab0493e3 item 2: a unit with KillMode=control-group is detected only under systemd; then the launcher does not pass the stop on
_ii = os.environ.pop("INVOCATION_ID", None)
check(mc.systemd_kills_group() is False, "not under systemd (no INVOCATION_ID): the launcher passes the stop on")
if _ii is not None:
    os.environ["INVOCATION_ID"] = _ii
for _st, _label in ((True, "systemd's own stop (unit deactivating)"), (False, "a manual kill <pid> or the idle stop (unit active)"), (None, "unit state unreadable")) if sys.platform.startswith("linux") else ():
    child3 = ("import signal,time,os,sys; n=[0]\n"
              "def h(sig, f):\n n[0]+=1; print('GOT', n[0], flush=True)\n"
              "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 4: time.sleep(0.05)\n"
              "sys.exit(0)")
    drv3 = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "m.systemd_kills_group=lambda: ('njae-server.service', True); m.systemd_stopping=lambda unit: %r; m.SYSD_GRACE_S=1.0; "
            "rc,_=m.run_child_once([sys.executable,'-c',%r], dict(os.environ)); print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), _st, child3)
    l3 = subprocess.Popen([sys.executable, "-c", drv3], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    lines3 = []
    threading.Thread(target=lambda: [lines3.append(x) for x in l3.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines3):
        time.sleep(0.05)
    time.sleep(0.3)
    os.kill(l3.pid, signal.SIGTERM); time.sleep(0.2); os.kill(l3.pid, signal.SIGTERM)          # twice (one forward per stop); only the launcher, as systemd with KillMode=control-group also signals the server itself (not simulated here)
    try:
        l3.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(l3.pid, 9)
    err3 = l3.stderr.read()
    got3 = [x.strip() for x in lines3 if x.startswith("GOT")]
    paths3 = [x for x in err3.splitlines() if "njae: SIGTERM:" in x]
    check(len(paths3) == 1, f"control-group unit, {_label}: the path taken is said once, though two SIGTERMs came ({paths3})")
    if _st is True:
        check(not got3 and "KillMode=control-group" in err3, f"control-group unit, {_label}: the launcher does not pass a second SIGTERM on and says why ({got3})")
    else:
        check(len(got3) == 1 and any(x.strip() == "LAUNCHER-RC 0" for x in lines3),
              f"control-group unit, {_label}: two SIGTERMs, the server gets one and ends with code 0 ({got3}, {[x.strip() for x in lines3 if x.startswith('LAUNCHER-RC')]})")

# SERVER-1465: the other children (run_plain_child here; the autotune probe, check, measure and the bench use the same _own_group_child) get a group signal once
if sys.platform.startswith("linux"):
    child4 = ("import signal,time,os,sys; n=[0]\n"
              "def h(sig, f):\n n[0]+=1; print('GOT', n[0], flush=True)\n"
              "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20 and n[0] == 0: time.sleep(0.05)\n"
              "time.sleep(1.0)\n"
              "sys.exit(1 if n[0] > 1 else 0)")
    drv4 = ("import sys,os,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "rc=m.run_plain_child([sys.executable,'-c',%r], dict(os.environ)); print('PLAIN-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child4)
    l4 = subprocess.Popen([sys.executable, "-c", drv4], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    lines4 = []
    threading.Thread(target=lambda: [lines4.append(x) for x in l4.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines4):
        time.sleep(0.05)
    time.sleep(0.3)
    os.killpg(l4.pid, signal.SIGTERM)
    try:
        l4.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(l4.pid, 9)
    time.sleep(0.2)
    got4 = [x.strip() for x in lines4 if x.startswith("GOT")]
    check(len(got4) == 1 and any(x.strip() == "PLAIN-RC 0" for x in lines4), f"SERVER-1465: run_plain_child's child gets a group SIGTERM once ({got4}, {[x.strip() for x in lines4 if x.startswith('PLAIN-RC')]})")
check("_own_group_child" in launcher_src.read_launcher_src() and "_own_group_child" in open(os.path.join(HERE, "..", "bin", "moe_cache_bench.py")).read(), "SERVER-1465: the probe, check, measure and bench children use _own_group_child")

# DeepSeek 73a87bcd items 2-4: one forward per stop on the plain path too; a server that ignores the SIGTERM is killed (after STOP_KILL_S, or at once on a
# second SIGTERM that comes STOP_REPEAT_S or more after the first); the real systemd_stopping against a stub systemctl; the real 10 s grace
# TEST-1827: every interval in this file uses time.monotonic() (CLOCK_MONOTONIC is shared by the child process): the PC's WSL2 steps the WALL clock back (about 2.5 s in some 10 s windows, measured 12-27), which made the real 10 s grace read 8.2-8.5 s. The launcher's own grace is monotonic.
def term_run(setup, child_ignores, sends, child_s=20, extra_env=None):
    """Runs run_child_once in a driver with `setup` (python statements on m), sends SIGTERM to the launcher at the times in `sends` (s after the child is up).
    Returns (GOT lines with their time.monotonic(), LAUNCHER-RC lines, stderr, the time.monotonic() of the first send, seconds the launcher took)."""
    child = ("import signal,time,os,sys; n=[0]\n"
             "def h(sig, f):\n n[0]+=1; print('GOT', n[0], time.monotonic(), flush=True)\n"
             "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
             "t=time.monotonic()\n"
             f"while time.monotonic()-t < {child_s} and (n[0] == 0 or {child_ignores!r}): time.sleep(0.05)\n"
             "sys.exit(0)")
    drv = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); %s; "
           "rc=m._run_child([sys.executable,'-c',%r], dict(os.environ), None, False, None, False, None); print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), setup, child)
    env = dict(os.environ, **(extra_env or {}))
    lp = subprocess.Popen([sys.executable, "-c", drv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True, env=env)
    lines = []
    threading.Thread(target=lambda: [lines.append(x) for x in lp.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines):
        time.sleep(0.05)
    time.sleep(0.3)
    t0 = time.monotonic(); m0 = time.monotonic(); first = None
    for at in sends:
        time.sleep(max(0, m0 + at - time.monotonic()))
        first = first or time.monotonic()
        os.kill(lp.pid, signal.SIGTERM)
    try:
        lp.wait(timeout=child_s + 15)
    except subprocess.TimeoutExpired:
        os.killpg(lp.pid, 9)
    took = time.monotonic() - t0
    time.sleep(0.2)
    err = lp.stderr.read()
    return ([x.split() for x in lines if x.startswith("GOT")], [x.strip() for x in lines if x.startswith("LAUNCHER-RC")], err, first, took)

if sys.platform.startswith("linux"):
    got, rcs, err, _, _ = term_run("m.systemd_kills_group=lambda: False", False, (0, 0.2))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC 0"], f"plain path: two SIGTERMs, the server gets exactly one and ends with code 0 ({len(got)}, {rcs})")
    got, rcs, err, _, took = term_run("m.systemd_kills_group=lambda: False; m.STOP_KILL_S=2.0", True, (0,))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC -9"] and "did not exit 2 s after the SIGTERM" in err and took < 8 and err.count("did not exit 2 s") == 1,
          f"a server that ignores the SIGTERM is killed STOP_KILL_S later and the launcher says so ({len(got)}, {rcs}, {took:.1f} s)")
    got, rcs, err, _, took = term_run("m.systemd_kills_group=lambda: False; m.STOP_KILL_S=60.0; m.STOP_REPEAT_S=1.0", True, (0, 1.5))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC -9"] and "a second SIGTERM came" in err and took < 6,
          f"a second SIGTERM after STOP_REPEAT_S kills a server that ignored the first, and says so ({len(got)}, {rcs}, {took:.1f} s)")
    got, rcs, err, _, _ = term_run("m.systemd_kills_group=lambda: ('njae-server.service', True); m.systemd_stopping=lambda u: False; m.STOP_KILL_S=2.0", True, (0,))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC -9"], f"control-group unit, not a systemd stop: an ignored SIGTERM is killed too ({len(got)}, {rcs})")

    stubdir = tempfile.mkdtemp()
    with open(os.path.join(stubdir, "systemctl"), "w") as f:
        f.write('#!/bin/sh\ncase "$STUB_STATE" in fail) exit 1;; *) echo "$STUB_STATE";; esac\n')
    os.chmod(os.path.join(stubdir, "systemctl"), 0o755)
    _path, _ss = os.environ.get("PATH", ""), os.environ.get("STUB_STATE")
    res = []
    try:
        os.environ["PATH"] = stubdir + os.pathsep + _path
        for st in ("deactivating", "active", "fail"):
            os.environ["STUB_STATE"] = st
            res.append(mc.systemd_stopping(("moe-cache-server.service", True)))
    finally:
        os.environ["PATH"] = _path
        os.environ.pop("STUB_STATE", None) if _ss is None else os.environ.__setitem__("STUB_STATE", _ss)
    check(res == [True, False, None], f"the real systemd_stopping with a stub systemctl on PATH: deactivating / active / error ({res})")

    got, rcs, err, first, _ = term_run("m.systemd_kills_group=lambda: ('njae-server.service', True)", False, (0,), child_s=25,
                                       extra_env={"PATH": stubdir + os.pathsep + _path, "STUB_STATE": "fail"})
    lag = float(got[0][2]) - first if got else None
    check(len(got) == 1 and rcs == ["LAUNCHER-RC 0"] and lag is not None and 9.5 <= lag <= 12.5 and "could not be read" in err,
          f"unit state unreadable (real systemctl call, stub fails): the SIGTERM is passed on after the real {mc.SYSD_GRACE_S:g} s grace ({lag})")

# DeepSeek aaef9082 item 1: a SIGTERM is a stop on every path: a not-ready server that printed an out-of-memory line and ignores the SIGTERM (killed, rc -9)
# starts nothing again
if sys.platform.startswith("linux"):
    child5 = ("import signal,time,os,sys\n"
              "signal.signal(signal.SIGTERM, lambda s, f: print('GOT', flush=True)); print('PID', os.getpid(), flush=True)\n"
              "print('ggml_vulkan: Device memory allocation of 1 bytes failed. ErrorOutOfDeviceMemory', file=sys.stderr, flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20: time.sleep(0.05)\n")
    for _sd, _lbl in (("lambda: False", "plain"), ("lambda: ('njae-server.service', True)", "systemd's own stop")):
        drv5 = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
                "m.systemd_kills_group=%s; m.systemd_stopping=lambda u: True; m.STOP_KILL_S=2.0; "
                "again=lambda *a: (print('RETRY', flush=True), [sys.executable,'-c','print(\\'SECOND-START\\', flush=True)'])[1]; "
                "rc=m._run_child([sys.executable,'-c',%r], dict(os.environ), None, False, None, False, again, again, lambda rc, seen: (again(), dict(os.environ))); "
                "print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), _sd, child5)
        l5 = subprocess.Popen([sys.executable, "-c", drv5], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        lines5 = []
        threading.Thread(target=lambda: [lines5.append(x) for x in l5.stdout], daemon=True).start()
        end = time.monotonic() + 15
        while time.monotonic() < end and not any(x.startswith("PID ") for x in lines5):
            time.sleep(0.05)
        time.sleep(0.5)
        os.kill(l5.pid, signal.SIGTERM)
        if "systemd" in _lbl:
            time.sleep(3.0)
            os.killpg(os.getpgid(int([x for x in lines5 if x.startswith("PID ")][0].split()[1])), 9)    # systemd's own SIGTERM (ignored), then its SIGKILL
        try:
            l5.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(l5.pid, 9)
        time.sleep(0.2)
        o5 = [x.strip() for x in lines5]
        check(not any(x in ("RETRY", "SECOND-START") for x in o5) and sum(x.startswith("PID ") for x in o5) == 1 and any(x.startswith("LAUNCHER-RC") for x in o5),
              f"{_lbl}: a not-ready server with an out-of-memory line that ignores a SIGTERM is not started again ({[x for x in o5 if not x.startswith('GOT')]})")
        if "systemd" in _lbl:
            e5 = l5.stderr.read()
            check("out of memory?" not in e5 and "killed after the stop request" in e5,
                  f"systemd's own stop ended with SIGKILL: the exit line says killed after the stop, not 'out of memory?' ({[x for x in e5.splitlines() if 'stopped' in x]})")
    # DeepSeek 62d202bd item 2: the server crashes by itself (SIGSEGV) while it stops after a SIGTERM: no retry, and the crash is still said
    child6 = (PRELUDE + "import signal,time,os,sys\n"
              "def h(s, f):\n time.sleep(0.3); signal.signal(signal.SIGSEGV, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGSEGV)\n"
              "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
              "print('ggml_vulkan: Device memory allocation of 1 bytes failed. ErrorOutOfDeviceMemory', file=sys.stderr, flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20: time.sleep(0.05)\n")
    drv6 = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "m.systemd_kills_group=lambda: False; m.nvidia_driver_version=lambda path=None: None; "
            "again=lambda *a: (print('RETRY', flush=True), [sys.executable,'-c','print(\\'SECOND-START\\', flush=True)'])[1]; "
            "rc=m._run_child([sys.executable,'-c',%r], dict(os.environ), None, False, None, False, again, again, lambda rc, seen: (again(), dict(os.environ))); "
            "print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child6)
    l6 = subprocess.Popen([sys.executable, "-c", drv6], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    lines6 = []
    threading.Thread(target=lambda: [lines6.append(x) for x in l6.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines6):
        time.sleep(0.05)
    time.sleep(0.5)
    os.kill(l6.pid, signal.SIGTERM)
    try:
        l6.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(l6.pid, 9)
    time.sleep(0.2)
    e6 = l6.stderr.read()
    o6 = [x.strip() for x in lines6]
    check(not any(x in ("RETRY", "SECOND-START") for x in o6) and "LAUNCHER-RC -11" in o6 and "SIGSEGV" in e6,
          f"a server that crashes (SIGSEGV) while stopping after a SIGTERM, with an out-of-memory line: no retry, the crash is said ({o6[-1:]}, {[x for x in e6.splitlines() if 'SIGSEGV' in x]})")

# DeepSeek c3fbbc69: a SIGTERM while a retry is being planned stops it (read again right before the start); a stop from an earlier run_child call
# in the same process does not block a later call's retry; the exit line after such a stop is not "out of memory?"
_once2, _say2 = mc.run_child_once, mc.say
try:
    starts, said = [], []
    mc.say = lambda m, err=False: said.append(str(m))
    def once_oom(cmd, env, *a, **k):
        starts.append(cmd)
        return -9, {"ready": False, "oom": True, "kvabort": None, "user_stop": False, "guard": None, "last": ""}
    mc.run_child_once = once_oom
    def plan_then_stop():
        mc.STOP_ASKED = True               # as the SIGTERM handler does, while the retry is being planned
        return ["again"]
    mc.run_child(["first"], {}, None, False, None, False, plan_then_stop)
    check(starts == [["first"]] and not any("out of memory?" in x for x in said),
          f"a SIGTERM during the retry's planning: no retry starts, and the exit line does not say out of memory ({starts}, {said})")
    starts.clear()
    mc.run_child(["second"], {}, None, False, None, False, lambda: ["again"])
    check(starts == [["second"], ["again"]], f"a later run_child call in the same process (a real out-of-memory exit) still retries: the old stop is reset ({starts})")
finally:
    mc.run_child_once, mc.say = _once2, _say2
    mc.STOP_ASKED = False

# systemd_kills_group only for our own service: a terminal or app scope (INVOCATION_ID set) or the user manager above it is not one
check(mc._systemd_unit("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-x-2470.scope") == (None, False)
      and mc._systemd_unit("0::/user.slice/user-1000.slice/user@1000.service/app.slice/moe-cache-server.service") == ("moe-cache-server.service", True)
      and mc._systemd_unit("0::/system.slice/moe-cache-server.service") == ("moe-cache-server.service", False),
      "systemd unit read from the cgroup leaf only (a scope or user@.service higher up is not our service)")
if sys.platform.startswith("linux"):
    _env, _run, _unit = os.environ.get("INVOCATION_ID"), mc.subprocess.run, mc._systemd_unit
    try:
        os.environ["INVOCATION_ID"] = "x"
        mc._systemd_unit = lambda t: ("moe-cache-server.service", True)
        res = []
        for mp in (os.getpid(), os.getppid(), mc._ancestors()[2] if len(mc._ancestors()) > 3 else os.getppid(), 1):
            mc.subprocess.run = lambda *a, mp=mp, **k: subprocess.CompletedProcess(a, 0, stdout=f"KillMode=control-group\nMainPID={mp}\n", stderr="")
            res.append(bool(mc.systemd_kills_group()))
        check(res == [True, True, True, False], f"control-group seen only when the unit's main process is the launcher or an ancestor (a wrapper's grandchild too), not pid 1 ({res})")
        mc.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="deactivating\n", stderr="")
        s1 = mc.systemd_stopping(("u.service", True))
        mc.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="active\n", stderr="")
        s2 = mc.systemd_stopping(("u.service", True))
        mc.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="", stderr="")
        s3 = mc.systemd_stopping(("u.service", True))
        check((s1, s2, s3) == (True, False, None), f"systemd_stopping: deactivating = systemd's stop, active = another SIGTERM, unreadable = None ({(s1, s2, s3)})")
    finally:
        mc.subprocess.run, mc._systemd_unit = _run, _unit
        if _env is None:
            os.environ.pop("INVOCATION_ID", None)
        else:
            os.environ["INVOCATION_ID"] = _env
# LAUNCHER-1431: an exception in the setup after the spawn (here: the log thread cannot start) stops the server and gives Ctrl-C back
real_start, real_popen, real_handler, spawned = threading.Thread.start, mc.subprocess.Popen, signal.getsignal(signal.SIGINT), []
def no_pump(self):
    if getattr(getattr(self, "_target", None), "__name__", "") == "pump":
        raise RuntimeError("can't start new thread")
    real_start(self)
def keep_popen(*a, **k):
    spawned.append(real_popen(*a, **k))
    return spawned[-1]
try:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Thread.start, mc.subprocess.Popen = no_pump, keep_popen
    try:
        mc.run_child_once([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), allow_sleep=True)
        raised = False
    except RuntimeError:
        raised = True
    handler = signal.getsignal(signal.SIGINT)
finally:
    threading.Thread.start, mc.subprocess.Popen = real_start, real_popen
    signal.signal(signal.SIGINT, real_handler)
child_proc = spawned[-1]
try:
    child_proc.wait(timeout=5); gone = True
except subprocess.TimeoutExpired:
    gone = False
    child_proc.kill()
check(raised and gone, "a setup exception after the spawn: it reaches the caller and the server is stopped")
check(handler is signal.default_int_handler, "a setup exception after the spawn: Ctrl-C works again (the hold handler is not left installed)")

# Codex critic 12-15 fix 2: a SECOND Ctrl-C during that cleanup, with a server that ignores SIGTERM, still ends in the kill, reaps it and keeps the original error
stubborn = "import time; time.sleep(60)"        # SIGTERM is ignored from the start (preexec_fn below: SIG_IGN survives exec, no race with the child's own start-up)
spawned2, real_handler2 = [], signal.getsignal(signal.SIGINT)
def keep_popen2(*a, **k):
    pre = k.pop("preexec_fn", None)
    def both():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if pre:
            pre()
    spawned2.append(real_popen(*a, preexec_fn=both, **k))
    return spawned2[-1]
def ctrl_c_later():
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGINT)
try:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Thread.start, mc.subprocess.Popen = no_pump, keep_popen2
    threading.Thread(target=ctrl_c_later, daemon=True).start()
    t0 = time.monotonic()
    try:
        mc.run_child_once([sys.executable, "-c", stubborn], dict(os.environ), allow_sleep=True)
        err2 = None
    except BaseException as e:
        err2 = e
    took = time.monotonic() - t0
finally:
    threading.Thread.start, mc.subprocess.Popen = real_start, real_popen
    signal.signal(signal.SIGINT, real_handler2)
c2 = spawned2[-1]
try:
    c2.wait(timeout=3); gone2 = True
except subprocess.TimeoutExpired:
    gone2 = False
    c2.kill()
check(isinstance(err2, RuntimeError) and "new thread" in str(err2), f"cleanup + second Ctrl-C: the ORIGINAL setup error reaches the caller ({err2!r})")
check(gone2 and c2.returncode == -9 and took < 5, f"cleanup + second Ctrl-C: the server that ignores SIGTERM is killed and reaped ({c2.returncode}, {took:.1f} s, not the 10 s grace)")

# row 9 (critic): a server ended after Ctrl-C is never retried
calls = []
_once, _sayexit = mc.run_child_once, mc.say_exit
try:
    def fake_once(cmd, env, *a, **k):
        calls.append(cmd)
        return -9, {"ready": False, "oom": True, "kvabort": "x", "user_stop": True, "guard": None}
    mc.run_child_once = fake_once
    mc.say_exit = lambda *a, **k: None
    with contextlib.redirect_stderr(io.StringIO()):
        mc._run_child(["x"], {}, None, False, None, False, lambda: ["again"], lambda: ["again"], lambda rc, seen: (["again"], {}))
    check(len(calls) == 1, f"a server killed after Ctrl-C starts nothing again ({len(calls)} start)")
finally:
    mc.run_child_once, mc.say_exit = _once, _sayexit
with tempfile.TemporaryDirectory() as d2:
    with open(os.path.join(d2, "m-00001-of-99999999.gguf"), "wb") as f:
        f.write(b"x")
    try:
        mc.model_file_bytes(os.path.join(d2, "m-00001-of-99999999.gguf"), strict=True); big = False
    except OSError:
        big = True
    check(big, "strict: a huge shard count in the name is refused at once (no huge set)")

# critic 4: a complete set plus a stray backup still sizes (canonical shards only); an exit after Ctrl-C is not called an out-of-memory kill; the busy thread honours quiet planning
with tempfile.TemporaryDirectory() as d3:
    for i in (1, 2):
        with open(os.path.join(d3, f"m-0000{i}-of-00002.gguf"), "wb") as f:
            f.truncate(1000)
    with open(os.path.join(d3, "m-00001-backup-of-00002.gguf"), "wb") as f:
        f.truncate(5000)
    check(mc.model_file_bytes(os.path.join(d3, "m-00001-of-00002.gguf"), strict=True) == 2000, "strict: a complete set plus a stray `-backup-of-` file is 2 canonical shards")
err = io.StringIO()
with contextlib.redirect_stderr(err):
    mc.say_exit(-9, {"user_stop": True, "user_escalated": True, "ready": False, "last": "", "guard": None}, False)
check("out of memory" not in err.getvalue() and "after Ctrl-C" in err.getvalue(), "an exit after Ctrl-C says the launcher stopped it, not 'out of memory'")
check("out of memory?" in mc.exit_reason(-9, False) and "out of memory" not in mc.exit_reason(-9, False, after_stop=True) and "SIGSEGV" in mc.exit_reason(-11, False, after_stop=True),
      "exit_reason: SIGKILL after a stop is not called out of memory; SIGSEGV is still named")
mc.busy_programs, mc.win_tool, mc.subprocess.run = (lambda timeout=30: [{"name": "x.exe", "kind": "gpu", "value": 9, "what": "9 %"}]), (lambda n: n), (lambda *a, **k: types.SimpleNamespace(stdout="", returncode=0))
try:
    mc._TL.quiet = 1
    e2 = io.StringIO()
    with contextlib.redirect_stderr(e2):
        mc.warn_heavy_background(); time.sleep(0.5)
    check("x.exe" not in e2.getvalue(), "quiet planning: the busy hint is not printed by a thread")
    mc._TL.quiet = 0
    e3 = io.StringIO()
    with contextlib.redirect_stderr(e3):
        mc.warn_heavy_background(); time.sleep(0.5)
    check("x.exe" in e3.getvalue(), "normal start: a qualifying busy program is still said")
finally:
    mc._TL.quiet = 0
    mc.busy_programs, mc.win_tool, mc.subprocess.run = mc_busy, mc_tool, mc_run

err = io.StringIO()
with contextlib.redirect_stderr(err):
    mc.say_exit(0, {"user_stop": True, "user_escalated": False, "ready": True, "last": "", "guard": None}, False)
check("did not exit by itself" not in err.getvalue(), "a graceful exit (rc 0) after Ctrl-C is not called a forced stop")
# critic 6: a model path with a doubled slash sizes like the normal one
with tempfile.TemporaryDirectory() as d4:
    for i in (1, 2):
        with open(os.path.join(d4, f"m-0000{i}-of-00002.gguf"), "wb") as f:
            f.truncate(1000)
    check(mc.model_file_bytes(d4 + "//m-00001-of-00002.gguf", strict=True) == 2000, "strict: `dir//m-00001-of-00002.gguf` sizes both shards")
# LAUNCHER-2023 N3 (critic dc7af1db): strict sizing takes the planner's one part list: an unpadded set the planner accepts sizes (its own :05d names refused it),
# its tenth part counted; a part missing or a part number outside the set is still an error (SplitModelError is an OSError)
with tempfile.TemporaryDirectory() as d5:
    for i in range(1, 11):
        with open(os.path.join(d5, f"u-{i}-of-10.gguf"), "wb") as f:
            f.truncate(100 * i)
    check(mc.model_file_bytes(os.path.join(d5, "u-1-of-10.gguf"), strict=True) == 5500, "LAUNCHER-2023 N3: strict sizes an unpadded -1-of-10 set, the tenth part too (5500 bytes)")
    os.remove(os.path.join(d5, "u-10-of-10.gguf"))
    for name, what in (("u-1-of-10.gguf", "part 10 missing"), ("u-11-of-10.gguf", "a part number outside the set")):
        try:
            mc.model_file_bytes(os.path.join(d5, name), strict=True); _n3 = None
        except OSError as e:
            _n3 = str(e)
        check(_n3 is not None and ("m-10" in _n3 or "u-10-of-10.gguf" in _n3 or "part 11 of 10" in _n3), f"LAUNCHER-2023 N3: strict: {what} is an error that says why ({_n3})")
mix = ("  Vulkan0: Intel(R) Arc(TM) Graphics (20000 MiB, 19000 MiB free)\n  Vulkan1: Intel(R) Arc(TM) A770 Graphics (16000 MiB, 15000 MiB free)\n")
agm = mc.auto_gpu_device([], mix)
check(agm is not None and agm[0] == "Vulkan1", "Core Ultra iGPU beside an Arc A770 card: the card is used")
# row 10: our-PC constants are labelled in the plan lines
M = types.SimpleNamespace
GIB = 2 ** 30
class Mach(mc.Machine):
    def __init__(self): self.total = 31.1 * GIB
    @property
    def windows(self): return True
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
    def mem_for_server(self, ram_gb): return 20 * GIB
    def mem_available(self): return 20 * GIB
    def mem_total(self): return self.total
    def mem_cap(self): return self.total - 4 * GIB
    def cgroup_limit(self): return None
a, _, _ = mc.parse_server(["m.gguf", "--no-pin"])
out = io.StringIO()
os.environ.pop("MOE_CACHE_RAM_GIB", None)
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", Mach())
check("guesses from our test PC" in out.getvalue(), "the RAM line labels the 3.0 + 3.5 GiB constants as our test PC's")
src = launcher_src.read_launcher_src()
for key in ("our-PC rule, not measured: 0 when the server may use under 16 GB", "context checkpoints: 8 per conversation (our default", "our-PC rule, not measured: a fixed figure", "a value from our test PC, not measured on this machine"):
    check(key in src, f"label present: {key[:40]}")
# LAUNCHER-1431: regression tests for the earlier 1408 and 1409 fixes through the whole `server --dry-run` path (the fake machines of launch_plan_test). They add coverage, not a fix:
# they already pass on 43f6ad10 and fail only when those two fixes are taken out.
import struct  # noqa: E402
sys.path.insert(0, HERE)
import launch_plan_test as lp, sparsefile  # noqa: E402,E401
def stock_env():
    os.environ["MOE_CACHE_STOCK_WHEN_FITS"] = "1"
with tempfile.TemporaryDirectory() as d:
    first = os.path.join(d, "m-00001-of-00002.gguf")
    lp.make_synthetic_model(first, n_layers=40, ne1=256)          # about 8.7 GiB: alone it fits the RAM
    for gib, want in ((0.1, "none"), (10, "mmap")):          # 10 GiB more still fits the engine rule (stock), but not a private copy
        with open(os.path.join(d, "m-00002-of-00002.gguf"), "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0)); sparsefile.truncate(f, int(gib * 2**30))
        r = lp.run_case("linux", ["--vram", "8", "--gpu-cache", "auto"], [], first, d, call=stock_env)
        line = next((x for x in r["stdout"].splitlines() if "llama-server" in x and " -m " in x), "")
        check(r["rc"] == 0 and "--moe-cache-mib" in line and "LD_PRELOAD" not in line and f"--load-mode {want}" in line, f"full dry run, second shard {gib} GiB: stock engine, --load-mode {want}")
    one = os.path.join(d, "one.gguf")
    lp.make_synthetic_model(one)
    lp.MACHINES["win_no_commit"] = dict(lp.MACHINES["win"], commit=(40e9, 0.0))
    for name, want in (("win_no_commit", 1), ("win", 0)):
        r = lp.run_case(name, ["--ctx", "131072"], [], one, d)
        n = r["stderr"].count("not starting: this model at this context needs")
        check(r["rc"] == want and n == want and r["stderr"].count("would REFUSE") == want and "llama-server" in r["stdout"],
              f"full dry run on {name}: exit {r['rc']} (want {want}), the reason printed {n} time(s), the plan printed")
print("launcher audit fixes test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: launcher_audit_fixes_test ====
# ==== case: passthrough_order_test ====
#!/usr/bin/env python3
"""TRAPS-C: in src/mc_state.inl the NJAE_DISABLE check and the backend API / ABI checks come before the pass-through return
(`if (!gib) { ... pass-through ...; return; }`), so a disabled or mismatched plugin says so, sets disabled = true and claims nothing in
pass-through mode too. Before the fix the pass-through return came first and skipped all three.

Limit: this is a source-order lint on one file, not a run. It finds the first line of each check by its text and compares line numbers; it does
not prove that every path reaches the checks (a new early return above them, or a check moved into a function that is never called, would pass),
nor that dev_supports_op honours `disabled`. It fails loudly when it cannot find a marker, so a rename is noticed rather than passed.
   python3 tests/passthrough_order_test.py"""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(HERE, "src", "mc_state.inl"), encoding="utf-8").read().splitlines()
dev = open(os.path.join(HERE, "src", "mc_device.inl"), encoding="utf-8").read()

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def first(pattern, what):
    rx = re.compile(pattern)
    for i, line in enumerate(src):
        if rx.search(line) and not line.lstrip().startswith("//"):
            return i + 1
    check(False, f"marker not found in src/mc_state.inl: {what} ({pattern})")
    return None

passthru = first(r'pass-through mode \(no cache\)', "the pass-through line")
gib_ret = first(r'if \(!gib\)', "the pass-through branch `if (!gib)`")
disable = first(r'\("MOE_CACHE_DISABLE"\)', "the NJAE_DISABLE read")
api = first(r'moe_cache_api_of_ggml\(', "the backend API check")
abi = first(r'ggml_abi_mismatch\(\)', "the ABI check")
if None not in (passthru, gib_ret, disable, api, abi):
    check(gib_ret <= passthru, f"`if (!gib)` (line {gib_ret}) opens the pass-through branch (line {passthru})")
    check(disable < gib_ret, f"NJAE_DISABLE check (line {disable}) is before the pass-through return (line {gib_ret})")
    check(api < gib_ret, f"backend API check (line {api}) is before the pass-through return (line {gib_ret})")
    check(abi < gib_ret, f"ABI check (line {abi}) is before the pass-through return (line {gib_ret})")
    # the DISABLE check uses the shared boolean parse (MOE_CACHE_DISABLE=false must not disable)
    check(re.search(r'env_on\("MOE_CACHE_DISABLE"\)', src[disable - 1]) is not None, "NJAE_DISABLE is read with mcenv::env_on")
# a disabled plugin claims no op
m = re.search(r'bool dev_supports_op\([^)]*\)\s*\{\s*if \(S\(\)\.disabled\)\s*\{\s*return false;', dev)
check(m is not None, "dev_supports_op returns false first when the plugin is disabled")
# TOOLS-1738: a set-but-empty MOE_CACHE_SIZE_GIB gets its own message (both ways out), after the pass-through return and before the size is parsed
empty = first(r'if \(!\*gib\)', "the empty-size check `if (!*gib)`")
emsg = first(r'NJAE_SIZE_GIB is set but empty: unset it for pass-through mode, or give a size in GiB or auto', "the empty-size message")
parse = first(r'parse_gib\("MOE_CACHE_SIZE_GIB"', "the size parse")
auto = first(r'strcmp\(gib, "auto"\)', "the auto branch")
if None not in (empty, emsg, parse, auto, gib_ret):
    check(gib_ret < empty < auto < parse, f"empty check (line {empty}) is after the pass-through return (line {gib_ret}) and before the auto branch (line {auto}) and the parse (line {parse})")
    check(empty < emsg <= empty + 2 and re.search(r'^\s*fail\(', src[emsg - 1]), f"the empty-size message (line {emsg}) is a fail() right under the check")

if fails:
    print(f"passthrough_order_test: {len(fails)} failure(s)")
    sys.exit(1)
print("passthrough_order_test: all checks passed")
# ==== end: passthrough_order_test ====
# ==== case: project_id_test ====
#!/usr/bin/env python3
"""server.id of a --project folder must record the KV types the server really runs with (--fast / 128k context add -ctk q8_0 -ctv q8_0 after the
identity used to be written), or a state saved with q8_0 KV is restored into an f16 server.
   python3 tests/project_id_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launch_plan_test as lp
mc = lp.mc

tmp = tempfile.mkdtemp(prefix="project-id-")
model = os.path.join(tmp, "synth.gguf")
lp.make_synthetic_model(model)
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def sid(opts, extra=()):
    shutil_dir = os.path.join(tmp, "cache", "slots", "p")
    if os.path.isdir(shutil_dir):
        for f in os.listdir(shutil_dir):
            os.unlink(os.path.join(shutil_dir, f))
    started = []
    def hold():
        mc.run_launch_plan = lambda plan: started.append(plan) or 0
    lp.run_case("linux", ["--ram", "12", "--project", "p", *opts], list(extra), model, tmp, flag="--no-starter", call=hold)
    return open(os.path.join(shutil_dir, "server.id")).read().strip(), started[0]

real = mc.run_launch_plan
i, plan = sid(["--fast"])
check(i.endswith("-q8_0-q8_0"), "--fast: server.id says q8_0 KV (got ...%s)" % i[-24:])
check(i == mc.model_identity(model, plan.ctx, "q8_0", "q8_0"), "--fast: server.id equals the identity of the command that runs")
# the floor's stock twin (planned after ours, f16 KV) must not write server.id: where the floor KEEPS our first plan nothing writes it again afterwards
# (experimental 51207650 recorded f16 for a q8_0 server in both cases below; found with LAUNCHER-1728 fix 1)
for more, what in ((["--vram", "24"], "a 24 GB card"), (["--ctx", "131072"], "128k context")):
    i, plan = sid(["--fast"] + more)
    kept = isinstance(getattr(plan, "floor", None), dict) and plan.floor.get("applied") and not plan.floor.get("adopted")
    check(kept, f"--fast, {what}: the floor keeps our first plan (the case where the twin wrote last; floor {getattr(plan, 'floor', None) and {k: plan.floor.get(k) for k in ('applied', 'adopted')}})")
    check(i == mc.model_identity(model, plan.ctx, "q8_0", "q8_0") and "-ctk q8_0" in " ".join(map(str, plan.cmd)),
          f"--fast, {what}: server.id is the running q8_0 command's identity, not the floor twin's f16 (got ...{i[-24:]})")
i, plan = sid([])
check(i.endswith("-f16-f16"), "no --fast: server.id says f16 KV")
i, plan = sid([], ["-ctk", "q4_0", "-ctv", "q4_0"])
check(i.endswith("-q4_0-q4_0"), "own -ctk/-ctv: recorded")
mc.run_launch_plan = real

# AUD-039: `project save` against a server that runs another model must not stamp the folder's identity on the state
import http.server, threading, json
props = {"model_path": "/models/other-model.gguf"}
class Fake(http.server.BaseHTTPRequestHandler):
    def _send(self, body):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self):
        self._send(props)
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0)); self._send({"ok": True})
    def log_message(self, *a): pass
srv = http.server.HTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = "http://127.0.0.1:%d" % srv.server_address[1]
mc.CACHE_DIR = os.path.join(tmp, "cache2")
sd = os.path.join(mc.CACHE_DIR, "slots", "pp"); os.makedirs(sd)
open(os.path.join(sd, "server.id"), "w").write("my_model_q4_gguf-1234-abcd-c4096-f16-f16\n")
mc.say = lambda *a, **k: None
mc.project(["save", "pp", "--url", url, "--api-key", "x"])
check(not os.path.exists(os.path.join(sd, "pp.bin.id")), "project save: a server running another model does not get the folder's identity")
props["model_path"] = "/models/my_model_q4.gguf"
mc.project(["save", "pp", "--url", url, "--api-key", "x"])
check(open(os.path.join(sd, "pp.bin.id")).read().strip().startswith("my_model_q4_gguf-1234"), "project save: the matching model gets it")
os.unlink(os.path.join(sd, "pp.bin.id")); props.clear()
mc.project(["save", "pp", "--url", url, "--api-key", "x"])
check(os.path.exists(os.path.join(sd, "pp.bin.id")), "project save: a server that does not report its model keeps the old behaviour")
print("\nall project id tests passed" if not fails else f"\n{len(fails)} FAILED")
sys.exit(1 if fails else 0)
# ==== end: project_id_test ====
# ==== case: scale_guard_plan_test ====
#!/usr/bin/env python3
"""ENGINE-1652: the expert-scale guard on the real launch path (critic 51fc0c3b, S1 / B1 / B2 / S2 / S3 / S5 / S7 / S8). launch_plan runs on synthetic GGUF headers
(tests/loop_plan_test.py's Inkling facts) with per-expert `_exps.scale` tensors of shape [128], through tests/launch_plan_test.py's FakeMachine: no model, no GPU.
Fails when the guard call in _launch_plan is removed or moved before a stage that sets NJAE_GPU_MIN_TOKENS, when a plugin start builds its load
environment without plugin_load_env, or when the start lines contradict the guard."""
import contextlib, io, os, re, struct, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "planner"), os.path.join(ROOT, "bin")]
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


import sparsefile  # noqa: E402

src = open(os.path.join(HERE, "loop_plan_test.py"), encoding="utf-8").read()
a0, a1 = src.index("MiB, GiB = "), src.index('tmp = tempfile.mkdtemp(prefix="loop-plan-")')
ns = {"sparsefile": sparsefile, "struct": struct, "os": os}
exec(src[a0:a1], ns)
_s, _val = ns["_s"], ns["_val"]
SCALES = [False]


def write_gguf(path, meta, tensors):
    """loop_plan_test's writer, with real shapes: a scale tensor is [128] F32 (512 bytes), the rest keep their 1-value shape and their byte size."""
    if SCALES[0]:
        tensors = list(tensors) + [(f"blk.{i}.ffn_{k}_exps.scale", 512) for i in range(20) for k in ("down", "gate")]
    kv = [_s(k) + _val(v) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        dim = 128 if name.endswith(".scale") else 1
        infos.append(_s(name) + struct.pack("<I", 1) + struct.pack("<Q", dim) + struct.pack("<IQ", 0, off))
        off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        sparsefile.truncate(f, len(head) + off)


ns["write_gguf"] = write_gguf
with contextlib.redirect_stdout(io.StringIO()):
    import launch_plan_test as lpt  # noqa: E402
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

tmp = tempfile.mkdtemp(prefix="scale-guard-")
SCALES[0] = True
INK = os.path.join(tmp, "inkling-loop.gguf"); ns["inkling"](INK)
PLAINSC = os.path.join(tmp, "plain-scaled.gguf"); ns["inkling"](PLAINSC, looped=False)
SCALES[0] = False
LOOPNS = os.path.join(tmp, "loop-noscale.gguf"); ns["inkling"](LOOPNS)
PLAIN = os.path.join(tmp, "plain.gguf"); ns["inkling"](PLAIN, looped=False)
LIB = os.path.join(tmp, "libggml-moe-cache.so"); open(LIB, "w").close()
open(os.path.join(tmp, "libmoe-cache-exit.so"), "w").close()      # ENGINE-1863 round 3: a kit ships the exit library next to the plugin, so exit_preload adds no line here (it would on a machine with the NVIDIA driver)
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False
LS = os.path.join(tmp, "ls"); open(LS, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\n"); os.chmod(LS, 0o755)


class VK(lpt.FakeMachine):
    def list_devices(self, ls): return f"Available devices:\n  Vulkan0: Fake GPU ({self.vram_mib} MiB, {self.free_mib} MiB free)\n"
    def nvidia_reports(self): return False


EXL = "njae: the plugin's CPU executor is off for this model"
GUARD_PREFIXES = ("njae: long-prompt GPU block off for this model", "njae: the plugin's CPU executor is off for this model", "njae: WARNING: your NJAE_", "njae: WARNING: your MOE_CACHE_")


def run(model, args, envset=None, M=lpt.FakeMachine, vram=(8188, 7600), ram="16"):
    for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_PROMPT_OFFLOAD", "MOE_CACHE_LOOP_FIT", "MOE_CACHE_GPU_PACK"):
        os.environ.pop(k, None)
    os.environ.update(envset or {})
    mc._LS_BUILD.clear()
    a, ex, argv = mc.parse_server([model, "--llama-server", LS, "--ram", ram, *args])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        plan = mc.launch_plan(a, ex, argv, machine=M(tmp, *vram), quiet=True)
    env = dict(plan.env)
    notes = [t for t, _ in plan.notes]
    # LAUNCHER-1646: the floor's own block lines (block off where llama.cpp's GPU layers leave under the block headroom; its WARNING on your MOE_CACHE_GPU_MIN_TOKENS
    # there) are not the guard's: they are left out of the guard's lines, and a 0 the floor set (plan.floor block_off) is the floor's, not the guard's
    return env.get("MOE_CACHE_GPU_MIN_TOKENS"), [n for n in notes if n.startswith(GUARD_PREFIXES) and "block headroom" not in n], notes, plan


def floor_off(plan):
    return bool((getattr(plan, "floor", None) or {}).get("block_off"))


# 0. the detector reads shapes (D2)
check(mc.expert_scale_tensors(INK) == 40 and mc.expert_scale_tensors(PLAINSC) == 40, "the detector counts the 40 [128] scale tensors of the synthetic files")
check(mc.expert_scale_tensors(PLAIN) == 0 and mc.expert_scale_tensors(LOOPNS) == 0, "files without scales count 0")

for M in (lpt.FakeMachine, VK):
    nm = M.__name__
    # S1: every plugin launch of a scaled model ends with 0 and one line, whatever earlier stage set the variable
    for label, model, args in (("looped default 8k", INK, ["--ctx", "8192"]), ("looped --always-plugin 64k", INK, ["--ctx", "65536", "--always-plugin"]),
                               ("looped --fast", INK, ["--ctx", "8192", "--fast", "--always-plugin"]), ("looped --exact", INK, ["--ctx", "8192", "--exact", "--always-plugin"]),
                               ("plain scaled --fast (its 64 replaced)", PLAINSC, ["--ctx", "8192", "--fast"]), ("plain scaled 64k", PLAINSC, ["--ctx", "65536"])):
        v, g, notes, plan = run(model, args, M=M)
        if plan.engine.startswith("stock"):
            check(v is None and not g, f"{nm} {label}: the engine went stock: no plugin variable, no line")
            continue
        check(v == "0" and len(g) == 1, f"{nm} {label}: NJAE_GPU_MIN_TOKENS=0 and one guard line [got {v}, {len(g)} lines]")
        check(dict(plan.env).get("MOE_CACHE_EXEC") == "0" and "NJAE_EXEC=0" in (g[0] if g else ""), f"{nm} {label}: B1 (critic 8ac795f5): the executor is off too, and the line says so")
        check(not any("still runs" in n and "GPU block" in n for n in notes), f"{nm} {label}: no line says the block still runs")
        check("MOE_CACHE_GPU_BLOCK_CAP_MIB" not in dict(plan.env), f"{nm} {label}: S4: no block room is capped for a block that is off")
    # B2: with your -ub the long-prompt line no longer says the block still runs
    v, g, notes, plan = run(INK, ["--ctx", "65536", "--always-plugin", "--ub", "512"], M=M)
    check(v == "0" and not any("still runs at -ub" in n for n in notes), f"{nm} B2: -ub 512 on a scaled model: no 'still runs at -ub 512' next to the guard")
    # S8: your --no-op-offload: one line, not two
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--", "--no-op-offload"], M=M)
    check(v == "0" and len(g) == 1 and not any("set NJAE_GPU_MIN_TOKENS yourself to keep the block" in n for n in notes),
          f"{nm} S8: your --no-op-offload on a scaled model: one line, and no invitation to switch the block back on")
    # S3: --hybrid's bank is named
    v, g, notes, plan = run(PLAINSC, ["--ctx", "8192", "--hybrid"], M=M)
    check(v == "0" and len(g) == 1 and "--hybrid" in g[0], f"{nm} S3: --hybrid on a scaled model: the line says the bank is off too [{g}]")
    # S5 / E3: --cpu-only: no block line, but the executor's own one line
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--cpu-only"], M=M)
    check(len(g) == 1 and g[0].startswith(EXL) and dict(plan.env).get("MOE_CACHE_EXEC") == "0", f"{nm} E3: --cpu-only: one line, the executor's [{g}]")
    # S2: your value wins, with a WARNING; with MOE_CACHE_GPU_PACK=0 no warning
    # S2 / E1: your MOE_CACHE_GPU_MIN_TOKENS decides the block only; the executor is off whatever it says (one executor line each)
    for envv, warn in (({"MOE_CACHE_GPU_MIN_TOKENS": "32"}, True), ({"MOE_CACHE_GPU_MIN_TOKENS": "32", "MOE_CACHE_GPU_PACK": "0"}, False),
                       ({"MOE_CACHE_GPU_MIN_TOKENS": "0"}, False), ({"MOE_CACHE_GPU_MIN_TOKENS": "-1"}, False)):
        v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], envv, M=M)
        ex = [l for l in g if l.startswith(EXL)]; wn = [l for l in g if "WARNING" in l]
        check(dict(plan.env).get("MOE_CACHE_EXEC") == "0" and len(ex) == 1 and len(wn) == (1 if warn else 0) and len(g) == 1 + warn and v is None,
              f"{nm} E1 {envv}: your block value kept, executor off with its own line, WARNING {'yes' if warn else 'no'} [{v}, {g}]")
        os.environ.pop("MOE_CACHE_GPU_PACK", None)
    # E2: your MOE_CACHE_EXEC=1 / 2 is kept, with a WARNING; your 0 is kept, no warning
    for ev, warn in (("1", True), ("2", True), ("0", False), ("-1", False), ("00", False), ("off", False), ("on", True)):
        v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_EXEC": ev}, M=M)
        wn = [l for l in g if "WARNING: your NJAE_EXEC" in l]
        check(len(wn) == (1 if warn else 0) and v == "0" and "NJAE_EXEC=0" not in [l for l in g if not l.startswith("njae: WARNING")][0],
              f"{nm} E2 NJAE_EXEC={ev}: kept, WARNING {'yes' if warn else 'no'}, the block line does not claim the executor off [{g}]")
    os.environ.pop("MOE_CACHE_EXEC", None)
    # E4: --fast on a scaled model: no routing env, and its line does not claim a skip
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin", "--fast"], M=M)
    check("MOE_CACHE_ROUTE" not in dict(plan.env) and any("--fast: no expert is skipped for this model" in n for n in notes)
          and not any("low-ranked experts that are not in RAM are skipped" in n for n in notes), f"{nm} E4: --fast: no skip claimed, none set")
    # not touched: stock, models without scales
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--stock"], M=M)
    check(v is None and not g, f"{nm} --stock: untouched")
    v, g, notes, plan = run(LOOPNS, ["--ctx", "8192", "--always-plugin"], M=M)
    check((v != "0" or floor_off(plan)) and not g, f"{nm} looped model without scales: untouched by the guard [{v}, floor block off {floor_off(plan)}]")
    v, g, notes, plan = run(PLAIN, ["--ctx", "8192", "--always-plugin"], M=M)
    check((v != "0" or floor_off(plan)) and not g, f"{nm} plain model without scales: untouched by the guard [{v}, floor block off {floor_off(plan)}]")

# S7: a plugin build that packs the scales switches the guard off
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed2\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check((v != "0" or floor_off(plan)) and not g, f"S7: a plugin with expert_scales=packed2: no guard [{v}, {g}, floor block off {floor_off(plan)}]")
# L2 (ENGINE-1652): with a fixed (packed2) plugin the looped note never says the executor runs the scaled layers (--no-floor reaches the note)
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "leaves the expert layers with per-expert scales to llama.cpp" in _ln[0] and "expert executor runs it" not in _ln[0],
      f"L2: packed2 + scaled looped model: the note says the executor leaves the scaled layers [{_ln[:1]}]")
_ln = [n for n in run(LOOPNS, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(all("per-expert scales" not in n for n in _ln), f"L2: a looped model without scales: no scale wording [{_ln[:1]}]")
os.environ["MOE_CACHE_EXEC"] = "0"      # W3: your MOE_CACHE_EXEC=0: the note says the executor is off, not that it leaves the scaled layers
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "its CPU executor is off: your NJAE_EXEC" in _ln[0] and "leaves the expert layers" not in _ln[0],
      f"W3: packed2 + NJAE_EXEC=0: the note says the executor is off [{_ln[:1]}]")
os.environ["MOE_CACHE_EXEC"] = "1"
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "leaves the expert layers with per-expert scales" in _ln[0], f"W3: packed2 + NJAE_EXEC=1: the scaled-layer wording stays [{_ln[:1]}]")
os.environ.pop("MOE_CACHE_EXEC", None)
# F1 (critic e6b7fc42, ENGINE-1652 2.1): a build whose executor applies the scales (exec_scales=applied) runs the scaled layers: the note says so
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed2 exec_scales=applied\0")
mc._SCALE_PACK_CACHE.clear()
_ln = [n for n in run(INK, ["--ctx", "65536", "--no-floor"])[2] if "looped model:" in n]
check(len(_ln) == 1 and "the plugin's expert executor runs it" in _ln[0] and "leaves the expert layers" not in _ln[0],
      f"F1: packed2 + exec_scales=applied: the note says the executor runs it [{_ln[:1]}]")
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check(dict(plan.env).get("MOE_CACHE_EXEC") != "0" and not g, f"F1: exec_scales=applied: no executor guard [{dict(plan.env).get('MOE_CACHE_EXEC')}, {g}]")
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed2\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "32", "MOE_CACHE_EXEC": "1"})
check(not g and "MOE_CACHE_EXEC" not in dict(plan.env) or dict(plan.env).get("MOE_CACHE_EXEC") == "1", "S7: no warning either, the executor untouched")
os.environ.pop("MOE_CACHE_EXEC", None)
# E7: an older build marked only "expert_scales=packed" (packing, no executor gate) is not taken as fixed
with open(LIB, "wb") as f:
    f.write(b"\0moe-cache: active: expert_scales=packed\0")
mc._SCALE_PACK_CACHE.clear()
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"])
check(v == "0" and dict(plan.env).get("MOE_CACHE_EXEC") == "0" and len(g) == 1, f"E7: an expert_scales=packed build keeps both guards [{v}, {g}]")
open(LIB, "w").close(); mc._SCALE_PACK_CACHE.clear()
for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_GPU_PACK"):
    os.environ.pop(k, None)

# B1 / N3: every load_env( call in any bin/*.py file, any spelling (mc., _mc., m., self., machine., bare), goes through plugin_load_env
import glob as _glob  # noqa: E402
for path in sorted(_glob.glob(os.path.join(ROOT, "bin", "*.py"))):
    txt = open(path, encoding="utf-8").read()
    bad = []
    for m in re.finditer(r"(?<![\w])(?:[A-Za-z_][\w]*\.)*load_env\(", txt):
        line = txt[txt.rfind("\n", 0, m.start()) + 1: txt.find("\n", m.start())]
        if m.group(0).startswith("plugin_") or "plugin_load_env" in m.group(0):
            continue
        if re.match(r"\s*def load_env\(", line) or "def load_env(self" in line or "(machine.load_env if machine is not None else load_env)" in line:
            continue
        bad.append(line.strip()[:120])
    check(not bad, f"B1/N3: {os.path.basename(path)}: no load_env( call past plugin_load_env {bad}")

# B1: learn and diffusion get the guard
import moe_cache_subcmds as sub  # noqa: E402
_le = mc.load_env
mc.load_env = lambda ls, lib, method="auto": ([("LD_PRELOAD", lib), ("MOE_CACHE_PRELOAD", "1")], "preload")
said = []; _say = mc.say; mc.say = lambda m, *x, **k: said.append(m)
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and dict(load).get("MOE_CACHE_EXEC") == "0" and len([s_ for s_ in said if s_.startswith(GUARD_PREFIXES)]) == 1,
      "plugin_load_env: a scaled model gets the block and the executor off, and the line")
os.environ["MOE_CACHE_GPU_MIN_TOKENS"] = "0"; said.clear()
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_EXEC") == "0" and len(said) == 1 and said[0].startswith(EXL), f"E1: plugin_load_env with your MIN_TOKENS=0: executor off, its line [{said}]")
os.environ.pop("MOE_CACHE_GPU_MIN_TOKENS", None)
os.environ["MOE_CACHE_EXEC"] = "1"; said.clear()
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check("MOE_CACHE_EXEC" not in dict(load) and "NJAE_EXEC=0" not in (said[0] if said else "") and any("WARNING: your NJAE_EXEC=1" in x for x in said),
      f"plugin_load_env: a NJAE_EXEC of yours is kept, the line does not claim it off, E2 WARNING [{said}]")
os.environ.pop("MOE_CACHE_EXEC", None); said.clear()
said.clear()
load, method = mc.plugin_load_env(LS, LIB, "auto", PLAIN)
check("MOE_CACHE_GPU_MIN_TOKENS" not in dict(load) and not said, "plugin_load_env: a model without scales: untouched")
load, method = mc.plugin_load_env(LS, LIB, "auto", None)
check("MOE_CACHE_GPU_MIN_TOKENS" not in dict(load), "plugin_load_env: no model (a device probe): untouched")
mc.say = _say; mc.load_env = _le
check("plugin_load_env(" in open(os.path.join(ROOT, "bin", "moe_cache_subcmds.py"), encoding="utf-8").read().split("def learn(", 1)[1].split("\ndef ", 1)[0],
      "B1: learn loads through plugin_load_env")
check("plugin_load_env(" in open(os.path.join(ROOT, "bin", "moe_cache_subcmds.py"), encoding="utf-8").read().split("def diffusion_plan(", 1)[1].split("\ndef ", 1)[0],
      "B1: diffusion loads through plugin_load_env")


# N1: the cost half of the line follows the real placement: Inkling's normal plugin launch puts expert layers on the CPU with an -ot and --n-cpu-moe 0
for M in (lpt.FakeMachine, VK):
    v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], M=M)
    ot = mc.arg_after(plan.cmd, "-ot", "--override-tensor") or ""
    if "=CPU" in ot:
        check(len(g) == 1 and "are slower" in g[0] and "nothing is slower" not in g[0], f"{M.__name__} N1: experts on the CPU by -ot: the line says prompts are slower [{g}]")
    else:
        check(False, f"{M.__name__} N1: the synthetic Inkling plan should carry an -ot ...=CPU [{ot}]")
check(mc.cpu_side_experts("0", ["-ot", "blk\\.(0|1)\\.ffn_(up|down)_exps\\.weight=CPU"]) and not mc.cpu_side_experts("0", ["-ot", "blk\\.0\\.attn_q\\.weight=CPU"])
      and mc.cpu_side_experts("12", []) and mc.cpu_side_experts("0", ["--cpu-moe"]) and not mc.cpu_side_experts("0", []), "N1: cpu_side_experts reads --n-cpu-moe, --cpu-moe and expert -ot =CPU")

# N2: the variable is read as the plugin reads it: spaces = unset (guard on), +32 = 32 (your value, with the WARNING)
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "   "})
check(v == "0" and len(g) == 1 and "WARNING" not in g[0], f"N2: NJAE_GPU_MIN_TOKENS of spaces counts as unset: the guard applies [{v}, {g}]")
v, g, notes, plan = run(INK, ["--ctx", "8192", "--always-plugin"], {"MOE_CACHE_GPU_MIN_TOKENS": "+32"})
check(len(g) == 2 and "WARNING" in g[1] and g[0].startswith(EXL), f"N2: +32 is your 32 (the plugin's strtol): it wins, with the WARNING [{g}]")
for k in ("MOE_CACHE_GPU_MIN_TOKENS",):
    os.environ.pop(k, None)

# N5: an unreadable tensor table: the guard on, and the line says the scales are unknown
_ets = mc.expert_scale_tensors
mc.expert_scale_tensors = lambda m: None
said = []; _say2 = mc.say; mc.say = lambda m, *x, **k: said.append(m)
_le2 = mc.load_env
mc.load_env = lambda ls, lib, method="auto": ([("LD_PRELOAD", lib)], "preload")
load, method = mc.plugin_load_env(LS, LIB, "auto", INK)
check(dict(load).get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and len(said) == 1 and "could not be read" in said[0] and "unknown" in said[0],
      f"N5: unreadable table: guard on, the line says the scales are unknown [{said}]")
mc.expert_scale_tensors = _ets

# N6: diffusion_plan puts the line in its notes and says nothing
said.clear()
notes_ = []
load, method = mc.plugin_load_env(LS, LIB, "auto", INK, notes=notes_)
check(len(notes_) == 1 and "per-expert scales" in notes_[0] and not said, "N6: with notes=, the line goes into the notes, nothing is said")
_src2 = launcher_src.read_launcher_src() + "".join(open(os.path.join(ROOT, "bin", f_), encoding="utf-8").read() for f_ in ("moe_cache_subcmds.py",) if os.path.isfile(os.path.join(ROOT, "bin", f_)))
check("notes=notes" in _src2.split("def diffusion_plan(", 1)[1].split("\ndef ", 1)[0], "N6: diffusion_plan hands its notes to plugin_load_env")
# N7: check / doctor says the line (once: run_check reuses that load)
_chk = [l for l in _src2.splitlines() if 'plugin_load_env(lsp, lib, "auto", a.model' in l]
check(len(_chk) == 1 and "say_line=False" not in _chk[0], f"N7: check / doctor says the guard line [{_chk}]")

# D5a: your draft model (-md) with scaled experts brings the guard to a model without scales
mc.say = _say2; mc.load_env = _le2
v, g, notes, plan = run(PLAIN, ["--ctx", "8192", "--always-plugin", "--", "-md", INK])
check(v == "0" and len(g) == 1, f"D5a: a draft file with per-expert scales: the guard applies [{v}, {g}]")
check(len(mc.guard_models(PLAIN, ["-md", INK])) == 2 and mc.guard_models(PLAIN, ["-md", "/no/such.gguf"]) == [PLAIN], "D5a: guard_models: the model and an existing draft file")
mc.say = _say2; mc.load_env = _le2
# F2: MOE_CACHE_EXEC read as the plugin's flag_value reads it
check([mc.exec_value_on(x) for x in ("0", "00", "-1", "+0", " off ", "FALSE", "no", "1", "+2", "on", "yes", "x")] == [False] * 7 + [True] * 5, "F2: exec_value_on follows flag_value")
# E5: the looped-model note does not say the executor runs it when the guard turned it off
_lp = launcher_src.read_launcher_src()
_lp = _lp[_lp.index("def _loop_switch_plan("):]
_lp = _lp[:_lp.index("\ndef ")]
check('if getattr(a, "exec_guard", False):\n            who = "the plugin runs it (its CPU executor is off for this model)"' in _lp, "E5: the looped note follows the executor guard")
for k in ("MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_GPU_PACK"):
    os.environ.pop(k, None)
print("scale_guard_plan_test: " + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: scale_guard_plan_test ====
# ==== case: start_check_test ====
#!/usr/bin/env python3
"""ENGINE-1617 (issue 4): the start check (bin/moe_cache_probe.py + probe_check / _run_child / start_check_config in bin/moe_cache.py). A fake llama-server (a small HTTP
script that answers /health and POST /completion, garbage or good by its own -ub); no model, no GPU.
   python3 tests/start_check_test.py"""
import contextlib, io, json, os, sys, tempfile, time, atexit, shutil
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import moe_cache_probe as pr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))

# --- judge ---
good = {"content": " 41, 42, 43, 44, 45, 46, 47, 48", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
check(pr.judge(json.dumps(good)) == (True, ""), "judge: a normal answer passes")
check(not pr.judge(json.dumps({"content": "", "tokens": []}))[0], "judge: an empty answer fails")
check(not pr.judge(json.dumps({"content": " log log log log.: log log log log.:", "tokens": [7, 8, 7, 8, 7, 8, 7, 8]}))[0], "L3: judge: a two-word loop fails")
check(pr.analyze(json.dumps({"content": " 41 41 41 41 41 41 41 41", "tokens": [5] * 8}))[0] == "garbage", "L3: '41' repeated is garbage, not ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 43, 44, 45, 46, 47, 48,", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}))[0] == "ok", "L3: a count that continues with 41 is ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 41, 42, 41, 42, 41, 42,", "tokens": [1, 2, 1, 2, 1, 2, 1, 2]}))[0] == "garbage", "L3: 41, 42 over and over is a loop, not ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 41, 42,", "tokens": [41, 5, 42, 5, 41, 5, 42, 5]}))[0] == "garbage", "L4: the real shape of 8 tokens ' 41, 42, 41, 42,' (3 distinct ids, the block twice) is a loop in the start check too")
check(pr.analyze(json.dumps({"content": " 41, 42, 43, 44,", "tokens": [41, 5, 42, 5, 43, 5, 44, 5]}))[0] == "ok", "L4: a real count with the same comma ids is still ok")
# review L-a: the digit-split tokenizer of Granite (real ids from the 12-21 laptop run: ' 41, 42, 43, 44,' = [225,38,35,30, 225,38,36,30, ...]): the real count is ok, the same block twice is a loop
check(pr.analyze(json.dumps({"content": " 41, 42, 43, 44,", "tokens": [225, 38, 35, 30, 225, 38, 36, 30, 225, 38, 37, 30, 225, 38, 38, 30]}))[0] == "ok", "L-a: the real Granite count (16 ids, digit-split) stays ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 41, 42,", "tokens": [225, 38, 35, 30, 225, 38, 36, 30, 225, 38, 35, 30, 225, 38, 36, 30]}))[0] == "garbage", "L-a: the digit-split ' 41, 42, 41, 42,' (period 8 in 16 ids) is a loop")
check(not pr.judge(json.dumps({"content": "   \n"}))[0], "judge: a blank answer fails")
check("repeated" in pr.judge(json.dumps({"content": "the the the the", "tokens": [9] * 8}))[1], "judge: one token id repeated 8 times fails")
check("repeated" in pr.judge(json.dumps({"content": " ".join(["ab"] * 8)}))[1], "judge: one word 8 times fails when the server sends no ids")
check(pr.judge(json.dumps({"content": "ab ab ab", "tokens": [1, 2, 1]}))[0], "judge: a short repeat is not garbage (below 8 tokens)")
check(not pr.judge("not json")[0] and not pr.judge("{}")[0], "judge: not JSON / no content fails")
check(pr.judge(json.dumps({"content": "Lyon is not the capital", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}))[0], "judge: a wrong answer is not garbage (the content is never judged)")

# --- request ---
r8 = pr.request(2048); r4 = pr.request(4096)
check(r8["prompt"] == pr.PROBE_PROMPT and r8["n_predict"] == 8 and r8["temperature"] == 0 and r8["cache_prompt"] is False and r8["ignore_eos"] is True, "request: short greedy 8-token request, no prompt cache, EOS ignored")
check(r4["prompt"] == pr.PROBE_PROMPT and len(pr.PROBE_PROMPT.replace(",", " , ").split()) >= 80, "request: the same ~100-token prompt at -ub 4096 (above the plugin's 32 / 64 token block threshold, not a full chunk)")
rl = pr.request(4096, long_chunk=True)
check(len(rl["prompt"].split()) > 2000 and rl["prompt"].endswith(pr.PROBE_PROMPT), "request(long_chunk=True) (tools/long_prompt_ub_check.py only): a prompt of well over one 4096 chunk")
check(pr.analyze(json.dumps(good))[0] == "ok" and pr.analyze(json.dumps({"content": "windows " * 8}))[0] == "garbage" and pr.analyze(json.dumps({"content": "log log log log.:", "tokens": [1, 2, 3, 4, 5, 6]}))[0] == "wrong",
      "analyze: the count continues = ok; one word repeated = garbage; the 6-token 'log log log log.:' of issue 4 = wrong")

# --- cache key ---
m = os.path.join(tmp, "m.gguf"); open(m, "w").write("x"); srv = os.path.join(tmp, "llama-server"); open(srv, "w").write("s")
c0 = [srv, "-m", m, "-ngl", "99", "--n-cpu-moe", "36", "-c", "36864", "-fa", "on", "-ub", "4096", "-b", "4096", "--port", "8093", "--cache-ram", "2048"]
k0 = pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1"})
c1 = list(c0); c1[c1.index("--port") + 1] = "9999"; c1[c1.index("--cache-ram") + 1] = "0"
check(pr.cache_key(m, c1, {"MOE_CACHE_PRELOAD": "1"}) == k0, "key: port and --cache-ram do not change it")
c2 = list(c0); c2[c2.index("-ub") + 1] = "2048"
check(pr.cache_key(m, c2, {"MOE_CACHE_PRELOAD": "1"}) != k0, "key: -ub changes it")
c3 = list(c0); c3[c3.index("--n-cpu-moe") + 1] = "41"
check(pr.cache_key(m, c3, {"MOE_CACHE_PRELOAD": "1"}) != k0, "key: --n-cpu-moe changes it")
check(pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_GPU_MIN_TOKENS": "0"}) != k0, "key: a plugin setting in the environment changes it")
check(pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_RAM_GIB": "17.3", "MOE_CACHE_PROFILE": "/x"}) == k0, "key: sizes that follow the free RAM do not change it")
open(m, "w").write("xy")
check(pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1"}) != k0, "key: another model file (size) changes it")
open(srv, "w").write("s2")
k_srv = pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1"})
check(k_srv != k0, "key: another server build (size) changes it")

# --- cache file ---
cd = os.path.join(tmp, "cache"); pr.cache_put(cd, "a", "ok"); pr.cache_put(cd, "b", "bad", "x")
check(pr.cache_get(cd, "a") == "ok" and pr.cache_get(cd, "b") == "bad" and pr.cache_get(cd, "zz") is None, "cache: ok, bad, unknown")
for i in range(pr.CACHE_MAX + 20):
    pr.cache_put(cd, f"k{i}", "ok")
check(len(json.load(open(os.path.join(cd, pr.CACHE_NAME)))) <= pr.CACHE_MAX, "cache: bounded")
open(os.path.join(cd, pr.CACHE_NAME), "w").write("{broken"); check(pr.cache_get(cd, "a") is None, "cache: a broken file reads as empty"); pr.cache_put(cd, "n", "ok"); check(pr.cache_get(cd, "n") == "ok", "cache: and is replaced")

# --- retry_cmd / applies ---
cl = [srv, "-m", m, "-ub", "4096", "-b", "4096", "-c", "1"]
nr = pr.retry_cmd(cl, False, True)
check(nr and nr[nr.index("-ub") + 1] == "2048" and nr[nr.index("-b") + 1] == "2048" and nr[nr.index("-c") + 1] == "1", "retry_cmd: -ub and -b to 2048, the rest stays")
check(pr.retry_cmd(cl, True, True) is None and pr.retry_cmd(cl, False, False) is None, "retry_cmd: your own -ub, or no long-prompt mode: no restart")
check(pr.retry_cmd([srv, "-ub", "2048"], False, True) is None and pr.retry_cmd([srv, "-m", m], False, True) is None, "retry_cmd: nothing to lower at -ub 2048 or with no -ub")
check(pr.applies(cl, {}) and not pr.applies(cl, {}, disabled=True) and not pr.applies(cl, {"MOE_CACHE_PROBE": "0"}) and not pr.applies(cl + ["--embedding"], {}) and not pr.applies(cl + ["--reranking"], {}),
      "applies: --no-probe, NJAE_PROBE=0, embedding and reranking servers are left alone")

# --- run(): cache hit adds no request, a bad answer is stored, a failed request is no verdict ---
calls = []
def post_good(body, t): calls.append(1); return 200, json.dumps(good)
def post_bad(body, t): calls.append(1); return 200, json.dumps({"content": "", "tokens": []})
def post_500(body, t): calls.append(1); return 500, "x"
cd2 = os.path.join(tmp, "cache2")
check(pr.run(post_good, cd2, "k", 2048) == (True, "", False) and len(calls) == 1, "run: first start asks once and passes")
check(pr.run(post_good, cd2, "k", 2048) == (True, "", True) and len(calls) == 1, "run: second start with the same key asks nothing (cached)")
ok, why, cached = pr.run(post_bad, cd2, "k2", 4096)
check(not ok and pr.cache_get(cd2, "k2") == "bad", f"run: a garbage answer fails and the key is stored bad ({why})")
ok, why, cached = pr.run(post_500, cd2, "k3", 4096)
check(ok and why.startswith("not checked") and pr.cache_get(cd2, "k3") is None, "run: an HTTP error is no verdict (starts, nothing stored)")

# --- the wiring: a fake llama-server child through mc.run_child ---
fake = os.path.join(tmp, "fake-server.py")
open(fake, "w").write('''
import os, sys, time, json
from http.server import BaseHTTPRequestHandler, HTTPServer
A = sys.argv; port, mode, mark, ub = (int(A[A.index('--port') + 1]), A[A.index('--mode') + 1], A[A.index('--mark') + 1], A[A.index('-ub') + 1])
n = int(open(mark).read()) if os.path.exists(mark) else 0
open(mark, "w").write(str(n + 1))
open(mark + ".ub", "a").write(ub + "\\n")
GOOD = {"content": " 41, 42, 43, 44, 45, 46, 47, 48", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
def answer():
    if mode == "garbage_always" or (mode == "garbage_4096" and ub == "4096"): return {"content": "", "tokens": []}
    if mode == "windows_4096" and ub == "4096": return {"content": " ".join(["windows"] * 8), "tokens": [9] * 8}
    if mode == "log_4096" and ub == "4096": return {"content": "log log log log.:", "tokens": [5, 5, 5, 5, 6, 7]}
    if mode == "quirk_always": return {"content": " Paris. The city of lights", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
    if mode == "wrong_4096" and ub == "4096": return {"content": " Paris. The city of lights", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
    if mode == "differs": return {"content": " Paris. The city of lights" if ub == "4096" else " Lyon. The old city", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
    return {"content": " 41, 42, 43, 44, 45, 46, 47, 48", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        open(mark + ".req", "a").write("1\\n")
        if os.environ.get("FAKE_BLOCKLINE") == ub: print("moe-cache: long-prompt block for 112 tokens: uploading whole expert tensors (shown once)", file=sys.stderr, flush=True)
        body = json.dumps(answer()).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
srv = HTTPServer(("127.0.0.1", port), H); srv.timeout = 0.2
t0 = time.time()
while time.time() - t0 < 3.0:
    srv.handle_request()
sys.exit(0)
''')
import socket
def free_port():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); return sk.getsockname()[1]
def lines(path):
    return open(path).read().split() if os.path.exists(path) else []

EV = []
class Args: pass
def go(mode, ub="4096", ub_user=False, lp=True, cache=None, enabled=True, name="x", replan=None):
    mark = os.path.join(tmp, f"mark_{name}"); port = free_port(); cdir = cache or os.path.join(tmp, f"c_{name}")
    cmd = [sys.executable, fake, "--port", str(port), "--mode", mode, "--mark", mark, "-m", m, "-ub", ub, "-b", ub]
    env = dict(os.environ)
    a = Args(); a.dry_run = False; a.plan_json = False; a.no_probe = not enabled; a.long_prompt = lp; a.ub = ub if ub_user else "auto"
    if replan: a.start_check_replan = lambda: replan(port)
    saved = mc.CACHE_DIR; mc.CACHE_DIR = cdir
    out = io.StringIO()
    try:
        with contextlib.redirect_stderr(out), contextlib.redirect_stdout(out):
            cfg = mc.start_check_config(a, cmd, env, m, port, None, [], ub if ub_user else None)
            kw = dict(probe=cfg["probe"], probe_retry=cfg["retry"]) if cfg else {}
            cmd2 = cmd
            if cfg:
                mc.START_CHECK_DONE.clear()
            rc = mc.run_child(cmd2, env, port=port, expect_plugin=False, allow_sleep=True, **kw)
    finally:
        mc.CACHE_DIR = saved
    EV.append(mc.START_CHECK_DONE.is_set())
    return rc, out.getvalue(), mark

rc, out, mark = go("good", name="good")
check(rc == 0 and len(lines(mark + ".req")) == 1 and "FAILED" not in out, f"good server: starts, one check request (rc {rc})")
rc, out, mark = go("good", name="good", cache=os.path.join(tmp, "c_good"))
check(rc == 0 and len(lines(mark + ".req")) == 1, "a second start with the same settings: no new request (cached; the count is still 1)")
t0 = time.monotonic(); rc, out, mark = go("good", name="good", cache=os.path.join(tmp, "c_good"))
check(len(lines(mark + ".req")) == 1, "cached start sends no request")

rc, out, mark = go("garbage_4096", name="g4096")
check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "starting again once at -ub 2048" in out and "start check passed at -ub 2048" in out,
      f"garbage at -ub 4096 in the long-prompt mode: restarts once at -ub 2048, says so, passes there (rc {rc}, ub {lines(mark + '.ub')})")

rc, out, mark = go("garbage_always", name="gall")
check(rc == 3 and lines(mark + ".ub") == ["4096", "2048"] and "start check FAILED" in out and "again, after the restart at -ub 2048" in out and "--exact" in out and "--no-start-check" in out,
      f"garbage at both: refuses (exit 3) with the fix to try after exactly two starts (rc {rc})")

rc, out, mark = go("garbage_4096", name="guser", ub_user=True)
check(rc == 3 and lines(mark + ".ub") == ["4096"] and "start check FAILED" in out and "--no-start-check" in out,
      f"your own -ub 4096 that gives garbage: no silent change, refused at once (rc {rc})")

# ENGINE-1616 (issue 4): a failed start says which long-prompt block path it took; the refusal quotes the last start's block lines
os.environ["FAKE_BLOCKLINE"] = "4096"
rc, out, mark = go("garbage_always", name="gall_blk")
check(rc == 3 and "the plugin's long-prompt block lines in that start: long-prompt block for 112 tokens: uploading whole expert tensors" in out,
      f"block lines: the failed -ub 4096 start's block line is said before the restart (rc {rc})")
check("printed no long-prompt block line in that start" in out.split("start check FAILED")[-1], "block lines: the refusal after the -ub 2048 start (no block line there) says the plugin printed none")
del os.environ["FAKE_BLOCKLINE"]
check(mc.block_path_note(["njae: a", "njae: b"]) == "njae: the plugin's long-prompt block lines in that start: a | b", "block_path_note: lines joined, prefix dropped")
check("printed no long-prompt block line" in mc.block_path_note(None) and "printed no long-prompt block line" in mc.block_path_note([]), "block_path_note: none")
check("plugin printed no long-prompt block line in that start" in mc.probe_refusal({}, "an empty answer", retried=False) and "Try: --exact" in mc.probe_refusal({}, "x", retried=False),
      "probe_refusal: without block lines it still names the fix to try")

# the two shapes of issue 4, review H1: pure repetition ("windows" x 8) and the 6-token "log log log log.:"
rc, out, mark = go("windows_4096", name="windows"); check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "repeated" in out, f"issue 4 shape 1 (one word repeated): restart at 2048 passes (rc {rc})")
rc, out, mark = go("log_4096", name="log"); check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "start check passed at -ub 2048" in out, f"issue 4 shape 2 (short incoherent 'log log log log.:'): restart at 2048 passes (rc {rc})")
# a model's own wrong answer at both settings is not the mode (review H1): it passes, and the next start is cached ok at the planned setting
rc, out, mark = go("quirk_always", name="quirk")
check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "this model's own answer" in out, f"the same wrong answer at both settings: the model, not the mode: passes (rc {rc})")
check("the check passed" not in out and "not a pass" in out, "L1: the same-answer line says the check could not tell, not 'the check passed' (the cache says indeterminate)")
rc2, out2, mark2 = go("quirk_always", name="quirk", cache=os.path.join(tmp, "c_quirk"))
check(rc2 == 0 and lines(mark2 + ".ub") == ["4096", "2048", "4096"], f"...and the next start goes back to the planned -ub 4096, no restart (ub list {lines(mark2 + '.ub')})")
# wrong at 4096 only, right at 2048: the mode is broken on this file: stay at 2048, and the next start goes there at once
rc, out, mark = go("wrong_4096", name="w4096"); check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "start check passed at -ub 2048" in out, f"a wrong answer only at 4096: restart at 2048 passes (rc {rc})")
check(pr.cache_get(os.path.join(tmp, "c_w4096"), pr.cache_key(m, [sys.executable, fake, "--port", "0", "--mode", "wrong_4096", "--mark", "x", "-m", m, "-ub", "4096", "-b", "4096"], dict(os.environ))) in ("bad", None),
      "(the cached bad key is read by start_check_known_bad: see below)")
# two different wrong answers: no evidence against the mode: NOT cached bad, the next start uses 4096 again (review N6)
rc, out, mark = go("differs", name="differs")
check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "NOT turned off" in out, f"two different wrong answers: a note, the mode stays on for the next start (rc {rc})")
rc2, out2, mark2 = go("differs", name="differs", cache=os.path.join(tmp, "c_differs"))
check(rc2 == 0 and lines(mark2 + ".ub") == ["4096", "2048", "4096"], f"...the next start is back at -ub 4096 (ub list {lines(mark2 + '.ub')})")
# your own -ub, a wrong (not garbage) answer: only a note
rc, out, mark = go("quirk_always", name="quser", ub_user=True); check(rc == 0 and lines(mark + ".ub") == ["4096"] and "only a note" in out, f"your own -ub and a wrong answer: a note, no restart (rc {rc})")

rc, out, mark = go("garbage_always", ub="2048", name="g2048", lp=False)
check(rc == 3 and lines(mark + ".ub") == ["2048"] and "start check FAILED" in out, f"garbage without the long-prompt mode: refused, one start (rc {rc})")

rc, out, mark = go("garbage_always", name="off", enabled=False)
check(rc == 0 and not lines(mark + ".req"), "no check configured (--no-probe): the server just runs, no request")

# --- start_check_config ---
class A: pass
a = A(); a.dry_run = False; a.plan_json = False; a.no_probe = False; a.long_prompt = True; a.ub = "auto"
env0 = {"MOE_CACHE_PRELOAD": "1"}
saved = (mc.CACHE_DIR,); mc.CACHE_DIR = os.path.join(tmp, "cfgc")
try:
    cfg = mc.start_check_config(a, c0, env0, m, 8093, None, [], None)
    check(cfg and cfg["probe"]["run"] and cfg["retry"], "config: a plan with -ub 4096 gets a check and a restart")
    outr = io.StringIO()
    with contextlib.redirect_stdout(outr), contextlib.redirect_stderr(outr):
        ret = cfg["retry"]("an empty answer")
    check(ret and ret[0][ret[0].index("-ub") + 1] == "2048" and "starting again once at -ub 2048" in outr.getvalue() and "an empty answer" in outr.getvalue(),
          "config: the restart is at -ub 2048 and one line says why")
    a.no_probe = True; check(mc.start_check_config(a, c0, env0, m, 8093, None, [], None) is None, "config: --no-probe: none")
    a.no_probe = False; a.dry_run = True; check(mc.start_check_config(a, c0, env0, m, 8093, None, [], None) is None, "config: --dry-run: none")
    a.dry_run = False; check(mc.start_check_config(a, c0 + ["--embedding"], env0, m, 8093, None, [], None) is None, "config: an embedding server: none")
    a.ub = "4096"; cfg = mc.start_check_config(a, c0, env0, m, 8093, None, [], "4096")
    check(cfg["retry"]("x") is None, "config: your own --ub: no restart")
    class Plan: pass
    pl = Plan(); pl.cmd = c0; pl.env = list(env0.items()); pl.key_env = []; pl.extra = []; pl.model = m
    a.ub = "auto"; a.dry_run = False; a.plan_json = False; a.no_probe = False; a.long_prompt = True
    check(mc.start_check_known_bad(a, pl) is False, "known_bad: nothing cached: False")
    k = pr.cache_key(m, c0, dict(os.environ, **env0)); pr.cache_put(mc.CACHE_DIR, k, "bad", "an empty answer")
    check(mc.start_check_known_bad(a, pl) is True, "known_bad: this plan was found bad before: True (the caller plans it again as --ub 2048)")
    a.ub = "4096"; check(mc.start_check_known_bad(a, pl) is False, "known_bad: your own --ub: False")
    a.ub = "auto"; a.no_probe = True; check(mc.start_check_known_bad(a, pl) is False, "known_bad: --no-start-check: False")
    a.no_probe = False; a.long_prompt = False; check(mc.start_check_known_bad(a, pl) is False, "known_bad: no long-prompt mode: False")
finally:
    mc.CACHE_DIR, = saved

check(all(EV), "N1: START_CHECK_DONE is set again after every run (the slot restores wait for it and then go on)")
mc.START_CHECK_DONE.clear(); import threading as _th, time as _tm
_r = []; _t = _th.Thread(target=lambda: (mc.start_check_wait(5), _r.append(1))); _t.start(); _tm.sleep(0.3)
check(not _r, "N1: start_check_wait blocks while a check is pending"); mc.START_CHECK_DONE.set(); _t.join(3); check(_r == [1], "N1: ...and goes on when it is done")
rc, out, mark = go("good", name="n2line")
check("start check passed (" in out and "remembered" in out, "N2: an uncached pass prints one line with its seconds")
# N5: backend path and shards in the key
bp = os.path.join(tmp, "backend.so"); open(bp, "w").write("1")
kk = pr.cache_key(m, c0, {"GGML_BACKEND_PATH": bp}); open(bp, "w").write("12")
check(pr.cache_key(m, c0, {"GGML_BACKEND_PATH": bp}) != kk, "N5: a plugin rebuilt at the same GGML_BACKEND_PATH changes the key")
sh1 = os.path.join(tmp, "big-00001-of-00002.gguf"); sh2 = os.path.join(tmp, "big-00002-of-00002.gguf"); open(sh1, "w").write("a"); open(sh2, "w").write("b")
k1 = pr.cache_key(sh1, [srv, "-m", sh1], {}); open(sh2, "w").write("bb")
check(pr.cache_key(sh1, [srv, "-m", sh1], {}) != k1, "N5: a changed second shard changes the key")
check(mc._with_ub_2048(["-m", "x.gguf", "--", "--reasoning-budget", "0"]) == ["-m", "x.gguf", "--ub", "2048", "--", "--reasoning-budget", "0"], "H1: --ub 2048 lands before the first bare --")
check(mc._with_ub_2048(["-m", "x.gguf"]) == ["-m", "x.gguf", "--ub", "2048"], "H1: no -- : appended")
a_, e_, _ = mc.parse_server(mc._with_ub_2048(["x.gguf", "--", "--reasoning-budget", "0"]))
check(str(a_.ub) == "2048" and "--ub" not in e_, "H1: parsed: a.ub is 2048 and --ub is not in llama-server's extras")
# review batch (outside review, R22): both answers wrong is NEVER cached "ok" (1), the restart is planned again when the launcher can (2), a stop we asked for is clean (LAUNCHER-1623)
cdir = os.path.join(tmp, "c_differs")
vals = {v.get("r") for v in json.load(open(os.path.join(cdir, "start-check.json"))).values()}
check("indeterminate" in vals and "bad" not in vals, f"(1) wrong at both settings with different answers is cached 'indeterminate', not 'ok' and not 'bad' (values {sorted(vals)})")
rc, out, mark = go("wrong_4096", name="replan", replan=lambda port: ([sys.executable, fake, "--port", str(port), "--mode", "good", "--mark", os.path.join(tmp, "mark_replan"), "-m", m, "-ub", "2048", "-b", "2048", "--n-cpu-moe", "20"], dict(os.environ)))
check("planned again for -ub 2048" in out, f"(2) the restart uses the re-planned command when the launcher can plan again (out: {out[-200:]!r})")
# ENGINE-1617c L2: a planner hook that gives nothing, raises or answers for another port falls back to the text swap and says so; the restart still runs at 2048
def _boom(port): raise RuntimeError("planner broke")
for nm, hook in (("none", lambda port: None), ("raises", _boom), ("otherport", lambda port: ([sys.executable, fake, "--port", str(port + 1), "--mode", "good", "--mark", os.path.join(tmp, "mark_otherport"), "-m", m, "-ub", "2048", "-b", "2048"], dict(os.environ)))):
    rc, out, mark = go("wrong_4096", name="fb_" + nm, replan=hook)
    check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "not re-planned" in out and "planned again for -ub 2048" not in out, f"L2: planner hook '{nm}': text swap at -ub 2048, 'not re-planned' (rc {rc}, ub {lines(mark + '.ub')})")
# L2/L3: the real hook (make_replan_2048) on a fixture argv, launch_plan replaced by a recorder: -ub 2048 in the argv, no retune, no fresh fit budget, no measuring; a commit refusal gives None
class _P3: pass
_seen = []
def _fake_plan(a3, e3, v3, machine=None, quiet=False):
    _seen.append((a3, machine, quiet))
    p = _P3(); p.cmd = ["llama-server", "--port", "8080", "-ub", str(a3.ub)]; p.env = [("K", "V")]; p.key_env = []; p.commit_refusal = _refusal[0]
    return p
_refusal = [None]
class _Pl: pass
_pl = _Pl(); _pl.a = Args(); _pl.a.fit_budget = mc.FitBudget([0.0]); _pl.machine = object()
_saved_lp = mc.launch_plan; mc.launch_plan = _fake_plan
try:
    _hook = mc.make_replan_2048(["x.gguf", "--retune", "--ub", "4096"], _pl)
    _res = _hook()
    _refusal[0] = "no room"
    _res_ref = _hook()
finally:
    mc.launch_plan = _saved_lp
_a3 = _seen[0][0]
check(str(_a3.ub) == "2048" and _a3.retune is False and _a3.autotune_probe is False and _a3.fit_budget is _pl.a.fit_budget and _seen[0][1] is _pl.machine and _seen[0][2] is True,
      f"L3: the real replan hook plans at -ub 2048, retune False, no measuring, the first plan's fit budget, the first machine, quiet (ub {_a3.ub}, retune {_a3.retune})")
check(_res and _res[0][-1] == "2048" and _res[1].get("K") == "V" and _res_ref is None, "L2: it returns (cmd, env), and None on a commit refusal")
_refusal[0] = None; _seen.clear(); mc.launch_plan = _fake_plan
try:
    mc.make_replan_2048(mc._with_no_mtp(["x.gguf", "--ub", "4096"]), _pl)()      # DEFAULTS-1613 merge: server() hands the hook the argv of the final plan (argv_final)
finally:
    mc.launch_plan = _saved_lp
check(_seen and _seen[0][0].mtp is False and str(_seen[0][0].ub) == "2048", "the -ub 2048 re-plan of a start planned without MTP (remembered mtp-bad) keeps MTP off")
# critic 09e5f6a7 #6: drive server() itself: the --approx canary steps down, an earlier start was garbage at -ub 4096 and wrong only with MTP: the argv each re-plan and the
# start check's -ub 2048 hook receive carries all three (the stepped-down --approx, --ub 2048, --no-mtp)
import tempfile as _tf
_names = ("launch_plan", "settle_first_start", "approx_canary", "start_check_known_bad", "start_check_mtp_bad", "make_replan_2048", "run_launch_plan", "plan_file_stage", "install_setup_sigterm")
_saved = {k: getattr(mc, k) for k in _names}
_got = {"plans": [], "hook": None}
with _tf.TemporaryDirectory() as _td:
    _gg = os.path.join(_td, "m.gguf"); open(_gg, "wb").write(b"GGUF" + b"\0" * 64)
    class _FP: pass
    def _flp(a_, e_, v_, quiet=False, machine=None):
        _got["plans"].append((a_.approx, str(a_.ub), a_.mtp))
        a_.approx_info = {"tier": a_.approx}
        p = _FP(); p.a = a_; p.commit_refusal = None; p.machine = None; p.cmd = ["llama-server"]; p.env = []; p.key_env = []; p.model = _gg
        return p
    try:
        mc.launch_plan = _flp
        mc.settle_first_start = lambda plan, f: plan
        mc.approx_canary = lambda plan: "safe"
        mc.start_check_known_bad = lambda a_, plan: str(a_.ub) != "2048"
        mc.start_check_mtp_bad = lambda a_, plan: a_.mtp is not False
        mc.make_replan_2048 = lambda argv, plan: _got.__setitem__("hook", list(argv))
        mc.run_launch_plan = lambda plan: 0
        mc.plan_file_stage = lambda a_, plan: None
        mc.install_setup_sigterm = lambda a_: None
        _rc = mc.server([_gg, "--approx", "careful", "--ctx", "8192", "--", "-fa", "on"])
    finally:
        for k, v in _saved.items():
            setattr(mc, k, v)
_h = _got["hook"] or []
check(_rc == 0 and [x[0] for x in _got["plans"]] == ["careful", "safe", "safe", "safe"] and _got["plans"][2][1] == "2048" and _got["plans"][3][1:] == ("2048", False),
      f"server(): first plan, the canary's step-down, the -ub 2048 re-plan and the no-MTP re-plan, each from the one before ({_got['plans']})")
check("--approx=safe" in _h and "--ub" in _h and _h[_h.index("--ub") + 1] == "2048" and "--no-mtp" in _h and _h.index("--no-mtp") < _h.index("--") and "careful" not in _h,
      f"server(): the start check's -ub 2048 hook gets the final argv (stepped-down --approx, --ub 2048, --no-mtp before the bare --) ({_h})")
rc, out, mark = go("wrong_4096", name="noreplan")
check("not re-planned" in out, "(2) without a planner hook the line says the 4096 placement is kept")
import signal as _sg
_buf = io.StringIO()
with contextlib.redirect_stderr(_buf):
    mc.say_exit(1, {"ready": True, "last": "", "user_stop": True}, 1)
    mc.say_exit(1, {"ready": True, "last": "", "user_stop": False}, 1)
check(_buf.getvalue().count("exited after it was ready with code 1") == 1, "LAUNCHER-1623: exit code 1 after a stop we asked for prints nothing; without a stop it still does")
check(pr.request(2048, True)["prompt"] != pr.PROBE_PROMPT and len(pr.request(2048, True)["prompt"]) > 4 * len(pr.PROBE_PROMPT), "(3) the optional long probe (NJAE_START_CHECK_LONG=1) is longer than one chunk at -ub 2048 too")
check(mc.long_probe_fits(["-c", "8192"], 4096) and not mc.long_probe_fits(["-c", "4096"], 4096) and not mc.long_probe_fits(["-c", "16384", "-np", "4"], 4096)
      and mc.long_probe_fits(["-c", "32768", "-np", "4"], 4096) and mc.long_probe_fits(["-c", "16384", "-np", "4", "-kvu"], 4096) and not mc.long_probe_fits(["-np", "2"], 4096),
      "L4: the long probe needs one slot's context (-c / -np, not with -kvu) of at least -ub + 600")
print("\nstart check tests: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: start_check_test ====
# ==== case: llama_flags_test ====
#!/usr/bin/env python3
"""LAUNCHER-1464 follow-up (critic finding 3): bin/moe_cache_llama_flags.py (the flags that take a value, which arg_after needs to tell a flag from a value)
must not go stale.
  - its LLAMA_FLAGS_PIN is the pinned base named in patches/llama.cpp/README.md (a pin move without a regeneration fails here, also on CI);
  - where that llama.cpp tree is on disk (LLAMA_SRC, or ../llama-<pin> next to this checkout), regenerating gives the same file;
  - the generator's rule on a small sample of common/arg.cpp forms: value, switch, --no- twin, int handler, help text with a markdown link."""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "bin"), os.path.join(HERE, "tools")]
import moe_cache_llama_flags as lf      # noqa: E402
import gen_llama_flags as gen           # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


readme = open(os.path.join(HERE, "patches", "llama.cpp", "README.md")).read()
m = re.search(r"\*\*Pinned base:\*\* release `(b\d+)`", readme)
pin = m.group(1) if m else None
check(pin is not None, f"patches/llama.cpp/README.md names the pinned base ({pin})")
check(lf.LLAMA_FLAGS_PIN == pin, f"bin/moe_cache_llama_flags.py was generated at the pin ({lf.LLAMA_FLAGS_PIN} vs {pin}): "
      f"run tools/gen_llama_flags.py PATH/TO/llama.cpp-{pin} {pin}")

src = os.environ.get("LLAMA_SRC") or os.path.join(os.path.dirname(HERE), f"llama-{pin}")
if pin and os.path.isfile(os.path.join(src, "common", "arg.cpp")):
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "gen_llama_flags.py"), src, pin, "--check"], capture_output=True, text=True)
    check(r.returncode == 0, f"regenerating from {src} gives the same file [{r.stdout.strip()}]")
else:
    print(f"  skip regenerate-and-diff: no llama.cpp tree at {src} (set LLAMA_SRC); the pin check above still holds")

sample = r'''
    add_opt(common_arg(
        {"-c", "--ctx-size"}, "N",
        string_format("size of the prompt context (default: %d)", params.n_ctx),
        [](common_params & params, int value) { params.n_ctx = value; }
    ));
    add_opt(common_arg(
        {"--jinja"},
        {"--no-jinja"},
        "use jinja",
        [](common_params & params, bool value) { params.use_jinja = value; }
    ));
    add_opt(common_arg(
        {"--no-warmup"},
        "skip warming up",
        [](common_params & params) { params.warmup = false; }
    ));
    add_opt(common_arg(
        {"-cram", "--cache-ram"}, "N",
        string_format("cache size [(more info)](https://example.invalid/pull/1)"),
        [](common_params & params, int value) { params.cache_ram_mib = value; }
    ));
    add_opt(common_arg(
        {"-a", "--alias"}, "STRING",
        "alias",
        [](common_params & params, const std::string & value) { params.model_alias = value; }
    ));
'''
check(gen.value_flags(sample) == ["--alias", "--cache-ram", "--ctx-size", "-a", "-c", "-cram"],
      f"generator rule: values in, switches and --no- twins out, a markdown link in the help is not a handler [{gen.value_flags(sample)}]")
check(len(lf.LLAMA_VALUE_FLAGS) > 300 and "-c" in lf.LLAMA_VALUE_FLAGS and "--jinja" not in lf.LLAMA_VALUE_FLAGS, "the stored set looks sane")

print(f"\n{len(fails)} failed" if fails else "\nllama flags: all passed")
sys.exit(1 if fails else 0)
# ==== end: llama_flags_test ====
# ==== case: kit_patch_line_test ====
#!/usr/bin/env python3
"""The kit's patched-build line has ONE source, tools/kit_patch_line.sh (critic e1a1ee3f F1, 12-23: the release and kit workflows grepped a copy of the
old "switches all off" text, so a changed line would have failed the release). Model-free:
  - the helper prints the line for the patch folder, naming the default-on patches 0108, 0111, 0117, 0118 and 0119 (and every patch whose README section title says "on by default" is in that list);
  - the launcher parses that line (bin/moe_cache.py llama_patch_codes) to the same numbers;
  - tools/bundle_llama_patched.sh writes the line through the helper, and no workflow or script keeps its own copy of the text;
  - each workflow check of the line (release.yml x2, kit_patched.yml x1) builds the expected text with the helper.
   python3 tests/kit_patch_line_test.py"""
import glob, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

helper = os.path.join(HERE, "tools", "kit_patch_line.sh")
check(os.access(helper, os.X_OK), "tools/kit_patch_line.sh is executable (the workflows run it directly)")
nums = ",".join(re.match(r"\d+", os.path.basename(p)).group(0) for p in sorted(glob.glob(os.path.join(HERE, "patches", "llama.cpp", "[0-9]*.patch"))))
line = subprocess.run(["bash", helper, "b13565"], capture_output=True, text=True).stdout.strip()
on = ",".join(n for n in nums.split(",") if n in ("0108", "0111", "0117", "0118", "0119", "0131"))
# critic 2ff4abca F2: the list above must not miss a patch whose README section says it is on by default
readme = open(os.path.join(HERE, "patches", "llama.cpp", "README.md"), encoding="utf-8").read()
said_on = sorted(set(re.findall(r"^## (\d{4})-[^\n]*\(on by default", readme, re.M)))
check(set(said_on) <= {"0108", "0111", "0117", "0118", "0119", "0131"}, f"every patch the README calls on by default is named in the kit line ({said_on})")
check(line == f"llama.cpp b13565 + moe-cache patches {nums} built in, switches off except {on} (on by default)", f"the helper's line for the patch folder ({line})")
check(subprocess.run(["bash", helper, "b1", "0004,0097"], capture_output=True, text=True).stdout.strip() == "llama.cpp b1 + moe-cache patches 0004,0097 built in, switches all off",
      "with neither default-on patch: the old 'switches all off' line")

with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(line + "\n")
    got = mc.llama_patch_codes(os.path.join(d, "llama-server"))
    check(got == nums.split(","), f"the launcher reads the helper's line back to the same numbers ({got})")

# critic 8912fa1b: llama_patch_line() cuts the line at KIT_LINE_MAX; a cut patch list would hide 0111 / 0108 / 0097 from the start lines
more = nums + "".join(f",{9000 + i}" for i in range(20))
long_line = subprocess.run(["bash", helper, "b13565", more], capture_output=True, text=True).stdout.strip()
check(len(long_line) < mc.KIT_LINE_MAX, f"the line with 20 more patches ({len(long_line)} characters) is under the launcher's cut ({mc.KIT_LINE_MAX})")
with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(long_line + "\n")
    got = mc.llama_patch_line(os.path.join(d, "llama-server"))
    check(got == long_line, "llama_patch_line returns the whole long line (the start lines search its patch list)")

bundle = open(os.path.join(HERE, "tools", "bundle_llama_patched.sh"), encoding="utf-8").read()
check('LINE="$("$HERE/tools/kit_patch_line.sh" "$TAG" "$NUMS")"' in bundle, "the bundler writes the line through the helper")
copies = []
for f in glob.glob(os.path.join(HERE, ".github", "workflows", "*.yml")) + glob.glob(os.path.join(HERE, "tools", "*.sh")) + glob.glob(os.path.join(HERE, "tools", "*.ps1")):
    if os.path.basename(f) == "kit_patch_line.sh":
        continue
    if re.search(r"built in, switches (all off|off except)", open(f, encoding="utf-8", errors="replace").read()):
        copies.append(os.path.relpath(f, HERE))
check(not copies, f"no workflow or tool keeps its own copy of the line text ({copies})")
for wf, n in (("release.yml", 2), ("kit_patched.yml", 1)):
    t = open(os.path.join(HERE, ".github", "workflows", wf), encoding="utf-8").read()
    check(len(re.findall(r'grep -F[xq] "\$\(tools/kit_patch_line\.sh b13565[^)]*\)"', t)) == n, f"{wf}: its {n} check(s) of the line build the expected text with the helper")
print("all ok" if not fails else f"{len(fails)} failed")
sys.exit(1 if fails else 0)
# ==== end: kit_patch_line_test ====
# ==== case: ls_build_source_test ====
#!/usr/bin/env python3
"""LAUNCHER-1646 (floor-1, 12-24): where llama-server's build number comes from (bin/moe_cache.py ls_build, ls_build_note). A llama.cpp built from a shallow clone or a
source tarball reports 'build 1' or a small count; before this, that meant 'unknown' and a looped model silently fell back to the old dense-bias rule (-ub 128, slower
prompts) even on the pinned build. Fake llama-server scripts print each --version form; no model, no GPU. Standard library only.
   python3 tests/ls_build_source_test.py"""
import os, re, stat, sys, tempfile, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="lsbuild-")
def fake(name, version_text, kit_note=None):
    d = os.path.join(tmp, name); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "llama-server")
    with open(p, "w") as f:
        f.write("#!/bin/sh\ncat <<'EOF' >&2\n" + version_text + "\nEOF\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    if kit_note:
        open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(kit_note + "\n")
    return p

def build(p):
    mc._LS_BUILD.clear(); mc._LS_BUILD_SRC.clear()
    return mc.ls_build_cached(p), mc.ls_build_note(p)

os.environ.pop("MOE_CACHE_LS_BUILD", None)
# 1. a real count: as before, no note
p = fake("real", "version: 1.1.0-dev (build 12969, commit 74e7f4465)\nbuilt with GNU 11.4.0 for Linux x86_64")
n, note = build(p)
check(n == 12969 and note == "", f"--version build 12969: 12969, no note [got {n}, {note!r}]")
# 2. a shallow clone of the pin: 'build 38' + the pin's commit -> named by the commit
p = fake("shallow", "version: 1.1.0-dev (build 38, commit 74e7f4465)\nbuilt with GNU 16.2.1 for Linux x86_64")
n, note = build(p)
check(n == 12969 and "commit 74e7f4465 = b12969" in note and "build 38" in note, f"shallow clone of the pin (build 38): b12969 from its commit, printed [got {n}, {note!r}]")
# 3. 'build 1' + an unknown commit: unknown, and the note says why and how to name it
p = fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)")
n, note = build(p)
check(n is None and "build 1" in note and "5c1d42e" in note and "NJAE_LS_BUILD" in note, f"build 1, unknown commit: None, the note names the reason and the switch [got {n}, {note!r}]")
# 4. the kit's own note next to it names the base tag
p = fake("kit", "version: 1.1.0-dev (build 1, commit 0123456ab)", kit_note="llama.cpp b13565 + moe-cache patches 0004,0020 built in, switches off")
n, note = build(p)
check(n == 13565 and "PATCHES-moe-cache.txt (b13565)" in note, f"kit note b13565 with build 1: 13565 from the kit note [got {n}, {note!r}]")
# 5. MOE_CACHE_LS_BUILD names it and wins
os.environ["MOE_CACHE_LS_BUILD"] = "13000"
n, note = build(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
check(n == 13000 and "NJAE_LS_BUILD" in note, f"NJAE_LS_BUILD=13000: 13000, printed [got {n}, {note!r}]")
os.environ["MOE_CACHE_LS_BUILD"] = "7"
n, _ = build(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
check(n is None, f"NJAE_LS_BUILD=7 (not a real count) is ignored [got {n}]")
os.environ.pop("MOE_CACHE_LS_BUILD", None)
# 6. the old '--version' form and a missing binary
n, note = build(fake("old", "version: 4567 (abcdef1)"))
check(n == 4567 and "untrusted" not in note and "under b12207" in note and "NJAE_LS_BUILD" in note,
      f"old form 'version: 4567 (abcdef1)': 4567 is used, and the note says a number under the oldest pin with an unknown commit may be a short count [got {n}, {note!r}]")
n, _ = build(os.path.join(tmp, "missing", "llama-server"))
check(n is None, f"no binary: None [got {n}]")

# 7. the table matches CI: every identity.yml row with a bNNNNN name, and llama_patched.yml's LLAMA_COMMIT with its 'release bNNNNN' comment
rows = {}
for line in open(os.path.join(HERE, ".github", "workflows", "identity.yml")):
    m = re.search(r'name: "[^"]*-b(\d{4,6})-[^"]*", sha: "([0-9a-f]{40})"', line)
    if m:
        rows[m.group(2)[:9]] = int(m.group(1))
m = re.search(r"LLAMA_COMMIT: ([0-9a-f]{40})\s+# llama\.cpp release b(\d+)", open(os.path.join(HERE, ".github", "workflows", "llama_patched.yml")).read())
check(bool(m), "llama_patched.yml names LLAMA_COMMIT and its release tag")
if m:
    rows[m.group(1)[:9]] = int(m.group(2))
missing = {k: v for k, v in rows.items() if mc.KNOWN_LLAMA_COMMITS.get(k) != v}
check(rows and not missing, f"KNOWN_LLAMA_COMMITS holds every CI pin with its build ({len(rows)} pins; missing or wrong: {missing})")
check(all(k in mc.KNOWN_LLAMA_COMMITS for k in mc.TESTED_COMMITS), "every TESTED_COMMITS entry has a known build")

# 8. end to end: a looped model on Vulkan, the default switches; the shallow clone of the pin gets the compact-bias -ub, an unknown build says so
META = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3,
        "inkling2_loop.attention.head_count": [24] * 24}
gguf_plan.read_meta = lambda p: dict(META)
MiB = 1048576
gguf_plan.model_layout = lambda p: {"expert_bytes_by_layer": {i: 547 * MiB for i in range(24)}}
mc.model_parts = lambda m: [m]
said = []
mc.say = lambda msg, *a, **k: said.append(msg)
mc.FLOOR_DEFAULT_ON = False
os.environ.pop("MOE_CACHE_LOOP_UB", None)
def loop_ub(ls):
    mc._LS_BUILD.clear(); mc._LS_BUILD_SRC.clear(); said.clear()
    a = types.SimpleNamespace(exact=False, cpu_only=False, n_cpu_moe=None, ub="auto", loop_armed=True, vulkan_listing=True, cuda_listing=False)
    extra = ["-ub", "512", "-b", "2048"]
    r = mc.inkling_loop_stage(a, extra, "m.gguf", "512", "12", None, False, ctx=65536, tuned={"compute_mib": 4660}, ls=ls)
    why = (mc.loop_compact_ub(a, ls, extra, mc.loop_meta("m.gguf")) or (None, None))[1] or ""
    return r[0], why, list(said)
ub, why, out = loop_ub(fake("shallow", "version: 1.1.0-dev (build 38, commit 74e7f4465)"))
check(ub == "512" and "b12969" in why and "commit 74e7f4465" in why, f"shallow clone of the pin: compact-bias -ub 512, the source printed [got {ub}, {why[:160]!r}]")
ub, why, out = loop_ub(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
note = [m for m in out if "build is unknown" in m]
check(ub == "128" and note and "dense-bias rule" in note[0] and "NJAE_LS_BUILD" in note[0], f"unknown build: -ub 128, and a start line says why (no silent fallback) [got {ub}, {note}]")
ub, why, out = loop_ub(fake("real", "version: 1.1.0-dev (build 12969, commit 74e7f4465)"))
check(ub == "512" and not [m for m in out if "build is unknown" in m], f"real b12969: -ub 512, no unknown-build line [got {ub}]")

# 9. critic b0985538 (L1-L5)
said.clear()
n, note = build(fake("short1000", "version: 1000 (74e7f44)"))
check(n == 12969 and "commit 74e7f44 = b12969" in note and "build 1000" in note, f"L1: a shallow clone of 1000 commits of the pin: the pin wins over the number, printed [got {n}, {note!r}]")
check(any(m.startswith("njae: llama-server build b12969 (build number from its commit") for m in said), f"L4: the start line names the source once [said {said[-2:]}]")
said.clear()
n, note = build(fake("short1000u", "version: 1.1.0-dev (build 1000, commit 0badc0de1)"))
check(n == 1000 and "under b12207" in note and "NJAE_LS_BUILD" in note and any("llama-server build b1000 (from --version" in m for m in said),
      f"L1: 1000 with an unknown commit is used but not silently: the start line says it may be a short count [got {n}, {said[-1:]}]")
os.environ["MOE_CACHE_LS_BUILD"] = "13000"
p_a, p_b = fake("rank_a", "version: 1.1.0-dev (build 12969, commit 74e7f4465)"), fake("rank_b", "version: 1.1.0-dev (build 13565, commit 223a76a1f)")
check(mc.ls_build(p_a) == 13000 == mc.ls_build(p_b) and mc.ls_build(p_a, use_env=False) == 12969 and mc.ls_build(p_b, use_env=False) == 13565,
      "L2: NJAE_LS_BUILD names the server you run, the ranking of several servers reads their own numbers (use_env=False)")
_rank_src = launcher_src.read_launcher_src()
check(_rank_src.count("ls_build(c, use_env=False)") == 3 and "ls_build(c) or 0" not in _rank_src, "L2: the three server rankings call ls_build(c, use_env=False)")
for bad in ("b12969", "7", "abc"):
    os.environ["MOE_CACHE_LS_BUILD"] = bad; said.clear(); mc._LS_BUILD_WARNED.clear()
    build(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
    check(any(f"NJAE_LS_BUILD={bad}: not understood" in m for m in said), f"L3: NJAE_LS_BUILD={bad} is not ignored silently [said {said[:1]}]")
os.environ.pop("MOE_CACHE_LS_BUILD", None)
n, note = build(fake("swapped", "version: 1.1.0-dev (build 38, commit 74e7f4465)", kit_note="llama.cpp b13565 + moe-cache patches 0004,0020 built in, switches off"))
check(n == 12969 and "kit note PATCHES-moe-cache.txt says b13565" in note, f"L5: a kit note that disagrees with the binary's commit: the commit wins, the conflict is printed [got {n}, {note!r}]")
n, note = build(fake("kitreal", "version: 1.1.0-dev (build 13565, commit 223a76a1f)", kit_note="llama.cpp b13565 + moe-cache patches 0004,0020 built in, switches off"))
check(n == 13565 and note == "", f"a CI kit whose note, number and commit agree: no note [got {n}, {note!r}]")

print(f"ls build source test: {'PASS' if not fails else 'FAIL (' + str(len(fails)) + ')'}")
sys.exit(1 if fails else 0)
# ==== end: ls_build_source_test ====
# ==== case: default_plan_features_test ====
#!/usr/bin/env python3
"""Rule 6 (owner 12-21 "Yes, all ON"): every built speed feature is ON for users where its own check passes, prints one line at start, has its own
off flag, and --exact turns all of them off. Driven by the launcher's own list (bin/mcinc_planobj.py SPEED_FEATURES), so a new feature fails here
until it is listed with its flag and its start line:
  1. every *_DEFAULT_ON = True constant in bin/moe_cache.py is a listed feature
  2. every listed flag is a real launcher flag with a help line; every listed start line is printed somewhere in bin/moe_cache.py
  3. a flag that stands for an environment switch sets it (the feature reads one switch)
  4. dry runs on the synthetic MoE and looped models (linux, win; 8k and 64k): each feature's ON line at most once; never under its own flag;
     none under --exact
CPU only, no model weights.   python3 tests/launch_flow_test.py --case default_plan_features_test"""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import launch_plan_test as lpt
import floor_test as ft
mc = lpt.mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

MC_FILE = str(mc.__file__)
SRC = open(MC_FILE, encoding="utf-8").read()
# the launcher's split modules print start lines too (the MTP decision moved to bin/moe_cache_draft.py on experimental)
import glob as _glob
for _p in sorted(_glob.glob(os.path.join(os.path.dirname(MC_FILE), "moe_cache_*.py")) + _glob.glob(os.path.join(os.path.dirname(MC_FILE), "mcinc_*.py"))):
    SRC += "\n" + open(_p, encoding="utf-8").read()
FEATS = mc.SPEED_FEATURES

# 1. every default-on switch is a listed feature
consts = sorted(set(re.findall(r"^([A-Z0-9_]+_DEFAULT_ON)\s*=\s*True\b", SRC, re.M)))
listed = {f["const"] for f in FEATS if f["const"]}
check(bool(consts), f"the launcher has default-on switches ({', '.join(consts)})")
for c in consts:
    check(c in listed, f"{c} is a listed speed feature (SPEED_FEATURES: flag + start line)")
for c in listed:
    check(c in consts, f"{c} named in SPEED_FEATURES exists as a default-on switch")

# 2. flags are real and documented; start lines are printed
h = subprocess.run([sys.executable, MC_FILE, "server", "--help"], capture_output=True, text=True, timeout=60)
help_text = h.stdout + h.stderr
names = [f["name"] for f in FEATS]
check(len(names) == len(set(names)), "feature names are unique")
flags = [f["flag"] for f in FEATS]
check(len(flags) == len(set(flags)), "every feature has its own off flag (no two share one)")
literals = [m.group(1) for m in re.finditer(r'f?"(njae: [^"]*)"', SRC)]
for f in FEATS:
    check(bool(f["flag"]) and f["flag"].startswith("--no-"), f"{f['name']}: its own off flag ({f['flag']})")
    check(re.search(r"(?m)^" + re.escape(f["flag"]) + r"\s", help_text) is not None or f"\n{f['flag']} " in help_text or f" {f['flag']}  " in help_text,
          f"{f['name']}: {f['flag']} has a help line")
    # the start line is built from pieces: compare the regex's fixed head (up to its first special) with the source literals
    head = re.split(r"\\[bdsS(]|\.\*|\(\?|\[", f["on"].lstrip("^"), maxsplit=1)[0].replace("\\", "")
    tail = head[len("njae: "):]
    check(any(l.startswith(head) for l in literals) or (len(tail) > 20 and tail in SRC), f"{f['name']}: its start line ({head!r}) is printed in bin/moe_cache*.py")

# 3. flags that stand for an environment switch set it
for flag, (dest, env, val) in mc.FEATURE_OFF_FLAGS.items():
    check(any(f["flag"] == flag for f in FEATS), f"{flag} belongs to a listed feature")
    saved = os.environ.get(env)
    os.environ.pop(env, None)
    try:
        ap_ok = True
        try:
            mc.parse_server([flag, "m.gguf"])
        except SystemExit:
            ap_ok = False
        got = os.environ.get(env)
    finally:
        if saved is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = saved
    check(ap_ok and got == val, f"{flag} sets {env}={val} (got {got})")

# 4. dry runs: ON lines at most once, never under the feature's own flag, none under --exact
tmpd = tempfile.mkdtemp(prefix="feat-test-")
moe = os.path.join(tmpd, "synthetic-moe.gguf"); lpt.make_synthetic_model(moe)
loop = os.path.join(tmpd, "Inkling-2-Mini-twin.gguf"); ft.make_looped_model(loop)


def on_lines(r):
    out = (r.get("stdout") or "") + "\n" + (r.get("stderr") or "")
    lines = [l for l in out.splitlines() if l.startswith("njae:")]
    return {f["name"]: sum(1 for l in lines if re.search(f["on"], l)) for f in FEATS}


seen_on = set()
seen_quiet = set()
with tempfile.TemporaryDirectory() as tmp:
    for mname in ("linux", "win"):
        for mlabel, model in (("MoE", moe), ("looped", loop)):
            for ctx in ("8192", "65536"):
                base = ["--ctx", ctx]
                r = lpt.run_case(mname, base, [], model, tmp)
                if r["rc"] not in (0, None):
                    check(False, f"{mname} {mlabel} {ctx}: the default dry run runs (rc {r['rc']})")
                    continue
                d = on_lines(r)
                for n, k in d.items():
                    check(k <= 1, f"{mname} {mlabel} {ctx}: {n}: its ON line at most once ({k})")
                    if k:
                        seen_on.add(n)
                rex = lpt.run_case(mname, base + ["--exact"], [], model, tmp)
                ex = on_lines(rex)
                _xl = [l for l in ((rex.get("stdout") or "") + "\n" + (rex.get("stderr") or "")).splitlines() if l.startswith("njae: --exact:") and "neither pins nor uses them" in l]
                for _n, _w in (("pinning to the performance cores", "CPU pinning"), ("expert executor on efficiency cores", "efficiency cores")):
                    if d.get(_n):
                        check(len(_xl) == 1 and _w in _xl[0], f"{mname} {mlabel} {ctx}: --exact turns {_n} off and says so in one start line ({_xl})")
                if not d.get("pinning to the performance cores") and not d.get("expert executor on efficiency cores"):          # critic cfdff849: nothing was on, so --exact has nothing to announce
                    check(not _xl, f"{mname} {mlabel} {ctx}: the default plan has pinning and the efficiency cores off, so --exact prints no such line ({_xl})")
                    seen_quiet.add(mname)
                on_ex = [n for n, k in ex.items() if k]
                check(not on_ex, f"{mname} {mlabel} {ctx}: --exact turns every speed feature off" + (f" (still on: {', '.join(on_ex)})" if on_ex else ""))
                for f in FEATS:
                    if not d.get(f["name"]):
                        continue
                    off = on_lines(lpt.run_case(mname, base + [f["flag"]], [], model, tmp))
                    check(not off[f["name"]], f"{mname} {mlabel} {ctx}: {f['flag']} turns {f['name']} off")
print("features seen ON in these fixtures: " + (", ".join(sorted(seen_on)) or "none"))
# 5. critic 0d3ff60e F4: a feature these two fixtures never switch on is covered by its own test, which matches the start-line pattern against REAL output
#    (speed_feature_probe.on where it is on, .off under its flag / --exact); that test must sit in a file, run in the quick suite, and call on() and off() for the feature
OWN_TESTS = {"MTP drafting": ("drafting_test.py", "mtp_default_test"), "n-gram drafting": ("ngram_default_test.py", "ngram_default_test"),
             "hand-over (decode graphs handed to the plugin)": ("handover_default_launch_test.py", "handover_default_launch_test"),
             "looped-model compact bias": ("inkling_loop_test.py", "inkling_loop_test"), "dense spill margin": ("dense_kv_test.py", "dense_spill_margin_launch_test"),
             "long-prompt mode (-ub 4096)": ("long_prompt_test.py", "long_prompt_test"), "auto-tune": ("windows_run_test.py", "autotune_test")}
quick = open(os.path.join(HERE, "..", "tools", "run_quick_tests.sh"), encoding="utf-8").read()
for f in FEATS:
    if f["name"] in seen_on:
        continue
    fn, case = OWN_TESTS.get(f["name"], (None, None))
    src = open(os.path.join(HERE, fn), encoding="utf-8").read() if fn and os.path.exists(os.path.join(HERE, fn)) else ""
    n_on = len(re.findall(r"sfp\.on\(check, " + re.escape(repr(f["name"]).replace("'", '"')), src.replace("_sfp.", "sfp.")))
    n_off = len(re.findall(r"sfp\.off\(check, " + re.escape(repr(f["name"]).replace("'", '"')), src.replace("_sfp.", "sfp.")))
    check(bool(fn) and n_on >= 1 and n_off >= 1 and re.search(r"(?<![\w])(?:\w+:)?" + re.escape(case) + r"(?![\w])", quick) is not None,
          f"{f['name']}: never on in these fixtures, so its own test ({fn}, case {case}) matches its start line on real output (on {n_on}, off {n_off}) and runs in the quick suite")
def _exact_line(_mn, _extra, _tc, _atom=False):
    """The --exact start line about pinning / efficiency cores for one fixture; _atom makes the Linux fixture a hybrid CPU with 4 efficiency cores (its sysfs is faked off by default)."""
    _M = lpt.mc.Machine
    _saved = (_M.has_cpu_atom, _M.cpu_atom_count)
    def _hook():
        if _atom:
            _M.has_cpu_atom = lambda self: True
            _M.cpu_atom_count = lambda self: 4
    try:
        _rc = lpt.run_case(_mn, ["--ctx", "8192", "--exact"], _extra, moe, _tc, call=_hook)
    finally:
        _M.has_cpu_atom, _M.cpu_atom_count = _saved
    return [x for x in ((_rc.get("stdout") or "") + "\n" + (_rc.get("stderr") or "")).splitlines() if "neither pins nor uses them" in x]
with tempfile.TemporaryDirectory() as _tc:          # critics 86ac1b97 / e5f8168a: a user -C on a hybrid CPU means neither pinning nor the e-cores were used by default, so --exact has nothing to announce;
    for _mn, _atom in (("win", False), ("linux", True)):          # each half has a positive control (the same run without -C prints the line) so it can fail; linux is a hybrid fixture (4 efficiency cores)
        _with = _exact_line(_mn, [], _tc, _atom)
        _free = _exact_line(_mn, ["-C", "0xff"], _tc, _atom)
        check(len(_with) == 1, f"{_mn}{' (hybrid, 4 efficiency cores)' if _atom else ''}: without -C, --exact prints its pinning / efficiency-core line once ({_with})")
        check(not _free, f"{_mn}{' (hybrid, 4 efficiency cores)' if _atom else ''}: your own -C with --exact: no such line ({_free})")
check(bool(seen_quiet), "at least one fixture has pinning and the efficiency cores off by default (the no-line test ran)")
for _n in ("never-slower floor", "pinning to the performance cores", "expert executor on efficiency cores"):          # critic 2799c66a: no own test exists for these, so the fixtures must show them ON; a silent-off regression fails here by name
    check(_n in seen_on, f"{_n}: ON in the fixtures (a plan that silently stops using it fails here)")
check(bool(seen_on), "at least one feature is ON in the fixtures (the dynamic part checks something)")

print("default plan features test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: default_plan_features_test ====
