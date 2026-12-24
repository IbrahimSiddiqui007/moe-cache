#!/usr/bin/env python3
"""LAUNCHER-1564: the plan's --n-cpu-moe is a placeholder when the plugin places the experts; the launcher reads what ran from the server's memory projection (MOE_CACHE row) and says it.
Real PC log fixture: tests/data/load_logs/pc_inkling_breakdown_20261206.txt (log lines 38-41 of a file kept outside this repository, Inkling 2 Mini UD-IQ4_XS 64k).
   python3 tests/placement_readback_test.py"""
import os, sys, io, contextlib
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import importlib.util as u
s = u.spec_from_file_location("mc", os.path.join(HERE, "bin", "moe_cache.py")); mc = u.module_from_spec(s); s.loader.exec_module(mc)
import gguf_plan

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

fx = open(os.path.join(HERE, "tests", "data", "load_logs", "pc_inkling_breakdown_20261206.txt"), encoding="utf-8").read().splitlines()
rows = [mc.MOE_ROW_RE.search(l) for l in fx]
held = [float(m.group(2)) for m in rows if m]
check(held == [7371.0], f"the MOE_CACHE row of the real PC log is read ({held})")
PER = 557.72          # MiB of one expert layer of Inkling-2-Mini-UD-IQ4_XS (the file's header, read on the laptop 12-19)
ln = mc.placement_readback_line(7371.0, PER, 24, 0)
check(ln and "about 13.2 of 24 expert layers" in ln and "plan said --n-cpu-moe 0" in ln and "placeholder" in ln, f"plan 0, server 13.2 layers: the line says both and why ({ln})")
ln2 = mc.placement_readback_line(2733.8, 547.0, 24, 5)
check(ln2 and "about 5.0 of 24" in ln2 and "placeholder" not in ln2, f"plan 5, server 5.0: agree, no 'differs' ({ln2})")
check(mc.placement_readback_line(None, PER, 24, 0) is None and mc.placement_readback_line(100.0, 0, 24, 0) is None, "a missing figure prints nothing")
# the whole pump: a child that prints the real rows and 'model loaded'
script = "import sys\n" + "".join(f"print({l!r}, file=sys.stderr, flush=True)\n" for l in fx) + "print('0.08.763.962 I srv  server_run_i: model loaded', file=sys.stderr, flush=True)\n"
real = gguf_plan.model_layout
gguf_plan.model_layout = lambda p: {"n_layers": 24, "expert_bytes_per_layer": PER * 1048576}
err = io.StringIO()
try:
    with contextlib.redirect_stderr(err):
        rc = mc.run_child_once([sys.executable, "-c", script, "-m", "x.gguf", "--n-cpu-moe", "0"], dict(os.environ), expect_plugin=True, allow_sleep=True)
finally:
    gguf_plan.model_layout = real
check("placement that ran" in err.getvalue() and "about 13.2 of 24" in err.getvalue(), "the server run prints the read-back line once the model is loaded")
check(err.getvalue().count("placement that ran") == 1, "said once")
# LAUNCHER-1561: a run without the plugin (dense model, --fit): the layers on the GPU as the server printed them (the line is llama.cpp's own, seen in the real Inkling PC log)
check(mc.OFFLOAD_RE.search("0.05.049.861 I load_tensors: offloaded 49/49 layers to GPU").groups() == ("49", "49"), "the server's 'offloaded N/M layers to GPU' line is parsed")
l1 = mc.offload_readback_line(54, 66, None)
check("54 of 66 layers on the GPU, 12 on the CPU" in l1 and "--fit" in l1, f"no -ngl in the plan: the line says --fit placed them ({l1})")
l4 = mc.offload_readback_line(41, 41, "99", "4")
check("41 of 41 layers on the GPU" in l4 and "the experts of 4 of them stay on the CPU (--n-cpu-moe 4" in l4 and "experts" not in mc.offload_readback_line(41, 41, "99", "0"),
      "LAUNCHER-1675: --n-cpu-moe 4 is named beside llama.cpp's whole-layer count; --n-cpu-moe 0 adds nothing")
check("asked for -ngl 99" in mc.offload_readback_line(66, 66, "99") and mc.offload_readback_line(None, 66, None) is None, "an -ngl in the plan is named; a missing figure prints nothing")
script2 = "import sys\nprint('0.05.049.861 I load_tensors: offloaded 54/66 layers to GPU', file=sys.stderr, flush=True)\nprint('0.08 I srv  server_run_i: model loaded', file=sys.stderr, flush=True)\n"
err2 = io.StringIO()
with contextlib.redirect_stderr(err2):
    mc.run_child_once([sys.executable, "-c", script2, "-m", "x.gguf"], dict(os.environ), expect_plugin=False, allow_sleep=True)
check(err2.getvalue().count("54 of 66 layers on the GPU") == 1, "a stock / dense run prints the read-back line once")
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
