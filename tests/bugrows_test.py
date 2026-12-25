#!/usr/bin/env python3
"""bugrows (2026-12-13, R22): tests for the parked rows that turned out to be bugs.
MODELS-731  the picker / control page no longer say "fits in RAM" for a dense file that does not fit the GPU (part of the layers then run on the CPU: measured 16.9 against 35 tok/s)
DECODE-816  closes the launcher half: a dense plan never gets GGML_OP_OFFLOAD_MIN_BATCH=512 (llama.cpp's own 32 stays), so the dense spill rule's -ub 256 still reaches the op offload
DOCS-002    docs/reference/launch_plan.md lists every setting the plan file writes
DOCS-742    the README row for the plugin on models that fit in RAM carries the start-up time
BENCH-1294  benchmarks/README.md documents the resolved_plan column (the chainkit side is tested outside this repository)"""
import os, re, sys, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc            # noqa: E402
import moe_cache_pick as pk       # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1; print("FAIL:", what)
    else:
        print("  ok  ", what)
GIB = 1 << 30

# MODELS-731
k, w = pk.dense_fit_words(16.5e9, 30e9, 16 * GIB, kv=1e9)
check(k == "spill" and "not in" in w and "slower" in w and "28.8" in w and "35.0" in w and "forecast" in w, f"16.5 GB dense on a 16 GiB card, 30 GB RAM -> spill, with the measurement: {k}")
check(pk.dense_fit_words(13.5e9, 30e9, 16 * GIB, kv=1e9)[0] == "gpu", "a 13.5 GB file with its KV cache fits the card -> gpu")
check(pk.dense_fit_words(16.5e9, 30e9, None)[0] == "ram" and pk.dense_fit_words(16.5e9, 30e9, 0)[0] == "ram" and pk.dense_fit_words(16.5e9, 30e9, None, vram_free=True)[0] == "ram", "no GPU known (None, or a total of 0 from the picker): fits in RAM, no spill claim")
k0, w0 = pk.dense_fit_words(16.5e9, 30e9, 0, vram_free=True)
check(k0 == "spill" and "no free GPU memory right now" in w0 and "llama.cpp's --fit" in w0 and "few or no layers on the GPU" in w0 and "forecast, not measured" in w0 and "part of the layers" not in w0 and "the plan keeps" not in w0 and "smaller quant" not in w0,
      f"LAUNCHER-1514 N2/C1: a GPU with 0 bytes free (free memory read) -> spill, with its own words (all layers, no 'smaller quant'): {k0}")
# C3: the control page's verdict at 0 bytes free reaches the spill line
import moe_cache_ui as ui_mod
_si = ui_mod.system_info
ui_mod.system_info = lambda *a, **k: {"vram_free": 0}
_out = {"reasons": []}
try:
    ui_mod.dense_verdict(_out, "x.gguf", 16.5e9, 30e9, False, None, 8192, None)
finally:
    ui_mod.system_info = _si
check(_out.get("kind") == "dense" and "no free GPU memory right now: llama.cpp's --fit places the layers" in str(_out.get("verdict")), f"LAUNCHER-1514 C3: dense_verdict with 0 free VRAM says spill ({_out.get('verdict')})")
check(pk.dense_fit_words(30e9, 20e9, 12 * GIB)[0] == "split" and pk.dense_fit_words(60e9, 20e9, 8 * GIB)[0] == "drive", "bigger than RAM: split / drive as before")
ui_src = open(os.path.join(HERE, "bin", "moe_cache_ui.py"), encoding="utf-8").read()
check('elif key == "spill":' in ui_src and 'key in ("spill", "split", "drive")' in ui_src, "the control page's dense verdict has a spill branch and says layers on the CPU are slow")

# DECODE-816 (launcher half)
a = types.SimpleNamespace(stock=True, api_stock=None, loop_min_batch=None)
os.environ.pop("GGML_OP_OFFLOAD_MIN_BATCH", None)
env, _ = mc.stock_env_stage(a, [], True, "7", 20e9, 40e9, "plugin", dense=True)
env_moe, _ = mc.stock_env_stage(a, [], True, "7", 20e9, 40e9, "plugin", dense=False)
check(not any(n == "GGML_OP_OFFLOAD_MIN_BATCH" for n, _ in env) and ("GGML_OP_OFFLOAD_MIN_BATCH", "512") in env_moe, "dense stock plan (CPU layers): no GGML_OP_OFFLOAD_MIN_BATCH, a MoE one gets 512; so llama.cpp's own 32 is below the spill rule's -ub 256")
check(mc.DENSE_SPILL_UB == 256 and mc.DENSE_SPILL_UB > 32 and mc.STOCK_OFFLOAD_MIN_BATCH == 512, "constants: -ub 256 > llama.cpp's op-offload minimum 32; 512 is set only for MoE stock runs with CPU expert layers")

# DOCS-002
import moe_cache_planfile as pf
src = open(os.path.join(HERE, "bin", "moe_cache_planfile.py"), encoding="utf-8").read()
doc = open(os.path.join(HERE, "docs", "reference", "launch_plan.md"), encoding="utf-8").read()
names = sorted(set(re.findall(r'_row\("([a-z_]+)"', src)))
miss = [n for n in names if f"| `{n}` |" not in doc]
check(not miss, f"launch_plan.md lists all {len(names)} settings of the plan file (missing: {miss})")
check(all(f"`{s}`" in doc for s in pf.SOURCES), "launch_plan.md explains every source word")

# DOCS-742
readme = open(os.path.join(HERE, "docs", "reference", "known-issues.md"), encoding="utf-8").read()    # DOCS-1546: the Known issues table moved out of the README
check(re.search(r"Start-up through the launcher is slower.*our test PC.*2026-11-06.*two runs per arm.*21.1 and 22.1 s.*13.9 and 12.8 s", readme) is not None, "known-issues.md: start-up time of the plugin on a model that fits in RAM, with machine, date, runs and both stock values")
import csv
check("resolved_plan" in next(csv.reader(open(os.path.join(HERE, "benchmarks", "reference.csv"), encoding="utf-8"))), "benchmarks/reference.csv has the resolved_plan column")

# BENCH-1294
bd = open(os.path.join(HERE, "benchmarks", "README.md"), encoding="utf-8").read()
check("`resolved_plan`" in bd and "plan_hash" in bd, "benchmarks/README.md documents resolved_plan next to plan_hash")

# DECODE-817 (long-prompt default excludes dense models)
src = launcher_src.read_launcher_src()
m = re.search(r"a\.long_prompt = a\.lp_explicit or \(ax\.default_on\(\"long-prompt\"\)[^\n]*", src)
check(m is not None and " not dense " in m.group(0), "DECODE-817: the long-prompt default is off for dense models (moe_cache.py, 'not dense' in the long_prompt default line)")

print("bugrows_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
