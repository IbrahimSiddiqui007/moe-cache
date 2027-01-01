#!/usr/bin/env python3
"""INKLING-SUPPORT-1 + LOOP-SPEED-1: inkling_loop_stage (bin/moe_cache.py) without a model: a mocked GGUF header. Standard library only.
   python3 tests/inkling_loop_test.py"""
import os, sys, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py
import gguf_plan  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

META = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3,
        "inkling2_loop.attention.head_count": [24] * 24}
gguf_plan.read_meta = lambda p: dict(META)
MiB = 1048576
gguf_plan.model_layout = lambda p: {"expert_bytes_by_layer": {i: (668 if i in (20, 21) else 547) * MiB for i in range(24)}}   # Inkling-2-Mini UD-IQ4_XS sizes
mc.ls_build = lambda ls: None; mc._LS_BUILD.clear()
mc.model_parts = lambda m: [m]
mc.say = lambda *a, **k: None
A = lambda **kw: types.SimpleNamespace(**{"exact": False, "cpu_only": False, "n_cpu_moe": None, "ub": "auto", "loop_armed": True, **kw})

extra = ["-ub", "2048", "-b", "2048"]
ub, nc = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "12", None, False)
check(nc == "0" and ub == "128" and extra[:4] == ["-ub", "128", "-b", "2048"] and "--no-op-offload" in extra, "default: ub 128, no-op-offload, placement through -ot")
rx = extra[extra.index("-ot") + 1]
check(rx.startswith("blk\\.(0|1|2|3|4|5|18|19|20|21|22|23)\\.ffn_") and rx.endswith("=CPU"), "12 CPU layers = the once-used layers (0-5, 18-23)")
extra = ["-ub", "2048"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "19", None, False)
check("blk\\.(0|1|2|3|4|5|6|7|8|9|10|11|18|19|20|21|22|23)\\." in extra[extra.index("-ot") + 1] or "6|7" in extra[extra.index("-ot") + 1], "19 CPU layers: once-used first, then loop layers from the front (6-12)")
extra = []
check(mc.inkling_loop_stage(A(exact=True), extra, "m.gguf", "2048", "12", None, False) == ("2048", "12") and extra == [], "--exact: untouched")
extra = []
check(mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "12", "10", False) == ("128", "12") and "-ot" not in extra and "--no-op-offload" in extra, "your --n-cpu-moe stands (placement), the other two rules still apply")
extra = ["-ub", "512"]
check(mc.inkling_loop_stage(A(ub="512"), extra, "m.gguf", "512", "12", None, False)[0] == "512" and extra[1] == "512", "your --ub stands")
extra = ["--no-op-offload"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "12", None, False)
check(extra.count("--no-op-offload") == 1, "no second --no-op-offload")
META["general.architecture"] = "qwen3moe"
extra = []
check(mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "12", None, False) == ("2048", "12") and extra == [], "other architectures: untouched")
META["general.architecture"] = "inkling2_loop"
extra = ["-ub", "2048"]
r0 = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "0", None, False)
check(r0 == ("2048", "0") and extra == ["-ub", "2048"],
      f"all on the GPU (0), default (no NJAE_LOOP_FIT): untouched, exactly 9114606's plan (main24 2026-11-23) [got {r0}]")
extra = ["-ub", "2048"]
r9 = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "999", None, False)
check(r9 == ("2048", "999") and extra == ["-ub", "2048"], f"GPU-cache plan (999): placeholder, the GPU-cache stage resolves it later: untouched (loop-speed-2 critic) [got {r9}, {extra}]")

# LOOP-SPEED-1: any arch with loop keys counts; count 1 does not
def rename(arch, count=3):
    META.clear(); META.update({"general.architecture": arch, f"{arch}.block_count": 24, f"{arch}.loop.start": 6, f"{arch}.loop.end": 18, f"{arch}.loop.count": count,
                               f"{arch}.attention.head_count": [24] * 24})
rename("future_looped")
extra = ["-ub", "2048"]
check(mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "12", None, False)[1] == "0" and "-ot" in extra, "generic: another arch with loop.* keys gets the placement")
rename("future_looped", count=1)
extra = []
check(mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "12", None, False) == ("2048", "12") and extra == [], "generic: loop.count 1 = not looped, untouched")
rename("inkling2_loop")
os.environ["MOE_CACHE_LOOP_FIT"] = "1"   # opt-in until PC item P1
T64 = {"compute_mib": 4660}            # tune() at 64k, IQ4_XS, 15.3 GiB free, long-prompt mode: -ub 4096, 13 CPU layers (checked 2026-11-23)
mc.ls_build = lambda ls: 12651; mc._LS_BUILD.clear()
extra = ["-ub", "4096", "-b", "4096"]
ub, nc = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check("--no-op-offload" not in extra and ub == "256" and extra[1] == "256", f"b12651 at 64k: op-offload on, -ub 256 (3072 bias + 690 + 547 staged = 4309 <= 4660) [got ub {ub}]")
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=131072, tuned={"compute_mib": 7958}, ls="ls")
check("--no-op-offload" not in extra and ub == "128", f"b12651 at 128k: -ub 256 fits the budget (7651 <= 7958) but its bias tensor (131072 x 256 x 24 x 4 B = 3 GiB) is over the 2 GiB per-tensor cap -> -ub 128 [got {ub}]")
# TOOLS-1309 c: the plan line that names the 2 GiB cap carries its R19 source label (assumed constant, not read from the device)
_said = []; _old_say = mc.say; mc.say = lambda m, *a, **k: _said.append(str(m))
try:
    mc.inkling_loop_stage(A(), ["-ub", "4096"], "m.gguf", "4096", "13", None, False, ctx=262144, tuned={"compute_mib": 20000}, ls="ls")      # -ub 128 alone: 3 GiB bias, over the cap, under the budget
finally:
    mc.say = _old_say
_cap = [l for l in _said if "per-tensor cap" in l]
check(len(_cap) == 1 and "our constant, assumed" in _cap[0] and "not read from the device" in _cap[0] and "2 GiB per-tensor cap" in _cap[0], f"the per-tensor cap line says it is an assumed constant [got {_cap}]")
_said.clear(); mc.say = lambda m, *a, **k: _said.append(str(m))
try:
    mc.inkling_loop_stage(A(), ["-ub", "4096"], "m.gguf", "4096", "13", None, False, ctx=65536, tuned={"compute_mib": 12000}, ls="ls")
finally:
    mc.say = _old_say
check(any("-ub 512 was skipped" in l and "our constant, assumed" in l for l in _said), f"a -ub kept out by the cap says so in the plan line [got {_said}]")
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=262144, tuned={"compute_mib": 7000}, ls="ls")
check("--no-op-offload" in extra and ub == "128", f"b12651 at 256k, budget 7000 MiB: even -ub 128 + staging (6144 bias + 577 loop_base_mib + 547) is over: op-offload off, -ub 128 [got {ub}]")
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=None, ls="ls")
check("--no-op-offload" in extra and ub == "128", "no planner budget: op-offload off, -ub 128 (the old rule)")
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned={"compute_mib": 900}, ls="ls")
check("--no-op-offload" in extra and ub == "128", "budget too small for staging at -ub 128: op-offload off")
mc.ls_build = lambda ls: 12207; mc._LS_BUILD.clear()
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check("--no-op-offload" in extra and ub == "256", f"b12207 (no PR 32807): op-offload off; -ub still sized to the budget without staging [got {ub}]")
mc.ls_build = lambda ls: 12651; mc._LS_BUILD.clear()
os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"] = "0"
extra = ["-ub", "4096"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check("--no-op-offload" in extra, "NJAE_INKLING_OP_OFFLOAD=0 forces it off")
os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"] = "1"
mc.ls_build = lambda ls: None; mc._LS_BUILD.clear()
extra = ["-ub", "4096"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check("--no-op-offload" not in extra, "NJAE_INKLING_OP_OFFLOAD=1 forces it on (unknown build)")
del os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"]
mc.ls_build = lambda ls: 12651; mc._LS_BUILD.clear()
extra = ["-ub", "4096", "--no-op-offload"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check(extra.count("--no-op-offload") == 1, "your --no-op-offload stands, once")
extra = ["-ub", "4096", "-ot", "blk\\.(6|7)\\.ffn_.*=CPU"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check(extra.count("-ot") == 1 and ub == "256" and "--no-op-offload" in extra, f"your -ot: all 12 loop layers counted as staged (errs high): op-offload off, -ub sized without staging [got {ub}]")

# engine-review-2 (2026-11-23): all on the GPU / cache plan / dense looped, at 64k with a budget
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "0", None, False, ctx=32768, tuned={"compute_mib": 4660}, ls="ls")
check(ub == "512" and "--no-op-offload" not in extra, f"all on the GPU at 32k, budget 4660: -ub 512 (3072 + 770) [got {ub}]")
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "999", None, False, ctx=65536, tuned=T64, ls="ls")
check(ub == "2048" and extra == ["-ub", "2048"], f"cache plan (999) at 64k on b12651, even with NJAE_LOOP_FIT=1: untouched, not decided before gpu_cache_stage [got {ub}]")
extra = ["-ub", "2048"]
ub, nc = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "", None, False, ctx=65536, tuned=T64, ls="ls", dense=True)
check(ub == "256" and "--no-op-offload" not in extra and "-ot" not in extra, f"dense looped on b12651: no expert placement, op-offload on, -ub fit without staging [got {ub}]")
mc.ls_build = lambda ls: None; mc._LS_BUILD.clear()
extra = ["-ub", "2048"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "", None, False, ctx=65536, tuned=T64, ls="ls", dense=True)
check("--no-op-offload" in extra, "dense looped, unknown build: op-offload off")
# loop-speed-2 critic fixes
mc.ls_build = lambda ls: 12651; mc._LS_BUILD.clear()
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=262144, tuned={"compute_mib": 40000}, ls="ls")
check("--no-op-offload" not in extra and ub == "128", f"256k, budget 40000: the 2 GiB tensor cap makes -ub 128 but does NOT turn op-offload off (it said 'no room' before) [got {ub}, {extra}]")
mc.ls_build = lambda ls: 12651; mc._LS_BUILD.clear()
a13 = A(); extra = ["-ub", "4096"]
mc.inkling_loop_stage(a13, extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check("--no-op-offload" not in extra and getattr(a13, "loop_min_batch", None) == int(extra[extra.index("-ub") + 1]), "op-offload on: loop_min_batch = -ub (stock_env_stage lowers GGML_OP_OFFLOAD_MIN_BATCH to it)")
META["inkling2_loop.attention.head_count"] = 0
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check(ub == "128" and "--no-op-offload" in extra, f"head count unknown: no fit, -ub 128, op-offload off [got {ub}]")
META["inkling2_loop.attention.head_count"] = [24] * 24
for v in ("false", "off", " 0"):
    os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"] = v; extra = ["-ub", "4096"]
    mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
    check("--no-op-offload" in extra, f"NJAE_INKLING_OP_OFFLOAD={v!r} = off")
del os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"]
os.environ["MOE_CACHE_LOOP_FIT"] = "true"; extra = ["-ub", "4096"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check("--no-op-offload" not in extra, "NJAE_LOOP_FIT=true = on")
# default path (LOOP_FIT off): all on the GPU keeps the planner's -ub when its bias fits, drops to 128 when not
del os.environ["MOE_CACHE_LOOP_FIT"]
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "0", None, False, ctx=4096, tuned={"compute_mib": 20000}, ls="ls")
check(ub == "2048" and extra == ["-ub", "2048"], f"default, all on the GPU, bias fits the budget: planner -ub kept [got {ub}]")
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "0", None, False, ctx=32768, tuned={"compute_mib": 4660}, ls="ls")
check(ub == "2048", f"default, all on the GPU, 12 GiB bias over the budget: still untouched without NJAE_LOOP_FIT [got {ub}]")
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "", None, False, ctx=65536, tuned=T64, ls="ls", dense=True)
check(ub == "2048" and extra == ["-ub", "2048"], "default, dense looped: untouched")
os.environ["MOE_CACHE_LOOP_FIT"] = "1"
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "0", None, False, ctx=32768, tuned={"compute_mib": 4660}, ls="ls")
check(ub == "512", f"NJAE_LOOP_FIT=1, all on the GPU at 32k, budget 4660: -ub 512 fit [got {ub}]")
del os.environ["MOE_CACHE_LOOP_FIT"]
extra = ["-ub", "2048"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "13", None, False, ctx=65536, tuned=T64, ls="ls")
check(ub == "128" and "--no-op-offload" in extra, "default, experts on the CPU: old rule, -ub 128 + --no-op-offload (unchanged)")
os.environ["MOE_CACHE_LOOP_FIT"] = "1"
# stock_env_stage: the 512 threshold goes down to the looped model's -ub
env, _m = mc.stock_env_stage(types.SimpleNamespace(stock=False, api_stock=None, loop_min_batch=256), [], True, "13", 10e9, 40e9, "x")
check(("GGML_OP_OFFLOAD_MIN_BATCH", "256") in env, f"stock_env_stage: GGML_OP_OFFLOAD_MIN_BATCH <= the looped -ub [{env}]")
env, _m = mc.stock_env_stage(types.SimpleNamespace(stock=False, api_stock=None, loop_min_batch=256), [], True, "0", 10e9, 40e9, "x")
check(("GGML_OP_OFFLOAD_MIN_BATCH", "256") in env, "stock_env_stage through the ncmoe '0' placement path: threshold follows the looped -ub")
env, _m = mc.stock_env_stage(types.SimpleNamespace(stock=False, api_stock=None), [], True, "0", 10e9, 40e9, "x")
check(not any(k == "GGML_OP_OFFLOAD_MIN_BATCH" for k, v in env), "stock_env_stage, other models at ncmoe 0: unchanged (no threshold)")
os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"] = "0"; extra = ["-ub", "2048"]
mc.inkling_loop_stage(A(), extra, "m.gguf", "2048", "999", None, False, ctx=65536, tuned=T64, ls="ls")
check(extra == ["-ub", "2048", "--no-op-offload"], f"999 with a forced NJAE_INKLING_OP_OFFLOAD=0: --no-op-offload only [{extra}]")
del os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"]
# model_type: one line, read once; dense looped header (synthetic)
LAYOUT = {"n_layers": 24, "expert_bytes_per_layer": 0, "mtp_blocks": 0, "expert_bytes_by_layer": {}}
gguf_plan.model_layout = lambda p: dict(LAYOUT)
mt = mc.model_type("m.gguf")
check(mt and mt["dense"] and mt["loop"][2:5] == (6, 18, 3) and "dense (24 layers)" in mt["line"] and "looped: layers 6-17 x3" in mt["line"] and "source: the GGUF header" in mt["line"],
      f"model_type: a dense looped header -> dense + looped, one line with its source [{mt and mt['line']}]")
# dense_ffn_override: a dense looped model sends once-used FFN layers to RAM first
mc.planner_path = lambda: None
gguf_plan.dense_ffn_split = lambda *a, **k: {"n_layers": 24, "first_layer": 10, "n_off": 14, "ffn_gib": 0.3, "need_gib": 20, "free_gib": 15, "kv_gib": 2, "fits_all": False}
a = A(vram="16", gpu_margin=None, no_ffn_ram=False, cpu_gpu_split=None); a.model_type = mt
ot = mc.dense_ffn_override(a, "m.gguf", 65536, False, None, types.SimpleNamespace(free_vram_bytes=lambda: 16 * 2**30), [])
check(ot == "blk\\.(0|1|2|3|4|5|16|17|18|19|20|21|22|23)\\.ffn_(up|down|gate|gate_up)\\.weight=CPU",
      f"dense looped spill: 12 once-used layers + loop layers 16,17 (from the back) in RAM [{ot}]")
a.model_type = dict(mt, loop=None)
ot = mc.dense_ffn_override(a, "m.gguf", 65536, False, None, types.SimpleNamespace(free_vram_bytes=lambda: 16 * 2**30), [])
check(ot and ot.startswith("blk\\.(10|11|"), f"dense, not looped: unchanged (the last 14 layers) [{ot}]")
META.update({"inkling2_loop.loop.count": 1})
check(mc.model_type("m.gguf")["loop"] is None and "looped: no" in mc.model_type("m.gguf")["line"], "model_type: loop.count 1 -> not looped")

# LAUNCHER-1285: with MOE_CACHE_LOOP_FIT=1 the stage runs after gpu_cache_stage, without it before (default command unchanged)
src = launcher_src.read_launcher_src()
k = src.index("    if loop_fit_on():\n        ncmoe = gpu_cache_stage(")
check(src.index("ncmoe = gpu_cache_stage(", k) < src.index("ub, ncmoe = inkling_loop_stage(", k) < src.index("    else:\n        ub, ncmoe = inkling_loop_stage(", k) < src.index("ncmoe = gpu_cache_stage(", src.index("    else:\n        ub, ncmoe = inkling_loop_stage(", k)),
      "LAUNCHER-1285: LOOP_FIT=1 runs gpu_cache_stage then the loop stage; default keeps the old order (loop stage first)")
# LAUNCHER-1284: the stage's budget excludes the bias the planner already counted
rename("inkling2_loop"); gguf_plan.model_layout = lambda p: {"expert_bytes_by_layer": {i: (668 if i in (20, 21) else 547) * MiB for i in range(24)}}; os.environ["MOE_CACHE_LOOP_FIT"] = "1"; mc.ls_build = lambda ls: 12651; mc._LS_BUILD.clear()
extra = ["-ub", "4096"]
ub, _ = mc.inkling_loop_stage(A(), extra, "m.gguf", "4096", "13", None, False, ctx=65536, tuned={"compute_mib": 4660 + 3072, "loop_bias_mib": 3072}, ls="ls")
check(ub == "256", f"tuned with loop_bias_mib: the whole compute budget counts (LAUNCHER-1303: the bias is no longer taken off it); -ub 512 stays out by the 2 GiB per-tensor cap [got {ub}]")
del os.environ["MOE_CACHE_LOOP_FIT"]

# PATCH-1336: MOE_CACHE_LOOP_UB=compact (opt-in): build >= 12931 and a Vulkan listing (the only backend measured; CUDA keeps the dense rule, R19) -> the planner's -ub, at most 1024; anything else keeps the dense rule
def compact(build, ub="2048", nc="12", env="compact", **kw):
    mc.ls_build = lambda ls: build; mc._LS_BUILD.clear()
    if env is None:
        os.environ.pop("MOE_CACHE_LOOP_UB", None)
    else:
        os.environ["MOE_CACHE_LOOP_UB"] = env
    extra = ["-ub", ub, "-b", "2048"]
    a = A(**{"vulkan_listing": True, "cuda_listing": False, **kw})
    r = mc.inkling_loop_stage(a, extra, "m.gguf", ub, nc, None, False, ctx=65536, tuned={"compute_mib": 4660}, ls="ls")
    os.environ.pop("MOE_CACHE_LOOP_UB", None)
    return r, extra
(r, x) = compact(12931)
check(r[0] == "1024" and x[1] == "1024" and "--no-op-offload" in x, f"compact, b12931, Vulkan, planner -ub 2048: -ub 1024 (cap), op-offload rule unchanged (off) [got {r}, {x}]")
(r, x) = compact(12931, ub="512")
check(r[0] == "512" and x[1] == "512", f"compact: a planner -ub under the cap is kept (512) [got {r}]")
(r, x) = compact(12931, cuda_listing=True, vulkan_listing=False)
check(r[0] == "128", f"compact on one CUDA device: not measured there, dense rule, -ub 128 (R19) [got {r}]")
(r, x) = compact(12930)
check(r[0] == "128", f"compact asked, b12930 (below the lowest build run): dense rule, -ub 128 [got {r}]")
(r, x) = compact(None)
check(r[0] == "128", f"compact asked, build unknown: dense rule, -ub 128 [got {r}]")
(r, x) = compact(12931, vulkan_listing=False, cuda_listing=False)
check(r[0] == "128", f"compact asked, no Vulkan listed (Metal, SYCL, ...): dense rule, -ub 128 [got {r}]")
(r, x) = compact(12931, env=None)
check(r[0] == "1024", f"DEFAULTS-1613: default (no NJAE_LOOP_UB) on b12931, Vulkan: the compact-bias micro-batch, -ub 1024 (cap) [got {r}]")
(r, x) = compact(12931, env="dense")
check(r[0] == "128", f"NJAE_LOOP_UB=dense on b12931: the old rule, -ub 128 [got {r}]")
os.environ["MOE_CACHE_LOOP_UB"] = "compact"; mc.ls_build = lambda ls: 12931; mc._LS_BUILD.clear()
ex = ["-ub", "256"]; r = mc.inkling_loop_stage(A(ub="256", vulkan_listing=True), ex, "m.gguf", "256", "12", None, False, ctx=65536, tuned={"compute_mib": 4660}, ls="ls")
check(r[0] == "256" and ex[1] == "256", f"compact: your --ub stands [got {r}]")
ex = []; r = mc.inkling_loop_stage(A(exact=True, vulkan_listing=True), ex, "m.gguf", "2048", "12", None, False, ctx=65536, tuned={"compute_mib": 4660}, ls="ls")
check(r == ("2048", "12") and ex == [], f"compact: --exact untouched [got {r}]")
os.environ.pop("MOE_CACHE_LOOP_UB", None)
a0 = A(vulkan_listing=True); os.environ["MOE_CACHE_LOOP_UB"] = "compact"; mc.ls_build = lambda ls: 12931; mc._LS_BUILD.clear()
check(mc.loop_compact_ub(a0, "ls")[0] and not mc.loop_compact_ub(A(vulkan_listing=True, exact=True), "ls")[0], "loop_compact_ub: on for b12931 + Vulkan, off with --exact (planner asks the same function)")
os.environ.pop("MOE_CACHE_LOOP_UB", None)
mc.ls_build = lambda ls: None; mc._LS_BUILD.clear()
# plugin long-prompt block and --no-op-offload (LOOP-SPEED-2)
Ah = lambda **kw: types.SimpleNamespace(**{"hybrid": False, **kw})
check(mc.plugin_no_op_offload_stage(Ah(), [], ["--no-op-offload"], False) == [("MOE_CACHE_GPU_MIN_TOKENS", "0")], "your --no-op-offload: plugin block off (MIN_TOKENS=0)")
check(mc.plugin_no_op_offload_stage(Ah(), [("MOE_CACHE_GPU_MIN_TOKENS", "64")], ["-nopo"], False) == [("MOE_CACHE_GPU_MIN_TOKENS", "0")], "-nopo replaces the 64 set by --fast")
check(mc.plugin_no_op_offload_stage(Ah(), [], ["-ub", "512"], False) == [], "no flag: env untouched (our own looped-model --no-op-offload never reaches user_extra)")
check(mc.plugin_no_op_offload_stage(Ah(hybrid=True), [], ["--no-op-offload"], False) == [] and mc.plugin_no_op_offload_stage(Ah(), [], ["--no-op-offload"], True) == [], "hybrid and stock runs untouched")
os.environ["MOE_CACHE_GPU_MIN_TOKENS"] = "32"
check(mc.plugin_no_op_offload_stage(Ah(), [], ["--no-op-offload"], False) == [], "your own NJAE_GPU_MIN_TOKENS wins")
del os.environ["MOE_CACHE_GPU_MIN_TOKENS"]
# ENGINE-1652 interim guard (header read: expert_scale_tensors finds the NVFP4 .scale tensors of the Inkling file when it is present): the long-prompt GPU block gives wrong output on models whose experts carry per-expert scales, so the launcher turns it off there; your own value wins; stock and plain models untouched
os.environ.pop("MOE_CACHE_GPU_MIN_TOKENS", None)
said = []; _say = mc.say; mc.say = lambda m, *x, **k: said.append(m)
g = mc.scale_block_guard_stage([("MOE_CACHE_GPU_MIN_TOKENS", "32"), ("X", "1")], "m.gguf", False, scaled=True)
check(g == [("X", "1"), ("MOE_CACHE_GPU_MIN_TOKENS", "0"), ("MOE_CACHE_EXEC", "0")], f"ENGINE-1652: scaled model, our own 32 replaced by 0 [got {g}]")
check(len(said) == 1 and "per-expert scales" in said[0] and "NJAE_GPU_MIN_TOKENS" in said[0], f"ENGINE-1652: one start line naming the reason and the override [got {said}]")
said.clear()
check(mc.scale_block_guard_stage([], "m.gguf", False, scaled=False) == [] and not said, "ENGINE-1652: a model without expert scales is untouched and nothing is printed")
check(mc.scale_block_guard_stage([], "m.gguf", True, scaled=True) == [] and not said, "ENGINE-1652: stock runs untouched")
os.environ["MOE_CACHE_GPU_MIN_TOKENS"] = "32"
check(mc.scale_block_guard_stage([], "m.gguf", False, scaled=True) == [("MOE_CACHE_EXEC", "0")] and len(said) == 1 and "CPU executor is off" in said[0],
      "ENGINE-1652: your own NJAE_GPU_MIN_TOKENS wins for the block; the executor is still off, with its line (E1)")
said.clear()
del os.environ["MOE_CACHE_GPU_MIN_TOKENS"]
check(mc.scale_block_guard_stage(mc.plugin_no_op_offload_stage(Ah(), [], ["-ub", "512"], False, ["--no-op-offload"]), "m.gguf", False, scaled=True) == [("MOE_CACHE_GPU_MIN_TOKENS", "0"), ("MOE_CACHE_EXEC", "0")],
      "ENGINE-1652: the looped-model rule's own 32 (LAUNCHER-1464) is overridden to 0 by the guard that runs after it")
mc.say = _say
# ENGINE-1652: the guard's key is read from the tensor table's shapes (critic D2): per-expert scales count, a one-value scale and other tensors do not
_rt, _mp = gguf_plan.read_tensor_shapes, mc.model_parts
mc.model_parts = lambda m: [m]
gguf_plan.read_tensor_shapes = lambda p: [("blk.0.ffn_down_exps.scale", (128,)), ("blk.0.ffn_gate_up_exps.input_scale", (128,)), ("blk.0.ffn_down_exps.weight", (2304, 1152, 128)),
                                          ("blk.1.ffn_down_exps.scale", (1,)), ("blk.0.attn_q.scale", (128,)), ("blk.2.ffn_up_exps.scale", (2304, 128))]
check(mc.expert_scale_tensors("m.gguf") == 3, "ENGINE-1652: expert_scale_tensors counts per-expert and per-channel expert scales, not a one-value one or a non-expert one")
gguf_plan.read_tensor_shapes = lambda p: [("blk.0.ffn_down_exps.weight", (2304, 1152, 128)), ("blk.0.ffn_up_exps.weight", (2304, 1152, 128))]
check(mc.expert_scale_tensors("m.gguf") == 0, "ENGINE-1652: a model without expert scales counts 0")
def _bad(p):
    raise ValueError("not a GGUF file")
gguf_plan.read_tensor_shapes = _bad
check(mc.expert_scale_tensors("m.gguf") is None, "ENGINE-1652: an unreadable header gives None (the guard then takes the safe side)")
gguf_plan.read_tensor_shapes, mc.model_parts = _rt, _mp
# LAUNCHER-1464 critic finding 1: the plugin reads --no-op-offload from argv now, so the launcher's own one comes with the plugin's default threshold (the block stays on)
check(mc.plugin_no_op_offload_stage(Ah(), [], ["-ub", "512"], False, ["-ub", "512", "--no-op-offload"]) == [("MOE_CACHE_GPU_MIN_TOKENS", str(mc.PLUGIN_GPU_MIN_TOKENS))],
      "our own looped-model --no-op-offload: NJAE_GPU_MIN_TOKENS at the plugin default keeps the block on")
check(mc.plugin_no_op_offload_stage(Ah(), [("MOE_CACHE_GPU_MIN_TOKENS", "64")], [], False, ["--no-op-offload"]) == [("MOE_CACHE_GPU_MIN_TOKENS", "64")],
      "our own --no-op-offload with a threshold already set (--fast / long-prompt 64): kept")
check(mc.plugin_no_op_offload_stage(Ah(), [("GGML_OP_OFFLOAD_MIN_BATCH", "512")], [], False, []) == [("GGML_OP_OFFLOAD_MIN_BATCH", "512"), ("MOE_CACHE_GPU_MIN_TOKENS", str(mc.PLUGIN_GPU_MIN_TOKENS))],
      "our own GGML_OP_OFFLOAD_MIN_BATCH (prompt-offload prototype): the plugin keeps its default threshold")
os.environ["GGML_OP_OFFLOAD_MIN_BATCH"] = "128"
check(mc.plugin_no_op_offload_stage(Ah(), [], [], False, []) == [], "your own GGML_OP_OFFLOAD_MIN_BATCH: the plugin follows it (nothing added)")
del os.environ["GGML_OP_OFFLOAD_MIN_BATCH"]
check(mc.plugin_no_op_offload_stage(Ah(), [], [], True, ["--no-op-offload"]) == [], "stock: nothing added")
import re as _re
_hdr = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "mc_state_gpu.h")).read()
_m = _re.search(r"int\s+gpu_min_tokens\s*=\s*(\d+)", _hdr)
check(_m and int(_m.group(1)) == mc.PLUGIN_GPU_MIN_TOKENS, f"PLUGIN_GPU_MIN_TOKENS ({mc.PLUGIN_GPU_MIN_TOKENS}) is the plugin's own default in src/mc_state_gpu.h")

# INKLING-1250 (2026-12-05): the compact-bias default: known looped arch, stock engine, Vulkan, b12931+, flash attention on -> -ub <= 512, op-offload on, tuner locked
def dflt(build=12969, ub="2048", nc="10", stock=True, user=(), env=None, **kw):
    for k in ("MOE_CACHE_LOOP_UB", "MOE_CACHE_LOOP_FIT", "MOE_CACHE_INKLING_OP_OFFLOAD"):
        os.environ.pop(k, None)
    os.environ.update(env or {})
    mc.ls_build = lambda ls: build; mc._LS_BUILD.clear()
    a = A(**{"vulkan_listing": True, **kw})
    ex = ["-ub", ub] + list(user)
    r = mc.inkling_loop_stage(a, ex, "m.gguf", ub, nc, None, stock, ctx=65536, tuned={"compute_mib": 1579}, ls="ls")
    for k in (env or {}):
        os.environ.pop(k, None)
    return r, ex, a

rename("inkling2_loop")
(r, x, a) = dflt()
check(r == ("512", "0") and x[1] == "512" and "--no-op-offload" not in x and a.loop_locked and a.loop_min_batch == 512 and "-ot" in x,
      f"default on b12969 Vulkan stock: -ub 512, op-offload on, tuner locked, loop-aware -ot [got {r}, {x}]")
(r, x, a) = dflt(ub="512", nc="0")
check(r == ("512", "0") and "--no-op-offload" not in x and a.loop_locked, f"default, nothing on the CPU: plan's -ub kept, tuner locked [got {r}, {x}]")
(r, x, a) = dflt(nc="19")
check(r[0] == "512" and "--no-op-offload" in x, f"default with loop layers on the CPU (19): op-offload's copies would not fit the room kept -> off [got {r}, {x}]")
for label, kw in (("older build", {"build": 12930}), ("build unknown", {"build": None}), ("CUDA listing", {"vulkan_listing": False, "cuda_listing": True}),
                  ("NJAE_LOOP_UB=dense", {"env": {"MOE_CACHE_LOOP_UB": "dense"}}),
                  ("your -fa off", {"user": ("-fa", "off")}), ("your --flash-attn=0", {"user": ("--flash-attn=0",)}),
                  ("your -ub above 1024 after --", {"loop_ub_over": True})):
    (r, x, a) = dflt(**kw)
    check(r[0] == "128" and "--no-op-offload" in x and not a.loop_locked, f"{label}: the old rule (-ub 128, no op-offload, tuner free) [got {r}, {x}]")
import speed_feature_probe as _sfp   # noqa: E402
_cap, _say0 = [], mc.say
mc.say = lambda *x, **k: _cap.append(str(x[0]) if x else "")
dflt(); _sfp.on(check, "looped-model compact bias", _cap, "stock engine default, b12969 on Vulkan")
_cap.clear(); dflt(stock=False); _sfp.on(check, "looped-model compact bias", _cap, "plugin engine default, b12969 on Vulkan")
_cap.clear(); dflt(env={"MOE_CACHE_LOOP_UB": "dense"}); _sfp.off(check, "looped-model compact bias", _cap, "NJAE_LOOP_UB=dense (what --no-loop-compact sets)")
_cap.clear(); dflt(exact=True); _sfp.off(check, "looped-model compact bias", _cap, "--exact")
mc.say = _say0
(r, x, a) = dflt(stock=False)
check(r[0] == "1024" and "--no-op-offload" in x and not a.loop_locked, f"DEFAULTS-1613: plugin engine: the compact-bias micro-batch by default (-ub 1024, op-offload rule unchanged, tuner free) [got {r}, {x}]")
for _ub, _on in (("1024", True), ("2048", False)):
    mc.ls_build = lambda ls: 12969; mc._LS_BUILD.clear()
    _a = A(vulkan_listing=True, ub=_ub); _x = ["-ub", _ub]
    mc.inkling_loop_stage(_a, _x, "m.gguf", _ub, "10", None, True, ctx=65536, tuned={"compute_mib": 2500}, ls="ls")
    check(("--no-op-offload" not in _x) is _on and _x[1] == _ub, f"your --ub {_ub}: default {'on' if _on else 'off (no room planned above 1024)'}, -ub stands [got {_x}]")
mc.ls_build = lambda ls: 12969; mc._LS_BUILD.clear()
_a = A(vulkan_listing=True); _x = ["-ub", "512"]
mc.inkling_loop_stage(_a, _x, "m.gguf", "512", "12", None, True, ctx=65536, tuned={"compute_mib": 911, "loop_stage_dropped": True}, ls="ls")
check("--no-op-offload" in _x, f"a plan without room for the copies keeps op-offload off [got {_x}]")
(r, x, a) = dflt(user=("--no-op-offload",))
check(x.count("--no-op-offload") == 1 and r[0] == "512", f"your --no-op-offload stands under the default [got {r}, {x}]")
(r, x, a) = dflt(env={"MOE_CACHE_INKLING_OP_OFFLOAD": "0"})
check("--no-op-offload" in x and r[0] == "512", f"NJAE_INKLING_OP_OFFLOAD=0 stands under the default [got {r}, {x}]")
(r, x, a) = dflt(exact=True)
check(r == ("2048", "10") and x == ["-ub", "2048"], f"default: --exact untouched [got {r}, {x}]")
rename("future_looped")
(r, x, a) = dflt()
check(r[0] == "128" and "--no-op-offload" in x, f"another looped arch: not the measured scope, old rule [got {r}, {x}]")
rename("inkling2_loop")
check(mc.loop_stage_bytes("m.gguf") == 668 * MiB, "op-offload room = the largest once-used layer's experts")
mc.ls_build = lambda ls: None; mc._LS_BUILD.clear()

# INKLING-1250 (PC 12-05): a looped model where the default applies stays on the stock engine (loop_keeps_stock), instead of the plugin's executor
class _M:
    def __init__(s, listing="  Vulkan0: AMD Radeon RX 9070 XT"): s.listing = listing
    def list_devices(s, ls): return s.listing
for k in ("MOE_CACHE_LOOP_UB", "MOE_CACHE_LOOP_FIT"):
    os.environ.pop(k, None)
mc.ls_build = lambda ls: 12969; mc._LS_BUILD.clear()
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is True, "looped model, Vulkan, b12969: stays on the stock engine")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", "  Vulkan0: X", _M("  CUDA0: Y"), 65536) is True, "the listing passed in wins over a new device read")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M("  CUDA0: NVIDIA"), 65536) is False, "CUDA server: the old engine choice")
check(mc.loop_keeps_stock(A(exact=True), [], "m.gguf", "ls", None, _M(), 65536) is False, "--exact: the old engine choice")
check(mc.loop_keeps_stock(A(), ["-fa", "off"], "m.gguf", "ls", None, _M(), 65536) is False, "flash attention off: the old engine choice")
os.environ["MOE_CACHE_LOOP_UB"] = "dense"
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is False, "NJAE_LOOP_UB=dense: the old engine choice")
del os.environ["MOE_CACHE_LOOP_UB"]
check(mc.loop_keeps_stock(A(), ["-ub", "2048"], "m.gguf", "ls", None, _M(), 65536) is False, "your -ub 2048 after --: above the compact range, the old engine choice")
check(mc.loop_keeps_stock(A(ub="2048"), [], "m.gguf", "ls", None, _M(), 65536) is False, "your --ub 2048: the old engine choice")
check(mc.loop_keeps_stock(A(), ["-ub", "512"], "m.gguf", "ls", None, _M(), 65536) is True, "your -ub 512 after --: inside the range, stock engine")
check(mc.loop_keeps_stock(A(loop_ub_over=True), [], "m.gguf", "ls", None, _M(), 65536) is True, "a stale loop_ub_over from an earlier plan is recomputed")
check(mc.loop_keeps_stock(A(multi_gpu=True), [], "m.gguf", "ls", None, _M(), 65536) is False, "--multi-gpu: not the measured scope, the old engine choice")
check(mc.loop_keeps_stock(A(model_type={"loop": mc.loop_meta("m.gguf"), "dense": False}), [], "m.gguf", "ls", None, _M(), 65536) is True, "model_type dict path (as _launch_plan sets it)")
check(mc.loop_keeps_stock(A(model_type={"loop": mc.loop_meta("m.gguf"), "dense": True}), [], "m.gguf", "ls", None, _M(), 65536) is False, "model_type says dense: the old engine choice")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 131072) is True, "128k: armed for the checked pass (which keeps it only for the measured placement)")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 131073) is False, "above 128k: not measured, the old engine choice")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), None) is False, "context unknown: the old engine choice")
check(mc.loop_keeps_stock(A(loop_no_switch=True), [], "m.gguf", "ls", None, _M(), 65536) is False, "loop_no_switch (the first plan was outside the measured case): the old engine choice")
_a = A(); mc.loop_keeps_stock(_a, [], "m.gguf", "ls", None, _M(), 65536)
check(getattr(_a, "loop_switched", False) is True, "a switch is flagged for _loop_switch_plan")
check(mc.loop_keeps_stock(A(loop_armed=False), [], "m.gguf", "ls", None, _M(), 65536) is False, "not armed by _loop_switch_plan: the old engine choice (fails closed)")
check(mc.loop_keeps_stock(A(long_prompt=True), [], "m.gguf", "ls", None, _M(), 65536) is False, "your --long-prompt: the old engine choice")
os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "1"
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is False, "NJAE_PROMPT_OFFLOAD set: the old engine choice")
for _off in ("0", "off", "No", " "):
    os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = _off
    check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is True, f"NJAE_PROMPT_OFFLOAD={_off!r} asks for nothing: stays on the stock engine")
del os.environ["MOE_CACHE_PROMPT_OFFLOAD"]
check(mc.loop_keeps_stock(A(gpu_cache="4"), [], "m.gguf", "ls", None, _M(), 65536) is False, "your --gpu-cache: the old engine choice")
check(mc.loop_keeps_stock(A(n_cpu_moe="5"), [], "m.gguf", "ls", None, _M(), 65536) is False, "your --n-cpu-moe: the old engine choice")
check(mc.loop_keeps_stock(A(), ["-ot", "x=CPU"], "m.gguf", "ls", None, _M(), 65536) is False, "your -ot: the old engine choice")
check(mc.loop_keeps_stock(A(), ["--n-cpu-moe=5"], "m.gguf", "ls", None, _M(), 65536) is False, "your --n-cpu-moe=5 after --: the old engine choice")
mc.ls_build = lambda ls: 12930; mc._LS_BUILD.clear()
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is False, "build below b12931: the old engine choice")
mc.ls_build = lambda ls: 12969; mc._LS_BUILD.clear()
rename("future_looped")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is False, "another looped arch: the old engine choice")
rename("inkling2_loop")
_lm = mc.loop_meta; mc.loop_meta = lambda m: None
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _M(), 65536) is False, "not a looped model: the old engine choice")
mc.loop_meta = _lm
class _Bad:
    def list_devices(s, ls): raise OSError("no server")
check(mc.loop_keeps_stock(A(), [], "m.gguf", "ls", None, _Bad(), 65536) is False, "device list unreadable: the old engine choice")
mc.ls_build = lambda ls: None; mc._LS_BUILD.clear()

# INKLING-1250 (Sonnet critic of 438f6399): _loop_switch_plan keeps the engine switch only when the final plan has op-offload on, no loop layer on the CPU and -ub 512;
# otherwise it plans again with the old engine choice from the same inputs. A fake _launch_plan stands in for the planner (the inputs it sees and the flags it sets).
import io, contextlib, tempfile
_mf = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False); _mf.close()
_real_lp = mc._launch_plan
def _fake(opo, loop_cpu, ub, switch=True):
    calls = []
    def lp(a, extra, argv, machine):
        calls.append((dict(a.__dict__), list(extra)))
        mc.say("njae: plan line " + str(len(calls)))
        extra.append("--mutated")
        a.mutated = True
        sw = switch and getattr(a, "loop_armed", False) and not getattr(a, "loop_no_switch", False)
        a.loop_switched = sw
        a.loop_opo, a.loop_cpu_loop = (opo, loop_cpu) if sw else (False, None)
        return types.SimpleNamespace(cmd=["llama-server", "-ub", ub if sw else "128"] + ([] if loop_cpu == 0 else ["--n-cpu-moe", "9"]))
    return lp, calls
def _run(opo, loop_cpu, ub, switch=True, quiet=False):
    lp, calls = _fake(opo, loop_cpu, ub, switch)
    mc._launch_plan = lp
    a = types.SimpleNamespace(model=_mf.name, x=1, autotune_probe=True); ex = ["-c", "65536"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        plan = mc.launch_plan(a, ex, [], machine=object(), quiet=quiet)
    mc._launch_plan = _real_lp
    return plan, calls, out.getvalue(), a, ex
def _say(msg, err=False):          # the real say (muted at the top of this file): notes recorders + print unless quiet
    for rec in getattr(mc._TL, "notes", ()):
        rec.append((str(msg), bool(err)))
    if not getattr(mc._TL, "quiet", 0):
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)
_muted = mc.say; mc.say = _say
mc.loop_meta = lambda m: ("inkling2_loop", 24, 6, 18, 3, 24)
plan, calls, out, a, ex = _run(True, 0, "512")
check(len(calls) == 2 and calls[0][0]["autotune_probe"] is False and calls[0][0]["loop_armed"] is True and calls[1][0]["autotune_probe"] is True
      and calls[1][0]["loop_armed"] is True and "mutated" not in calls[1][0] and calls[1][1] == ["-c", "65536"],
      "kept: a quiet check pass without auto-tune, then the real plan from the same inputs, armed, auto-tune as asked")
check("plan line 1" not in out and "plan line 2" in out and "plain llama-server runs it" in out and "-ub 512" in out, f"kept: only the real plan's lines, then the switch line [{out!r}]")
check(any("plain llama-server runs it" in t for t, e in plan.notes) and not any("plan line 1" in t for t, e in plan.notes), "kept: plan.notes hold the real plan and the line, not the check pass")
for label, args in (("op-offload off", (False, 0, "512")), ("a loop layer on the CPU", (True, 3, "512")), ("placement unknown", (True, None, "512")), ("-ub 256", (True, 0, "256")),
                    ("a GPU cache placement (999)", (True, 0, "512"))):
    if label.startswith("a GPU cache"):
        lp, calls = _fake(*args); _orig = lp
        def lp2(a_, e_, v_, m_, _o=_orig):
            r = _o(a_, e_, v_, m_); r.cmd += ["--n-cpu-moe", "999"]; return r
        mc._launch_plan = lp2
        a_ = types.SimpleNamespace(model=_mf.name, autotune_probe=True); ex_ = ["-c", "65536"]; o_ = io.StringIO()
        with contextlib.redirect_stdout(o_):
            plan = mc.launch_plan(a_, ex_, [], machine=object())
        mc._launch_plan = _real_lp; out = o_.getvalue()
    else:
        plan, calls, out, a, ex = _run(*args)
    check(len(calls) == 2 and calls[1][0].get("loop_no_switch") is True and calls[1][0].get("loop_armed") is False and "mutated" not in calls[1][0]
          and calls[1][1] == ["-c", "65536"] and "plain llama-server runs it" not in out and "plan line 1" not in out and "plan line 2" in out,
          f"{label}: the real plan uses the old engine choice, from the same inputs; the check pass not shown [{out!r}]")
plan, calls, out, a, ex = _run(True, 0, "512", switch=False)
check(len(calls) == 2 and "plan line 2" in out and "plain llama-server runs it" not in out and calls[1][0].get("loop_no_switch") is True, "no switch in the check pass: old engine choice")
plan, calls, out, a, ex = _run(True, 0, "512", quiet=True)
check(out == "" and any("plain llama-server runs it" in t for t, e in plan.notes), "quiet (control page): nothing printed, the line is in plan.notes")
mc.loop_meta = lambda m: None
plan, calls, out, a, ex = _run(True, 0, "512")
check(len(calls) == 1 and "plan line 1" in out and calls[0][0].get("loop_armed") is False, "not a looped model: one plan printed live, never armed")
_a = types.SimpleNamespace(model=None, autotune_probe=True)
mc.loop_meta = lambda m: ("inkling2_loop", 24, 6, 18, 3, 24)
lp, calls = _fake(True, 0, "512"); mc._launch_plan = lp
with contextlib.redirect_stdout(io.StringIO()):
    mc.launch_plan(_a, [], [], machine=object())
mc._launch_plan = _real_lp
check(len(calls) == 1 and calls[0][0].get("loop_armed") is False, "a model picked by the launcher (no MODEL): one plan, never armed (old engine choice)")
mc.loop_meta = _lm
mc.say = _muted
os.unlink(_mf.name)

# INKLING-1250 (critic d608376c B1): the measured case is judged on the FINAL command (the commit check may move loop layers to the CPU after the loop stage)
_ot = lambda L: "blk\\.(" + "|".join(map(str, L)) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
mc.loop_meta = lambda m: ("inkling2_loop", 24, 6, 18, 3, 24)
for _c, _e, _l in ((["-ub", "512", "--n-cpu-moe", "0", "-ot", _ot([0, 1, 2, 3, 4, 5, 18, 19, 20, 21])], True, "once-used layers only"),
                   (["-ub", "512", "--n-cpu-moe", "9", "-ot", _ot([0, 1, 2, 3, 4, 5, 18, 19, 20, 21])], False, "--n-cpu-moe 9 from the commit check: loop layers 6-8 on the CPU"),
                   (["-ub", "512", "-ot", _ot([0, 5, 6])], False, "-ot with loop layer 6"), (["-ub", "256"], False, "-ub 256"),
                   (["-ub", "512", "--no-op-offload"], False, "--no-op-offload"), (["-ub", "512", "--n-cpu-moe", "999"], False, "GPU cache 999"),
                   (["-ub", "512", "-ot", "weird=CPU"], False, "an -ot it cannot read"), (["-ub", "512", "--n-cpu-moe", "6"], True, "--n-cpu-moe 6 (layers 0-5)")):
    check(mc.loop_final_ok(_c, "m") is _e, f"final command: {_l} -> {_e}")
mc.loop_meta = _lm

# INKLING-1250, 128k scope (R21 review of plan_ink128_rev1, 2026-12-06): above 64k only the layout the PC ran (layers 0-7,18-23: two loop layers on the CPU), with run-time headroom
# for op-offload's unreserved copies. Figures: the 128k plan's on this header (weights 1139, KV 4831, compute 1267 MiB, reserve 477; PC room 13.66 GiB = 13988 MiB, 14 CPU layers).
mc.loop_meta = lambda m: ("inkling2_loop", 24, 6, 18, 3, 24)
_ld, _lb = mc.loop_default_on, mc.ls_build_cached
mc.loop_default_on = lambda *a, **k: True
mc.ls_build_cached = lambda ls: 12969
rename("inkling2_loop")
_said = []
mc.say = lambda m, *a, **k: _said.append(str(m))
def _t(dropped=True):
    return {"compute_mib": 1267, "loop_stage_dropped": dropped, "inputs": [{"setting": k, "value": v} for k, v in
            (("gpu_weights_mib", 1139), ("gpu_kv_mib", 4831), ("gpu_compute_mib", 1267), ("gpu_overhead_mib", 0), ("gpu_reserve_mib", 477))]}
def _stage(free=13988, ctx=131072, n="14", user_n=None, ub="512", extra=None, tuned="t", **kw):
    a = A(**dict({"plan_free_mib": free, "plan_free_source": "room", "vulkan_listing": True}, **kw))
    ex = ["-ub", "512", "-b", "2048"] if extra is None else extra
    del _said[:]
    r = mc.inkling_loop_stage(a, ex, "m.gguf", ub, n, user_n, True, ctx=ctx, tuned=_t() if tuned == "t" else tuned, ls="ls")
    return a, ex, r
_B = "blk\\.(0|1|2|3|4|5|6|7|18|19|20|21|22|23)\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"      # the -ot of the PC's 128k B runs (ink128abba_20261206)
for _kw, _bumped, _l in (({}, False, "the PC's case: 13.66 GiB, 14 CPU layers"), ({"free": 14080, "n": "13"}, True, "13.75 GiB, the planner's 13 CPU layers: one more taken")):
    a, ex, r = _stage(**_kw)
    line, place = next((x for x in _said if "op-offload" in x), ""), next((x for x in _said if "expert placement" in x), "")
    check(r == ("512", "0") and "--no-op-offload" not in ex and ex[ex.index("-ot") + 1] == _B and a.loop_wide_ok and a.loop_opo and a.loop_cpu_loop == 2,
          f"128k, {_l}: the measured -ot and -ub 512, op-offload on [got {r}, {ex}]")
    check("layout measured on our test PC" in place and ("1 layer more on the CPU than needed here" in place) is _bumped, f"the placement line names the measured layout [{place[:300]}]")
    check("minus the plan's GPU total 12707 MiB" in line and "668 MiB" in line and "477 MiB" in line and "= 1145 MiB" in line and "which also covers the experts of both CPU-held loop layers together (1094 MiB, an estimate that errs high, never measured)" in line and "about 543 MiB more than the plan" in line and "128k context quality not measured" in line,
          f"the line prints the sum and its source [{line[:600]}]")
# critic m-4 (12-11): with the PC fit of the compute buffer a room 0.15 GiB above the PC's own gave the planner 12 CPU layers (every once-used layer, no loop layer)
# and the launch fell to the plugin: the measured layout is now taken there too, two layers more on the CPU than needed
a, ex, r = _stage(free=14400, n="12", loop_compact_fit=True)
place = next((x for x in _said if "expert placement" in x), "")
check(r == ("512", "0") and ex[ex.index("-ot") + 1] == _B and a.loop_wide_ok and a.loop_opo and "2 layers more on the CPU than needed here" in place,
      f"128k, the planner's 12 CPU layers (more room than the PC's case): the measured layout, op-offload on [{r}, {place[:200]}]")
# R19 (critic of a1662324, F2): the same 12 CPU layers WITHOUT the PC fit of the compute buffer stay outside the measured range: no measured layout is taken
a, ex, r = _stage(free=14400, n="12")
check(not getattr(a, "loop_wide_ok", False) and "layout measured on our test PC" not in next((x for x in _said if "expert placement" in x), ""),
      f"128k, the planner's 12 CPU layers with the compact fit off: the measured layout is not taken [{r}]")
# critic m-4 (12-11): under the PC fit of the compute buffer the 128k bar counts the experts of BOTH CPU-held loop layers (1094 MiB) + the reserve: the old sizing's
# 3-4x compute estimate hid what op-offload held beyond the plan (13251 against the fit's 12087 MiB in the measured run)
_tf = {"compute_mib": 649, "loop_stage_dropped": True, "inputs": [{"setting": k, "value": v} for k, v in
       (("gpu_weights_mib", 1139), ("gpu_kv_mib", 4831), ("gpu_compute_mib", 649), ("gpu_overhead_mib", 0), ("gpu_reserve_mib", 477))]}
for _free, _ok in ((13763, True), (13312, False)):
    a, ex, r = _stage(free=_free, tuned=_tf, loop_compact_fit=True)
    line = next((x for x in _said if "op-offload" in x), "")
    check(a.loop_wide_ok is _ok and ("= 1571 MiB" in line if _ok else True), f"PC fit, free {_free} MiB: the both-loop-layers bar (1571 MiB) {'passes' if _ok else 'fails'} [{line[:300]}]")
a, ex, r = _stage(free=13312, tuned=_tf)
check(a.loop_wide_ok, "the same free figure without the fit flag: the old bar (1145 MiB) passes, as before")
_bytes = mc.__dict__["loop_stage_headroom"]
_by = sys.modules["gguf_plan"].model_layout("m.gguf")["expert_bytes_by_layer"]
check(max(_by[i] for i in mc.loop_wide_layout(24, 6, 18)) / MiB + 477 >= (_by[6] + _by[7]) / MiB, "the bar (largest layer + reserve) is not below both CPU-held loop layers together")
a, ex, r = _stage(free=13853)
check(a.loop_wide_ok, "1146 MiB left: enough")
for _kw, _l in (({"free": 13851}, "1144 MiB left is under 668 + 477"), ({"free": None}, "no free GPU figure"), ({"n": "15"}, "three loop layers on the CPU"),
                ({"n": "11", "free": 14700}, "fewer than the once-used layers on the CPU: a bigger card, not measured"),
                ({"ctx": 65536}, "64k keeps the old rule"), ({"ctx": 262144}, "above 128k"), ({"ub": "256", "extra": ["-ub", "256"]}, "-ub 256"),
                ({"extra": ["-ub", "512", "-ub", "256"]}, "your -ub 256 after --"), ({"tuned": _t(False)}, "a plan that did not drop the staging room"),
                ({"extra": ["-ub", "512", "-ot", _B]}, "your own -ot"), ({"extra": ["-ub", "512", "--no-op-offload"], "n": "13", "free": 14080}, "your --no-op-offload: the planner's own layout")):
    a, ex, r = _stage(**_kw)
    check(not a.loop_wide_ok and (not a.loop_opo or _kw.get("tuned") is not None), f"old choice: {_l} [opo {a.loop_opo}, {ex}]")      # a plan with its room kept: the old op-offload rule decides, never the 128k switch
    if _kw.get("n") == "13" or _kw.get("free") == 13851:
        _n = int(_kw.get("n", "14"))
        check(a.loop_cpu_loop == _n - 12, f"old choice keeps the planner's own layer count [{a.loop_cpu_loop} for n {_n}]")
os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"] = "1"
a, ex, r = _stage(free=14080, n="13")
check(not a.loop_wide_ok and a.loop_cpu_loop == 1, "a forced NJAE_INKLING_OP_OFFLOAD: the planner's own layout, not the switch")
del os.environ["MOE_CACHE_INKLING_OP_OFFLOAD"]
a, ex, r = _stage(user_n="13", extra=["-ub", "512"])
check(not a.loop_wide_ok and "--no-op-offload" in ex, "old choice: your own --n-cpu-moe")
_td = _t(); _td["inputs"].append({"setting": "mtp_draft_mib", "value": 200})
a, ex, r = _stage(tuned=_td)
line = next((x for x in _said if "op-offload" in x), "")
check(not a.loop_wide_ok and "12907 MiB" in line and "200 MiB MTP draft" in line and "leaves 1081 MiB" in line, f"a plan with an MTP draft counts it in the GPU total [{line[:500]}]")
rename("future_looped"); mc.loop_meta = lambda m: ("future_looped", 24, 6, 18, 3, 24)
a, ex, r = _stage()
check(not a.loop_wide_ok and "--no-op-offload" in ex, "old choice: another looped architecture at 128k (assumed ones keep it)")
rename("inkling2_loop"); mc.loop_meta = lambda m: ("inkling2_loop", 24, 6, 18, 3, 24)
_cmd = lambda c, L, *more: ["-c", str(c), "-ub", "512", "--n-cpu-moe", "0", "-ot", _ot(L)] + list(more)
_ONCE = [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]
for _c, _e, _l in ((_cmd(131072, _ONCE + [6, 7]), True, "128k, layers 6-7"), (_cmd(131072, _ONCE + [6]), False, "128k, layer 6 only (not measured)"), (_cmd(131072, _ONCE + [6, 7, 8]), False, "128k, layers 6-8"), (_cmd(131072, _ONCE[1:] + [6, 7]), False, "128k, a once-used layer left on the GPU"), (_cmd(131072, _ONCE + [7]), False, "128k, layer 7 only"),
                   (_cmd(131072, _ONCE), False, "128k, no loop layer (not measured)"), (_cmd(65536, _ONCE + [6]), False, "64k, layer 6"), (_cmd(65536, _ONCE), True, "64k, none"),
                   (_cmd(262144, _ONCE + [6, 7]), False, "256k"), (_cmd(131072, _ONCE + [6, 7], "--no-op-offload"), False, "128k, op-offload off"),
                   (["-c", "131072", "-ub", "512"], False, "128k without an -ot")):
    check(mc.loop_final_ok(_c, "m") is _e, f"final command: {_l} -> {_e}")
mc.loop_meta = lambda m: ("future_looped", 24, 6, 18, 3, 24)
check(mc.loop_final_ok(_cmd(131072, _ONCE + [6, 7]), "m") is False, "final command: another architecture at 128k -> False")
mc.loop_meta = lambda m: ("inkling2_loop", 24, 6, 18, 3, 24)
_sw = lambda n, ok, opo=True: types.SimpleNamespace(loop_switched=True, loop_opo=opo, loop_cpu_loop=n, loop_wide_ok=ok)
for _a, _c, _e, _l in ((_sw(2, True), _cmd(131072, _ONCE + [6, 7]), True, "128k measured case"), (_sw(2, False), _cmd(131072, _ONCE + [6, 7]), False, "128k without the headroom check (a forced env)"),
                       (_sw(0, False), _cmd(65536, _ONCE), True, "64k as before"), (_sw(1, True), _cmd(65536, _ONCE), False, "64k with a loop layer counted"),
                       (_sw(2, True, False), _cmd(131072, _ONCE + [6, 7]), False, "op-offload off")):
    check(mc._loop_case_ok(_a, _c, "m") is _e, f"switch: {_l} -> {_e}")
# INKLING-1250 128k cliff (12-11, plan_inkling128_cliff.md + review): the three outcomes from the PC's printed numbers. r2b: room 13892 MiB (13.57 GiB), plan total 12708 at
# -ub 512 -> kept at 512. r3b: room 13763 MiB (13.44 GiB), same total -> the -ub 512 bar fails (1055 < 1145); at -ub 256 the compute buffer is 635 MiB (total 12073) -> the step
# passes (1690 left). Below ~12.9 GiB the step fails too -> the old rule.
def _t256(dropped=True):
    t = _t(dropped); t["compute_mib"] = 635
    for r in t["inputs"]:
        if r["setting"] == "gpu_compute_mib":
            r["value"] = 635
    return t
a, ex, r = _stage(free=13892)
check(a.loop_wide_ok and r[0] == "512" and not a.loop_wide_room_fail, "r2b (13.57 GiB): kept at -ub 512")
a, ex, r = _stage(free=13763)
check(not a.loop_wide_ok and a.loop_wide_room_fail and "leaves 1056 MiB" in (a.loop_wide_sums or "") and "= 1145 MiB" in a.loop_wide_sums,
      f"r3b (13.44 GiB) at -ub 512: the headroom bar fails and says so [{(a.loop_wide_sums or '')[:200]}]")
a, ex, r = _stage(free=13763, n="13", ub="256", extra=["-ub", "256", "-b", "2048"], tuned=_t256(), loop_ub_step=256)
line = next((x for x in _said if "micro-batch -ub" in x), "")
check(a.loop_wide_ok and a.loop_opo and r[0] == "256" and ex[ex.index("-ot") + 1] == _B and "--no-op-offload" not in ex and a.loop_cpu_loop == 2,
      f"r3b with the -ub 256 step: the measured layout at -ub 256, op-offload on [{r}, {ex}]")
check("the -ub 256 step" in line and "measured at 128k only (two runs on our test PC, not paired, a forecast; here context 131072)" in line and "NJAE_LOOP_UB_STEP=0" in line, f"the step's micro-batch line names it [{line[:300]}]")
a, ex, r = _stage(free=13107, n="14", ub="256", extra=["-ub", "256", "-b", "2048"], tuned=_t256(), loop_ub_step=256)
check(not a.loop_wide_ok and "--no-op-offload" in ex, "12.8 GiB: the step fails too: the old rule")
a, ex, r = _stage(free=13763, n="13", ub="256", extra=["-ub", "256", "-b", "2048"], tuned=_t256())
check(not a.loop_wide_ok, "-ub 256 WITHOUT the step (e.g. yours): not the measured case")
a, ex, r = _stage(free=13600, n="15")
check(not a.loop_wide_ok and a.loop_wide_room_fail and "15 expert layers" in (a.loop_wide_n_fail or ""), "15 CPU layers at -ub 512: a room failure, named")
_W = _cmd(131072, _ONCE + [6, 7])
_W256 = [x if x != "512" else "256" for x in _W]
check(mc.loop_final_ok(_W256, "m", 256) is True and mc.loop_final_ok(_W256, "m") is False and mc.loop_final_ok(_W, "m", 256) is False,
      "final command at 128k: -ub 256 only with the step's allowed -ub; -ub 512 is then not the step's case")
_N256 = [x if x != "512" else "256" for x in _cmd(65536, _ONCE)]
check(mc.loop_final_ok(_N256, "m", 256) is False and mc.loop_final_ok(["-ub", "256"], "m", 256) is False, "64k tier and no context: the step's -ub never counts")
_sw2 = types.SimpleNamespace(loop_switched=True, loop_opo=True, loop_cpu_loop=2, loop_wide_ok=True, loop_ub_step=256)
check(mc._loop_case_ok(_sw2, _W256, "m") is True and mc._loop_case_ok(_sw(2, True), _W256, "m") is False, "switch: -ub 256 is a measured case only with a.loop_ub_step")

# _loop_switch_plan with the step: a fake planner whose room passes at -ub 512 only above `ok512`, at -ub 256 only above `ok256`
def _fake_step(free, ok512=13853, ok256=13218, n512_fail=False):
    calls = []
    def lp(a, extra, argv, machine):
        step = getattr(a, "loop_ub_step", None)
        calls.append(step)
        armed = getattr(a, "loop_armed", False) and not getattr(a, "loop_no_switch", False)
        ub = str(step or 512)
        fits = free >= (ok256 if step else ok512) and not (n512_fail and not step)
        a.loop_switched = armed
        a.loop_wide_ok = armed and fits
        a.loop_opo = a.loop_wide_ok
        a.loop_cpu_loop = 2
        a.loop_wide_sums = None if (n512_fail and not step) else f"free GPU figure {free} MiB ... leaves X MiB; needed ... = 1145 MiB"
        a.loop_wide_n_fail = "the planner put 15 expert layers on the CPU at -ub 512, the measured layout has 14 (two loop layers): too little GPU room" if (n512_fail and not step) else None
        a.loop_wide_room_fail = armed and not fits
        a.loop_opo_why = "x"
        if armed:
            return types.SimpleNamespace(engine="stock", cmd=[x if x != "512" else ub for x in _W])
        return types.SimpleNamespace(engine="plugin", cmd=["-c", "131072", "-ub", "128", "--no-op-offload"])
    return lp, calls
def _run_step(free, a_kw=None, ex0=None, **kw):
    lp, calls = _fake_step(free, **kw)
    mc._launch_plan = lp
    a_ = types.SimpleNamespace(model=_mf2.name, autotune_probe=True, ub="auto", **(a_kw or {})); ex_ = list(ex0 or ["-c", "131072"]); o_ = io.StringIO()
    with contextlib.redirect_stdout(o_):
        plan = mc.launch_plan(a_, ex_, [], machine=object())
    mc._launch_plan = _real_lp
    return plan, calls, o_.getvalue(), a_
_mf2 = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False); _mf2.close()
mc.say = _say
plan, calls, out, a_ = _run_step(13892)
check(calls == [None, None] and plan.engine == "stock" and "-ub 512 and op-offload" in out and "step" not in out, f"switch plan r2b: one check, kept at 512 [{calls}]")
plan, calls, out, a_ = _run_step(13763)
check(calls == [None, 256, 256] and plan.engine == "stock" and "with -ub 256" in out and "was measured at 128k on our test PC in two runs (not paired, a forecast, figures later in this line)" in out and "which had no room here (the headroom check failed" in out,
      f"switch plan r3b: the -ub 256 step is checked and kept, its own line [{calls}, {out[-600:]!r}]")
plan, calls, out, a_ = _run_step(13600, n512_fail=True)
check(calls == [None, 256, 256] and plan.engine == "stock" and "15 expert layers" in out, "switch plan: 15 CPU layers at -ub 512 -> the step too")
plan, calls, out, a_ = _run_step(13000)
check(calls == [None, 256, None] and plan.engine == "plugin" and "the plugin's expert executor runs it" in out and "the -ub 256 step did not pass either" in out
      and a_.loop_check_why and "headroom check failed" in a_.loop_check_why, f"switch plan below the step: the old rule, the failing check printed [{out[-500:]!r}]")
plan, calls, out, a_ = _run_step(13763, a_kw={}, ex0=["-c", "131072", "-ub", "256"])
check(calls == [None, None] and plan.engine == "plugin" and "headroom check failed" in out, "your -ub after --: no step, the failure printed")
os.environ["MOE_CACHE_LOOP_UB_STEP"] = "0"
plan, calls, out, a_ = _run_step(13763)
check(calls == [None, None] and plan.engine == "plugin" and "step is off" in out, "NJAE_LOOP_UB_STEP=0: no step, said")
del os.environ["MOE_CACHE_LOOP_UB_STEP"]
os.unlink(_mf2.name)

# review F9: the plugin engine's old-rule plan on a compact-bias llama-server is sized at the -ub it runs (no dense bias)
_lrc = types.SimpleNamespace(exact=False, cpu_only=False, ub="auto", vulkan_listing=True)
_lm2 = ("inkling2_loop", 24, 6, 18, 3, 24)
check(mc.loop_rule_compact(_lrc, [], "ls", _lm2) is True, "compact sizing of the old rule: Vulkan, b12969, flash attention on")
check(mc.loop_rule_compact(_lrc, ["-fa", "off"], "ls", _lm2) is False and mc.loop_rule_compact(types.SimpleNamespace(**dict(_lrc.__dict__, vulkan_listing=False)), [], "ls", _lm2) is False
      and mc.loop_rule_compact(types.SimpleNamespace(**dict(_lrc.__dict__, exact=True)), [], "ls", _lm2) is False and mc.loop_rule_compact(_lrc, [], "ls", ("future_looped",) + _lm2[1:]) is False,
      "not with -fa off, a non-Vulkan listing, --exact or an unknown architecture")
os.environ["MOE_CACHE_LOOP_UB"] = "dense"
check(mc.loop_rule_compact(_lrc, [], "ls", _lm2) is False, "NJAE_LOOP_UB=dense keeps the old sizing")
del os.environ["MOE_CACHE_LOOP_UB"]
os.environ["MOE_CACHE_LOOP_COMPACT_SIZING"] = "0"
check(mc.loop_rule_compact(_lrc, [], "ls", _lm2) is False and not mc.loop_compact_sizing_on(), "NJAE_LOOP_COMPACT_SIZING=0: the old sizing")
_said2 = []; mc.say = lambda m, *a, **k: _said2.append(str(m)); _ldo = mc.loop_default_on; mc.loop_default_on = lambda *a, **k: False      # the plugin path
_ex = ["-ub", "2048", "-b", "2048"]
mc.inkling_loop_stage(A(vulkan_listing=True), _ex, "m.gguf", "2048", "14", None, False, ctx=131072, ls="ls")
check(any("NJAE_LOOP_COMPACT_SIZING=0" in x and "-ub 128" in x for x in _said2), f"the switch is said at start in the -ub line [{[x for x in _said2 if 'micro-batch' in x]}]")
for _v in ("false", "off", "no"):
    os.environ["MOE_CACHE_LOOP_COMPACT_SIZING"] = _v
    check(not mc.loop_compact_sizing_on(), f"NJAE_LOOP_COMPACT_SIZING={_v}: off")
os.environ["MOE_CACHE_LOOP_COMPACT_SIZING"] = "1"
check(mc.loop_compact_sizing_on() and mc.loop_rule_compact(_lrc, [], "ls", _lm2) is True, "NJAE_LOOP_COMPACT_SIZING=1: on")
del os.environ["MOE_CACHE_LOOP_COMPACT_SIZING"]
_said2.clear(); _ex = ["-ub", "2048", "-b", "2048"]
mc.inkling_loop_stage(A(vulkan_listing=True), _ex, "m.gguf", "2048", "14", None, False, ctx=131072, ls="ls")
check(_ex[1] == "1024" and any("on by default, NJAE_LOOP_UB=dense turns it off" in x and "-ub 1024" in x for x in _said2),
      f"DEFAULTS-1613: the plugin path gets the compact-bias micro-batch by default (-ub up to 1024), said with its off switch [{[x for x in _said2 if 'micro-batch' in x]}]")
mc.LOOP_COMPACT_DEFAULT_ON = False          # the older rule below is what runs where the compact default is off
_a3 = A(vulkan_listing=True, loop_rule_compact=True); _said2.clear(); _ex = ["-ub", "128", "-b", "2048"]
mc.inkling_loop_stage(_a3, _ex, "m.gguf", "128", "14", None, False, ctx=131072, ls="ls")
check(any("NJAE_LOOP_COMPACT_SIZING=0 for the old sizing" in x for x in _said2), "compact sizing on: the -ub line names the switch")
mc.LOOP_COMPACT_DEFAULT_ON = True
# critic d14a8412 R22: the skip reason of the compact sizing is named (scope holds), None out of scope
for _env, _kw2, _want in (((("MOE_CACHE_LOOP_COMPACT_SIZING", "0"),), {}, "NJAE_LOOP_COMPACT_SIZING=0"), ((("MOE_CACHE_LOOP_FIT", "1"),), {}, "NJAE_LOOP_FIT=1"),
                          ((), {"exact": True}, "--exact"), ((), {"cpu_only": True}, "--cpu-only"), ((), {"vulkan_listing": False}, None)):
    for k, v in _env:
        os.environ[k] = v
    _r = mc.loop_rule_compact_why(types.SimpleNamespace(**dict(_lrc.__dict__, **_kw2)), [], "ls", _lm2)
    for k, v in _env:
        del os.environ[k]
    check(_r == (False, _want), f"compact sizing skip reason: {_want} [{_r}]")
check(mc.loop_rule_compact_why(_lrc, ["-fa", "off"], "ls", _lm2)[1].startswith("flash attention is off"), "skip reason: -fa off")
check(mc.loop_rule_compact_why(_lrc, [], "ls", _lm2) == (True, None), "in scope, no switch: on, nothing to say")
# critic d14a8412 M4: the auto-tuner leaves -ub alone for the step and for the compact plugin sizing (a -ub 256 probe would outgrow the -ub 128 buffer)
_lk = mc.loop_autotune_locks(types.SimpleNamespace(loop_locked=True, loop_ub_step=256))
check("ub" in _lk and "-ub 256 step" in _lk["ub"] and "ncmoe" in _lk, f"auto-tune: the -ub 256 step locks -ub and placement [{_lk}]")
_lk = mc.loop_autotune_locks(types.SimpleNamespace(loop_locked=False, loop_rule_compact=True))
check("ub" in _lk and "-ub 128 only" in _lk["ub"] and "ncmoe" not in _lk, f"auto-tune: compact plugin sizing locks -ub only [{_lk}]")
check(mc.loop_autotune_locks(types.SimpleNamespace()) == {}, "auto-tune: other models: no lock")
mc.say = _say; mc.loop_default_on = _ldo
mc.ls_build_cached = lambda ls: 12900
check(mc.loop_rule_compact(_lrc, [], "ls", _lm2) is False, "an older build than b12931: old sizing")
mc.ls_build_cached = lambda ls: 12969
mc.loop_meta, mc.loop_default_on, mc.ls_build_cached, mc.say = _lm, _ld, _lb, _muted

# LAUNCHER-1303 (R22): --always-plugin / --fast / --hybrid asked for the plugin: the plan line says so, not "outside its scope"
for _kw, _word in (({"always_plugin": True}, "--always-plugin"), ({"fast": "kv"}, "--fast"), ({"hybrid": True}, "--hybrid"), ({}, "outside its scope")):
    _w = mc._loop_case_why(types.SimpleNamespace(loop_switched=False, **_kw), ["-c", "16384"], "m.gguf")[0]
    check(_word in _w, f"the loop-switch reason names {_word!r}: {_w[-70:]}")
    if _kw:
        check("769" in _w and "384" in _w and "forecast" in _w and "test PC" in _w, f"{_word}: the line carries the measured prompt-speed cost of the plugin on this model, labelled")

# LAUNCHER-1303 (a): op-offload's staging room = the largest expert TENSOR of the layers on the CPU x 1.16 (PC 4k / 8k / 16k: 419-424 MiB real vs the unmargined fit, the old layer-sized figure was 244-249 MiB too high)
_gm, _gl = gguf_plan.model_layout, gguf_plan.shards
gguf_plan.shards = lambda p: [p]
gguf_plan.model_layout = lambda p: {"expert_max_tensor_by_layer": {i: (445 if i in (20, 21) else 364.5) * MiB for i in range(24)}}
_s6, _s10 = gguf_plan.loop_stage_mib_for("m.gguf", 6), gguf_plan.loop_stage_mib_for("m.gguf", 10)
check(abs(_s6 - 364.5 * 1.16) < 0.01 and _s10 > _s6 and abs(_s10 - 445 * 1.16) < 0.01, f"staging room: 6 CPU layers -> {_s6:.0f} MiB (largest tensor x 1.16), 10 CPU layers (adds layers 20, 21 after the loop) -> {_s10:.0f} MiB")
check(gguf_plan.loop_stage_mib_for("m.gguf", 0) == 0.0, "no CPU layers: no staging room")
gguf_plan.model_layout, gguf_plan.shards = _gm, _gl
_w0 = mc._loop_case_why(types.SimpleNamespace(loop_switched=True, loop_opo=True, loop_cpu_loop=0, ub="auto", loop_ub_step=256), ["-c", "16384"], "m.gguf")[0]
check("your -ub None" not in _w0, f"no typed -ub: no 'your -ub None' ({_w0[:60]})")
_w = mc._loop_case_why(types.SimpleNamespace(loop_switched=True, loop_opo=True, loop_cpu_loop=0, ub="auto"), ["-c", "16384", "-ub", "1024"], "m.gguf")[0]      # a -ub 1024 after -- : a.ub stays auto
check("your -ub 1024" in _w, f"a -ub 1024 after -- is named too: {_w[:50]}")
_w = mc._loop_case_why(types.SimpleNamespace(loop_switched=False, fast="kv", fast_from_approx="careful"), ["-c", "16384"], "m.gguf")[0]
check("--approx careful" in _w and "(--fast)" not in _w, f"--approx careful names itself, not --fast: {_w[60:130]}")
_w = mc._loop_case_why(types.SimpleNamespace(loop_switched=True, loop_opo=True, loop_cpu_loop=0, ub="1024"), ["-c", "16384", "-ub", "1024"], "m.gguf")[0]
check("your -ub 1024" in _w and "measured -ub 512" in _w, f"a typed -ub 1024 is named as the reason the plugin keeps the engine: {_w[:60]}")
print("inkling_loop_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
