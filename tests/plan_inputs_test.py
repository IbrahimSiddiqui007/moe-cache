#!/usr/bin/env python3
"""plan_inputs_test suite (20 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/plan_inputs_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: block_room_test ====
"""LAUNCHER-1303/1236: the plugin's long-prompt block room at short contexts (planner/gguf_plan.py block_weight_share / small_ctx_block, launcher block_cap_stage,
plugin NJAE_GPU_BLOCK_CAP_MIB). Synthetic sparse GGUF headers (no weights, no model download):
  - a 35B-A3B-like model (the header twin of Qwen3.6-35B-A3B UD-IQ3_XXS, tests/twin35b.py);
  - an Inkling-2-Mini-like model (24 layers, ~558 MiB of experts per layer, ~1.1 GiB of other GPU weights), plain and looped (<arch>.loop.count 3, 24 heads).
Checks: on a 16 GB card (13.5-15.5 GiB of room) at 4k / 8k the plugin plan never keeps more expert layers on the CPU than before and keeps fewer somewhere in that range;
from 32k on (64k, 128k, 256k) nothing changes; the block room never falls under the batch's results + the plugin's headroom + 1/4 of a layer; the planned use never exceeds
the room; a looped model whose bias buffer the compute estimate does not count keeps its full block room; stock plans and GPU-cache plans are unchanged; the launcher passes
the cut room to the plugin (and only then); the plugin source caps the block with it. Forecasts of the planner, nothing here is measured on a GPU."""
import os
import struct
import sys
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "tests"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import gguf_plan   # noqa: E402
from twin35b import make_twin   # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails += 1


MiB, GiB = 1 << 20, 1 << 30


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = []
    for k, v in meta.items():
        kv.append(s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)))
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off))
        off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        sparsefile.truncate(f, len(head) + off)        # sparse: no weights written


def inkling_like(path, looped):
    """Sizes of Inkling-2-Mini-UD-IQ4_XS (read from the real header on the laptop 2026-11-25: 24 layers, 584811349 B of experts per layer, 1686 MB other, 492 MB token_embd)."""
    a = "loopmoe" if looped else "plainmoe"
    meta = {"general.architecture": a, f"{a}.block_count": 24, f"{a}.embedding_length": 2304, f"{a}.expert_count": 128, f"{a}.expert_used_count": 8,
            f"{a}.expert_feed_forward_length": 1152, f"{a}.attention.head_count": 24, f"{a}.attention.head_count_kv": 8, f"{a}.attention.key_length": 128,
            f"{a}.attention.value_length": 128, f"{a}.context_length": 1048576}
    if looped:
        meta.update({f"{a}.loop.count": 3, f"{a}.loop.start": 6, f"{a}.loop.end": 18})
    t = [("token_embd.weight", 492106752), ("output.weight", 492106752)]
    per = 584811349 // 3
    for i in range(24):
        t += [(f"blk.{i}.ffn_gate_exps.weight", per), (f"blk.{i}.ffn_up_exps.weight", per), (f"blk.{i}.ffn_down_exps.weight", per),
              (f"blk.{i}.attn_q.weight", (1686304128 - 2 * 492106752) // 24)]
    write_gguf(path, meta, t)


tmp = tempfile.mkdtemp(prefix="block-room-")
TWIN = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(TWIN)
INK = os.path.join(tmp, "inkling-like.gguf")
inkling_like(INK, looped=False)
INKL = os.path.join(tmp, "inkling-like-looped.gguf")
inkling_like(INKL, looped=True)


def plan(path, ctx, free_gib, old=False, **kw):
    """tune() as the launcher calls it for a static plan on the room figure; old=True: the rule before LAUNCHER-1303 (the full layer at every context)."""
    keep = gguf_plan.BLOCK_MIN_WEIGHT_SHARE
    if old:
        gguf_plan.BLOCK_MIN_WEIGHT_SHARE = 1.0
    try:
        return gguf_plan.tune(path, ctx, free=free_gib * GiB, want_cache=kw.pop("want_cache", False), plugin=kw.pop("plugin", True), free_source="room", **kw)
    finally:
        gguf_plan.BLOCK_MIN_WEIGHT_SHARE = keep


def block_mib(t):
    return next(r["value"] for r in t["inputs"] if r["setting"] == "long_prompt_block_mib")


check(gguf_plan.block_weight_share(4096) == 0.25 and gguf_plan.block_weight_share(16384) == 0.5 and gguf_plan.block_weight_share(32768) == 1.0
      and gguf_plan.block_weight_share(262144) == 1.0 and gguf_plan.block_weight_share(None) == 1.0, "weight share: 1/4 floor, ctx/32k below 32k, 1 from 32k on and when unknown")
check(gguf_plan.loop_heads(INKL) == 24 and gguf_plan.loop_heads(INK) == 0 and gguf_plan.loop_heads(TWIN) == 0, "looped model read from the header (loop.count > 1), not from a name")

FREES = [13.5 + 0.1 * i for i in range(21)]          # 13.5 .. 15.5 GiB of room on a 16 GB card
for name, path in (("35B-like", TWIN), ("Inkling-like", INK)):
    lay = gguf_plan.model_layout(path)
    for ctx in (4096, 8192):
        fewer, worse, over, small = 0, [], [], []
        for f in FREES:
            o, n = plan(path, ctx, f, old=True), plan(path, ctx, f)
            fewer += n["n_cpu_moe"] < o["n_cpu_moe"]
            if n["n_cpu_moe"] > o["n_cpu_moe"]:
                worse.append(f)
            used = (gguf_plan.gpu_fixed_weights_bytes(lay) + n["kv_mib"] * MiB + n["compute_mib"] * MiB + block_mib(n) * MiB + 0.5e9
                    + gguf_plan.gpu_expert_bytes(lay, n["n_cpu_moe"]))
            if used > f * GiB + 2 * MiB:
                over.append(f)
            floor_b = (0.25 + 0.6) * lay["expert_bytes_per_layer"] + 416 * MiB          # results (0.6 of a layer at -ub 2048) + 160 + 256 MiB + 1/4 layer
            if n["ub"] == 2048 and block_mib(n) * MiB < floor_b - 2 * MiB:
                small.append(f)
            if f == 14.0:
                print(f"     forecast {name} ctx {ctx} room 14.0 GiB: --n-cpu-moe {o['n_cpu_moe']} -> {n['n_cpu_moe']}, block {block_mib(o)} -> {block_mib(n)} MiB, cap {n['block_cap_mib']}")
        check(not worse, f"{name} ctx {ctx}: never more CPU layers than before over 13.5-15.5 GiB ({worse or 'none worse'})")
        check(fewer > 0, f"{name} ctx {ctx}: fewer CPU layers than before at {fewer} of {len(FREES)} room figures")
        check(not over, f"{name} ctx {ctx}: planned use (weights, KV, compute, block, 0.5 GB reserve, GPU experts) within the room ({over or 'all within'})")
        check(not small, f"{name} ctx {ctx}: the block room keeps 1/4 layer + the batch's results + the plugin's headroom ({small or 'all'})")
    for ctx in (32768, 65536, 131072, 262144):
        diff = [f for f in FREES if (lambda o, n: (o["n_cpu_moe"], o["ub"], block_mib(o)) != (n["n_cpu_moe"], n["ub"], block_mib(n)) or n["block_cap_mib"])(plan(path, ctx, f, old=True), plan(path, ctx, f))]
        check(not diff, f"{name} ctx {ctx}: the same plan as before, no cap ({diff or 'identical'})")

# the cut is kept only when it frees an expert layer (critic 2026-11-25): a cap exactly where the plan has fewer CPU layers than the full-room plan; elsewhere the
# full-room plan itself (same --n-cpu-moe, same block, no cap). cut_block=False (--exact, MOE_CACHE_GPU_CHUNKS=0) is the full-room plan at every room figure.
for name, path in (("35B-like", TWIN), ("Inkling-like", INK), ("looped Inkling-like", INKL)):
    for ctx in (4096, 8192, 31744):
        bad, offbad = [], []
        for f in FREES + [2.0, 6.0]:
            o, n, x = plan(path, ctx, f, old=True), plan(path, ctx, f), plan(path, ctx, f, cut_block=False)
            if bool(n["block_cap_mib"]) != (n["n_cpu_moe"] < o["n_cpu_moe"]) or (not n["block_cap_mib"] and (n["n_cpu_moe"], n["ub"], block_mib(n)) != (o["n_cpu_moe"], o["ub"], block_mib(o))):
                bad.append(f)
            if (x["n_cpu_moe"], x["ub"], block_mib(x), x["block_cap_mib"]) != (o["n_cpu_moe"], o["ub"], block_mib(o), 0):
                offbad.append(f)
        check(not bad, f"{name} ctx {ctx}: a cap only where the cut frees a layer, else the full-room plan ({bad or 'all'})")
        check(not offbad, f"{name} ctx {ctx}: cut_block=False (--exact / NJAE_GPU_CHUNKS=0) = the full-room plan, no cap ({offbad or 'all'})")
allcpu = plan(TWIN, 4096, 2.0)
check(allcpu["n_cpu_moe"] == gguf_plan.model_layout(TWIN)["n_layers"] and not allcpu["block_cap_mib"], f"all expert layers on the CPU (2 GiB room): no cap ({allcpu['n_cpu_moe']})")

# a looped model whose bias buffer is not counted (loop_n_head=0, as --exact plans it): the room the plan cannot see is never given to expert layers
for ctx in (4096, 8192):
    same = all(plan(INKL, ctx, f, loop_n_head=0)["n_cpu_moe"] == plan(INKL, ctx, f, old=True, loop_n_head=0)["n_cpu_moe"] for f in FREES)
    n = plan(INKL, ctx, 14.0, loop_n_head=0)
    check(same and block_mib(n) == block_mib(plan(INKL, ctx, 14.0, old=True, loop_n_head=0)) and n["block_cap_mib"] == 0,
          f"looped Inkling-like ctx {ctx} -ub {n['ub']}: bias {gguf_plan.loop_bias_bytes(ctx, n['ub'], 24) // MiB} MiB uncounted >= the cut: full block, same pick, no cap")
# LAUNCHER-1303 critic: by default (loop_n_head None, no loop_ubs) the bias is not counted (CUDA has no dense bias buffer): the same plan as loop_n_head=0, as before 2026-11-25
dflt = plan(INKL, 4096, 14.2)
check(dflt["loop_bias_mib"] == 0 and dflt == plan(INKL, 4096, 14.2, loop_n_head=0), f"looped, default without loop_ubs: bias not counted, = loop_n_head 0 (n_cpu_moe {dflt['n_cpu_moe']}, cap {dflt['block_cap_mib']})")
# ... and when the bias is counted (loop_n_head given), the cut applies again
nc = plan(INKL, 4096, 14.2, loop_n_head=24)
check(block_mib(nc) < block_mib(plan(INKL, 4096, 14.2, old=True, loop_n_head=24)) and nc["block_cap_mib"] > 0, f"looped, bias counted: the block room is cut ({block_mib(nc)} MiB, cap {nc['block_cap_mib']})")
# a measured compute buffer already holds the bias: the cut applies
nm = plan(INKL, 4096, 14.2, measured={"buffers": {2048: {"compute_mib": 2600}}})
check(nm["block_cap_mib"] > 0, "looped, compute buffer measured at the last load: the cut applies")

# stock and GPU-cache plans are untouched
for path in (TWIN, INK):
    for ctx in (4096, 8192):
        s_same = all(plan(path, ctx, f, plugin=False)["n_cpu_moe"] == plan(path, ctx, f, plugin=False, old=True)["n_cpu_moe"] for f in FREES)
        c_new, c_old = plan(path, ctx, 7.6, want_cache=True), plan(path, ctx, 7.6, want_cache=True, old=True)
        check(s_same and c_new["gpu_cache_mib"] == c_old["gpu_cache_mib"] and c_new["n_cpu_moe"] == c_old["n_cpu_moe"] and not c_new["block_cap_mib"],
              f"{os.path.basename(path)} ctx {ctx}: stock plan and GPU-cache plan unchanged, no cap")

# the rule path (MOE_CACHE_PLAN_RULE=1) uses the same cut
os.environ["MOE_CACHE_PLAN_RULE"] = "1"
try:
    r_new, r_old = plan(TWIN, 4096, 14.0), plan(TWIN, 4096, 14.0, old=True)
    check(block_mib(r_new) < block_mib(r_old) and r_new["n_cpu_moe"] <= r_old["n_cpu_moe"] and abs(r_new["block_cap_mib"] - block_mib(r_new)) <= 1,
          f"plan rule: the block room is cut the same way ({block_mib(r_old)} -> {block_mib(r_new)} MiB)")
    r64 = plan(TWIN, 65536, 14.0)
    check(block_mib(r64) == block_mib(plan(TWIN, 65536, 14.0, old=True)) and not r64["block_cap_mib"], "plan rule at 64k: unchanged")
finally:
    del os.environ["MOE_CACHE_PLAN_RULE"]

# multigpu.plan() on one card places as tune() does (same block)
import multigpu   # noqa: E402
for ctx in (4096, 65536):
    m1, t1 = multigpu.plan(TWIN, ctx, [14 * GiB]), plan(TWIN, ctx, 14.0)
    check(m1 is not None and m1["n_cpu_moe"] == t1["n_cpu_moe"], f"multigpu one card ctx {ctx}: {m1 and m1['n_cpu_moe']} = tune {t1['n_cpu_moe']}")

# launcher: block_cap_stage
nof = None
for fg in [x / 4 for x in range(8, 64)]:
    t = gguf_plan.tune(TWIN, 65536, free=fg * GiB, want_cache=False, plugin=True, free_source="room", ub=512)
    if t.get("ub_nofit"):
        nof = t
        break
check(nof is not None and not nof.get("ub_fit"), "-ub 512 with no room for its block: ub_nofit is set (the launcher warns; nothing smaller to offer)")
import moe_cache as mc   # noqa: E402
t = plan(TWIN, 4096, 14.2)
env = mc.block_cap_stage([("A", "1")], t, False, None)
check(("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(t["block_cap_mib"])) in env, f"launcher passes the cut room to the plugin ({env[-1]})")
check(mc.block_cap_stage([("A", "1")], t, True, None) == [("A", "1")], "stock: no cap")
check(mc.block_cap_stage([("A", "1")], t, False, "3") == [("A", "1")], "your --n-cpu-moe: no cap (the plan's room is not what runs)")
# PLUGIN-1928 F3a/F3c (LAUNCHER-1685, PC 12-31): the launcher passes other programs' use of the card ABOVE what llama-server's start figure already holds back
_rr = dict(mc.REAL_ROOM)
try:
    mc.REAL_ROOM.clear()
    check(mc.gpu_others_stage([("A", "1")], False) == [("A", "1")], "others not measured (Linux, no counters): the others name not passed")
    mc.REAL_ROOM.update(others_mib=1147.0, total_mib=16304.0, driver_mib=15419.0)
    check(mc.gpu_others_stage([("A", "1")], False) == [("A", "1"), ("MOE_CACHE_GPU_OTHERS_MIB", "262")], "PC 12-31 (others 1147, card 16304, start figure 15419): 1147 - 885 = 262 MiB passed")
    mc.REAL_ROOM.update(others_mib=2665.0)
    check(mc.gpu_others_stage([], False) == [("MOE_CACHE_GPU_OTHERS_MIB", "1780")], "PC 12-31 03:01 (others 2665, the same start figure): 1780 MiB")
    mc.REAL_ROOM.update(others_mib=600.0)
    check(mc.gpu_others_stage([], False) == [("MOE_CACHE_GPU_OTHERS_MIB", "0")], "others under what the budget holds back: 0")
    mc.REAL_ROOM.pop("driver_mib")
    check(mc.gpu_others_stage([], False) == [("MOE_CACHE_GPU_OTHERS_MIB", "600")], "no start figure: the full others (the careful side)")
    check(mc.gpu_others_stage([("A", "1")], True) == [("A", "1")], "stock: not passed")
    check(mc.gpu_others_stage([("MOE_CACHE_GPU_OTHERS_MIB", "7")], False) == [("MOE_CACHE_GPU_OTHERS_MIB", "7")], "a value already in env stands")
    for k in ("MOE_CACHE_GPU_OTHERS_MIB", "NJAE_GPU_OTHERS_MIB"):
        os.environ[k] = "9"
        check(mc.gpu_others_stage([("A", "1")], False) == [("A", "1")], f"your {k} stands")
        del os.environ[k]
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "mc_backend.inl"), encoding="utf-8").read()
    i = src.index("PLUGIN-1928 F3a (Windows) + F3b (every OS")
    j = src.index("mcdl::device_local_fit(", i)
    check("const size_t need = mcdl::need_at_batch(need_fixed, need_tok, blk_tok, ub);" in src[i:j] and "#ifdef" not in src[i:j] and "fit_need" not in src,
          "the plugin's check judges the full block at the server's batch (need_at_batch) on every OS, with no OS branch (F3a + F3b + F3d; tests/headroom_test.cpp pins the numbers)")
    # F3d (n1231fit1928): the weights count whole (mmid_weight_side), the rest scales with the tokens; the batch comes from llama-server's own -ub / -b
    check("mctok::mmid_weight_side(k)" in src[i:j] and "mcargs::parse_batch_args(plat::command_line(), njae_getenv(\"LLAMA_ARG_BATCH\"), njae_getenv(\"LLAMA_ARG_UBATCH\"))" in src[i:j]
          and "mcdl::judge_ubatch(" in src[i:j], "the token part is scaled to the server's batch, read from its command line and environment")
    check("a fallback rule of ours: llama-server's -ub / -b could not be read" in src[i:j], "the fallback is said in the decision line, never silent")
finally:
    mc.REAL_ROOM.clear(); mc.REAL_ROOM.update(_rr)
check(mc.block_cap_stage([("A", "1")], plan(TWIN, 65536, 14.0), False, None) == [("A", "1")], "64k: no cap (full room, as before)")
check(mc.block_cap_stage([("MOE_CACHE_GPU_BLOCK_CAP_MIB", "9")], t, False, None) == [("MOE_CACHE_GPU_BLOCK_CAP_MIB", "9")], "a value already set wins")
check(mc.block_cap_stage([], None, False, None) == [], "no plan: nothing")
check(mc.block_cap_stage([("A", "1")], t, False, None, str(t["n_cpu_moe"])) == [("A", "1"), ("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(t["block_cap_mib"]))], "the plan's own --n-cpu-moe runs: cap")
check(mc.block_cap_stage([("A", "1")], t, False, None, "999") == [("A", "1")], "--hybrid / a GPU cache (n-cpu-moe 999 runs, not the plan's): no cap")
check(mc.block_cap_stage([("A", "1")], t, False, None, str(t["n_cpu_moe"]), exact=True) == [("A", "1")], "--exact: no cap")
check(mc.block_cap_stage([("MOE_CACHE_GPU_CHUNKS", "0")], t, False, None) == [("MOE_CACHE_GPU_CHUNKS", "0")], "NJAE_GPU_CHUNKS=0 in the launch env: no cap (a capped block never fits)")
os.environ["MOE_CACHE_GPU_CHUNKS"] = "0"
try:
    check(mc.block_cap_stage([], t, False, None) == [] and not mc.block_cut_on(types.SimpleNamespace(exact=False)), "NJAE_GPU_CHUNKS=0 in your environment: no cut, no cap")
finally:
    del os.environ["MOE_CACHE_GPU_CHUNKS"]
check(mc.block_cut_on(types.SimpleNamespace(exact=False)) and not mc.block_cut_on(types.SimpleNamespace(exact=True)), "the launcher asks for the cut by default, not with --exact")

# plugin source: the cap goes through the tested free_for_block helper, on the first card only
src = open(os.path.join(HERE, "src", "mc_backend.inl"), encoding="utf-8").read()
check('getenv("MOE_CACHE_GPU_BLOCK_CAP_MIB")' in src and "gpu_free = mcshared::free_for_block(gpu_free, held, (size_t) block_cap_mib * 1048576);" in src
      and src.index("MOE_CACHE_GPU_BLOCK_CAP_MIB") < src.index("auto fits = [&](size_t need)"), "plugin: the block's free figure is capped before fits() decides whole / split")
# LAUNCHER-1303 (c): the cut only when the plugin library that will load reads the cap
import tempfile
_d = tempfile.mkdtemp()
_new, _old = os.path.join(_d, "new.so"), os.path.join(_d, "old.so")
open(_new, "wb").write(b"\0abc MOE_CACHE_GPU_BLOCK_CAP_MIB \0")
open(_old, "wb").write(b"\0abc moe-cache-api=3 \0")
check(mc.lib_has_block_cap(_new) and not mc.lib_has_block_cap(_old) and not mc.lib_has_block_cap(os.path.join(_d, "none.so")), "lib_has_block_cap: string present / absent / file missing")
class _M:
    def lib_has_block_cap(self, lib): return mc.lib_has_block_cap(lib)
for lib, want, tag in ((_new, True, "new plugin"), (_old, False, "old plugin"), (os.path.join(_d, "none.so"), False, "missing lib")):
    _a = types.SimpleNamespace(exact=False)
    mc.block_cap_lib_stage(_a, lib, False, _M())
    check(mc.block_cut_on(_a) == want, f"{tag}: block_cut_on is {want}")
_a = types.SimpleNamespace(exact=False)
mc.block_cap_lib_stage(_a, _old, True, _M())
check(mc.block_cut_on(_a), "stock path: the lib is not used, nothing is switched off")
# walk_floor: Vulkan with your own -ub (heads, no loop_ubs): the floor counts the looped bias like the plan did
_seen = []
def _spy(model, ctx, **k):
    _seen.append(k.get("loop_n_head")); return {"n_cpu_moe": 5, "inputs": []}
_fa = types.SimpleNamespace(gpu_margin=None, leave_room=False)
_t = lambda: {"n_cpu_moe": 10, "ub": 2048, "inputs": []}
mc.walk_floor(_spy, "m", 4096, 1e9, False, {"loop_n_head": 24}, _t(), _fa)
mc.walk_floor(_spy, "m", 4096, 1e9, False, {"loop_n_head": 24, "loop_ubs": (128,)}, _t(), _fa)
mc.walk_floor(_spy, "m", 4096, 1e9, False, {"loop_n_head": 0}, _t(), _fa)
check(_seen == [24, 0, 0], f"walk_floor: explicit heads (user -ub) kept, the usual looped plan zeroed ({_seen})")
# LAUNCHER-1378: a -ub you chose that leaves no room for the long-prompt block is named, with the largest -ub whose block fits
hit = None
for fg in [x / 4 for x in range(16, 64)]:          # 4 to 16 GiB of room
    t = gguf_plan.tune(TWIN, 65536, free=fg * GiB, want_cache=False, plugin=True, free_source="room", ub=4096)
    if t.get("ub_fit"):
        hit = (fg, t)
        break
check(hit is not None and hit[1]["ub"] == 4096 and hit[1]["room_mib"] <= 0 and hit[1]["ub_fit"] < 4096,
      f"-ub 4096 with no room for the block: tune names a smaller -ub that fits ({hit and (hit[0], hit[1]['ub_fit'], hit[1]['room_mib'])})")
if hit:
    t2 = gguf_plan.tune(TWIN, 65536, free=hit[0] * GiB, want_cache=False, plugin=True, free_source="room", ub=hit[1]["ub_fit"])
    check(t2["room_mib"] > 0 and not t2.get("ub_fit"), f"... and that -ub {hit[1]['ub_fit']} leaves room for the block ({t2['room_mib']} MiB)")
    st = gguf_plan.tune(TWIN, 65536, free=hit[0] * GiB, want_cache=False, plugin=False, free_source="room", ub=4096)
    check(not st.get("ub_fit"), "stock llama-server (no plugin block): no -ub offer")
big = gguf_plan.tune(TWIN, 65536, free=40 * GiB, want_cache=False, plugin=True, free_source="room", ub=4096)
check(not big.get("ub_fit"), "a card with room for -ub 4096 and its block: no offer")
import moe_cache as mc   # noqa: E402
_say = mc.say
said = []
mc.say = lambda m, err=False: said.append(m)
try:
    a = types.SimpleNamespace(exact=False, ub="auto")
    extra = ["-c", "65536", "-ub", "4096", "--ubatch-size=4096"]
    t, ua = mc.ub_too_big(a, extra, {"ub_fit": 1024, "block_mib": 900}, "4096", lambda u: {"ub": u})
    check(t == {"ub": 1024} and ua == "1024" and extra == ["-c", "65536", "-ub", "1024", "--ubatch-size=1024"] and any("using -ub 1024" in m for m in said),
          "launcher: your -ub that does not fit becomes the offered one, in the command too, with the reason printed")
    a2 = types.SimpleNamespace(exact=True, ub="4096")
    extra2 = ["-ub", "4096"]
    said.clear()
    t, ua = mc.ub_too_big(a2, extra2, {"ub_fit": 1024, "block_mib": 900, "ub": 4096}, "4096", lambda u: {"ub": u})
    check(ua == "4096" and extra2 == ["-ub", "4096"] and a2.ub == "4096" and any("WARNING" in m and "--exact" in m for m in said),
          "launcher --exact: your -ub stays, with a warning that names what fits")
    check(mc.arg_after(["-c", "8", "--ubatch-size=4096"], "-ub", "--ubatch-size") == "4096" and mc.arg_after(["-ub", "512"], "-ub", "--ubatch-size") == "512",
          "arg_after reads --ubatch-size=4096 as well as -ub 512")
finally:
    mc.say = _say

doc = open(os.path.join(HERE, "docs", "reference", "configuration.md"), encoding="utf-8").read()
check("`NJAE_GPU_BLOCK_CAP_MIB`" in doc, "configuration.md documents NJAE_GPU_BLOCK_CAP_MIB")

print(f"{fails} failed" if fails else "all passed")
sys.exit(1 if fails else 0)
# ==== end: block_room_test ====
# ==== case: cpu_only_test ====
#!/usr/bin/env python3
"""LINUX-011: the launcher's CPU-only mode really is CPU-only: `--device none` and `-ngl 0` (with -ngl 0 alone llama.cpp can still put the KV cache on a
loaded GPU backend). Model-free: a synthetic GGUF header (sparse file) and a fake machine, as in tests/launch_plan_test.py.
   python3 tests/cpu_only_test.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launch_plan_test as T
mc = T.mc

bad = 0
def check(ok, what):
    global bad
    print(("  ok   " if ok else "  FAIL ") + what)
    bad += 0 if ok else 1

GPU = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n"
NONE = "ggml_backend_load_best: ...\nAvailable devices:\n"
D = mc.cpu_only_decision
check(D(False, [], GPU) == (False, None), "decision: a GPU is listed -> not CPU-only")
check(D(False, [], NONE)[0] is True, "decision: the device list answered and has no GPU -> CPU-only")
check(D(False, [], "")[0] is False and D(False, [], None)[0] is False, "decision: no answer from --list-devices -> nothing changes")
check(D(False, [], "some error text")[0] is False, "decision: output without 'Available devices' -> nothing changes")
check(D(True, [], GPU) == (True, "--cpu-only"), "decision: --cpu-only forces it even with a GPU")
check(D(True, ["--device", "CUDA0"], GPU)[0] is False and D(False, ["--device=Vulkan0"], NONE)[0] is False, "decision: your own --device wins")
check(D(False, [], NONE, vram_given=True)[0] is False, "decision: --vram given -> not auto CPU-only")

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "m.gguf")
    T.make_synthetic_model(model)
    T.MACHINES["nogpu"] = dict(T.MACHINES["linux"], listing=NONE, nvidia=False, free_vram=0, total_vram=0)
    def cmdline(machine, opts, extra=()):
        r = T.run_case(machine, ["--ram", "12", *opts], list(extra), model, tmp)
        line = next((l for l in r["stdout"].splitlines() if "llama-server" in l and "-m" in l.split()), "")
        return line.split(), r
    c, r = cmdline("nogpu", [])
    check(c and c[c.index("-ngl") + 1] == "0" and "--device" in c and c[c.index("--device") + 1] == "none", f"no GPU device: -ngl 0 --device none in the command ({' '.join(c)[:120]})")
    check("CPU-only (llama-server lists no GPU device)" in r["stdout"] + r["stderr"], "...and one line says why")
    c, r = cmdline("linux", [])
    check(c and c[c.index("-ngl") + 1] == "99" and "--device" not in c, "with a GPU: unchanged (-ngl 99, no --device)")
    c, r = cmdline("linux", ["--cpu-only"])
    check(c and c[c.index("-ngl") + 1] == "0" and c[c.index("--device") + 1] == "none", "--cpu-only on a GPU machine: -ngl 0 --device none")
    c, r = cmdline("nogpu", [], ["--device", "CUDA0"])
    check(c and c.count("--device") == 1 and c[c.index("--device") + 1] == "CUDA0", "your --device after -- is kept, no second --device")
print("cpu_only_test:", "all passed" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
# ==== end: cpu_only_test ====
# ==== case: hybrid_guard_wiring_test ====
#!/usr/bin/env python3
"""PLUGIN-1430 (audit 14 and 13): the hybrid bank allocation (hybrid_init, and hybrid_reload through it) runs inside mcguard::guarded: a throw turns the bank off for the run instead of
leaving be_compute. The guard itself is mc_guard.h (tests/gpu_guard_test.cpp). Here: no unguarded hybrid_init call is left in the compute path."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
c = open(os.path.join(R, "src", "mc_compute.inl"), encoding="utf-8").read()
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
check("bool hybrid_init_guarded(" in c and "mcguard::guarded(catch_mode, injected, [&] { ok = hybrid_init(c, s); return ok; }" in c, "hybrid_init_guarded runs hybrid_init inside mcguard::guarded")
check("hybrid_unwind(c);" in c[c.index("bool hybrid_init_guarded("):c.index("bool hybrid_init_guarded(") + 900], "a throw marks the bank failed (never tried again)")
calls = [m.start() for m in re.finditer(r"hybrid_init\(c, s\)", c)]
inside = c.index("bool hybrid_init_guarded(")
outside = [p for p in calls if not (inside <= p <= inside + 700)]
check(not outside, f"no other hybrid_init(c, s) call in mc_compute.inl ({len(outside)} left)")
pool = open(os.path.join(R, "src", "mc_pool.inl"), encoding="utf-8").read()
i = pool.index("PLUGIN-1430 (audit 13)")
w = pool[i:pool.index("#endif", i)]
check("mcabort::stop_requested(mcabort::global())" in w and "cancelled = true" in w and "fin++;" in w and "continue;" in w, "audit 13: the pool's wait for an expert still being read checks the cancel flag, counts the chunk as done and moves on")
ex = open(os.path.join(R, "src", "mc_exec.inl"), encoding="utf-8").read()
bk = open(os.path.join(R, "src", "mc_backend.inl"), encoding="utf-8").read()
check("mcabort::wait_while_set(f, mcabort::global())" in ex[ex.index("bool exec_wait_loaded("):], "audit 13: exec_wait_loaded waits through the cancellable wait")
check("mcabort::wait_while_set(f, mcabort::global())" in bk[bk.index("static bool wait_experts("):], "audit 13: wait_experts waits through the cancellable wait")
check("std::this_thread::yield();" not in ex[ex.index("bool exec_wait_loaded("):ex.index("bool exec_wait_loaded(") + 1200] and "std::this_thread::yield();" not in bk[bk.index("static bool wait_experts("):bk.index("static bool wait_experts(") + 1500], "no bare yield spin left in the two waits")
# H1 (critic f4fdfd51): no consumer runs after a cancelled wait
import re as _re
unguarded = []
for m in _re.finditer(r"wait_experts\(s, ", bk):
    line = bk[bk.rfind("\n", 0, m.start()) + 1:m.start()]
    if not ("if (!" in line or "w_ok = " in line or "return " in line):
        unguarded.append(line)
check(not unguarded, f"audit 13: every wait_experts call is tested for a cancel before the weights are touched ({len(unguarded)} not)")
check("static bool wait_experts(" in bk, "wait_experts says whether the experts are complete")
cp = open(os.path.join(R, "src", "mc_compute.inl"), encoding="utf-8").read()
check(cp.count("cancelled while an expert was still being read") + cp.count("PLUGIN-1430 (audit 13): cancelled while waiting") + cp.count("a cancelled wait for an expert still being read") >= 3, "audit 13: the CPU paths (cpu_path_check, tiled batch, llama.cpp's CPU graph) stop after a cancelled exec_wait_loaded")
check(bk.count('"cancelled while an expert was still being read"') >= 6, "audit 13: the GPU block ends (seg_fail) at every cancelled wait")
hy = open(os.path.join(R, "src", "mc_hybrid.inl"), encoding="utf-8").read()
u = hy[hy.index("void hybrid_unwind("):hy.index("void hybrid_unwind(") + 700]
check("hybrid_pg_clear(c)" in u and "ggml_backend_buffer_free(c->hb_buf)" in u and "c->hybrid_failed = true" in u and "->data = nullptr" in u, "audit 14 (critic f4fdfd51): a throw out of hybrid init releases the persistent graphs and the bank buffer, clears the tensor pointers and marks the bank failed")
check("c->galloc = nullptr;" in hy[hy.index("bool hybrid_reload("):hy.index("bool hybrid_reload(") + 700], "hybrid_reload does not leave a freed allocator pointer if the new one throws")
check("break;" in cp[cp.index("exec_one_op(s, nd);\n            if (mcabort::stop_requested"):cp.index("exec_one_op(s, nd);\n            if (mcabort::stop_requested") + 400] and cp.index("exec_one_op(s, nd);\n            if (mcabort::stop_requested") < cp.index("if (s.exec_check && !routed_op) {\n                const size_t nb"), "H2 (critic 6404c994): NJAE_EXEC_CHECK verification is not entered after a cancel")
check("held_filled ? *held_filled : local_filled" in bk and "x.filled = true" not in bk, "H1 (critic 6404c994): the keeper's filled flag is published only by mcheld::upload_once, after the upload")
print(f"hybrid guard wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: hybrid_guard_wiring_test ====
# ==== case: kv_paths_test ====
#!/usr/bin/env python3
"""Your own -ctk / -ctv reach every MoE plan as the KV type you set (DeepSeek 3a8fce84 follow-up, R22): the multi-GPU plan (multi_gpu_apply, multigpu.fit_check) and the
two out-of-memory retry plans (oom_retry: the GPU-cache fall-back and the static re-plan) used to plan f16 whenever you set them (kv_q8 is False then). Synthetic MoE header,
FAKE machines (tests/launch_plan_test.py), no model run, no GPU.
   python3 tests/kv_paths_test.py"""
import contextlib, copy, io, os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp   # noqa: E402
import multigpu                 # noqa: E402
import gguf_plan as gp          # noqa: E402

mc = lp.mc
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


Q4 = ["-ctk", "q4_0", "-ctv", "q4_0"]
TWO = "Available devices:\n  CUDA0: NVIDIA RTX A (8188 MiB, 7600 MiB free)\n  CUDA1: NVIDIA RTX B (8188 MiB, 7600 MiB free)\n"

# --- multigpu.kv_flags / fit_check: the KV types go to llama-fit-params as set ---
check(multigpu.kv_flags(False) == [] and multigpu.kv_flags("f16") == [] and multigpu.kv_flags(True) == ["-ctk", "q8_0", "-ctv", "q8_0"]
      and multigpu.kv_flags("q4_0") == ["-ctk", "q4_0", "-ctv", "q4_0"] and multigpu.kv_flags(("q8_0", "q4_0")) == ["-ctk", "q8_0", "-ctv", "q4_0"],
      "kv_flags: f16 none, q8_0, q4_0 and a K / V pair as given")
cmds = []
def runner(cmd):
    cmds.append(cmd)
    return "CUDA0 3000 1000 500\nCUDA1 3000 1000 500\n"
cards = [{"dev": "CUDA0", "free_mib": 7600}, {"dev": "CUDA1", "free_mib": 7600}]
for kv in (False, True, "q4_0", ("q8_0", "q4_0")):
    multigpu.fit_check("fp", "m.gguf", 65536, 2048, ["--device", "CUDA0,CUDA1", "-ts", "1,1"], 20, cards, kv_q8=kv, runner=runner)
got = [(c[c.index("-ctk") + 1], c[c.index("-ctv") + 1]) if "-ctk" in c else None for c in cmds]
check(got == [None, ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q8_0", "q4_0")], f"fit_check passes the KV types it is given (f16: none, as before) ({got})")

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    lp.MACHINES["linux2"] = dict(copy.deepcopy(lp.MACHINES["linux"]), listing=TWO)
    real_tune, real_la, real_fc = gp.tune, multigpu.launch_args, multigpu.fit_check

    # --- multi_gpu_apply: the split plan and the projection get your KV type ---
    seen = {}
    multigpu.launch_args = lambda *a, **k: (seen.setdefault("la", []).append(k.get("kv_q8")), real_la(*a, **k))[1]
    fp_saved = gp.find_fit_params
    gp.find_fit_params = lambda ls=None: "fp"
    multigpu.fit_check = lambda *a, **k: (seen.setdefault("fc", []).append(k.get("kv_q8")), real_fc(*a, **dict(k, runner=runner)))[1]
    try:
        def ncm(extra):
            seen.clear()
            # --ub 512 in both: with the ladder free, the room q4_0 frees goes to a bigger -ub (512 -> 2048) instead of layers, as on one card
            r = lp.run_case("linux2", ["--ram", "12", "--always-plugin", "--multi-gpu", "--ctx", "131072", "--ub", "512"], extra, model, tmp)
            line = next((l for l in r["stdout"].splitlines() if re.search(r"llama-server\S* -m ", l)), "")
            m = re.search(r"--n-cpu-moe (\d+)", line)
            return r["rc"], int(m.group(1)) if m else None, "--device CUDA0,CUDA1" in line, dict(seen)
        rc0, n0, two0, s0 = ncm([])
        rc4, n4, two4, s4 = ncm(Q4)
    finally:
        multigpu.launch_args, multigpu.fit_check, gp.find_fit_params = real_la, real_fc, fp_saved
    check(rc0 == 0 and two0 and s0.get("la") == [False] and s0.get("fc") == [False], f"multi-GPU without -ctk: planned and projected as f16, as before ({s0})")
    check(rc4 == 0 and two4 and s4.get("la") == ["q4_0"] and s4.get("fc") == ["q4_0"], f"multi-GPU with your own q4_0: planned and projected as q4_0 ({s4})")
    check(n0 is not None and n4 is not None and n4 < n0, f"... and at the same -ub 512 the smaller KV cache leaves room for more expert layers on the GPUs (--n-cpu-moe {n0} -> {n4})")

    # --- oom_retry: a real start (run_child faked) whose first load runs out of GPU memory; the retry's tune gets your KV type ---
    def retry_kv(opts, extra):
        calls, out = [], {}
        def spy(*a, **k):
            calls.append(k.get("kv_q8"))
            return real_tune(*a, **k)
        def fake_run_child(cmd, env, **kw):
            gp.tune = spy
            try:
                out["new"] = kw["oom_retry"]()
            finally:
                gp.tune = real_tune
            return 1
        saved = (mc.run_child, mc.port_busy, mc.time.sleep, gp.gpu_total_free_bytes)
        mc.run_child, mc.port_busy, mc.time.sleep = fake_run_child, (lambda port: False), (lambda s: None)
        gp.gpu_total_free_bytes = lambda *a, **k: (8188 * 2**20, 7000 * 2**20)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                r = lp.run_case("linux", ["--ram", "12", "--ctx", "65536"] + opts, extra, model, tmp, flag="--no-warm")
        finally:
            mc.run_child, mc.port_busy, mc.time.sleep, gp.gpu_total_free_bytes = saved
        new = out.get("new")
        cmd_new = (new[0] if new and isinstance(new[0], (list, tuple)) else new) or []       # a command, or (command, environment) from the cache fall-back
        m = re.search(r"--n-cpu-moe (\d+)", " ".join(map(str, cmd_new)))
        return calls, int(m.group(1)) if m else None, r
    c0, n0, r0 = retry_kv(["--always-plugin"], [])
    c4, n4, r4 = retry_kv(["--always-plugin"], Q4)
    check(c0 == [False], f"static re-plan after out-of-memory, no -ctk: planned as f16, as before ({c0})")
    check(c4 == ["q4_0"], f"static re-plan after out-of-memory, your own q4_0: planned as q4_0 ({c4})")
    check(n0 is not None and n4 is not None and n4 < n0, f"... and the q4_0 re-plan keeps fewer expert layers on the CPU than the f16 one (--n-cpu-moe {n0} vs {n4})")
    g0, m0, _ = retry_kv(["--stock", "--gpu-cache", "auto"], [])
    g4, m4, _ = retry_kv(["--stock", "--gpu-cache", "auto"], Q4)
    check(g0 == [False], f"GPU-cache fall-back after out-of-memory, no -ctk: planned as f16, as before ({g0})")
    check(g4 == ["q4_0"], f"GPU-cache fall-back after out-of-memory, your own q4_0: planned as q4_0 ({g4})")
    check(m0 is not None and m4 is not None and m4 < m0, f"... and its static plan keeps fewer expert layers on the CPU with q4_0 (--n-cpu-moe {m0} vs {m4})")
sys.exit(1 if fails else 0)
# ==== end: kv_paths_test ====
# ==== case: kv_types_test ====
#!/usr/bin/env python3
"""KV cache types as you set them, everywhere the launcher sizes memory (DeepSeek e76491fe notes 1-4): llama-fit-params gets your types and keys its cache by them (old f16 /
q8_0 entries still found); every llama.cpp KV type is sized by its own bytes per value (an unknown one as f16, with one line); LLAMA_ARG_CACHE_TYPE_K / _V count when the
command sets none; your own types (explicit f16 too) get no other KV type suggested, on the MoE and the dense path alike; the host-RAM and Windows commit checks size the exact
type. Synthetic MoE header (tests/launch_plan_test.py), fake processes, no model run.
   python3 tests/kv_types_test.py"""
import json, os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp   # noqa: E402
import gguf_plan as gp          # noqa: E402
import commit_guard as cg       # noqa: E402

mc = lp.mc
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


# --- note 3: every same-type pair llama.cpp has is sized by its own bytes per value; an unknown one as f16 and named ---
cases = {("f16", "f16"): False, ("q8_0", "q8_0"): True, ("q4_0", "q4_0"): "q4_0", ("q5_1", "q5_1"): "q5_1", ("q5_0", None): ("q5_0", "f16"),
         ("q4_1", "q4_1"): "q4_1", ("iq4_nl", "iq4_nl"): "iq4_nl", ("bf16", "bf16"): "bf16", ("f32", "f32"): "f32", ("q8_0", "q4_0"): ("q8_0", "q4_0")}
got = {kv: gp.kv_type_of(*kv)[0] for kv in cases}
check(got == cases, f"kv_type_of: each type kept as itself ({ {k: v for k, v in got.items() if cases[k] != v} or 'all as expected'})")
check(gp.kv_type_of("q9_9", "q9_9") == (False, ["q9_9"]), "an unknown type is sized as f16 and named")
check([gp.kv_elems(t)[0] for t in ("q5_1", "q4_1", "iq4_nl", "bf16", "f32")] == [24 / 32, 20 / 32, 18 / 32, 2.0, 4.0], "bytes per value: q5_1 0.75, q4_1 0.625, iq4_nl 0.5625, bf16 2, f32 4")
flat = lambda kv: gp._kv_or_flat("/nonexistent.gguf", 8192, kv)
check(abs(flat(True) / flat(False) - 34 / 64) < 1e-9 and abs(flat("q4_0") / flat(False) - 18 / 64) < 1e-9 and flat("f32") == 2 * flat(False),
      "the flat KV fallback follows the type too (q8_0 0.53 as before, q4_0 0.28, f32 2x)")

# --- note 1: llama-fit-params flags and its cache key by the KV type; old f16 / q8_0 entries still found, other types measured on their own ---
check(gp.kv_key(False) is False and gp.kv_key("f16") is False and gp.kv_key(True) is True and gp.kv_key("q8_0") is True and gp.kv_key(("q8_0", "q8_0")) is True
      and gp.kv_key("q4_0") == "q4_0/q4_0" and gp.kv_key(("q8_0", "q4_0")) == "q8_0/q4_0", "kv_key: False / True for f16 / q8_0 (the old keys), K/V text for the rest")
with tempfile.TemporaryDirectory() as t:
    fp, model = os.path.join(t, "llama-fit-params"), os.path.join(t, "m.gguf")
    open(fp, "w").close(); open(model, "w").close()
    saved = (gp.gpu_identity, gp.fit_disk_file, gp.subprocess.run, dict(gp._FIT_CACHE))
    gp.gpu_identity = lambda: "fake-gpu"
    gp.fit_disk_file = lambda: os.path.join(t, "fit.json")
    ran = []
    def fake_run(cmd, **kw):
        ran.append(cmd)
        return types.SimpleNamespace(stdout="", returncode=0)
    gp.subprocess.run = fake_run
    try:
        gp._FIT_CACHE.clear()
        # an entry written by the old code: the key held bool(kv_q8)
        old_key = json.dumps([gp._file_id(os.path.realpath(fp)), [gp._file_id(model)], 8192, 2048, True, "fake-gpu"])
        gp._fit_disk_store(old_key, 321.0)
        v8 = gp.fit_params_buffer_mib(fp, model, 8192, 2048, kv_q8=True)
        check(v8 == 321.0 and not ran, f"a q8_0 entry stored by the old key is still found, nothing re-measured ({v8}, {len(ran)} runs)")
        gp.fit_params_buffer_mib(fp, model, 8192, 2048, kv_q8="q4_0")
        gp.fit_params_buffer_mib(fp, model, 8192, 2048, kv_q8=("q8_0", "q4_0"))
        gp.fit_params_buffer_mib(fp, model, 8192, 2048, kv_q8=False)
        fl = [(c[c.index("-ctk") + 1], c[c.index("-ctv") + 1]) if "-ctk" in c else None for c in ran]
        check(fl == [("q4_0", "q4_0"), ("q8_0", "q4_0"), None], f"q4_0 and K q8_0 / V q4_0 are measured with their own flags (not the q8_0 entry), f16 with none ({fl})")
    finally:
        gp.gpu_identity, gp.fit_disk_file, gp.subprocess.run = saved[:3]
        gp._FIT_CACHE.clear(); gp._FIT_CACHE.update(saved[3])

# --- notes 3, 4: the launcher's kv_plan_type ---
said = []
real_say = mc.say
mc.say = lambda m, err=False: said.append(m)
env_saved = {n: os.environ.pop(n, None) for n in mc.KV_ENV}
try:
    mc._SAID_ONCE.clear()
    check(mc.kv_plan_type(["-ctk", "q5_1", "-ctv", "q5_1"]) == "q5_1" and mc.kv_plan_type(["-ctk", "bf16", "-ctv", "bf16"]) == "bf16", "q5_1 and bf16 pairs kept as themselves")
    said.clear()
    u = (mc.kv_plan_type(["-ctk", "q9_9", "-ctv", "q9_9"]), mc.kv_plan_type(["-ctk", "q9_9", "-ctv", "q9_9"]))
    check(u == (False, False) and len([m for m in said if "q9_9 is not in the planner's table" in m]) == 1, f"an unknown type: sized as f16, one line ({said})")
    os.environ["LLAMA_ARG_CACHE_TYPE_K"], os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "q4_0", "q4_0"
    check(mc.kv_plan_type([]) == "q4_0" and mc.kv_user_set([]), "LLAMA_ARG_CACHE_TYPE_K / _V with no -ctk / -ctv: planned as q4_0, and counted as your choice")
    check(mc.kv_plan_type(["-ctk", "q8_0", "-ctv", "q8_0"]) is True, "your -ctk / -ctv win over the environment")
    check(mc.kv_plan_type([], True) == "q4_0", "the environment's type is yours: it wins over the launcher's own q8_0 and is planned (DeepSeek 7ad814bb)")
    os.environ["LLAMA_ARG_CACHE_TYPE_V"] = ""
    check(mc.kv_plan_type([]) == ("q4_0", "f16"), "only LLAMA_ARG_CACHE_TYPE_K set: V stays f16")
    for n in mc.KV_ENV:
        os.environ.pop(n, None)
    check(mc.kv_plan_type([]) is False and not mc.kv_user_set([]) and mc.kv_user_set(["-ctk", "f16", "-ctv", "f16"]), "nothing set: f16, not yours; an explicit f16 is yours")

    # --- note 2: the dense path suggests q8_0 only for an f16 KV cache the launcher chose ---
    real_split = gp.dense_ffn_split
    gp.dense_ffn_split = lambda *a_, **k_: {"n_off": None, "kv_gib": 9.9}
    a = types.SimpleNamespace(vram="16", gpu_margin=None, no_ffn_ram=False, cpu_gpu_split=None, model_type=None)
    try:
        def dense_line(extra):
            said.clear()
            mc.dense_ffn_override(a, "m.gguf", 131072, False, True, None, list(extra))
            return next((m for m in said if "dense model: the KV cache" in m), "")
        d0, d16 = dense_line([]), dense_line(["-ctk", "f16", "-ctv", "f16"])
        os.environ["LLAMA_ARG_CACHE_TYPE_K"] = os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "f16"
        de = dense_line([])
        for n in mc.KV_ENV:
            os.environ.pop(n, None)
    finally:
        gp.dense_ffn_split = real_split
    check("a q8_0 KV cache halves it" in d0, "dense, f16 the launcher chose: q8_0 is suggested")
    check(d16 and "q8_0" not in d16 and de and "q8_0" not in de, "dense, your own explicit f16 (flags or environment): no q8_0 suggestion, as on the MoE path")
finally:
    mc.say = real_say
    for n, v in env_saved.items():
        if v is not None:
            os.environ[n] = v

with tempfile.TemporaryDirectory() as t:
    model = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    # --- note 2, MoE path through the launcher: the environment's f16 is yours too: no "stays f16 ... --fast=kv" hint ---
    os.environ["LLAMA_ARG_CACHE_TYPE_K"] = os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "f16"
    try:
        r_env = lp.run_case("linux", ["--ram", "12", "--ctx", "131072"], [], model, t)
    finally:
        for n in mc.KV_ENV:
            os.environ.pop(n, None)
    r_none = lp.run_case("linux", ["--ram", "12", "--ctx", "131072"], [], model, t)
    check("KV cache stays f16" in r_none["stdout"] and "KV cache stays f16" not in r_env["stdout"], "MoE: the 'stays f16 ... --fast=kv' hint only when the launcher chose f16, not for LLAMA_ARG_CACHE_TYPE f16")
    # --- note 4 through the launcher: the plan sizes the environment's q4_0 ---
    seen = []
    real_tune = gp.tune
    gp.tune = lambda *a_, **k_: (seen.append(k_.get("kv_q8")), real_tune(*a_, **k_))[1]
    os.environ["LLAMA_ARG_CACHE_TYPE_K"] = os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "q4_0"
    try:
        lp.run_case("linux", ["--ram", "12", "--ctx", "131072"], [], model, t)
    finally:
        gp.tune = real_tune
        for n in mc.KV_ENV:
            os.environ.pop(n, None)
    check(seen and seen[0] == "q4_0", f"MoE plan with LLAMA_ARG_CACHE_TYPE_K / _V = q4_0 and no flags: sized as q4_0 ({seen[:2]})")

    # --- note 3: the host-RAM check sizes the exact type (q4_0 was sized as q8_0) ---
    got = {}
    real_wrc = mc.weights_ram_check
    def spy_wrc(*a_, **k_):
        got["kv_at"] = k_.get("kv_at")
        return None
    mc.weights_ram_check = spy_wrc
    mach = types.SimpleNamespace(mem_available=lambda: 64e9, mem_total=lambda: 64e9, mem_for_server=lambda r: 64e9)
    try:
        kvs = {}
        for name, ex in (("q8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]), ("q4_0", ["-ctk", "q4_0", "-ctv", "q4_0"])):
            got.clear()
            mc.weights_ram_stage(types.SimpleNamespace(ctx=None), model, 65536, ["llama-server", "-m", model, "-ngl", "99"] + ex, mach, True)
            kvs[name] = got["kv_at"](65536) if got.get("kv_at") else None
    finally:
        mc.weights_ram_check = real_wrc
    check(kvs.get("q8_0") and kvs.get("q4_0") and abs(kvs["q4_0"] / kvs["q8_0"] - 18 / 34) < 0.05, f"host-RAM check: q4_0 sized as q4_0, about 18/34 of q8_0 ({kvs})")

    # --- note 3: the Windows commit check reads both -ctk and -ctv and sizes the exact type ---
    f = cg.facts_from_model(model)
    base = ["llama-server", "-m", model, "-c", "65536", "-ngl", "99"]
    L = {n: cg.layout_from_cmd(base + ex, [], f) for n, ex in (("f16", []), ("q8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]), ("q4_0", ["-ctk", "q4_0", "-ctv", "q4_0"]),
                                                               ("k8v4", ["-ctk", "q8_0", "-ctv", "q4_0"]))}
    kv = {n: float(f["kv"](65536, l["kv_type"] if l["kv_type"] else bool(l["kv_q8"]))) for n, l in L.items()}
    est = {n: cg.estimate(f, l)["total"] for n, l in L.items()}
    check(L["q4_0"]["kv_type"] == "q4_0" and L["k8v4"]["kv_type"] == ("q8_0", "q4_0") and L["f16"]["kv_type"] is False and L["q8_0"]["kv_q8"],
          "commit check layout: the exact K / V types (q4_0 was q8_0, -ctv was not read)")
    check(est["f16"] > est["q8_0"] > est["k8v4"] > est["q4_0"], f"commit estimate falls with the KV type: f16 > q8_0 > K q8_0 / V q4_0 > q4_0 ({ {k: round(v / 2**30, 2) for k, v in est.items()} } GiB)")
# --- DeepSeek 7ad814bb note 2: kv_quantized is True only for quantized types ---
check([mc.kv_quantized(["x", "-ctk", t, "-ctv", t]) for t in ("bf16", "f32", "f16", "q8_0", "q4_0", "q5_1", "iq4_nl")] == [False, False, False, True, True, True, True]
      and mc.kv_quantized(["x", "-ctk", "bf16", "-ctv", "q4_0"]) is True, "kv_quantized: bf16 / f32 / f16 are not quantized; q8_0, q4_0, q5_1, iq4_nl and a pair with one are")
# --- DeepSeek 7ad814bb note 1, trap 13: the KV variables get an accurate line (planned and used), not 'NOT used' ---
ln = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0", "LLAMA_ARG_CACHE_TYPE_V": "q4_0"})
check(len(ln) == 2 and all("llama-server uses it, and the launcher's memory plan sizes it" in x and "NOT used" not in x and "WARNING" not in x for x in ln),
      f"trap 13: LLAMA_ARG_CACHE_TYPE_K / _V say they are used and planned ({ln})")
ln2 = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "-ctk", "q8_0", "-ctv", "q8_0"], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0"})
check(len(ln2) == 1 and "NOT used" in ln2[0], "with -ctk on the command line (your own after --) the variable is not used, and the line still says so")

with tempfile.TemporaryDirectory() as t:
    model = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    def with_env(kv, fn):
        for n in mc.KV_ENV:
            if kv is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = kv
        try:
            return fn()
        finally:
            for n in mc.KV_ENV:
                os.environ.pop(n, None)
    def line_of(r):
        return next((l for l in r["stdout"].splitlines() if " -m " in l and "llama-server" in l), "")
    # --fast=kv with LLAMA_ARG_CACHE_TYPE q4_0: the launcher adds no q8_0 of its own; the plan sizes q4_0
    seen = []
    real_tune = gp.tune
    gp.tune = lambda *a_, **k_: (seen.append(k_.get("kv_q8")), real_tune(*a_, **k_))[1]
    try:
        r = with_env("q4_0", lambda: lp.run_case("linux", ["--ram", "12", "--ctx", "131072", "--fast=kv"], [], model, t))
    finally:
        gp.tune = real_tune
    check(r["rc"] == 0 and "-ctk" not in line_of(r) and seen and seen[0] == "q4_0", f"--fast=kv with env q4_0: no -ctk q8_0 added, planned as q4_0 ({seen[:2]})")
    # the MoE kv-fit step (f16 cannot fit the card at all -> q8_0) does not override your env f16; the stage itself, with a plan that cannot fit (hard_room_mib < 0)
    def kvfit(env_kv):
        ex, a_ = [], types.SimpleNamespace(exact=False, stock=False, multi_gpu=False)
        real_tl = mc.tune_launch
        mc.tune_launch = lambda *a2, **k2: ({"hard_room_mib": 100, "why": []}, None, None)
        try:
            with_env(env_kv, lambda: mc.kv_fit_stage(a_, ex, "ls", model, 262144, None, None, "off", False, 0, {"hard_room_mib": -500, "why": []}, None, None))
        finally:
            mc.tune_launch = real_tl
        return ex
    e0, e16 = kvfit(None), kvfit("f16")
    check(e0 == ["-ctk", "q8_0", "-ctv", "q8_0"] and e16 == [], f"kv-fit: f16 that cannot fit becomes q8_0 when nothing is set ({e0}); your env f16 is kept, no -ctk added ({e16})")
    # the Windows commit check locks the KV type when the environment sets it
    import commit_guard as cgm
    real_decide, locks = cgm.decide, []
    cgm.decide = lambda f_, L_, free_, limit_, locked=(), **kw_: (locks.append(set(locked)), real_decide(f_, L_, free_, limit_, locked=locked, **kw_))[1]
    try:
        locks.clear(); lp.run_case("win", ["--ram", "12", "--ctx", "65536"], [], model, t); l_none = list(locks)
        locks.clear(); with_env("q4_0", lambda: lp.run_case("win", ["--ram", "12", "--ctx", "65536"], [], model, t)); l_env = list(locks)
    finally:
        cgm.decide = real_decide
    check(l_none and l_env and "kv" not in l_none[0] and all("kv" in x for x in l_env), f"commit check: the KV type is locked when LLAMA_ARG_CACHE_TYPE is set ({l_none[:1]} / {l_env[:1]})")
    # kv_retry (llama.cpp refused the KV cache at load): your own bf16 is never dropped, even when kv_q8 was set from the command (the auto-tune path); the launcher's q8_0 is
    def retry(opts, extra, force_q8=False):
        out = {}
        def fake_run_child(cmd, env, **kw):
            out["new"] = kw["kv_retry"]() if kw.get("kv_retry") else "no kv_retry"
            return 1
        saved = (mc.run_child, mc.port_busy, mc.kv_quantized)
        mc.run_child, mc.port_busy = fake_run_child, (lambda port: False)
        if force_q8:
            mc.kv_quantized = lambda c: True
        try:
            lp.run_case("linux", ["--ram", "12", "--ctx", "65536"] + opts, extra, model, t, flag="--no-warm")
        finally:
            mc.run_child, mc.port_busy, mc.kv_quantized = saved
        return out.get("new")
    nb = retry(["--always-plugin"], ["-ctk", "bf16", "-ctv", "bf16"])
    nf = retry(["--always-plugin", "--n-cpu-moe", "30"], ["-ctk", "f32", "-ctv", "f32"], force_q8=True)
    nq = retry(["--always-plugin", "--fast=kv"], [])
    check(nb is None and nf is None, f"kv_retry: your own bf16 / f32 are kept (no f16 retry), also with kv_q8 forced ({nb!r}, {nf!r})")
    check(isinstance(nq, list) and "q8_0" not in " ".join(map(str, nq)), f"kv_retry: the launcher's own q8_0 is retried with f16 (no q8_0 left: {str(nq)[:120]})")
sys.exit(1 if fails else 0)
# ==== end: kv_types_test ====
# ==== case: other_build_fit_test ====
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
check(abs(m["compute_from"]["margin_mib"] - OLD_MARGIN) < 0.1 and not calls, "NJAE_OTHER_BUILD_FIT=0: today's margin, the tool is not even run")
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
# ==== end: other_build_fit_test ====
# ==== case: other_build_test ====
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
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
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
kv_name_ = lambda kv: lr.kv_name(kv)
fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


if os.name == "nt":
    print("SKIP other build checks: run on Linux and macOS only (the header twin is a sparse file)")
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


def store(ls, tag, at="2026-12-14T12:39:00", scale=1.0, engine="plugin", mtp=False, fa="on", ctx=32768, ub=2048, kv=("f16", "f16"), gid=GID):
    ent = lr.entries(lv4, ctx, ub, kv, engine, False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
    ent["buffers"] = dict(ent["buffers"], at=at, compute_mib=ent["buffers"]["compute_mib"] * scale)
    ent["at_ub"], ent["at_kv"] = ub, kv_name_(kv)
    lr.save(CACHE, gid, lr.build_id(ls), MID, ctx, ub, kv, engine, mtp, ent, free_source="room", base=tag, fa=fa)


def fresh():
    global CACHE
    CACHE = tempfile.mkdtemp(prefix="lr1521-cache-", dir=tmp)
    mc.CACHE_DIR = CACHE


class _M2(_M):
    def gpu_identity(self): return GID + "-other"


def ml(ls, plugin=True, mtp=False, fa="on", ctx=32768, kv=False, machine=None):
    return mc.measured_loads(A, ls, TWIN, ctx, kv, machine or _M(), plugin, mtp, None, "room", fa=fa)


KA = kit("kit-a", "b12969", "build a")
KB = kit("kit-b", "b12969", "build b")
KC = kit("kit-c", "b13000", "build c")
KD = kit("kit-d", "b12969", "build d")             # a third build of the same tag
KG = kit("kit-g", "b12969x", "build g")            # a garbage tag: no match of the tag pattern, so no tag
KH = kit("kit-h", None, "build h")
open(os.path.join(os.path.dirname(KH), "PATCHES-moe-cache.txt"), "w").write("something else b12969\n")
KN = kit("kit-n", None, "build n")
check(len({lr.build_id(k) for k in (KA, KB, KC, KD, KG, KH, KN)}) == 7, "seven different build ids")
check(mc.llama_base_tag(KA) == "b12969" and mc.llama_base_tag(KN) == "" and mc.llama_base_tag(KG) == "" and mc.llama_base_tag(KH) == "",
      "the base tag comes from PATCHES-moe-cache.txt ('' without it, with a suffixed tag or with another first line)")

# 1
fresh()
store(KA, "b12969", scale=3.0)
raw = 660.02 * 3.0
want = raw + max(raw * 0.10, 256.0)
m = ml(KB)
got = m.get("buffers", {}).get(2048, {}).get("compute_mib")
check(got is not None and abs(got - want) < 0.1, f"build B (same tag) plans from build A's compute buffer + max(10 %, 256 MiB): {got} vs {want:.2f}")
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
check(t["n_cpu_moe"] != t_tab["n_cpu_moe"], f"...and differs from the table's plan ({t['n_cpu_moe']} vs {t_tab['n_cpu_moe']}: the fallback really sized it)")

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
raw1 = 660.02
want1 = raw1 + max(raw1 * 0.10, 256.0)
store(KA, "b12969", at="2026-12-13T10:00:00", scale=2.0)
store(KD, "b12969", at="2026-12-14T09:00:00", scale=1.0)           # the same tag under another build id: the newest of the two
mw = ml(KB)
check(abs(mw["buffers"][2048]["compute_mib"] - want1) < 0.05, f"the newest other-build load wins ({mw['buffers'][2048]['compute_mib']:.1f})")
store(KB, "b12969", at="2026-12-14T11:00:00", scale=1.5)
mo = ml(KB)
check(abs(mo["buffers"][2048]["compute_mib"] - 660.02 * 1.5) < 0.05 and "from_build" not in mo["buffers"][2048], "this build's own load wins, with no margin and no 'measured on build' note")

# 6: what must match (critic 96f8753e F1-F3, F6): each mismatch alone sends the plan to the table
fresh()
store(KA, "b12969")
check(ml(KB).get("buffers", {}).get(2048, {}).get("compute_mib"), "baseline: the matching record is used")
for what, kw in (("engine (a stock plan, a plugin record)", dict(plugin=False)), ("MTP (an MTP plan, a record without)", dict(mtp=True)),
                 ("flash attention (-fa off plan, -fa on record)", dict(fa="off")), ("no -fa figure in the plan", dict(fa=None)),
                 ("context (65536)", dict(ctx=65536)), ("KV type (q8_0)", dict(kv=True)), ("GPU (another identity)", dict(machine=_M2()))):
    got = ml(KB, **kw)
    check(not got.get("buffers", {}).get(2048, {}).get("compute_mib"), f"{what}: not used ({sorted(got)})")
fresh()
store(KA, "b12969", engine="stock")
check("buffers" not in ml(KB), "a stock record does not feed a plugin plan")
check(ml(KB, plugin=False).get("buffers", {}).get(2048, {}).get("compute_mib"), "...and feeds a stock plan")
fresh()
store(KA, "b12969", mtp=True)
check("buffers" not in ml(KB), "an MTP record does not feed a plan without MTP")
fresh()
store(KA, "b12969", fa="off")
check("buffers" not in ml(KB) and ml(KB, fa="off").get("buffers", {}).get(2048), "a -fa off record feeds only a -fa off plan")
fresh()
store(KA, "b12969", ub=4096)
check(2048 not in ml(KB).get("buffers", {}) and 4096 in ml(KB).get("buffers", {}), "a record at -ub 4096 sizes only -ub 4096")
fresh()
store(KA, "b12969")
check("buffers" not in ml(KG) and "buffers" not in ml(KH), "a build with a garbage tag (b12969x, another first line) borrows nothing")
fresh()
store(KA, "b12969")
d = lr._read(CACHE)
for k in d["buffers"]:
    for f in ("engine", "mtp", "fa", "by_engine"):          # an older store: no per-engine window either (LAUNCHER-1688)
        d["buffers"][k].pop(f, None)
lr._write(CACHE, d)
check("buffers" not in ml(KB), "an entry that does not say its engine, MTP and -fa (older store) is not used")

# 8: LAUNCHER-1521 L1/L2: an own-build record that says it ran with another -fa is not used; a bare -fa means on
fresh()
store(KB, "b12969", fa="off")
check("buffers" not in ml(KB) and ml(KB, fa="off").get("buffers", {}).get(2048), "an own-build record made with -fa off does not feed a -fa on plan (and feeds a -fa off one)")
w_ = (ml(KB).get("miss") or " ".join((ml(KB).get("miss_by_ub") or {}).values()))
check("flash attention off (this plan: on)" in w_, f"...and the row names it ({w_[:140]})")
fresh()
store(KB, "b12969", fa="on")
d_ = lr._read(CACHE)
for k_ in d_["buffers"]:
    d_["buffers"][k_].pop("fa", None)
lr._write(CACHE, d_)
check(ml(KB).get("buffers", {}).get(2048, {}).get("compute_mib"), "an own-build record that says nothing about -fa (older store) is used as before")
check(mc.fa_key(["-fa"], "on") == "on" and mc.fa_key(["-fa", "-ub", "512"], "on") == "on" and mc.fa_key(["-fa", "off"], "on") == "off" and mc.fa_key([], "on") == "on"
      and mc.fa_key(["--no-flash-attn"], "on") == "off", "a bare -fa (last token, or before another flag) is on, as -fa on; -fa off and --no-flash-attn are off")

# the start-up warning for a bare -fa (source check: the warning is in main's flow)
_src = launcher_src.read_launcher_src()
check("your -fa has no value (on, off or auto)" in _src and '(i_ + 1 >= len(ex_) or ex_[i_ + 1].startswith("-"))' in _src, "a bare -fa after -- gets a start-up warning (llama.cpp's -fa needs a value)")

# 7: the row says the real reason (critic 9653046d N1, L1, L2)
def why(ls, **kw):
    g = ml(ls, **kw)
    return g.get("miss") or " ".join((g.get("miss_by_ub") or {}).values())
fresh()
store(KA, "b12969", engine="stock")
w = why(KB)
check("engine stock (this plan: plugin)" in w and "same llama.cpp base tag (b12969)" in w and "libraries changed" not in w, f"a stock record, a plugin plan: the row names the engine ({w[:160]})")
fresh()
store(KA, "b12969", fa="off")
w = why(KB)
check("flash attention off (this plan: on)" in w and "libraries changed" not in w, f"a -fa off record: the row names flash attention ({w[:160]})")
fresh()
store(KA, "b12969", mtp=True)
w = why(KB)
check("MTP on (this plan: MTP off)" in w, f"an MTP record: the row names MTP ({w[:160]})")
fresh()
store(KA, "b12969")
w = why(KC)
check("b12969, this build is b13000" in w, f"another base tag: the row names both tags ({w[:200]})")
w = why(KN)
check("this build has no llama.cpp base tag" in w, f"a build with no tag: the row says so ({w[:200]})")
fresh()
store(KA, None)
w = why(KB)
check("that load has no llama.cpp base tag" in w, f"a record with no tag: the row says so ({w[:200]})")

# 5
check(lr.other_build_margin(100) == 256.0 and abs(lr.other_build_margin(4000) - 400.0) < 1e-9, "the margin is max(10 %, 256 MiB)")

# 6: LAUNCHER-1592 (PC 2026-12-20): the kit with patch 0108 (CPU-only) planned its first start from the old kit's 2775.78 MiB + 10 % (3053) and the second from its own load (2775.78)
OLD = "0004,0020,0030,0040,0090,0091,0092,0093,0094,0095,0096,0097,0098,0099,0101,0106,0107".split(",")
H1 = "h0123456789abcdef"
OLD = OLD + [H1]
ND = "n" + lr.NEUTRAL_PATCH_DIGESTS["0108"]
NEW = OLD + ["0108", ND]
check(lr.other_build_margin(2775.78, NEW, OLD) == 0.0 and lr.other_build_margin(2775.78, OLD, NEW) == 0.0, "builds that differ only by the CPU-only patch 0108: no margin (both starts plan from 2775.78)")
check(abs(lr.other_build_margin(2775.78, NEW, OLD + ["0109"]) - 277.578) < 1e-6, "another patch in the difference keeps the 10 % margin")
check(abs(lr.other_build_margin(2775.78, NEW, None) - 277.578) < 1e-6 and abs(lr.other_build_margin(2775.78, None, OLD) - 277.578) < 1e-6, "an unknown patch list on either side keeps the margin")
check(lr.other_build_margin(100, NEW, OLD) == 0.0 and lr.other_build_margin(100, NEW, OLD[:-1] + ["0108", ND]) == 256.0, "a removed non-neutral patch keeps the margin")
cache6 = os.path.join(tmp, "c6"); os.makedirs(cache6)
ent6 = {"buffers": {"compute_mib": 2775.78, "context_mib": 100.0}}
lr.save(cache6, GID, "a" * 16, MID, 65536, 512, None, "plugin", False, dict(ent6, buffers=dict(ent6["buffers"])), base="b12969", fa="on", patches=OLD)
m6 = lr.lookup(cache6, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=NEW)
check(m6.get("compute_mib") == 2775.78 and m6["compute_from"]["margin_mib"] == 0.0, f"lookup: a load of the build without 0108 sizes the compute buffer as measured ({m6.get('compute_mib')})")
m6b = lr.lookup(cache6, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=None)
check(abs(m6b.get("compute_mib", 0) - 3053.358) < 1e-3, f"lookup with no patch list: the 10 % margin as before ({m6b.get('compute_mib')})")

# 7: Codex f77b6761 H1 / M8: identical lists keep the margin; invalid cached metadata never raises and keeps the margin
check(abs(lr.other_build_margin(2775.78, OLD, OLD) - 277.578) < 1e-6 and lr.neutral_patch_diff(OLD, OLD) is None, "identical patch lists (two different binaries): the margin stays")
check(lr.neutral_patch_diff(NEW, OLD) == ["0108"], "the exempt difference is exactly the neutral patch")
for bad in (5, "0004,0108", [4, 108], ["0004", "0004"], [], ["0004", "108x"], {"a": 1}, None):
    try:
        mg = lr.other_build_margin(2775.78, NEW, bad)
    except Exception as e:                      # noqa: BLE001
        mg = f"raised {type(e).__name__}"
    check(isinstance(mg, float) and abs(mg - 277.578) < 1e-6, f"invalid cached patch metadata {bad!r}: no exception, the margin stays ({mg})")
cache7 = os.path.join(tmp, "c7"); os.makedirs(cache7)
lr.save(cache7, GID, "a" * 16, MID, 65536, 512, None, "plugin", False, {"buffers": {"compute_mib": 2775.78, "context_mib": 100.0}}, base="b12969", fa="on", patches=OLD)
m7 = lr.lookup(cache7, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=OLD)
check(abs(m7.get("compute_mib", 0) - 3053.358) < 1e-3 and not m7["compute_from"]["neutral_patches"], "lookup with identical patch lists: the 10 % margin")
m7b = lr.lookup(cache7, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=NEW)
check(m7b["compute_from"]["neutral_patches"] == ["0108"], "lookup: the exemption is recorded in compute_from (the plan line names it)")
# the plan line says why there is no margin (Codex M7)
fresh()
store(KA, "b12969", scale=3.0)
m8 = ml(KB)
m8["buffers"][2048]["from_build"] = dict(m8["buffers"][2048]["from_build"], margin_mib=0.0, neutral_patches=["0108"])
r8, t8 = rows(m8)
w8 = r8["gpu_compute_mib"]["why"]
check("+0 MiB margin (none: the two builds differ only by patch 0108, a CPU-only patch by reading its source, with one equal GPU compute figure on our PC (n=1, forecast)" in w8 and "PATCHES-moe-cache.txt next to the server" in w8 and "applied-patches manifest" in w8 and "max of 10 %" not in w8, f"the plan row explains the zero margin ({w8[:200]})")
# 8: the strict PATCHES parser (Codex H2)
import moe_cache as mc8
def codes_of(line):
    d = os.path.join(tmp, "ls8"); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w", newline="").write(line)
    return mc8.llama_patch_codes(os.path.join(d, "llama-server"))
NUMS = [c for c in NEW if not c.startswith(("h", "n"))]
good = "llama.cpp b12969 + moe-cache patches " + ",".join(NUMS) + " built in, switches all off"
check(codes_of(good + "\n") == sorted(NUMS) and codes_of(good + "\r\n") == sorted(NUMS), "the bundler's line (LF or CRLF) parses to the full sorted list")
check(codes_of(good + "\npatch content " + H1[1:] + "\npatch 0108 content " + ND[1:] + "\n") == sorted(NEW) and codes_of(good + "\npatch content zz\n") == sorted(NUMS), "the second line adds the content hash; a malformed one adds nothing (no exemption)")
# Codex ac112b91 (4): 0108 with other content, or no digest, gets no exemption
check(lr.other_build_margin(100, OLD + ["0108", "n0123456789abcdef"], OLD) == 256.0 and lr.other_build_margin(100, OLD + ["0108"], OLD) == 256.0 and lr.other_build_margin(100, OLD, OLD + ["0108"]) == 256.0, "0108 with another digest or none: the margin stays")
check(lr.neutral_patch_diff(["0108", H1, ND], [H1]) is None and not lr.patch_list_ok([H1, ND]), "a list of only hash tokens is not a patch list (critic-fable-1 L2)")
# M1 (critic-opus-20): equal numbers but a different content hash, or no hash on one side, keep the margin
H2 = "hfedcba9876543210"
check(lr.other_build_margin(100, NEW, [c for c in OLD if c != H1] + [H2]) == 256.0 and lr.other_build_margin(100, NEW, [c for c in OLD if c != H1]) == 256.0 and lr.other_build_margin(100, [c for c in NEW if c != H1], OLD) == 256.0, "a different or missing content hash keeps the margin")
for bad_line in ("llama.cpp b12969 + moe-cache patches 0004,0108, 0109 built in, switches all off", "llama.cpp b12969 + moe-cache patches 0004,0108,0109x built in, switches all off",
                 "llama.cpp b12969 + moe-cache patches 0004,0004 built in, switches all off", good + " extra", "llama.cpp b12969 + moe-cache patches 0004,0108", "official build", "",
                 "llama.cpp b12969 + moe-cache patches " + ",".join(["%04d" % i for i in range(4, 80)]) + " built in, switches all off X"):
    check(codes_of(bad_line + "\n") is None, f"odd PATCHES line is refused (None, margin kept): {bad_line[:70]!r}")
long_ok = "llama.cpp b12969 + moe-cache patches " + ",".join(["%04d" % i for i in range(4, 60)]) + " built in, switches all off"
check(len(long_ok) > 200 and codes_of(long_ok + "\n") == ["%04d" % i for i in range(4, 60)], "a long but complete list (over 200 characters) is read whole, not truncated")
check(mc8.llama_patch_codes(os.path.join(tmp, "nonexistent", "llama-server")) is None, "no PATCHES file: None")

# 9: critic-sonnet-12 M1: the exact PC case: the old kit's record was saved BEFORE the patches field existed -> no list -> the margin stays (the exemption helps from the next kit on)
cache9 = os.path.join(tmp, "c9"); os.makedirs(cache9)
lr.save(cache9, GID, "a" * 16, MID, 65536, 512, None, "plugin", False, {"buffers": {"compute_mib": 2775.78, "context_mib": 100.0}}, base="b12969", fa="on")        # no patches= at all
m9 = lr.lookup(cache9, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=NEW)
check(abs(m9.get("compute_mib", 0) - 3053.358) < 1e-3 and not m9["compute_from"]["neutral_patches"], "a record saved before the patch list existed (the PC's old kit): the 10 % margin stays, no exemption line")

print("\nother build checks: " + ("FAILED: " + "; ".join(fails) if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: other_build_test ====
# ==== case: planner_smi_test ====
#!/usr/bin/env python3
"""planner/plan.py smi(): a hanging nvidia-smi (a wedged driver) must not hang the planner. The fake nvidia-smi sleeps 40 s in a child process (not exec'd, so
the child keeps the pipe open like the real tool's helpers); plan.py has to give up after its 5 s timeout and carry on without a GPU reading.
   python3 tests/planner_smi_test.py"""
import os, signal, stat, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

if os.name == "nt":
    print("  skip: the fake nvidia-smi is a shell script")
    sys.exit(0)

TMP = tempfile.mkdtemp(prefix="moe-smi-test-")
model = os.path.join(TMP, "m.gguf")
lpt.make_synthetic_model(model)
bindir = os.path.join(TMP, "bin"); os.makedirs(bindir)
fake = os.path.join(bindir, "nvidia-smi")
open(fake, "w").write("#!/bin/sh\nsleep 40\necho 8192\n")
os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
env = dict(os.environ, PATH=bindir + os.pathsep + os.environ.get("PATH", ""))

t0 = time.time()
# its own process group: the fake's "sleep 40" outlives the killed nvidia-smi, so the test stops it afterwards (TOOLS-1275)
p = subprocess.Popen([sys.executable, os.path.join(HERE, "planner", "plan.py"), model, "--ram-gib", "16"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                     env=env, start_new_session=True)
try:
    o, e = p.communicate(timeout=60)
    rc, out = p.returncode, o + e
except subprocess.TimeoutExpired:
    rc, out = None, ""
took = time.time() - t0
try:
    os.killpg(p.pid, signal.SIGKILL)
except ProcessLookupError:
    pass
p.wait()
check(rc == 0, f"plan.py finishes (rc {rc}) although nvidia-smi hangs")
check(took < 20, f"...within the 5 s smi timeout plus slack ({took:.1f} s; the fake sleeps 40 s)")
check("8192" not in out, "...and does not use a reading that never arrived")
import shutil; shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nplanner smi tests passed")
sys.exit(1 if fails else 0)
# ==== end: planner_smi_test ====
# ==== case: real_room_demand_test ====
#!/usr/bin/env python3
"""The learned demand bracket, the second half of LAUNCHER-1839's backstop (planner/real_room.py demand_learn / demand_room, wired in bin/mcinc_loads.py real_room_stage):
a start of one plan shape (model file, context, KV types, -ub) that paged teaches the next start of the same shape a smaller GPU room - one expert layer under
what paged, then between what ran clean and what did not, never under today's room minus two expert layers minus 1024 MiB, and after 3 clean starts half a layer
higher once. The 35B case of the ledger row is the worked example: bad(room 13998, demand 12966, layer 280) then clean(demand 12420), the bracket narrowing to
its stop rule. The golden case replays the fake Windows PC of tests/launch_plan_test.py fed our test PC's own recorded loads (tests/data/pc_loads_1227.json):
with the bad record stored and the never-slower floor on, the plan keeps at least 7 CPU expert layers (without the record that harness plans 6, the row's bug).
   python3 tests/real_room_demand_test.py"""
import os, re, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-demand-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"       # the learning is opt-in (owner 2026-11-25), like the rest of the real-room planner
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc   # noqa: E402
import real_room as rr   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


DEV = "AMD Radeon RX 9070 XT"
MDL = "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
CFG = rr.demand_config(MDL, 65536, "f16", "f16", 2048)
T0 = 1_000_000.0

# --- the config tuple ---
check(CFG == [MDL, 65536, "f16", "f16", 2048] and rr.demand_config(MDL, "65536", "q8_0", "q4_0", "auto") is None, f"demand_config: the model file's name, the context, the KV types and the -ub ({CFG})")

# --- the 35B case: the bracket ---
d = os.path.join(TMP, "bracket")
check(rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0) is None, "nothing learned: no demand room")
check(rr.demand_learn(d, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0) is True, "a paging start is learned (bad: room 13998, demand 12966, layer 280, spilled 1100)")
r1 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 60)
check(r1 is not None and r1[0] == 13718 and "one layer under it" in r1[1] and "planning with 13.40 GiB, not 13.67 GiB" in r1[1] and "moved 1100 MiB" in r1[1]
      and "planning for 12686 MiB" in r1[1] and "learned 1 min ago" in r1[1] and "NJAE_LEARN_ROOM=0 turns the learning off" in r1[1] and "between what ran clean" not in r1[1],
      f"no clean start known: one layer under the bad record's demand (target 12686, room 13718): {r1}")
check(rr.demand_learn(d, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 3600) is True, "a clean start is learned (ok: demand 12420 at 8 CPU layers)")
r2 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 3660)
check(r2 is not None and r2[0] == 13725 and "between what ran clean and what did not" in r2[1] and "planning for 12693 MiB" in r2[1] and "one layer under it" not in r2[1],
      f"a clean record under the bad one: the middle of the bracket (target 12693, room 13725): {r2}")
check(rr.demand_learn(d, DEV, 13725, 12693, 0, 280, 1127, CFG, now=T0 + 7200) is True, "a clean start at the bracket's middle is learned (ok: demand 12693)")
r3 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 7260)
check(r3 is not None and r3[0] == 13725 and "planning for 12693 MiB" in r3[1],
      f"the stop rule: within one layer of the bad record the clean record's own demand pins the target (room 13725, not the mid 13861): {r3}")

# --- bad is the lowest-demand paging record; ok stays under it ---
check(rr.demand_learn(d, DEV, 13791, 12800, 900, 280, 1127, CFG, now=T0 + 10800) is True, "a paging start at a lower demand is learned")
st = rr._read_json(rr._store_file(d))[DEV]["demand"]
check(st["bad"]["demand"] == 12800 and st["ok"]["demand"] == 12693, "a lower-demand paging start narrows bad, the clean record under it stays")
r4 = rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 10860)
check(r4 is not None and r4[0] == 13791 - (12800 - 12693), f"the narrowed bracket plans against the new bad record's own room (room {13791 - (12800 - 12693)}): {r4 and r4[0]}")
check(rr.demand_learn(d, DEV, 13998, 13100, 500, 280, 1127, CFG, now=T0 + 14400) is True, "a paging start at a higher demand is learned too")
check(rr._read_json(rr._store_file(d))[DEV]["demand"]["bad"]["demand"] == 12800, "a higher-demand paging start does not loosen the bad record")

# --- not used: others moved, another config, 31 days old ---
check(rr.demand_room(d, DEV, 13993, 1127 + 1025, CFG, now=T0 + 15000) is None, "the other programs' use moved by more than 1024 MiB: not used")
check(rr.demand_room(d, DEV, 13993, 1127 + 1024, CFG, now=T0 + 15000) is not None, "a move of exactly 1024 MiB is not notable (the room is used)")
check(rr.demand_room(d, DEV, 13993, 1127, rr.demand_config(MDL, 32768, "f16", "f16", 2048), now=T0 + 15000) is None, "another context: not used")
check(rr.demand_room(d, DEV, 13993, 1127, rr.demand_config(MDL, 65536, "q8_0", "q8_0", 2048), now=T0 + 15000) is None, "another KV type: not used")
check(rr.demand_room(d, DEV, 13993, 1127, rr.demand_config(MDL, 65536, "f16", "f16", 4096), now=T0 + 15000) is None, "another -ub: not used")
check(rr.demand_room(d, DEV, 13993, 1127, CFG, now=T0 + 31 * 86400) is None, "31 days old: not used")
check(rr.demand_room(d, "GPU B", 13993, 1127, CFG, now=T0 + 15000) is None, "another GPU has no entry: not used")

# --- another config replaces the entry whole (one demand entry per device) ---
check(rr.demand_learn(d, DEV, 10000, 9500, 400, 250, 900, rr.demand_config("Other-27B-Q4_K_M.gguf", 65536, "f16", "f16", 2048), now=T0 + 20000) is True
      and rr._read_json(rr._store_file(d))[DEV]["demand"]["bad"]["demand"] == 9500 and "ok" not in rr._read_json(rr._store_file(d))[DEV]["demand"],
      "a start of another plan shape replaces the entry whole (its bad record only, no borrowed ok)")

# --- LAUNCHER-1839 part 1: the card's driver overhead, learned from clean starts (per GPU, in the same demand entry) ---
dov = os.path.join(TMP, "overhead")
check(rr.demand_overhead(dov, DEV, now=T0) is None, "overhead: nothing learned -> None")
check(rr.demand_overhead_learn(dov, DEV, 219.7, now=T0) is True and rr.demand_overhead(dov, DEV, now=T0 + 60) is None, "overhead: one clean start is kept but not used (under 3, critic N2)")
check(rr.demand_overhead_learn(dov, DEV, 50.0, now=T0 + 3600) is True and rr.demand_overhead(dov, DEV, now=T0 + 3600) is None,
      "overhead: two clean starts: still not used")
check(rr.demand_overhead_learn(dov, DEV, 300.0, now=T0 + 7200) is True and rr.demand_overhead(dov, DEV, now=T0 + 7260) == 219.7, "overhead: three clean starts: the middle one")
for k in range(4):
    rr.demand_overhead_learn(dov, DEV, 300.0, now=T0 + 7300 + k)
check(rr.demand_overhead(dov, DEV, now=T0 + 7400) == 300.0, "overhead: only the last 5 clean starts count")
check(rr.demand_overhead(dov, DEV, now=T0 + 7303 + rr.ROOM_KEEP_S + 5) is None, "overhead: 30 days after the last clean start it is gone")
check(rr.demand_overhead_learn(dov, DEV, 600.0, now=T0 + 10800) is False, "overhead: above 512 MiB (a rule of ours): not kept")
dov2 = os.path.join(TMP, "overhead_edges")
check(rr.demand_overhead_learn(dov2, "GPU O1", -200.0, now=T0) is False, "overhead: under -128 MiB (a rule of ours): not kept")
check(rr.demand_overhead_learn(dov2, "GPU O2", -128.0, now=T0) is True and rr.demand_overhead_learn(dov2, "GPU O2", 512.0, now=T0 + 60) is True
      and rr.demand_overhead_learn(dov2, "GPU O2", 100.0, now=T0 + 90) is True
      and rr.demand_overhead(dov2, "GPU O2", now=T0 + 120) == 100.0 and rr.demand_overhead(dov2, "GPU O1", now=T0 + 120) is None,
      "overhead: the range's ends are kept, and the figure is per GPU")
check(rr.demand_learn(dov, DEV, 10000, 9500, 400, 250, 900, rr.demand_config("Other-27B-Q4_K_M.gguf", 65536, "f16", "f16", 2048), now=T0 + 14400) is True
      and rr._read_json(rr._store_file(dov))[DEV]["demand"]["bad"]["demand"] == 9500 and rr.demand_overhead(dov, DEV, now=T0 + 14460) == 300.0,
      "overhead: another plan shape replaces the bracket but not the card's own overhead figure (per device, not per config)")
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
check(rr.demand_overhead_learn(dov2, "GPU O3", 100.0, now=T0) is False, "overhead: NJAE_LEARN_ROOM=0 writes nothing")
del os.environ["MOE_CACHE_LEARN_ROOM"]

# --- the guard floor and the cap ---
dg = os.path.join(TMP, "guard")
rr.demand_learn(dg, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
g1 = rr.demand_room(dg, DEV, 15500, 1127, CFG, now=T0 + 60)
check(g1 is not None and g1[0] == 15500 and "guard floor" in g1[1] and "planning with today's 15.14 GiB" in g1[1] and "a rule of ours" in g1[1] and "1024 MiB" in g1[1],
      f"under today's room minus two expert layers minus 1024 MiB: today's room is kept and the line says so: {g1}")
check(rr.demand_room(dg, DEV, 13000, 1127, CFG, now=T0 + 60) is None, "the learned room above today's room: capped silently (a record never raises the room)")

# --- critic F1: the paging record ages by its own time; clean starts do not keep it alive ---
dx = os.path.join(TMP, "expiry")
rr.demand_learn(dx, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
for i in range(29):
    rr.demand_learn(dx, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 86400 * (i + 1))      # a clean start every day
check(rr.demand_room(dx, DEV, 13993, 1127, CFG, now=T0 + 29 * 86400 + 60) is not None, "day 29: the paging record is still used")
for i in range(29, 40):
    rr.demand_learn(dx, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 86400 * (i + 1))
check(rr.demand_room(dx, DEV, 13993, 1127, CFG, now=T0 + 31 * 86400) is None,
      "day 31: the paging record is forgotten although clean starts kept coming (it ages by its own time; the next start plans at the full room)")

# --- critic N1: after the record expires, a spill at the same demand is learned again ---
dr = os.path.join(TMP, "relearn")
rr.demand_learn(dr, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
for i in range(31):
    rr.demand_learn(dr, DEV, 13718, 12420, 0, 280, 1127, CFG, now=T0 + 86400 * (i + 1))
check(rr.demand_room(dr, DEV, 13993, 1127, CFG, now=T0 + 31 * 86400 + 60) is None, "day 31: expired, the start plans at the full room")
rr.demand_learn(dr, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0 + 31 * 86400 + 600)       # it spills again with the same buffers
rl = rr.demand_room(dr, DEV, 13993, 1127, CFG, now=T0 + 31 * 86400 + 700)
check(rl is not None and rl[0] == 13725 and "between what ran clean and what did not" in rl[1],
      f"the same spill after expiry is learned afresh, with day 31's own clean start as the clean side (room 13725): {rl and rl[0]}")

# --- the off flags ---
dof = os.path.join(TMP, "off")
rr.demand_learn(dof, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0)
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
check(rr.demand_room(dof, DEV, 13993, 1127, CFG, now=T0 + 60) is None and rr.demand_learn(dof, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0 + 120) is False,
      "NJAE_LEARN_ROOM=0: nothing is read or written")
del os.environ["MOE_CACHE_LEARN_ROOM"]
del os.environ["MOE_CACHE_REAL_ROOM"]
check(rr.demand_room(dof, DEV, 13993, 1127, CFG, now=T0 + 60) is None, "without NJAE_REAL_ROOM=1 (the default): not used")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"

# --- a damaged store is ignored and replaced ---
dd = os.path.join(TMP, "damaged")
os.makedirs(dd, exist_ok=True)
open(os.path.join(dd, "gpu_room.json"), "w").write("not json")
check(rr.demand_room(dd, DEV, 13993, 1127, CFG, now=T0) is None and rr.demand_learn(dd, DEV, 13998, 12966, 1100, 280, 1127, CFG, now=T0) is True
      and rr.demand_room(dd, DEV, 13993, 1127, CFG, now=T0 + 60)[0] == 13718, "a damaged store file is ignored and replaced")

# --- the wiring: real_room_stage plans with the bracket and says one line ---
class SM:
    windows = True
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    others = 2400
    def gpu_process_text(self): return f"\\\\pc\\gpu process memory(pid_100_luid_0x0_0x1_phys_0)\\dedicated usage|{self.others * 1048576}"


def stage(store_dir, learn_room=None):
    a = types.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None, model=os.path.join(TMP, MDL), ctx=None, agent=False, ub="auto", fast=None, plan_ub=None, approx_kv=False)
    sv_lr = os.environ.get("MOE_CACHE_LEARN_ROOM")
    if learn_room is not None:
        os.environ["MOE_CACHE_LEARN_ROOM"] = learn_room
    else:
        os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    sv_cd = mc.CACHE_DIR; mc.CACHE_DIR = store_dir; mc.REAL_ROOM.clear()
    try:
        mc.gpu_stage(a, "llama-server", True, SM())
    finally:
        mc.say = sv; mc.CACHE_DIR = sv_cd
        if sv_lr is None:
            os.environ.pop("MOE_CACHE_LEARN_ROOM", None)
        else:
            os.environ["MOE_CACHE_LEARN_ROOM"] = sv_lr
    return a, said


dw = os.path.join(TMP, "wire")
a0, s0 = stage(dw)
check(abs(a0.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and len([x for x in s0 if "GPU room" in x and "GPU room figures" not in x]) == 1 and not any("an earlier start" in x for x in s0)
      and mc.REAL_ROOM.get("demand_config") == [MDL, 8192, "f16", "f16", 512] and "demand_room_mib" not in mc.REAL_ROOM and a0.room_fresh,
      f"no record: today's behaviour exactly (one pre-load room line, no extra line), the plan's shape stashed: {mc.REAL_ROOM.get('demand_config')}")
rr.demand_learn(dw, DEV, 12700, 12600, 1100, 280, 2400, rr.demand_config(MDL, 8192, "f16", "f16", 512))
a1, s1 = stage(dw)
check(any("GPU room figures (MiB): card 16304" in x for x in s0), "LAUNCHER-1685 step 1: the room's inputs in MiB are printed once (changes no plan)")
rline = [x for x in s1 if "GPU room" in x and "GPU room figures" not in x]
check(abs(a1.room_gib - 12420 / 1024) < 0.01 and len(rline) == 2 and "the card's room before learning is 12.40 GiB" in rline[0] and "the desktop and other programs hold" in rline[0]
      and "an earlier start" in rline[1] and "planning with 12.13 GiB, not 12.40 GiB" in rline[1] and "planning for 12320 MiB" in rline[1] and not a1.room_fresh
      and mc.REAL_ROOM.get("room_mib") == 12700 and mc.REAL_ROOM.get("demand_room_mib") == 12420,
      f"a stored record: the room is the bracket's (12.13 GiB), the pre-load room line then the demand line (critic F6), and the watcher keeps the pre-load room: {[x[:90] for x in rline]}")
a2, s2 = stage(dw, learn_room="0")
check(abs(a2.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and not any("an earlier start" in x for x in s2), "NJAE_LEARN_ROOM=0: the record is ignored, the pre-load room stays")
dwg = os.path.join(TMP, "wire_guard")
check(rr.demand_learn(dwg, DEV, 9000, 12600, 1100, 280, 2400, rr.demand_config(MDL, 8192, "f16", "f16", 512)) is True, "the guard-case record is stored")
a3, s3 = stage(dwg)
glines = [x for x in s3 if "GPU room" in x and "GPU room figures" not in x]
check(abs(a3.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and len(glines) == 2 and "guard floor" in glines[1] and glines[1].startswith("njae: GPU room: an earlier start"),
      f"the guard floor through the stage: today's room and its own line after the pre-load room line: {[x[:80] for x in glines]}")

# --- ENGINE-1876 (review item 11): the card's adapter is told apart, or the start learns nothing ---
class SM2(SM):
    adapters = []
    def dxgi_adapters(self): return self.adapters
    def gpu_process_text(self):
        return (f"\\\\pc\\gpu process memory(pid_100_luid_0x0_0x1_phys_0)\\dedicated usage|{self.others * 1048576};"
                "\\\\pc\\gpu process memory(pid_101_luid_0x0_0x2_phys_0)\\dedicated usage|9437184000")      # 9000 MiB on the other card
def stage2(store_dir, adapters):
    sv = SM; globals()["SM"] = SM2; SM2.adapters = adapters
    try:
        return stage(store_dir)
    finally:
        globals()["SM"] = sv
twin = [{"name": "AMD Radeon RX 9070 XT", "luid": (0, 1), "dedicated": 16304 << 20, "software": False},
        {"name": "AMD Radeon RX 9070 XT", "luid": (0, 2), "dedicated": 16304 << 20, "software": False}]
a4, s4 = stage2(dw, twin)
amb = [x for x in s4 if "could not be told" in x]
check(len(amb) == 1 and "2 of the 2 adapters" in amb[0] and "nothing is learned" in amb[0] and "device" not in mc.REAL_ROOM and mc.REAL_ROOM.get("luid") is None
      and not any("an earlier start" in x for x in s4), f"two identical cards: said once, nothing learned or reused for the card ({amb}; REAL_ROOM keys {sorted(mc.REAL_ROOM)})")
one = [twin[0], {"name": "AMD Radeon(TM) Graphics", "luid": (0, 2), "dedicated": 512 << 20, "software": False}]
a5, s5 = stage2(os.path.join(TMP, "wire_luid"), one)
check(mc.REAL_ROOM.get("luid") == (0, 1) and mc.REAL_ROOM.get("others_mib") == 2400 and abs(a5.room_gib - (15400 - 2400 - 300) / 1024) < 0.01
      and not any("could not be told" in x for x in s5) and mc.REAL_ROOM.get("device"),
      f"card + iGPU: the card's LUID by name, the others' use is the card's 2400 MiB, not the sum with the other adapter's 9000 ({mc.REAL_ROOM.get('others_mib')})")

# --- the golden case: the fake PC fed our test PC's own recorded loads, the bad record stored, the floor on ---
import shutil   # noqa: E402
import load_record as lr   # noqa: E402
import launch_plan_test as lp   # noqa: E402
lpMc = lp.mc
from twin35b import make_twin   # noqa: E402
gtmp = tempfile.mkdtemp(prefix="moe-demand-golden-")
Q = os.path.join(gtmp, MDL)
make_twin(Q)
lp.MACHINES["win_pc"] = dict(lp.MACHINES["win"], listing="Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15420 MiB free)\n", others_mib=1127, driver="32.0.32015.7029")
sv_build, sv_model, sv_ident = lr.build_id, lr.model_id, lpMc.Machine.gpu_identity
lr.build_id = lambda ls: "9bd1733efaf41583"
lr.model_id = lambda m: f"{MDL}:13211155424:4bded06061c678d9"
lpMc.Machine.gpu_identity = lambda self: "listdev:AMD Radeon RX 9070 XT:16304;driver 32.0.32015.7029"
gcache = os.path.join(gtmp, "cache")
os.makedirs(gcache, exist_ok=True)
shutil.copy(os.path.join(HERE, "tests", "data", "pc_loads_1227.json"), lr.store_path(gcache))
# the PC's paging start of the ledger row: room 13998, expected demand 12966, one expert layer about 280 MiB, about 1.1 GiB moved to shared memory
check(rr.demand_learn(gcache, DEV, 13998, 12966, 1100, 280, 1127, rr.demand_config(Q, 65536, "f16", "f16", 512)) is True, "golden: the bad record is stored in the fake PC's cache")
rg = lp.run_case("win_pc", ["--ram", "32", "--ctx", "65536"], [], Q, gtmp, call=lambda: os.environ.update(MOE_CACHE_REAL_ROOM="1"))
txt = rg["stdout"] + "\n" + rg["stderr"]
m = re.search(r"--n-cpu-moe (\d+)", rg["stdout"])
d4 = [l for l in txt.splitlines() if "an earlier start on this card" in l]
floor_on = "floor: placement" in txt and "--no-floor" in txt
check(m is not None and int(m.group(1)) >= 7, f"golden: with the stored bad record and the never-slower floor on, the plan keeps at least 7 CPU expert layers (--n-cpu-moe {m and m.group(1)})")
check(len(d4) == 1 and "planning with 13.40 GiB, not 13.67 GiB" in d4[0] and "planning for 12686 MiB" in d4[0] and "NJAE_LEARN_ROOM=0 turns the learning off" in d4[0],
      f"golden: one start line says the learned room and the off flag: {d4[:1]}")
check(floor_on, "golden: the never-slower floor ran (the line the ledger row's both slow results went through)")
lp.MACHINES.pop("win_pc", None)
lr.build_id, lr.model_id, lpMc.Machine.gpu_identity = sv_build, sv_model, sv_ident
mc.REAL_ROOM.clear()

print("real_room_demand_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: real_room_demand_test ====
# ==== case: ub_over_test ====
#!/usr/bin/env python3
"""An asked -ub that does not fit on the GPU even without the long-prompt block (stage-2 arm B, main38 12-10; DeepSeek 099eedcc notes 2, 3, 5) and LAUNCHER-1378's
lowering of a -ub that leaves no room for the block. Synthetic MoE header (tests/launch_plan_test.py), the fake 8 GB Linux card, no model run.
   python3 tests/ub_over_test.py"""
import math, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp   # noqa: E402
import gguf_plan as gp          # noqa: E402

MiB = 2**20
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


OVER = "does not fit on the GPU by this plan, even without the long-prompt block"
LOWER = "leaves no room on the GPU for the long-prompt block"

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
    FREE = 7600 * MiB

    def tu(free=FREE, **kw):
        return gp.tune(m, 65536, free=free, want_cache=False, plugin=True, free_source="room", **kw)

    # --- the planner (gguf_plan.tune) ---
    base = tu(ub=4096)
    over = base.get("ub_over") or {}
    check(over.get("over_mib", 0) > 0 and over.get("fit") == 2048 and not over.get("draft_mib") and "ub_fit" not in base,
          f"f16 KV, -ub 4096, 8 GB card: over-full without the block, -ub 2048 fits with it, no draft, no lowering offer ({over})")
    # the boundary (note 2): the smallest free memory (bytes) at which -ub 4096 is no longer over-full = weights + KV + compute + reserve exactly (room + block == 0)
    lo, hi = FREE, FREE + 4096 * MiB
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if "ub_over" not in tu(free=mid, ub=4096) else (mid + 1, hi)
    need = lo
    t_zero = tu(free=need, ub=4096)
    check(need > FREE and "ub_over" not in t_zero and t_zero.get("ub_fit") == 2048,
          f"zero slack without the block (room + block == 0) is the lowering case (-ub 2048 offered), not over-full ({t_zero.get('ub_over')}, {t_zero.get('ub_fit')})")
    check(math.ceil((need - FREE) / MiB) == over.get("over_mib"), f"the reported overage is the ceil of the real one ({(need - FREE) / MiB:.3f} MiB -> {over.get('over_mib')})")
    check((tu(free=need - 3 * MiB, ub=4096).get("ub_over") or {}).get("over_mib") == 3, "exactly 3 MiB over says 3, not 4")
    check((tu(free=need - 1, ub=4096).get("ub_over") or {}).get("over_mib") == 1, "1 byte over says 1 MiB")
    # the MTP draft (notes 3, 5): counted in the overage and named
    om = tu(ub=4096, mtp=True).get("ub_over") or {}
    check(om.get("draft_mib", 0) > 0 and abs(om.get("over_mib", 0) - (over["over_mib"] + om["draft_mib"])) <= 1,
          f"MTP on: the draft ({om.get('draft_mib')} MiB) is in the overage ({om.get('over_mib')} = {over['over_mib']} + draft, +-1 for rounding)")
    # ub_fit counts the draft (note 5): with the cap case (q8_0 KV) and MTP on, the offered -ub leaves positive room with the draft counted
    tq = tu(ub=4096, kv_q8=True, mtp=True)
    fit = tq.get("ub_fit") or (tq.get("ub_over") or {}).get("fit")
    ok_fit = fit is not None and tu(ub=fit, kv_q8=True, mtp=True)["room_mib"] > 0
    check(ok_fit, f"q8_0 KV + MTP: the -ub offered ({fit}) really fits with the draft counted")
    check("ub_over" not in tu(ub=None) and "ub_fit" not in tu(ub=None), "auto -ub (none asked): neither the over-full nor the lowering result")

    # what the draft is called (DeepSeek 3a8fce84 note 3): your -md draft model is not "the MTP draft"
    spec = {"path": m, "ngl": None, "kv": False, "ub": None, "weights_only": False}
    names = [(tu(ub=4096, **kw).get("ub_over") or {}).get("draft_what") for kw in (dict(mtp=True), dict(draft_model=spec), dict(mtp=True, draft_model=spec))]
    check(names == ["the MTP draft", "the draft model", "the MTP draft and the draft model"], f"the draft is named for what it is ({names})")

    # --- the launcher (dry runs on the fake Linux machine, 8 GB card) ---
    def run(opts):
        r = lp.run_case("linux", ["--ram", "24", "--ctx", "65536", "--always-plugin"] + opts, [], m, t)
        return r["rc"], r["stdout"] + r["stderr"]

    rc, out = run(["--ub=4096"])
    check(rc == 0 and OVER in out and "about 428 MiB more" in out and "-ub 2048 fits with the block" in out and "Kept as asked" in out and "MTP draft" not in out
          and "--fast=kv leaves room" in out and " -ub 4096" in out, "launcher: over-full -ub 4096 warned, kept, names --fast=kv (f16 KV), no draft clause")
    rc, out = run(["--ub=4096", "--exact"])
    check(rc == 0 and OVER in out and " -ub 4096" in out and "using -ub" not in out, "--exact: the over-full warning is still printed and -ub 4096 kept")
    rc, out = run(["--ub=4096", "--cpu-only"])
    check(OVER not in out and LOWER not in out, "--cpu-only: no GPU warning")
    rc, out = run([])
    check(rc == 0 and OVER not in out and LOWER not in out, "auto -ub: no warning")
    rc, out = run(["--ub=4096", "--fast=kv"])
    check(OVER not in out and LOWER in out and "using -ub 2048" in out, "q8_0 KV: not over-full; the block lowering applies (LAUNCHER-1378)")
    # the draft clause, through the launcher: tune as the launcher calls it, with MTP on (the synthetic header has no MTP head, so --mtp itself stops the dry run)
    real = gp.tune
    gp.tune = lambda *a, **k: real(*a, **dict(k, mtp=True))
    try:
        rc, out = run(["--ub=4096"])
    finally:
        gp.tune = real
    check(OVER in out and "the MTP draft (" in out, "MTP draft counted: the warning names it")
    # a looped model (LAUNCHER-1378: its -ub rules stay; warning only, never lowered)
    mc = lp.mc
    lm = mc.loop_meta
    mc.loop_meta = lambda path: ("inkling2_loop", 24, 6, 18, 3, 24)
    try:
        rc, out = run(["--ub=4096", "--fast=kv"])
        rc2, out2 = run(["--ub=4096"])
    finally:
        mc.loop_meta = lm
    check(rc == 0 and "using -ub 2048" not in out and "-ub 2048 fits (a looped model keeps its own -ub rules, so it is not changed here)" in out
          and "micro-batch -ub 4096" in out, "looped model, q8_0 KV: no room for the block is a warning only; -ub 4096 kept")
    check(rc2 == 0 and OVER in out2 and "using -ub" not in out2 and "micro-batch -ub 4096" in out2, "looped model, f16 KV: the over-full warning, -ub 4096 kept")
    # your own KV types (DeepSeek 3a8fce84 notes 1 and 3): the MoE plan sizes them as given, and --fast=kv is never offered over them (it does nothing for q8_0
    # and would make q4_0 bigger). 128k context: every case is over-full at -ub 4096 on the 8 GB card, so the warning (and its advice) is printed for each
    real = gp.tune
    seen = []
    gp.tune = lambda *a, **k: (seen.append(k.get("kv_q8")), real(*a, **k))[1]
    try:
        res = {}
        for name, ex in (("f16", []), ("q8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]), ("q4_0", ["-ctk", "q4_0", "-ctv", "q4_0"]), ("q8_0/q4_0", ["-ctk", "q8_0", "-ctv", "q4_0"])):
            seen.clear()
            r = lp.run_case("linux", ["--ram", "24", "--ctx", "131072", "--always-plugin", "--ub=4096"], ex, m, t)
            res[name] = (r["rc"], r["stdout"] + r["stderr"], seen[0] if seen else None)
    finally:
        gp.tune = real
    check(res["f16"][0] == 0 and OVER in res["f16"][1] and "--fast=kv leaves room" in res["f16"][1] and res["f16"][2] is False,
          "f16 KV the launcher chose: planned as f16, the warning offers --fast=kv")
    for name, want in (("q8_0", True), ("q4_0", "q4_0"), ("q8_0/q4_0", ("q8_0", "q4_0"))):
        rc, out, kv = res[name]
        check(rc == 0 and OVER in out and "--fast=kv" not in out and "KV cache stays f16" not in out and kv == want,
              f"your own {name} KV: planned as {want!r} (got {kv!r}), no --fast=kv advice and no 'stays f16' hint")
    o16 = int(res["f16"][1].split("are about ")[1].split(" MiB")[0]); o8 = int(res["q8_0"][1].split("are about ")[1].split(" MiB")[0])
    o4 = int(res["q4_0"][1].split("are about ")[1].split(" MiB")[0]); om = int(res["q8_0/q4_0"][1].split("are about ")[1].split(" MiB")[0])
    check(o16 > o8 > om > o4, f"the overage follows the KV type you set: f16 {o16} > q8_0 {o8} > K q8_0 / V q4_0 {om} > q4_0 {o4} MiB")
sys.exit(1 if fails else 0)
# ==== end: ub_over_test ====
# ==== case: ub_scale_test ====
#!/usr/bin/env python3
"""LAUNCHER-1784 (main 12-26): a plan at a -ub with no load of its own, but with this engine's own load of the model at another -ub, scales that figure by the
-ub ratio (+10 %, a forecast) before it takes the other engine's figure or a table measured on another model. The PC's case (RX 9070 XT, Qwen3.6-35B-A3B,
64k, f16, 12-26): the plugin measured 550.1 MiB at -ub 2048 and 1129 at 4096, but the first start at -ub 4096 planned with the table's 4660 MiB (a Flash-Next
figure) and kept 30 expert layers on the CPU where its own figure gave 23. No GPU, no download: a synthetic MoE header (tests/launch_plan_test.py)."""
import atexit, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan  # noqa: E402
import launch_plan_test as lpt  # noqa: E402

TMP = tempfile.mkdtemp(prefix="ub_scale_test_")
atexit.register(shutil.rmtree, TMP, True)
MODEL = os.path.join(TMP, "synthetic-moe.gguf")
lpt.make_synthetic_model(MODEL)
GIB = 2**30
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def comp(t):
    return next(r for r in t["inputs"] if r["setting"] == "gpu_compute_mib")


orig = gguf_plan.model_shape
gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 2048, 256, 8)       # a shape we never measured: the PC's file planned from the Flash-Next table
base = dict(free=14 * GIB, want_cache=False, llama_build=13565, ub=4096)
try:
    table = gguf_plan.tune(MODEL, 65536, **base)
    check(comp(table)["source"] == "constant" and "scaled" not in comp(table)["why"], f"nothing recorded: a table still ({comp(table)['value']} MiB) (fallback 3, unchanged here)")

    rec = {"buffers": {2048: {"compute_mib": 550.1}}}
    t = gguf_plan.tune(MODEL, 65536, measured=rec, **base)
    want = 550.1 * 2 * gguf_plan.SCALE_MARGIN
    check(abs(comp(t)["value"] - round(want)) <= 1 and comp(t)["source"] == "forecast" and "scaled from this engine's own load" in comp(t)["why"] and "-ub 2048" in comp(t)["why"],
          f"the plugin's own 550.1 MiB at -ub 2048 -> -ub 4096: 550.1 x 2 + 10 % = {want:.0f} MiB, a forecast, said ({comp(t)['value']}: {comp(t)['why'][:90]})")
    check(want >= 1129 and comp(t)["value"] < comp(table)["value"], f"it covers the PC's measured 1129 MiB at -ub 4096 and is under the table's {comp(table)['value']} (the PC's table figure was 4660)")
    check(t["n_cpu_moe"] < table["n_cpu_moe"], f"fewer CPU expert layers than with the table ({t['n_cpu_moe']} < {table['n_cpu_moe']})")

    tw = gguf_plan.tune(MODEL, 65536, measured=dict(rec, twin=True), **base)
    check(abs(comp(tw)["value"] - round(550.1 * 2)) <= 1 and "no margin" in comp(tw)["why"], f"the floor's twin: scaled without the margin, the strict side ({comp(tw)['value']})")
    check(tw["n_cpu_moe"] <= t["n_cpu_moe"], f"the twin keeps no more CPU layers than the real plan ({tw['n_cpu_moe']} <= {t['n_cpu_moe']})")

    own = gguf_plan.tune(MODEL, 65536, measured={"buffers": {2048: {"compute_mib": 550.1}, 4096: {"compute_mib": 1129.0}}}, **base)
    check(comp(own)["value"] == 1129 and comp(own)["source"] == "measured", f"a load at -ub 4096 itself beats the scaled figure ({comp(own)['value']})")

    # order: this engine's own load at another -ub (1) beats the other engine's figure + margin at this -ub (2)
    bor = {"buffers": {2048: {"compute_mib": 954.1},
                       4096: {"compute_mib": 1129.0 + 450.0, "buffer_engine": "plugin", "buffer_forecast": {"engine": "plugin", "raw_mib": 1129.0, "margin_mib": 450.0}}}}
    sb = gguf_plan.tune(MODEL, 65536, measured=bor, plugin=False, stock_row_ok=True, **base)
    want_s = 954.1 * 2 * gguf_plan.SCALE_MARGIN
    check(abs(comp(sb)["value"] - round(want_s)) <= 1 and "scaled from this engine's own load" in comp(sb)["why"],
          f"plain llama-server: its own 954.1 MiB at -ub 2048 scaled ({want_s:.0f}) beats the plugin's 1129 + 450 at -ub 4096 ({comp(sb)['value']})")
    nob = gguf_plan.tune(MODEL, 65536, measured={"buffers": {4096: bor["buffers"][4096]}}, plugin=False, stock_row_ok=True, **base)
    check(comp(nob)["value"] == 1579 and comp(nob)["source"] == "forecast" and "margin" in comp(nob)["why"], f"with no own load at any -ub: the other engine's figure + margin ({comp(nob)['value']})")

    # critic 7bd1c042 F4: off a measured shape, a figure from a LARGER -ub is used as it is, never scaled down (a fixed part can make it too small)
    gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 4096, 256, 8)      # a shape we never measured
    dn = gguf_plan.tune(MODEL, 65536, measured={"buffers": {4096: {"compute_mib": 1129.0}}}, **dict(base, ub=2048))
    gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 2048, 256, 8)
    check(comp(dn)["value"] == 1129 and "not scaled down" in comp(dn)["why"] and "NOT measured for this model's shape" in comp(dn)["why"],
          f"-ub 2048 with only an own load at 4096 (1129): 1129 as it is, said ({comp(dn)['value']}: {comp(dn)['why'][:110]})")
    # borrowed, other-build and other-KV figures at another -ub are not this engine's own load: they are not scaled
    for k, v in (("buffer_engine", "plugin"), ("from_build", {"build": "abcdef12", "margin_mib": 256, "raw_mib": 500}), ("from_kv", {"kv": "q8_0", "margin_mib": 128, "raw_mib": 500})):
        x = gguf_plan.tune(MODEL, 65536, measured={"buffers": {2048: {"compute_mib": 600.0, k: v}}}, **base)
        check("scaled from this engine's own load" not in comp(x)["why"], f"a {k} figure at another -ub is not scaled ({comp(x)['value']})")

    # option z (main 12-26): with nothing recorded the table is the last resort and says so; the first real load is used from the next start
    gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 4096, 256, 8)      # a shape with no table of its own (as tests/compute_shape_test.py)
    other = gguf_plan.tune(MODEL, 65536, **base)
    gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 2048, 256, 8)
    check(comp(other)["why"].startswith("compute buffer at -ub 4096: " + gguf_plan.COMPUTE_TABLE_LABEL), f"the first start of an unmeasured shape: another model's table, labelled ({comp(other)['why'][:120]})")
    # the launcher's start line itself, once per start (critic 7bd1c042 F2, F8): every case of the synthetic set that plans from the table says it exactly once
    gguf_plan.model_shape = orig
    lines = {}
    for name, opts, extra in [c for c in lpt.CASES if c[0] in ("plain_ram12", "vram2_margin", "ctx_256k")]:
        r = lpt.run_case("linux", opts, extra, MODEL, TMP)
        lines[name] = [l for l in (r["stdout"] + r["stderr"]).splitlines() if l.startswith("njae: compute buffer ") and gguf_plan.COMPUTE_TABLE_LABEL in l]
    check(all(len(v) == 1 for v in lines.values()), f"the table start line, once per start ({ {k: len(v) for k, v in lines.items()} })")
    gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 2048, 256, 8)
    second = gguf_plan.tune(MODEL, 65536, measured={"buffers": {4096: {"compute_mib": 1129.0}}}, **base)
    check(comp(second)["value"] == 1129 and comp(second)["source"] == "measured" and gguf_plan.COMPUTE_TABLE_LABEL not in comp(second)["why"],
          f"the second start: the load recorded at the first start, not the table ({comp(second)['value']})")

    leg = gguf_plan.tune(MODEL, 65536, measured={"buffers": {2048: {"compute_mib": 550.1, "buffer_legacy": True}}}, **base)
    check("scaled from this engine's own load" not in comp(leg)["why"], "a record from before the engines were kept apart is not scaled")
    old = gguf_plan.tune(MODEL, 65536, measured=rec, **dict(base, llama_build=11966))
    check("scaled from this engine's own load" not in comp(old)["why"], "an older llama.cpp build: no scaling (as LAUNCHER-1382)")
finally:
    gguf_plan.model_shape = orig

print(f"{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
# ==== end: ub_scale_test ====
# ==== case: win_memcap_test ====
#!/usr/bin/env python3
"""WINDOWS-082: tools/windows_test.ps1 caps llama-server's memory with a job object and refuses a model bigger than the cap. PowerShell is not available on
the Linux CI, so this checks the script's text against the launcher's rule (mem_cap: RAM minus max(4 GiB, 12.5 %)) and that the pieces are all there; the
Windows workflow runs the script itself (it prints "job memory limit ... read back").
   python3 tests/win_memcap_test.py"""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc
bad = 0
def check(ok, what):
    global bad
    print(("  ok   " if ok else "  FAIL ") + what)
    bad += 0 if ok else 1
ps = open(os.path.join(HERE, "tools", "windows_test.ps1"), encoding="utf-8").read()
check("$ramBytes - [math]::Max(4GB, 0.125 * $ramBytes)" in ps, "the cap formula is RAM minus max(4 GiB, 12.5 %)")
os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
mc.mem_total = lambda: 32 * 2**30
check(abs(mc.mem_cap() - 28 * 2**30) < 1, f"...and the launcher's rule gives the same 28 GiB on a 32 GiB PC ({mc.mem_cap() / 2**30:.1f})")
check("MOE_CACHE_MAX_RAM_GB" in ps, "NJAE_MAX_RAM_GB overrides it, as in the launcher")
check("0x2000 | 0x200" in ps and "JobMemoryLimit" in ps and "AssignProcessToJobObject" in ps, "job object: KILL_ON_JOB_CLOSE + JOB_MEMORY, process assigned")
check("QueryInformationJobObject" in ps and "read back" in ps, "the limit is read back and printed")
check(re.search(r"\$modelBytes -gt \$capBytes -and -not \$AllowBigModel", ps) is not None and "throw" in ps, "a model bigger than the cap is refused unless -AllowBigModel")
check("[double]$MemLimitGB = 0" in ps and "[switch]$AllowBigModel" in ps, "parameters -MemLimitGB and -AllowBigModel exist")
check(ps.count("@\"") == 1 and re.search(r'^"@', ps, re.M) is not None, "the C# here-string is closed at the start of a line")
# WINDOWS-838: the header no longer calls the script an untested port; on a GPU build of llama.cpp the job limit (it counts GPU memory and broke Vulkan) is off unless asked for
check("UNTESTED" not in ps.splitlines()[0], "WINDOWS-838: the header does not call the script an UNTESTED port")
check("$jobBytes = $capBytes; if ($gpuBuild -and -not $explicitCap) { $jobBytes = 0 }" in ps and "vulkan|cuda|hip|sycl" in ps, "WINDOWS-838: a GPU build gets no job limit unless a cap was asked for")
check("[MoeJob]::Assign($p.Handle, [uint64]$jobBytes" in ps and ps.count("$capBytes -gt 0") == 1, "WINDOWS-838: the job object uses the job figure; the oversize-model refusal keeps the cap")
print("win_memcap_test:", "all passed" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
# ==== end: win_memcap_test ====
# ==== case: zero_free_test ====
#!/usr/bin/env python3
"""LAUNCHER-1514 F2': a card that lists 0 MiB free is said as "0 MiB free", and a dense plan leaves the placement to llama.cpp's --fit (real launcher dry run on a fake machine)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("tests", "planner", "bin"):
    sys.path.insert(0, os.path.join(HERE, d))
fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)

# 9. LAUNCHER-1514 F2': a card that lists 0 MiB free is said as "0 MiB free", and the dense plan leaves the placement to --fit (real launcher dry run, fake machine)
import io, re, struct, contextlib
import sparsefile
import launch_plan_test as lp   # noqa: E402
import moe_cache as mc          # noqa: E402
_ds = open(os.path.join(HERE, "tests", "dense_share_test.py")).read().split("\n")
_ns = dict(struct=struct, sparsefile=sparsefile, GIB=2**30)
exec("\n".join(_ds[22:44]), _ns)            # make_dense(path): a 24-layer dense GGUF header
lp.MACHINES["linux0"] = dict(lp.MACHINES["linux"], free_vram=0, listing=lp.LINUX_LIST.replace("7600 MiB free", "0 MiB free"))
with tempfile.TemporaryDirectory() as _t:
    _m = os.path.join(_t, "dense", "dense-7b-Q4.gguf"); os.makedirs(os.path.dirname(_m)); _ns["make_dense"](_m)
    _old = mc.other_llama_servers
    mc.other_llama_servers = lambda: []
    try:
        _r = lp.run_case("linux0", ["--ram", "12"], [], _m, _t)
    finally:
        mc.other_llama_servers = _old
_o = _r["stdout"] + _r["stderr"]
check("reports 0 MiB free of 8188 MiB right now: no usable memory figure to plan with" in _o, "0 MiB free: the message says the card reports 0 MiB free")
_cmd = [l for l in _o.split("\n") if re.search(r"llama-server\S* -m ", l)]
check(bool(_cmd) and " -ngl " not in _cmd[0] and " -ot " not in _cmd[0], "0 MiB free, dense: the command has no -ngl and no -ot (llama.cpp's --fit places the layers)")
check("llama.cpp's --fit places the layers" in _o, "0 MiB free, dense: the plan says --fit places the layers")
check("no GPU found" not in _o and "the GPU reports no free memory right now (0 bytes free)" in _o, "0 MiB free, dense: the FFN line says 0 free, never 'no GPU found'")

# a card WITH free memory whose memory the vision projector + headroom takes: the line says so, never "0 bytes free"
import types as _ty
class _Gpu:
    def free_vram_bytes(self): return 1 * 2**30
_A = _ty.SimpleNamespace(vram=None, gpu_margin=None, no_ffn_ram=False)
_buf = io.StringIO()
with tempfile.TemporaryDirectory() as _t2:
    _m2 = os.path.join(_t2, "dense-7b-Q4.gguf"); _ns["make_dense"](_m2)
    with contextlib.redirect_stdout(_buf):
        _res = mc.dense_ffn_override(_A, _m2, 8192, False, None, _Gpu(), [], mm_bytes=int(1.5 * 2**30))
_b = _buf.getvalue()
check(_res is None and "is all taken by the vision projector and its headroom" in _b and "1024 MiB" in _b and "0 bytes free" not in _b, "a vision projector takes all the free memory: the line says so (%s)" % _b.strip()[-160:])

print("\nzero free VRAM checks: " + ("FAILED: " + "; ".join(fails) if fails else "all passed"))
sys.exit(1 if fails else 0)
# ==== end: zero_free_test ====
# ==== case: slot_prune_test ====
#!/usr/bin/env python3
"""LAUNCHER-1429 #13: slot saves of OTHER model tags older than 30 days are deleted at start (one line per file + a total); the current tag's saves, new files, anything
that is a symlink or points out of the folder, and a --slot-save-path outside the launcher's cache are never touched; --exact and NJAE_SLOT_SAVE_DAYS=0 turn it off."""
import importlib.util, os, sys, tempfile, time
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("mc", os.path.join(R, "bin", "moe_cache.py")); mc = importlib.util.module_from_spec(sp); sp.loader.exec_module(mc)
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
def mk(d, name, days_old, size=1000):
    f = os.path.join(d, name); open(f, "wb").write(b"x" * size)
    t = time.time() - days_old * 86400; os.utime(f, (t, t)); return f
T = tempfile.mkdtemp(); D = os.path.join(T, "slots"); os.makedirs(D); OUT = os.path.join(T, "outside"); os.makedirs(OUT)
old = mk(D, "other-aaa-s0.bin", 40); oldnew = mk(D, "other-aaa-s1.new.bin", 40); new = mk(D, "other-bbb-s0.bin", 5)
cur = mk(D, "cur-xyz-s0.bin", 90); cur_new = mk(D, "cur-xyz-s2.new.bin", 90); notsave = mk(D, "notes.txt", 90)
victim = mk(OUT, "victim-s0.bin", 90); os.symlink(victim, os.path.join(D, "link-s0.bin"))
odir = os.path.join(OUT, "dir-s0.bin"); os.makedirs(odir); os.symlink(odir, os.path.join(D, "dirlink-s0.bin"))
lines = []
n, freed = mc.prune_old_slot_saves(D, "cur-xyz", days=30, emit=lines.append)
check(not os.path.exists(old) and not os.path.exists(oldnew), "old files of another tag removed")
check(os.path.exists(new), "new file of another tag kept")
check(os.path.exists(cur) and os.path.exists(cur_new), "current tag kept, however old")
check(os.path.exists(notsave), "a file that is not a slot save kept")
check(os.path.exists(victim) and os.path.islink(os.path.join(D, "link-s0.bin")) and os.path.isdir(odir), "symlink out of the folder refused: target and link untouched")
check(n == 2 and freed == 2000, f"count {n}, bytes {freed}")
check(sum("deleted other-aaa-s0.bin" in l and "1 KiB" not in l and "40 days" in l for l in lines) == 1 and any("2 file(s)" in l for l in lines), "one line per file (name, size, age) and a total")
check(sum("left alone" in l for l in lines) == 2, "the two refused links are named")
# a link whose real path is inside the folder is still a link: refused
mk(D, "real-s9.bin", 90); os.symlink(os.path.join(D, "real-s9.bin"), os.path.join(D, "alias-s9.bin"))
mc.prune_old_slot_saves(D, "cur-xyz", days=30, emit=lambda m: None)
check(os.path.islink(os.path.join(D, "alias-s9.bin")), "a symlink inside the folder is not followed")
# off switches
mk(D, "other-ccc-s0.bin", 99)
os.environ["MOE_CACHE_SLOT_SAVE_DAYS"] = "0"
check(mc.prune_old_slot_saves(D, "cur-xyz", emit=lambda m: None) == (0, 0) and os.path.exists(os.path.join(D, "other-ccc-s0.bin")), "NJAE_SLOT_SAVE_DAYS=0 turns it off")
os.environ["MOE_CACHE_SLOT_SAVE_DAYS"] = "100"
check(mc.prune_old_slot_saves(D, "cur-xyz", emit=lambda m: None)[0] == 0, "NJAE_SLOT_SAVE_DAYS=100: a 99-day file stays")
os.environ["MOE_CACHE_SLOT_SAVE_DAYS"] = "50"
check(mc.prune_old_slot_saves(D, "cur-xyz", emit=lambda m: None)[0] >= 1 and not os.path.exists(os.path.join(D, "other-ccc-s0.bin")), "NJAE_SLOT_SAVE_DAYS=50 changes the days")
del os.environ["MOE_CACHE_SLOT_SAVE_DAYS"]
check(mc.slot_save_days() == 30, "default is 30 days")
# wiring: only the folder the launcher chose itself, never under --exact (the launch path itself is run in slot_prune_launch_test.py)
src = launcher_src.read_launcher_src()
i = src.index("prune_old_slot_saves(slotdir")
check("not a.exact" in src[i - 300:i] and "SLOT_DIR_OURS[0] == slotdir" in src[i - 300:i], "the call is skipped under --exact and for any folder the user gave")
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
# ==== end: slot_prune_test ====
# ==== case: plan_check_test ====
#!/usr/bin/env python3
"""tools/plan_check.py and conversation_bench_pair.sh --plan-check (test-fixes 2026-11-17): two arms must run the same plan apart from what they declare. Fake launchers that print
a recorded plan (tests/plan_check_linux_stock.txt = a real laptop --dry-run of 2026-11-17); no model, no server.
   python3 tests/plan_check_test.py"""
import os, shutil, socket, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import plan_check as pc
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

REAL = open(os.path.join(HERE, "tests", "plan_check_linux_stock.txt"), encoding="utf-8").read()
p = pc.parse_plan(REAL)
check((p["engine"], p["load_mode"], p["ub"], p["n_cpu_moe"], p["ngl"], p["ctx"], p["cache_ram"]) == ("stock", "none", "2048", "999", "99", "65536", "2048"), "parses the real laptop plan: stock engine, --load-mode none, -ub 2048, --n-cpu-moe 999")
check(p["gpu_cache_gib"] == 2.34 and p["moe_cache_gib"] is None and p["np"] == "default", "GPU expert cache 2.34 GiB (VRAM, not host RAM); -np not given = default")
plug = REAL.replace("env GGML_OP_OFFLOAD_MIN_BATCH=512", "env GGML_BACKEND_PATH=/path/to/plugin.so GGML_OP_OFFLOAD_MIN_BATCH=512").replace("-fa on", "-fa on -np 1")
q = pc.parse_plan(plug)
check(q["engine"] == "plugin" and q["load_method"] == "path" and q["np"] == "1", "plugin text (GGML_BACKEND_PATH in the command line) -> engine plugin, method path, -np 1")
# ENGINE-1863 round 3 (critic de6b9feb F1): path mode with the exit library on LD_PRELOAD (an NVIDIA machine) is still path; preload stays preload
qx = pc.parse_plan(plug.replace("env GGML_BACKEND_PATH=", "env LD_PRELOAD=/k/build/libmoe-cache-exit.so GGML_BACKEND_PATH="))
check(qx["engine"] == "plugin" and qx["load_method"] == "path", "path mode with the exit library on LD_PRELOAD -> method path, not preload")
qp = pc.parse_plan(plug.replace("env GGML_BACKEND_PATH=/path/to/plugin.so", "env LD_PRELOAD=/k/build/libggml-moe-cache.so:/k/build/libmoe-cache-exit.so MOE_CACHE_PRELOAD=1"))
check(qp["engine"] == "plugin" and qp["load_method"] == "preload", "preload mode (plugin and exit library on LD_PRELOAD) -> method preload")
probs, notes = pc.compare(p, q, set())
check(any(x.startswith("engine:") for x in probs) and any(x.startswith("np:") for x in probs), "engine path and -np differences are FAILs when not declared")
probs, notes = pc.compare(p, q, {"engine", "np"})
check(not probs and len(notes) >= 2, "declared differences are notes")
r = pc.parse_plan(REAL.replace("--load-mode none", "--load-mode mmap"))
check(any(x.startswith("load_mode:") for x in pc.compare(p, r, set())[0]), "--load-mode difference is a FAIL")
check(pc.compare(p, pc.parse_plan(REAL.replace("--cache-ram 2048", "--cache-ram 512")), set())[0] == [], "--cache-ram follows free memory: a note, not a FAIL")
check(not pc.parse_plan("nothing")["has_server_line"], "no server line = nothing to compare")

# the plan as data: real laptop plugin plans (--plan-json, Qwen3-30B-A3B Q4_K_M, --ram 4, --always-plugin; paths replaced), preload and path form
import json
PRE = json.load(open(os.path.join(HERE, "tests", "plan_check_plugin_preload.json"))); PATH = json.load(open(os.path.join(HERE, "tests", "plan_check_plugin_path.json")))
jp, jh = pc.parse_json_plan(PRE), pc.parse_json_plan(PATH)
check((jp["engine"], jp["load_method"], jh["load_method"], jp["ub"], jp["n_cpu_moe"], jp["load_mode"], jp["fa"], jp["cpu_mask"]) == ("plugin", "preload", "path", "2048", "38", "mmap", "on", "0x555"), "plugin plan from --plan-json: engine plugin, preload vs path, -ub 2048, --n-cpu-moe 38, -fa on, -C 0x555")
check("MOE_CACHE_EXEC_ECORES=4" in jp["env"] and "PROFILE" not in jp["env"] and "GGUF" not in jp["env"] and jp["moe_cache_gib"] is None, "speed env is listed (NJAE_EXEC_ECORES), path env (PROFILE, GGUF) is not")
check(any(x.startswith("load_method:") for x in pc.compare(jp, jh, set())[0]) and pc.compare(jp, jh, {"load_method"})[0] == [], "preload vs path is a FAIL unless declared")
def with_args(d, extra, env=()):
    d = json.loads(json.dumps(d)); d["argv"] += extra; d["env"] += [list(e) for e in env]; return d
check(pc.parse_json_plan(with_args(PRE, ["--cache-type-k", "q8_0"]))["kv"] == "q8_0/f16", "long flag --cache-type-k is read as -ctk")
for flag, val, key in [("--ctx-size", "32768", "ctx"), ("--ubatch-size", "512", "ub"), ("--batch-size", "512", "batch"), ("--n-gpu-layers", "20", "ngl"), ("--threads", "6", "threads"), ("-ot", "x=CPU", "ot"), ("--flash-attn", "off", "fa"), ("-C", "0xff", "cpu_mask"), ("--no-mmap", None, "no_mmap"), ("--mlock", None, "mlock")]:
    q = pc.parse_json_plan(with_args(PRE, [flag] + ([val] if val else [])))
    check(q[key] != jp[key] and any(x.startswith(key + ":") for x in pc.compare(jp, q, set())[0]), "%s changes %s: HARD FAIL" % (flag, key))
check(any(x.startswith("env:") for x in pc.compare(jp, pc.parse_json_plan(with_args(PRE, [], [("GGML_OP_OFFLOAD_MIN_BATCH", "512")])), set())[0]), "GGML_OP_OFFLOAD_MIN_BATCH differs: FAIL")
check(pc.compare(jp, pc.parse_json_plan(with_args(PRE, [], [("MOE_CACHE_LOG", "1"), ("MOE_CACHE_RECORD", "x")])), set())[0] == [], "MOE_CACHE log/record env does not count")
check(pc.compare(jp, pc.parse_json_plan(PRE, [("GGML_VK_X", "1")]), set())[0] != [], "an arm's own --env words (GGML_VK_*) are compared")
check(any(x.startswith("fa:") for x in pc.compare({"fa": "on"}, {"fa": "off"}, set())[0]), "fa is a HARD difference")

# fix-batch-1 2026-11-24: plugin off is the declared plan key `plugin` (MOE_CACHE_DISABLE=1 in the arm's env), not a loose env word
off = pc.parse_json_plan(PRE, [("MOE_CACHE_DISABLE", "1")])
check(jp["plugin"] == "on" and off["plugin"] == "off" and off["env"] == jp["env"], "NJAE_DISABLE=1 -> plugin off, and it is not also an env difference")
check([x.split(":")[0] for x in pc.compare(jp, off, set())[0]] == ["plugin"], "plugin on vs off is a FAIL when not declared")
check(pc.compare(jp, off, {"plugin"})[0] == [] and any(x.startswith("plugin:") for x in pc.compare(jp, off, {"plugin"})[1]), "declared with --allow plugin: a note")
check(pc.parse_json_plan(PRE, [("MOE_CACHE_DISABLE", "0")])["plugin"] == "on", "NJAE_DISABLE=0 is plugin on")

tmp = tempfile.mkdtemp()
FAKE = ('import sys, os, json\na = sys.argv[1:]\nsep = a.index("--") if "--" in a else len(a)\nhere = os.path.dirname(__file__)\n'
        'if "--dry-run" in a[sep:] or "--plan-json" in a[sep:]:\n    sys.exit(7)       # a flag after the separator goes to llama-server: the real launcher exits 1 (fixtures/plan/wrong_order)\n'
        'if "--plan-json" in a and os.path.exists(os.path.join(here, "..", "plan.json")):\n    d = json.load(open(os.path.join(here, "..", "plan.json"))); d["argv"] += a[sep + 1:]; print(json.dumps(d))\n'
        'elif "--plan-json" in a:\n    sys.exit(2)          # an old launcher: unrecognized arguments\n'
        'elif "--dry-run" in a:\n    print(open(os.path.join(here, "..", "plan.txt")).read())\n')
def root(name, text=None, js=None):
    d = os.path.join(tmp, name); os.makedirs(os.path.join(d, "bin"))
    if text is not None: open(os.path.join(d, "plan.txt"), "w").write(text)
    if js is not None: json.dump(js, open(os.path.join(d, "plan.json"), "w"))
    open(os.path.join(d, "bin", "moe_cache.py"), "w").write(FAKE)
    return d
RA, RB, RC = root("a", REAL), root("b", REAL), root("c", REAL.replace("--load-mode none", "--load-mode mmap"))      # old launchers: text fallback
JA, JB, JC = root("ja", js=PRE), root("jb", js=PRE), root("jc", js=PATH)
base = ["--model", "m.gguf", "--llama-server", "ls", "--ctx", "65536"]
check(pc.main(base + ["--root-a", RA, "--root-b", RB]) == 0, "old launcher (dry-run text fallback), same plan in both arms: OK")
check(pc.main(base + ["--root-a", RA, "--root-b", RC]) == 1, "load-mode differs and is not declared: FAIL (exit 1)")
check(pc.main(base + ["--root-a", RA, "--root-b", RC, "--allow", "load_mode"]) == 0, "load-mode declared with --allow: OK")
check(pc.main(base + ["--root-a", RA, "--root-b", RB, "--allow", "bogus"]) == 2, "unknown --allow key is refused")
check(pc.main(base + ["--root-a", RA, "--root-b", RB, "--args-a", "--n-cpu-moe 24 -- --alias x"]) == 0, "--dry-run is inserted BEFORE the -- separator (the fake launcher exits 7 otherwise)")
check(pc.main(base + ["--root-a", JA, "--root-b", JB]) == 0, "--plan-json launcher, same plan: OK")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-a", "--n-cpu-moe 24 -- --alias x"]) == 0, "--plan-json is inserted BEFORE the -- separator")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-b", "-- --cache-type-k q8_0"]) == 1, "--args-b \"-- --cache-type-k q8_0\" must FAIL (KV type differs)")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-b", "-- --cache-type-k q8_0", "--allow", "kv"]) == 0, "... and passes when kv is declared")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-b", "--no-ecores"]) == 0, "--args-b --no-ecores (value starting with --) is accepted")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-b=--no-ecores"]) == 0, "--args-b=--no-ecores form is accepted")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-a", "--no-ecores"]) == 0, "--args-a --no-ecores (value starting with --) is accepted")
check(pc.main(base + ["--root-a", JA, "--root-b", JB, "--args-a=--no-ecores"]) == 0, "--args-a=--no-ecores form is accepted")
check(pc.main(base + ["--root-a", JA, "--root-b", JC]) == 1 and pc.main(base + ["--root-a", JA, "--root-b", JC, "--allow", "load_method"]) == 0, "preload vs path launcher plans: FAIL unless declared")
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    pc.main(base + ["--root-a", JA, "--root-b", JB])
check("PRE-TUNE" in buf.getvalue(), "without a seed the output says plainly that the check is pre-tune")
buf = io.StringIO(); seed = os.path.join(tmp, "seed"); os.makedirs(seed)
with contextlib.redirect_stdout(buf):
    pc.main(base + ["--root-a", JA, "--root-b", JB, "--seed-a", seed, "--seed-b", seed])
check("TUNED plans" in buf.getvalue() and "PRE-TUNE" not in buf.getvalue(), "with the prepared caches as seeds the output says it checked the tuned plans")

if os.name != "nt" and shutil.which("bash"):
    out = os.path.join(tmp, "out")
    k = socket.socket(); k.bind(("127.0.0.1", 0)); free_port = k.getsockname()[1]; k.close()
    drv = ["bash", os.path.join(HERE, "tools", "conversation_bench_pair.sh"), "--out", out, "--model", os.path.join(tmp, "m.gguf"), "--llama-server", os.path.join(tmp, "ls"), "--ctx", "4096",
           "--no-evict", "--no-cool", "--plan-check", "--root-a", RA, "--root-b", RC, "--port", str(free_port)]
    open(os.path.join(tmp, "m.gguf"), "wb").write(b"x"); open(os.path.join(tmp, "ls"), "w").write("#!/bin/sh\n"); os.chmod(os.path.join(tmp, "ls"), 0o755)
    r = subprocess.run(drv, capture_output=True, text=True, timeout=120)
    check(r.returncode == 1 and "plan check (pre-tune) FAILED" in r.stdout and "nothing was run further" in r.stdout and "PLAN-FAIL load_mode" in r.stdout, "pair driver --plan-check stops before any arm when the plans differ")
    check(not any(f.startswith("server-") or f.startswith("cache-") for f in os.listdir(out)), "no arm directory was created")
    out2 = os.path.join(tmp, "out2")
    r = subprocess.run(drv + ["--out", out2, "--args-b", "--no-ecores"], capture_output=True, text=True, timeout=120)
    check(r.returncode == 1 and "PLAN-FAIL load_mode" in r.stdout and "expected one argument" not in r.stdout + r.stderr, "pair driver passes --args-b --no-ecores through to plan_check")
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % fails if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: plan_check_test ====
# ==== case: plan_file_test ====
#!/usr/bin/env python3
"""The plan file (bin/moe_cache_planfile.py): `server --dry-run --plan-file PATH` writes one JSON row per decided setting (value, source, reason), the sources are
the right ones for a few known cases (your flag = user, the stock path still shows its --n-cpu-moe), and the summary is printed. Same fake machines as launch_plan_test.py
(no model, no GPU). The 'commands unchanged' proof is launch_plan_test.py (golden) itself."""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launch_plan_test as lp   # noqa: E402


def row(rec, name):
    return next(r for r in rec["settings"] if r["setting"] == name)


import moe_cache_planfile as pf  # noqa: E402


def main():
    bad = 0
    def check(ok, what):
        nonlocal bad
        print(("  ok   " if ok else "  FAIL ") + what)
        bad += 0 if ok else 1
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "synthetic-moe.gguf")
        lp.make_synthetic_model(model)
        def plan(opts, extra=(), machine="linux"):
            path = os.path.join(tmp, "plan.json")
            if os.path.exists(path):
                os.unlink(path)
            r = lp.run_case(machine, opts + ["--plan-file", path], list(extra), model, tmp)
            return r, (json.load(open(path)) if os.path.exists(path) else None)
        # LAUNCHER-1312: the real Inkling command (server log 2026-11-28, chain30 c1271_trace_inkling): --n-cpu-moe 0 plus the planner's 13 layers by -ot
        ot = "blk\\.(0|1|2|3|4|5|6|18|19|20|21|22|23)\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
        check(pf.cpu_expert_layers(["llama-server", "--n-cpu-moe", "0", "-ot", ot]) == [0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21, 22, 23], "1312: the -ot rule is read as the real CPU expert layers (13)")
        check(pf.cpu_expert_layers(["llama-server", "--n-cpu-moe", "0"]) == [] and pf.cpu_expert_layers(["-ot", "exps=CPU"]) == [], "1312: no launcher -ot rule = no layers")
        _mini = os.environ.get("INKLING_MINI_GGUF", "/home/ibrum/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
        if os.path.exists(_mini):      # ENGINE-1639 rule 8: with the model file the layers come from the shared per-tensor helper
            _lay = list(range(14)) + list(range(18, 24))
            _rule = "blk\\.(" + "|".join(map(str, _lay)) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
            check(pf.cpu_expert_layers(["llama-server", "--n-cpu-moe", "0", "-ot", _rule], _mini) == _lay, "ENGINE-1639: the plan-file layers from the shared helper on the real Inkling-2-Mini file (20 layers)")
            check(pf.cpu_expert_layers(["llama-server", "-ot", "blk\\.(3|4)\\.ffn_down_exps\\.weight=CPU"], _mini) == [3, 4], "ENGINE-1639: a partial-type rule names only the layers it really touches")
        r, rec = plan(["--ram", "12"])
        check(rec is not None and rec["schema"] == 1 and rec["settings"], "a dry run with --plan-file writes the file")
        check(all(x["source"] in ("probe", "measured", "constant", "user", "llama") and x["why"] for x in rec["settings"]), "every row has a source and a reason")
        check("launch plan" in r["stdout"], "the summary is printed")
        r, rec = plan(["--ram", "12", "--n-cpu-moe", "20"])
        check(row(rec, "n_cpu_moe")["source"] == "user" and row(rec, "n_cpu_moe")["value"] == "20", "--n-cpu-moe is the user's")
        r, rec = plan(["--ram", "12"], ["-ub", "256"])
        check(row(rec, "ub")["source"] == "user" and row(rec, "ub")["value"] == "256", "-ub after -- is the user's")
        r, rec = plan(["--ram", "12", "--stock"])
        check(rec["engine"] == "stock" and row(rec, "n_cpu_moe")["value"] is not None, "the stock path shows its final --n-cpu-moe")
        r, rec = plan(["--ram", "12", "--ctx", "131072"])
        check(row(rec, "context")["source"] == "user" and row(rec, "kv_type")["value"] == "f16" and "owner 2026-12-03" in row(rec, "kv_type")["why"], "context from --ctx is the user's; the 128k KV type is f16 (LAUNCHER-1354), with the reason")
        r, rec = plan(["--ram", "12", "--stock"])
        check(row(rec, "engine")["source"] == "user", "--stock is the user's")
        r, rec = plan(["--ram", "12", "--leave-room"])
        check(row(rec, "threads")["source"] == "constant" and "leave-room" in row(rec, "threads")["why"], "--leave-room threads are labelled as --leave-room, not as pinning")
        r, rec = plan(["--ram", "12", "--mtp"])
        check(rec is None and r["rc"] not in (None, 0), "--mtp on a model without an MTP head stops, no plan file")
        r, rec = plan(["--ram", "12", "--ctx", "65536"], machine="win")
        check(row(rec, "ub")["source"] in ("probe", "user", "constant") and rec["engine"] in ("plugin", "stock"), "a Windows fake machine builds the file")
        # stubs for paths the fake machines do not reach: a stored auto-tune pick, the Windows commit check
        import types
        def stub(cmd, tune=None, changed=None, **kw):
            a = types.SimpleNamespace(stock=False, ub="auto", ctx=None, vram=None, ram=None, mtp=None, leave_room=False, dense_kv=False, lp_kv=False, fast=None, approx_spec=False)
            return types.SimpleNamespace(a=a, cmd=cmd, env=[], plan_env=[], argv_in=[], user_flags={}, user_extra=[], commit_changed=changed or {}, autotune=tune, tuned={"why": []},
                                         planner_info={"free_vram_GiB": 7.5}, ncmoe_user=None, engine="plugin", model="m.gguf", port=8080, ctx=8192, avail=None)
        base = ["llama-server", "--n-cpu-moe", "27", "-ub", "1024", "-c", "8192"]
        rec2 = pf.build(stub(base, {"changed": True, "state": "tuned", "picked": "ramlock"}))
        check(row(rec2, "n_cpu_moe")["source"] == "probe", "a ramlock pick does not make --n-cpu-moe 'measured'")
        rec2 = pf.build(stub(base, {"changed": True, "state": "cached", "picked": "ncmoe-2"}))
        check(row(rec2, "n_cpu_moe")["source"] == "measured", "an ncmoe pick makes --n-cpu-moe 'measured'")
        rec2 = pf.build(stub(base, None, {"ub": ("2048", "1024"), "n_cpu_moe": ("25", "27")}))
        check(row(rec2, "ub")["source"] == "probe" and "commit" in row(rec2, "ub")["why"] and "commit" in row(rec2, "n_cpu_moe")["why"], "a value the commit check changed says so")
        # LAUNCHER-1792 (critic 0a130ca9 F1): layers the floor set by its measured offset are not "your --n-cpu-moe", and the planner's input rows stay
        st_f = stub(["llama-server", "--n-cpu-moe", "45", "-ub", "4096", "-c", "65536"])
        st_f.ncmoe_user, st_f.ncmoe_floor = "45", 45
        st_f.tuned = {"why": [], "inputs": [{"setting": "gpu_weights_mib", "value": 1000, "source": "measured", "why": "w"}]}
        rec_f = pf.build(st_f)
        check(row(rec_f, "n_cpu_moe")["source"] == "constant" and "measured on our test PC" in row(rec_f, "n_cpu_moe")["why"] and "your --n-cpu-moe" not in row(rec_f, "n_cpu_moe")["why"],
              "1792: the floor's layer offset is labelled as the floor's, not yours")
        check(row(rec_f, "gpu_weights_mib") is not None, "1792: the planner's input rows stay with the floor's layer offset")
        st_u = stub(["llama-server", "--n-cpu-moe", "45", "-ub", "4096", "-c", "65536"])
        st_u.ncmoe_user = "45"
        check(row(pf.build(st_u), "n_cpu_moe")["source"] == "user", "1792: a typed --n-cpu-moe is still yours")
        # LAUNCHER-1152: the table and the control page's figures show the GPU memory the placement planned with (the room), not the driver's figure
        st = stub(base)
        st.a.plan_free_mib, st.a.plan_free_source = 13.66 * 1024, "room"
        st.planner_info = {"free_vram_GiB": 15.06}
        rec4 = pf.build(st)
        r4 = row(rec4, "free_gpu_gib")
        check(r4["value"] == 13.66 and "room figure" in r4["why"] and "15.06" in r4["why"] and r4["source"] == "probe", "1152: free_gpu_gib is the room figure, with the driver's named")
        st.a.plan_free_mib = 15.06 * 1024
        check(pf.planned_free_gib(st) is None and row(pf.build(st), "free_gpu_gib")["value"] == 15.06, "1152: figures that agree change nothing")
        st.a.plan_free_mib, st.a.plan_free_source = 13.66 * 1024, "nvidia-smi-free"
        # INKLING-1250 (critic d14a8412 m8): a model that FITS the RAM but keeps expert layers on the CPU (plugin_for_partial_offload, any model, looped or not: here a
        # non-looped Qwen-style command) no longer reads "does not fit the RAM"; a model that does not fit keeps the old text; the looped-switch reason is added only when set
        st5 = stub(base)
        st5.a.partial_offload = True
        e5 = row(pf.build(st5), "engine")["why"]
        check("fits the RAM this server may use, but some expert layers stay on the CPU" in e5 and "does not fit" not in e5 and "looped-model switch" not in e5,
              f"m8: a non-looped partial-offload plan names the real reason [{e5[:160]}]")
        st5.a.loop_check_why = "the headroom check failed: X"
        check("the looped-model switch to plain llama-server was not used: the headroom check failed" in row(pf.build(st5), "engine")["why"], "m8: a looped model adds the switch reason")
        check("does not fit the RAM" in row(pf.build(stub(base)), "engine")["why"], "m8: without partial offload (model bigger than RAM) the old text stays")
        check(pf.planned_free_gib(st) is None, "1152: a second driver reading that differs, with nothing taken off, is no override")
        st.mm_bytes = 600 * 2**20
        check(pf.planned_free_gib(st) == 13.66 and "vision projector or MTP head" in row(pf.build(st), "free_gpu_gib")["why"], "1152: a projector / MTP head file taken off is named")
        st.mm_bytes, st.a.plan_free_source = 0, "room"
        st.a.plan_free_mib, st.tuned = 13.66 * 1024, None
        check(pf.planned_free_gib(st) is None, "1152: no tuned placement, no override")
        n = lp.mc.LaunchPlan.numbers(types.SimpleNamespace(planner_info={"layers": 48, "n_cpu_moe": 40, "cache_GiB": 1, "cpu_experts_GiB": 1, "free_vram_GiB": 15.06, "experts": 1, "used": 1, "arch": "x"},
                                                          tuned={"ub": 512}, n_cpu_moe="46", ub="512", kv="f16", kv_q8=False, a=types.SimpleNamespace(plan_free_mib=13.66 * 1024, plan_free_source="room")))
        check(n["free_vram_GiB"] == 13.66, "1152: the control page's free VRAM is the planned figure")
        # LAUNCHER-1312 (critic): build() with the launcher's own -ot placement shows the real CPU layers, labelled probe / measured, never constant
        inkling = ["llama-server", "--n-cpu-moe", "0", "-ot", ot, "-ub", "128", "-c", "131072"]
        rec3 = pf.build(stub(inkling))
        r3 = row(rec3, "n_cpu_moe")
        check(r3["value"] == 13 and "0, 1, 2" not in r3["why"] and "18,19,20,21,22,23" in r3["why"] and r3["source"] == "probe", "1312: build() prints 13 CPU expert layers (layers listed) with source probe")
        check(row(pf.build(stub(inkling, {"changed": True, "state": "cached", "picked": "ncmoe-2"})), "n_cpu_moe")["source"] == "measured", "1312: a measured pick labels the -ot row measured")
        user_ot = stub(inkling); user_ot.user_extra = ["-ot", ot]
        check(row(pf.build(user_ot), "n_cpu_moe")["value"] == "0", "1312: the user's own -ot keeps the flag value (their placement, not ours)")
        own_ot = stub(inkling); own_ot.argv_in = ["--override-tensor", ot]
        check(row(pf.build(own_ot), "n_cpu_moe")["value"] == "0", "1312: a user -ot before -- keeps the flag value")
        path = os.path.join(tmp, "x", "p.json")
        check(pf.write(os.path.join(tmp, "y", "p.json"), {"bad": object()}) is False, "a value that cannot be written never raises")
        pf.write(path, rec2)
        pf.remove(path, rec2)
        check(not os.path.exists(path), "remove deletes the file this launcher wrote")
        pf.write(path, rec2)
        pf.remove(path, {"other": 1})
        check(os.path.exists(path), "remove keeps a file another launcher wrote")
        os.unlink(path)
        check(pf.write(path, {"schema": 1}) and json.load(open(path)) == {"schema": 1}, "write makes the folder and the file")
    print("plan file: all checks passed" if not bad else f"{bad} checks failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
# ==== end: plan_file_test ====
# ==== case: qwen4_test ====
#!/usr/bin/env python3
"""MODELS-1364 (Qwen4 and later Qwen4 sizes): the sampling card's label, a separate mtp-*.gguf head (found, passed with -md, counted in the memory plan),
the AMD checkpoint rule and the catalogue entries. Model-free: sparse GGUF headers. Standard library only."""
import contextlib, io, json, os, re, struct, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "bin"), os.path.join(HERE, "planner")]
import moe_cache as mc

fails = 0


def check(ok, what):
    global fails
    print(("ok    " if ok else "FAIL  ") + what)
    fails += 0 if ok else 1


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    def val(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, list):
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        return struct.pack("<I", 4) + struct.pack("<I", v)
    kv = [s(k) + val(v) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", size) + struct.pack("<IQ", 24, off))       # type 24 = I8: one byte per element
        off += size + (-size % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * (-len(head) % 32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + off)


def model(path, name, arch="qwen4exp", head=False, sidecar=False, width=2048, vocab=3):
    meta = {"general.architecture": arch, "general.name": name, f"{arch}.block_count": 4, f"{arch}.expert_count": 8, f"{arch}.embedding_length": width,
            "tokenizer.ggml.tokens": ["t"] * vocab}
    t = [] if sidecar else [("token_embd.weight", 64), ("per_layer_token_embd.weight", 4096), ("blk.0.ffn_up_exps.weight", 1024)]
    if head or sidecar:
        t.append(("blk.3.nextn.eh_proj.weight", 512))
    write_gguf(path, meta, t)
    return path


said = []
mc.say = lambda *a, **k: said.append(" ".join(str(x) for x in a))
mc.ls_help = lambda ls: "--spec-type TYPE  draft-mtp"

with tempfile.TemporaryDirectory() as tmp:
    # ---- sampling card: the label follows the model's name, the values stay ----
    def card(name, extra=(), agent=False):
        return mc.sampling_decide({"arch": "qwen4exp", "name": name}, name + "-Q4_K_M.gguf", list(extra), agent)
    a, why = card("Qwen4-35B-A3B", ["--reasoning", "on"])      # LAUNCHER-1464: temp/top-p only when the mode is fixed on the server
    check("from the Qwen4 model card" in why and "3.8" not in why and a[a.index("--temp") + 1] == "1" and a[a.index("--top-p") + 1] == "0.95", f"sampling: Qwen4-35B says Qwen4 [{why}]")
    check("from the Qwen4 model card" in card("Qwen4-27B")[1], "sampling: a later Qwen4 size needs no new entry")
    check("from the Qwen3.8 model card" in card("Qwen3.8-Flash-Next")[1], "sampling: Flash-Next still says Qwen3.8")
    check("from the Qwen3.8 / Qwen4 model card" in mc.sampling_decide({"arch": "qwen4exp"}, "model.gguf", [], False)[1], "sampling: a nameless qwen4exp file claims neither")
    check(all("Qwen3.8 / Qwen4 model card" in card(n)[1] for n in ("Qwen5-Next", "Qwen4.5-40B")), "sampling: a generation whose card was not read claims none")
    a, why = card("Qwen4-35B-A3B", ["--reasoning", "off"])
    check(a[a.index("--temp") + 1] == "0.7" and "--presence-penalty" not in a and "the card's presence penalty 1.5 is not set" in why,
          "sampling: non-thinking values unchanged; the presence penalty is named, not passed (LAUNCHER-1462)")

    # ---- a separate MTP head file ----
    d = os.path.join(tmp, "a")
    main = model(os.path.join(d, "Qwen4-35B-A3B-UD-Q4_K_M.gguf"), "Qwen4-35B-A3B")
    check(mc.mtp_sidecar(main) is None, "sidecar: none without a head file")
    model(os.path.join(d, "mtp-Qwen4-27B-Q8_0.gguf"), "Qwen4-27B", sidecar=True)
    model(os.path.join(d, "mtp-Qwen4-35B-A3B-F16.gguf"), "Qwen4-35B-A3B", arch="qwen35moe", sidecar=True)
    check(mc.mtp_sidecar(main) is None, "sidecar: another size's head and another architecture's head are not taken")
    model(os.path.join(d, "mtp-Qwen4-35B-Q8_0.gguf"), "Qwen4-35B-A3B", sidecar=True, width=3072)
    model(os.path.join(d, "mtp-Qwen4-35B-F32.gguf"), "Qwen4-35B-A3B", sidecar=True, vocab=4)
    check(mc.mtp_sidecar(main) is None, "sidecar: a same-name head of another width or vocabulary is not taken (llama-server would abort)")
    side = model(os.path.join(d, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), "Qwen4-35B-A3B", sidecar=True)
    got = mc.mtp_sidecar(main)
    check(got and got[0] == side and got[1] == 1 and got[2] == os.path.getsize(side), f"sidecar: found next to the model [{got}]")
    args = mc.mtp_args(True, False, "ls", main, [], dense=False)
    check(args == mc.MTP_ARGS + ["-md", side], f"sidecar: --mtp adds -md, draft length stays 2 [{args}]")
    said.clear()
    check(mc.mtp_args(None, True, "ls", main, [], dense=False) == [] and "--mtp uses it" in said[-1] and os.path.basename(side) in said[-1], "sidecar: never on by default; agent mode says the file is there")
    said.clear()
    check(mc.mtp_args(None, False, "ls", main, [], dense=False) == [], "sidecar: off by default outside agent mode (DECODE-1860 guard: the row mtp is off)")
    import moe_cache_approx as _ax_mtp
    _ax_mtp.token_mode("mtp")["status"] = "kept"      # the default-on path, kept tested for when the gate passes (this process only)
    try:
        said.clear()
        check(mc.mtp_args(None, False, "ls", main, [], dense=False) == [] and said and "--mtp uses it" in said[-1] and "measured slower" in said[-1],
              "sidecar: off by default outside agent mode too (a separate head measured slower), and says the file is there (DEFAULTS-1613: MTP is a default, so its absence is said)")
    finally:
        _ax_mtp.token_mode("mtp")["status"] = "lost"
    check(mc.mtp_args(False, True, "ls", main, [], dense=False) == [], "sidecar: --no-mtp")
    check(mc.mtp_args(True, False, "ls", main, ["-md", "x.gguf"], dense=False) == [], "sidecar: your own -md is left as given")
    d2 = os.path.join(tmp, "draftname")
    main2 = model(os.path.join(d2, "Qwen4-35B-A3B-GSQ-RCO-Q2_0-00001-of-00002.gguf"), "Qwen4-35B-A3B")
    import shutil; shutil.copyfile(main2, os.path.join(d2, "Qwen4-35B-A3B-GSQ-RCO-Q2_0-00002-of-00002.gguf"))      # LAUNCHER-1984: a split model has every part (shards() refuses a missing one)
    side2 = model(os.path.join(d2, "mtp-Qwen4-35B-A3B-draft.gguf"), "Qwen4-35B-A3B", sidecar=True)
    check((mc.mtp_sidecar(main2) or [None])[0] == side2, "sidecar: a head named mtp-<model>-draft.gguf (no quant in its name) is found (DEFAULTS-1613)")
    check(mc.mtp_args(None, True, "ls", main, [], exact=True) == [], "sidecar: --exact")
    check(mc.mtp_args(True, False, "ls", main, ["--spec-draft-n-max", "3"], dense=False) == ["--spec-type", "draft-mtp", "-md", side], "sidecar: your draft length wins")
    A = lambda **k: types.SimpleNamespace(**dict(dict(mmproj=None, mtp=True, agent=False, approx_spec=False, exact=False, stock=False, fast=False, hybrid=False, always_plugin=False), **k))
    with contextlib.redirect_stdout(io.StringIO()):
        _, mmb, _, _, size = mc.vision_dense_start(A(), [], main, False, 10**9, 0)
        _, mmb0, _, _, size0 = mc.vision_dense_start(A(mtp=None, agent=True), [], main, False, 10**9, 0)
    check(mmb == os.path.getsize(side) and size == 10**9 + mmb, "sidecar: its bytes are counted in the plan (GPU side and RAM floor)")
    proj = os.path.join(d, "mmproj-x.gguf"); open(proj, "wb").write(b"p" * 100)
    with contextlib.redirect_stdout(io.StringIO()):
        _, mm2, _, _, _ = mc.vision_dense_start(A(mmproj=proj), [], main, False, 10**9, 0)
    check(mm2 == 100 + os.path.getsize(side) + mc.MMPROJ_VRAM_HEADROOM, "sidecar beside a projector: a compute buffer for each")
    check(mmb0 == 0 and size0 == 10**9, "sidecar: nothing counted when MTP stays off")
    emb = model(os.path.join(d, "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"), "Qwen4-35B-A3B", head=True)
    check(mc.mtp_args(True, False, "ls", emb, [], dense=False) == mc.MTP_ARGS and mc.mtp_sidecar_planned(True, emb, [], False) is None,
          "sidecar: the head inside the model file wins")
    # ---- DECODE-1860 (2026-12-28): the row mtp is off (wrong-output guard): no MTP by default, in agent mode too; --mtp still turns it on ----
    said.clear()
    check(mc.mtp_args(None, True, "ls", emb, [], dense=False) == [] and said and "MTP off by default" in said[-1] and "--mtp turns it on" in said[-1], f"guard: qwen4exp head, agent mode: off, said [{said[-1:]}]")
    said.clear()
    check(mc.mtp_args(None, False, "ls", emb, [], dense=False) == [] and said and "MTP off by default" in said[-1], f"guard: qwen4exp head, plain server: off, said [{said[-1:]}]")
    check(mc.mtp_args(True, False, "ls", emb, [], dense=False) == mc.MTP_ARGS, "guard: --mtp still turns it on")
    _ax_mtp.token_mode("mtp")["status"] = "kept"      # the default-on checks below, kept for when the gate passes (this process only)
    # ---- the head inside a qwen4exp file: ON by default since DEFAULTS-1613 (owner 2026-12-21; the MODELS-1364 hold is dropped, see MTP_QWEN4_WHY's comment) ----
    said.clear()
    check(mc.mtp_args(None, True, "ls", emb, [], dense=False) == mc.MTP_ARGS and "MTP on: by default" in said[-1], f"qwen4exp head: on by default in agent mode [{said[-1:]}]")
    said.clear()
    check(mc.mtp_args(None, False, "ls", emb, [], dense=False) == mc.MTP_ARGS and "--no-mtp turns it off" in said[-1], f"qwen4exp head: on by default outside agent mode too, said [{said[-1:]}]")
    check(mc.mtp_args(None, True, "ls", emb, [], dense=False, tier=True) == mc.MTP_ARGS, "qwen4exp head: an --approx tier with its own drafting: on")
    check(mc.mtp_args(False, True, "ls", emb, [], dense=False) == [], "qwen4exp head: --no-mtp turns it off")
    other = model(os.path.join(tmp, "c", "Other-35B-Q4_K_M.gguf"), "Other-35B", arch="qwen35moe", head=True)
    said.clear()
    check(mc.mtp_args(None, True, "ls", other, [], dense=False) == mc.MTP_ARGS and "MTP on: by default" in said[-1], "another architecture's head: on by default too")
    check(mc.mtp_args(None, False, "ls", other, [], dense=False, tier=True) == mc.MTP_ARGS, "another architecture's head: an --approx tier with its own drafting: on")
    check(mc.mtp_args(True, True, "ls", other, [], dense=False) == mc.MTP_ARGS, "another architecture's head: --mtp turns it on")
    import moe_cache_ui as ui
    check(ui.mtp_info(emb)["held"] is False and ui.mtp_info(other)["held"] is False, f"no head is held back any more [{ui.mtp_info(emb)} {ui.mtp_info(other)}]")
    has, ui.server_has_mtp = ui.server_has_mtp, lambda ls: True
    auto, forced = ui.mtp_reason(emb, None, True, "ls"), ui.mtp_reason(emb, True, False, "ls")
    ui.server_has_mtp = has
    check(auto.startswith("MTP on: by default") and forced.startswith("MTP on"), f"qwen4exp head: the page's plan line [{auto}] [{forced}]")
    _ax_mtp.token_mode("mtp")["status"] = "lost"
    sub = model(os.path.join(tmp, "b", "UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00001.gguf"), "Qwen4-35B-A3B")
    up = model(os.path.join(tmp, "b", "MTP", "mtp-Qwen4-35B-A3B-Q8_0.gguf"), "Qwen4-35B-A3B", sidecar=True)
    check((mc.mtp_sidecar(sub) or [None])[0] == up, "sidecar: found in the MTP/ folder of the Hugging Face layout")

    # ---- the AMD Windows checkpoint rule stays on the architecture ----
    mc.WINDOWS, mc.win_driver_version = True, lambda name: None
    said.clear()
    r = mc.amd_windows_checkpoint_args(("Vulkan0", "AMD Radeon RX 9070 XT"), main, [])
    check(r == ["--ctx-checkpoints", "0"] and "seen on Qwen3.8-Flash-Next" in said[-1], "AMD checkpoints: Qwen4 (same architecture, untried) keeps the safe side and says so")

# ---- the catalogue ----
cat = {m["id"]: m for m in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))["models"]}
q = [cat.get("qwen4-35b"), cat.get("qwen4-35b-iq3_xxs")]
check(all(q) and all(not m["measured"] and m["fit"]["min_build"] == 12969 for m in q), "catalogue: both Qwen4-35B files, no speed record, needs b12969")
for m, other in (q, q[::-1]):
    f = m["files"][0]["name"]
    check(re.search(m["local_pattern"], f) and not re.search(other["local_pattern"], f) and not re.search(m["local_pattern"], "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
          f"catalogue: {m['id']} matches its own file only")
print("FAILED" if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: qwen4_test ====
# ==== case: mtp_budget_test ====
#!/usr/bin/env python3
"""LAUNCHER-1389 / LAUNCHER-813 (mtp-budget): the plan counts the MTP draft's GPU memory at a long context, with the numbers the PC measured.

Measured (PC, Qwen3.6-35B-A3B Q4_K_M, patched kit v0.3.10.1, MTP on, -ub 2048, server logs: 128k in chain31 records t1bisect_20261206/run1_A/server-1-mc.err.log:259 (also n1207_pf/run4_A), 256k in sp_1213/n1213sp_spill_draft_1_A and spill_20261206/run1_A (two loads), forecast for other models):
  draft KV 512 MiB at 256k (256 MiB at 128k), draft compute buffer 1196.06 MiB at 256k and 682.06 MiB at 128k (514 MiB per 128k = 2 B x 2048 x 131072), h_nextn 16.03 MiB,
  MTP head weights 525.4 MiB on the GPU (Vulkan1 model buffer 3820.12 with the head, 3294.74 without). The estimate used to be 660 MiB of compute at every context.
Synthetic header of that model (sparse file: only the sizes of the tensors are in it)."""
import os, struct, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner"))
import gguf_plan
bad = 0
MiB = 1 << 20


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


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
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")


def qwen36(path, mtp=True):
    meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 41 if mtp else 40, "qwen35moe.nextn_predict_layers": 1 if mtp else 0,
            "qwen35moe.context_length": 262144, "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256, "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8,
            "qwen35moe.expert_feed_forward_length": 512, "qwen35moe.full_attention_interval": 4}
    t = [("token_embd.weight", 150 * MiB), ("output.weight", 150 * MiB)]
    for b in range(40):
        t += [(f"blk.{b}.attn_q.weight", 12 * MiB), (f"blk.{b}.ffn_gate_exps.weight", 154 * MiB), (f"blk.{b}.ffn_up_exps.weight", 154 * MiB), (f"blk.{b}.ffn_down_exps.weight", 153 * MiB)]
    if mtp:       # the MTP block: 525 MiB of non-expert tensors on the GPU (measured), its experts are counted like any layer's
        t += [("blk.40.nextn.eh_proj.weight", 8 * MiB), ("blk.40.attn_q.weight", 517 * MiB), ("blk.40.ffn_gate_exps.weight", 154 * MiB), ("blk.40.ffn_up_exps.weight", 154 * MiB), ("blk.40.ffn_down_exps.weight", 153 * MiB)]
    write_gguf(path, meta, t)
    return path


T = tempfile.mkdtemp()
p = qwen36(os.path.join(T, "q36.gguf"))
est = lambda ctx, ub=2048: gguf_plan.mtp_draft_estimate_mib(p, ctx, ub)
MEAS = {131072: 256.0 + 682.06 + 16.03, 262144: 512.0 + 1196.06 + 16.03}      # the draft context's KV + compute + h_nextn, MiB (head weights are in the weights row)
check(abs(gguf_plan.mtp_draft_kv_bytes(p, 262144) / MiB - 512.0) < 0.01 and abs(gguf_plan.mtp_draft_kv_bytes(p, 131072) / MiB - 256.0) < 0.01, "draft KV from the header: 512 MiB at 256k, 256 MiB at 128k (as the server logged)")
for ctx, m in MEAS.items():
    e, words = est(ctx)
    check(m <= e <= m + 500, f"{ctx // 1024}k, -ub 2048: estimate {e:.0f} MiB covers the measured {m:.0f} (not under it, at most 500 MiB over)")
before = 512 + 64.1 + 81.7 + 0.2826 * 2048
check(est(262144)[0] - before > 800 and "attention mask" in est(262144)[1], f"256k: the old estimate ({before:.0f} MiB) was {MEAS[262144] - before:.0f} MiB under the measured figure; the new one adds the mask term and says so")
check(abs(est(32768)[0] - 870.4) < 1 and "attention mask" not in est(32768)[1], "32k: unchanged (the 870 MiB floor), no mask term")
check(est(262144, 512)[0] < est(262144, 2048)[0], "the mask term follows the draft micro-batch (-ub 512 reserves less than 2048)")
# the plan: the draft's reserve is a row of the plan file with its source and words (R19), and it moves layers to the CPU
GIB = 1 << 30
kw = dict(free=int(14.6 * GIB), want_cache=False, plugin=True, mtp_head_loaded=True)
on, off = gguf_plan.tune(p, 262144, mtp=True, **kw), gguf_plan.tune(qwen36(os.path.join(T, "q36_nomtp.gguf"), mtp=False), 262144, mtp=False, **kw)
row = {r["setting"]: r for r in on["inputs"]}.get("mtp_draft_mib")
check(row is not None and row["value"] > 1900 and row["source"] in ("constant", "estimate") and "attention mask" in row["why"] and "KV cache 512 MiB" in row["why"],
      f"plan row mtp_draft_mib at 256k: {row and row['value']} MiB, source {row and row['source']}, words name the KV, compute and mask")
check(on["n_cpu_moe"] >= off["n_cpu_moe"] + 3, f"256k, 14.6 GiB card: with the draft {on['n_cpu_moe']} expert layers stay on the CPU, without {off['n_cpu_moe']} (the draft's memory is not free)")
check(on["n_cpu_moe"] >= 36, f"the plan keeps at least the 36 CPU expert layers of the measured arm (the sp_1213 arm, device peaks 13521 and 13491 MiB per n1213sp_spill_draft.log, spilled to shared memory): {on['n_cpu_moe']}")
# LAUNCHER-1635: a llama.cpp build that shares the target's compute buffers with the draft (b13565): the draft is KV + h_nextn + a margin, without the 870 MiB floor
sh, shw = gguf_plan.mtp_draft_estimate_mib(p, 32768, 512, shared=True)
check(abs(sh - (gguf_plan.mtp_draft_kv_bytes(p, 32768) / MiB + gguf_plan.MTP_DRAFT_HNEXTN_MIB + gguf_plan.MTP_DRAFT_SHARED_MARGIN_MIB)) < 0.5 and sh < 300 and "shares the target's compute buffers" in shw
      and "floor" not in shw, f"shared estimate at 32k: {sh:.0f} MiB (KV + h_nextn + margin, no floor), the words say why [{shw[:80]}]")
check(gguf_plan.mtp_draft_estimate_mib(p, 32768, 512)[0] > 800, "not shared (older build): the 870 MiB floor stays")
kw8 = dict(free=int(7.6 * GIB), want_cache=False, plugin=True, mtp_head_loaded=True, mtp_draft_ub=512)
t_sh, t_old = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, **kw8), gguf_plan.tune(p, 8192, mtp=True, **kw8)
rsh = {r["setting"]: r for r in t_sh["inputs"]}.get("mtp_draft_mib")
check(t_sh["n_cpu_moe"] < t_old["n_cpu_moe"] and rsh and rsh["value"] < 300, f"8k, 7.6 GiB card: shared draft {rsh and rsh['value']} MiB keeps {t_sh['n_cpu_moe']} expert layers on the CPU, the old reserve {t_old['n_cpu_moe']}")
# a GPU expert cache turns the sharing off (its borrow): the cache's room is the shared plan's room less the draft's own compute
kwc = dict(free=int(14.6 * GIB), want_cache=True, plugin=False, mtp_head_loaded=True, mtp_draft_ub=512)
c_sh, c_old = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, **kwc), gguf_plan.tune(p, 8192, mtp=True, **kwc)
if c_sh.get("gpu_cache_mib") and c_old.get("gpu_cache_mib"):
    check(c_sh["gpu_cache_mib"] <= c_old["gpu_cache_mib"] + 1, f"GPU expert cache plan: no more room than with the draft's own compute counted ({c_sh['gpu_cache_mib']} vs {c_old['gpu_cache_mib']} MiB)")
else:
    check(True, f"GPU expert cache plan not picked on this synthetic model ({c_sh.get('gpu_cache_mib')}, {c_old.get('gpu_cache_mib')}): the cache branch is checked with measured below")
mc_ = {"drafts": {1024: 84.1, 2048: 84.1}, "drafts_shared_compute": {1024: 427.1, 2048: 427.1}}      # a cache plan runs -ub 1024
c_m = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, measured=mc_, **dict(kwc, mtp_draft_ub=None))
c_m0 = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, measured={"drafts": {1024: 84.1, 2048: 84.1}}, **dict(kwc, mtp_draft_ub=None))
check(bool(c_m.get("gpu_cache_mib") and c_m0.get("gpu_cache_mib")), f"the measured case picks a GPU cache ({c_m.get('gpu_cache_mib')}, {c_m0.get('gpu_cache_mib')} MiB)")
if c_m.get("gpu_cache_mib") and c_m0.get("gpu_cache_mib"):
    check(c_m0["gpu_cache_mib"] - c_m["gpu_cache_mib"] >= 420, f"measured shared draft + GPU cache: the cache is {c_m0['gpu_cache_mib'] - c_m['gpu_cache_mib']} MiB smaller (the draft's own 427 MiB compute, the sharing is off)")
# the launcher's build check: the log line in the llama library next to llama-server
sys.path.insert(0, os.path.join(R, "bin"))
import importlib.util
_spec = importlib.util.spec_from_file_location("moe_cache_l1635", os.path.join(R, "bin", "moe_cache.py")); mcl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mcl)
for name, body, want in (("new", b"x" * (5 << 20) + b"I sched_new: sharing the compute buffers of the parent context\n", True), ("old", b"no such line", False)):
    d = tempfile.mkdtemp(prefix="share-" + name + "-")
    open(os.path.join(d, "llama-server"), "wb").write(b"\x7fELF")
    open(os.path.join(d, "libllama.so.0.0.1"), "wb").write(body)
    got = mcl.draft_compute_shared(os.path.join(d, "llama-server"), [])
    check(got is want, f"draft_compute_shared: {name} build -> {got} (the line found past a 4 MiB read block: {name == 'new'})")
    if want:
        check(mcl.draft_compute_shared(os.path.join(d, "llama-server"), ["--moe-cache-mib", "1024"]) is False, "draft_compute_shared: --moe-cache-mib (GPU expert cache borrow) -> False")
# critic 94a80126 F1: b13565 shares only when sched_shareable() holds (src/llama-context.cpp): every other case keeps the full draft reserve
dnew = [d for d in os.listdir(tempfile.gettempdir()) if d.startswith("share-new-")]
lsn = os.path.join(tempfile.gettempdir(), sorted(dnew)[-1], "llama-server")
for args, env, ndev, why in (([], {"LLAMA_SHARE_COMPUTE_BUFFERS": "0"}, 1, "LLAMA_SHARE_COMPUTE_BUFFERS=0"), ([], {"LLAMA_SHARE_COMPUTE_BUFFERS": "abc"}, 1, "LLAMA_SHARE_COMPUTE_BUFFERS=abc (atoi reads 0)"),
                             ([], {}, 2, "two devices (pipeline parallelism possible)"), (["-sm", "tensor"], {}, 1, "-sm tensor"), (["--split-mode=tensor"], {}, 1, "--split-mode=tensor"),
                             (["--device", "Vulkan0,Vulkan1"], {}, 1, "--device with two GPUs")):
    check(mcl.draft_compute_shared(lsn, args, n_devices=ndev, env=env) is False, f"draft_compute_shared: {why} -> False (the full draft reserve)")
check(mcl.draft_compute_shared(lsn, ["-sm", "layer", "--device", "Vulkan1"], env={"LLAMA_SHARE_COMPUTE_BUFFERS": "1"}) is True, "draft_compute_shared: one device, layer split, the switch at 1 -> True")
check(mcl.draft_compute_shared("/nonexistent/llama-server", []) is False, "draft_compute_shared: an unreadable build -> False (the old, larger reserve)")
print("mtp_budget_test:", "ok" if not bad else f"{bad} failure(s)")
sys.exit(1 if bad else 0)
# ==== end: mtp_budget_test ====
# ==== case: ram_cap_decision_test ====
#!/usr/bin/env python3
"""ram_cap_decision_test: the real decision function bin/moe_cache.ram_cap_decision / avail_reserve_gib (no stubs of the function itself; only the machine's probes are fixed numbers).
The plugin's RAM is sized from the RAM available at start minus a reserve for the OS and the user's programs, on Windows and Linux; a model file bigger than the cache keeps
extra back for its memory-mapped pages. The user's --ram, NJAE_RAM_GIB, stock, and a Linux cgroup limit are untouched. Numbers: the PC on 2026-11-17 (31.1 GiB, 17.4 GiB
available with the owner's programs open, Flash-Next IQ3_XXS 70.6 GB file). Built, not measured: the stream term is an assumption until the PC re-run."""
import os, sys, tempfile
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

GIB = 2 ** 30
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


D = mc.ram_cap_decision
TOT = 31.1 * GIB
# 1. the PC case, a model that does not fit: 17.4 - 4.0 - 2.0 stream = 11.4
d = D(17.4 * GIB, TOT, windows=True, model_bytes=70.6e9)
check(d and abs(d["gib"] - 11.4) < 0.01 and d["stream"] == 2.0 and "memory-mapped" in d["why"] and "Windows" in d["why"], f"PC, file bigger than the cache: 17.4 - 4 - 2 = 11.4 GiB ({d and d['gib']})")
# 2. a model that fits next to the reserve: no stream term
d = D(30 * GIB, TOT, windows=True, model_bytes=10e9)
check(d and abs(d["gib"] - 26.0) < 0.01 and d["stream"] == 0 and "memory-mapped" not in d["why"], "small model: no stream term")
# 3. Linux uses MemAvailable and says so
d = D(17.4 * GIB, TOT, windows=False, model_bytes=70.6e9)
check(d and abs(d["gib"] - 11.4) < 0.01 and "Linux MemAvailable" in d["why"], "Linux: same arithmetic, source named")
# 4. reserve: max(4 GiB, 12.5 %) of the RAM, so 12.5 % on a 64 GiB machine and at least the owner's example max(3 GB, 10 %)
check(mc.ram_keep_bytes(31.1 * GIB) == 4 * GIB and mc.ram_keep_bytes(64 * GIB) == 8 * GIB, "reserve 4 GiB at 31 GiB, 8 GiB at 64 GiB")
check(all(mc.ram_keep_bytes(t * GIB) >= max(3e9, 0.10 * t * GIB) for t in (8, 16, 31.1, 64, 128)), "never below the brief's max(3 GB, 10 %)")
# 5. untouched cases
check(D(17.4 * GIB, TOT, windows=True, ram_flag="10") is None, "--ram wins")
check(D(17.4 * GIB, TOT, windows=True, env_ram="9") is None, "NJAE_RAM_GIB wins")
check(D(17.4 * GIB, TOT, windows=True, stock=True) is None, "stock: nothing set")
check(D(17.4 * GIB, TOT, windows=False, cgroup_limit=20 * GIB) is None, "Linux cgroup limit: the plugin reads it itself")
check(D(17.4 * GIB, TOT, windows=True, cgroup_limit=20 * GIB) is not None, "a cgroup figure means nothing on Windows")
check(D(None, TOT, windows=True) is None and D(17.4 * GIB, None, windows=True) is None, "unknown figures: nothing")
# 6. little RAM: floor 4 GiB (the plugin then floors its own cache at 1 GiB); never above what is available
d = D(5 * GIB, TOT, windows=True, model_bytes=70e9)
check(d is None or d["gib"] * GIB < 5 * GIB, "5 GiB available: never plans more than is available")
d = D(6 * GIB, TOT, windows=True, model_bytes=70e9)
check(d and d["gib"] == 4.0, "6 GiB available: the 4 GiB floor")
# 7. through avail_reserve_gib with a real file on disk and fixed probes
class M(mc.Machine):
    def __init__(self, avail, windows, limit=None): self.avail, self._w, self.limit = avail, windows, limit
    @property
    def windows(self): return self._w
    def mem_for_server(self, ram_gb): return self.avail
    def mem_available(self): return self.avail
    def mem_total(self): return TOT
    def cgroup_limit(self): return self.limit
a, _, _ = mc.parse_server(["m.gguf", "--no-pin"])
with tempfile.TemporaryDirectory() as td:
    big = os.path.join(td, "m.gguf")
    with open(big, "wb") as f:
        sparsefile.truncate(f, 30 * GIB)             # sparse: 30 GiB file, bigger than 17.4 - 4
    saved = os.environ.pop("MOE_CACHE_RAM_GIB", None)
    try:
        for win in (True, False):
            r = mc.avail_reserve_gib(a, M(17.4 * GIB, win), model=big)
            check(r and abs(r[0] - 11.4) < 0.01 and r[3]["stream"] == 2.0, f"avail_reserve_gib reads the file size ({'Windows' if win else 'Linux'}): {r and round(r[0], 2)}")
        r = mc.avail_reserve_gib(a, M(17.4 * GIB, False, limit=20 * GIB), model=big)
        check(r is None, "Linux with a cgroup limit: None")
        ax, _, _ = mc.parse_server(["m.gguf", "--no-pin", "--exact"])
        check(mc.avail_reserve_gib(ax, M(17.4 * GIB, False), model=big) is None, "--exact on Linux: as before (none)")
        rx = mc.avail_reserve_gib(ax, M(17.4 * GIB, True), model=big)
        check(rx and abs(rx[0] - 13.4) < 0.01 and rx[3]["stream"] == 0, "--exact on Windows: as before (13.4, no stream term)")
        class Clip(M):
            def mem_for_server(self, r): return 28 * GIB          # clipped at the whole-server cap
            def mem_available(self): return 30 * GIB
        rc = mc.avail_reserve_gib(a, Clip(30 * GIB, True))
        check(rc and abs(rc[0] - 26.0) < 0.01, f"the reserve is taken once: 30 GiB available -> 26, not the clipped 28 - 4 = 24 ({rc and rc[0]})")
        os.environ["MOE_CACHE_STREAM_GIB"] = "0"
        r = mc.avail_reserve_gib(a, M(17.4 * GIB, True), model=big)
        check(r and abs(r[0] - 13.4) < 0.01, "NJAE_STREAM_GIB=0 gives the old 13.4")
    finally:
        os.environ.pop("MOE_CACHE_STREAM_GIB", None)
        if saved is not None:
            os.environ["MOE_CACHE_RAM_GIB"] = saved
# 8. RAM-LIVE: the keep the launcher hands to the plugin
K = mc.live_keep_decision
check(abs(K(31.1 * GIB) - 4.0) < 1e-9 and abs(K(64 * GIB) - 8.0) < 1e-9, "live keep = the start reserve: 4 GiB at 31 GiB, 8 GiB at 64 GiB")
check(K(31.1 * GIB, stock=True) is None and K(31.1 * GIB, exact=True) is None and K(31.1 * GIB, env_keep="6") is None and K(31.1 * GIB, off="0") is None and K(None) is None,
      "live keep off: stock, --exact, the user's own value, NJAE_LIVE_FOLLOW=0, no RAM figure")
check(K(31.1 * GIB, windows=True) is None and K(31.1 * GIB, windows=True, off="0") is None and abs(K(31.1 * GIB, windows=True, off="1") - 4.0) < 1e-9
      and abs(K(31.1 * GIB, windows=False) - 4.0) < 1e-9 and K(31.1 * GIB, windows=True, off="1", stock=True) is None,
      "0.3.9: Windows live follow is OFF by default, NJAE_LIVE_FOLLOW=1 turns it on, Linux unchanged")
import contextlib, io
class M2(M):
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
    def mem_cap(self): return TOT - 4 * GIB
os.environ.pop("MOE_CACHE_AVAIL_KEEP_GIB", None); os.environ.pop("MOE_CACHE_LIVE_FOLLOW", None)
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    envd = dict(mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", M2(17.4 * GIB, True))[3])
os.environ.pop("MOE_CACHE_LIVE_FOLLOW", None)
check("MOE_CACHE_AVAIL_KEEP_GIB" not in envd and "live RAM follow: off (default on Windows" in out.getvalue(), "Windows default: no NJAE_AVAIL_KEEP_GIB, the plan line says off and names the switch")
os.environ["MOE_CACHE_LIVE_FOLLOW"] = "1"
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    envd = dict(mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", M2(17.4 * GIB, True))[3])
check(envd.get("MOE_CACHE_AVAIL_KEEP_GIB") == "4.000" and "live RAM follow" in out.getvalue(), "Windows with NJAE_LIVE_FOLLOW=1: NJAE_AVAIL_KEEP_GIB is passed and the plan line is printed")
os.environ.pop("MOE_CACHE_LIVE_FOLLOW", None)
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    envl = dict(mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", M2(17.4 * GIB, False))[3])
check(envl.get("MOE_CACHE_AVAIL_KEEP_GIB") == "4.000", "Linux default unchanged: NJAE_AVAIL_KEEP_GIB is set")
ax2, _, _ = mc.parse_server(["m.gguf", "--no-pin", "--exact"])
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    envx = dict(mc.memory_env_stage(ax2, "llama-server", "lib.so", "m.gguf", "p", False, "off", M2(17.4 * GIB, True))[3])
check("MOE_CACHE_AVAIL_KEEP_GIB" not in envx, "--exact: not set")
# --- LAUNCHER-1277: the plan line says off exactly where the plugin's guard (mclive::follows) is off: Linux file-view (default), on with MOE_CACHE_LINUX_VIEW=0 and on Windows ---
import re as _re
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "mc_livecap.h")).read()
_m = _re.search(r"constexpr bool follows\(bool file_view, bool is_windows\) \{\s*return ([^;]+);", _src)
check(bool(_m), "mc_livecap.h has the follows() rule")
def _plugin_follows(file_view, is_windows):          # the header's expression, evaluated
    return eval(_m.group(1).replace("!", " not ").replace("||", " or ").replace("&&", " and ").replace("file_view", str(file_view)).replace("is_windows", str(is_windows)))
for _win in (False, True):
    for _env in (None, "0", "1"):
        if _env is None: os.environ.pop("MOE_CACHE_LINUX_VIEW", None)
        else: os.environ["MOE_CACHE_LINUX_VIEW"] = _env
        _mach = M2(17.4 * GIB, _win)
        os.environ.pop("MOE_CACHE_AVAIL_KEEP_GIB", None)
        _o = io.StringIO()
        with contextlib.redirect_stdout(_o), contextlib.redirect_stderr(_o):
            mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", _mach)
        _says_off = "live RAM follow: off on Linux's default path" in _o.getvalue()
        _file_view = (_env != "0")                     # Linux default = file view; the Windows default view does not matter (is_windows wins)
        check(_says_off == (not _plugin_follows(_file_view, _win)), f"plan line matches the plugin guard (windows={_win}, NJAE_LINUX_VIEW={_env}): says off {_says_off}")
os.environ.pop("MOE_CACHE_LINUX_VIEW", None)

# the plugin's two use sites call the one rule (a copy of the old inline guard would not fail the truth table above); live_keep is set only where it follows (critic 2026-11-23: with it set and the probe skipped, growth stopped)
_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
_tune = open(os.path.join(_base, "mc_state_profile.inl")).read(); _init = open(os.path.join(_base, "mc_state.inl")).read()
check("if (live_keep && mclive::follows(win_view, plat::is_windows))" in _tune, "tune(): the RAM-LIVE guard is mclive::follows()")
_i = _init.index("if (!mclive::follows(win_view, plat::is_windows)) {"); _blk = _init[_i:_i + 1800]
check(_blk.index("live RAM follow is OFF") < _blk.index("live_keep = k") if "live_keep = k" in _blk else False, "start-up: live_keep is set only in the branch where it follows (off branch leaves it 0)")
check(_init.count("live_keep = k") == 1, "live_keep is assigned once, from the launcher's value")

# LAUNCHER-1382: the user's own --ram is checked against the cgroup limit and the available RAM: warned, never changed
N = mc.ram_flag_notes
check(N("25", 19e9) and "more than the 19.0 GB" in N("25", 19e9)[0] and "plan is not changed" in N("25", 19e9)[0], "--ram above the available RAM: warned")
check(N("25", 26e9) == [] and N("25", None) == [] and N(None, 1e9) == [], "--ram that fits, unknown RAM or no --ram: silent")
check(len(N("25", 30e9, 16e9)) == 1 and "cgroup" in N("25", 30e9, 16e9)[0] and "16.0 GB" in N("25", 30e9, 16e9)[0], "--ram above the cgroup limit, RAM free: that line only")
check(len(N("25", 19e9, 16e9)) == 2, "--ram above the cgroup limit and above the free RAM: both")
r = N("32", 24e9, None, 30.1e9)
check(len(r) == 1 and "even the memory cap of 30.1 GB" in r[0], "--ram above the cap, and the cap above the free RAM: one line that says both")
check(N("32", 31e9, None, 30.1e9) == [], "--ram above the cap but the cap fits the free RAM: silent here (the cap line says it)")


class _M:
    def __init__(self, windows, cg, av, free=None):
        self.windows, self.cg, self.av, self.free = windows, cg, av, free

    def cgroup_limit(self): return self.cg

    def mem_available(self): return self.av

    def mem_free(self): return self.free

    def mem_cap(self): return None


class _A:
    ram = "25"


_said, _say = [], mc.say
mc.say = lambda m, **k: _said.append(m)
try:
    mc.ram_flag_check(_A(), _M(False, 30e9, 30e9, 28e9))      # inside the limit and the free RAM
    check(_said == [], "inside the cgroup limit and the free RAM: silent")
    mc.ram_flag_check(_A(), _M(False, 64e9, 64e9, 14e9))      # a limit above physical RAM: the free RAM still counts
    check(len(_said) == 1 and "14.0 GB" in _said[0], "cgroup limit above the free RAM: warned from the free RAM")
    _said.clear()
    mc.ram_flag_check(_A(), _M(True, 8e9, 19e9))        # Windows: no cgroup is read, the available RAM decides
    check(len(_said) == 1 and "19.0 GB" in _said[0] and _A.ram == "25", "Windows: available RAM, --ram unchanged")
finally:
    mc.say = _say

print("ram cap decision test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: ram_cap_decision_test ====
# ==== case: seg_why_test ====
#!/usr/bin/env python3
"""DeepSeek 099eedcc note 4 (R22): every way gpu_segment() (src/mc_backend.inl) keeps a long-prompt block on the CPU names its reason, so the running fallback line
("long-prompt blocks run on the CPU instead of the GPU ... latest reason: ...") never says "not recorded" where the plugin knows why. Source check, no build:
every `return false;` of gpu_segment outside its lambdas must set c->seg_why just before it (or follow gpu_result_bad, which sets it), and every other exit
goes through seg_fail(c, "<reason>").
   python3 tests/seg_why_test.py"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


def code_only(line):
    """The line without string / char literals and // comments (braces inside them do not count)."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])'", "''", line)
    return line.split("//", 1)[0]


def bare_returns(src, func_head, near=6):
    """-> (body found, [(line number, text)] of `return false;` lines in the function outside lambdas that do not set a reason).
    A reason counts only when it is set in the same block as the return (not inside a nested or an earlier sibling block), within the block's last `near` lines
    of its own depth (the block's opening line included, so an `if (gpu_result_bad(...)) {` condition counts). DeepSeek 3a8fce84 note 4: the whole function
    was the look-back before, so a bare return at the function's top level passed whenever any reason was set anywhere above it."""
    lines = src.split("\n")
    start = next((i for i, l in enumerate(lines) if l.startswith(func_head)), None)
    if start is None:
        return False, []
    frames, bad = [], []          # one per open brace: {"lam": a lambda body, "own": lines at this block's own depth}
    for i in range(start, len(lines)):
        c = code_only(lines[i])
        is_lambda_line = re.search(r"\[[&=][^\]]*\]\s*(\([^)]*\))?", c) is not None
        if c.strip() == "return false;" and frames and not any(f["lam"] for f in frames[1:]):
            back = "\n".join(lines[j] for j in frames[-1]["own"][-near:])
            if "seg_why =" not in back and "gpu_result_bad(" not in back:
                bad.append((i + 1, lines[i].strip()))
        if frames:
            frames[-1]["own"].append(i)
        for ch in c:
            if ch == "{":
                frames.append({"lam": is_lambda_line, "own": [i]})
                is_lambda_line = False       # only the first brace a lambda header opens is its body
            elif ch == "}":
                frames.pop()
                if not frames:
                    return True, bad
    return False, bad

src = open(os.path.join(ROOT, "src", "mc_backend.inl"), encoding="utf-8").read()
found, bad = bare_returns(src, "bool gpu_segment(")
check(found, "gpu_segment() found in src/mc_backend.inl and its body walked to the end")
check(not bad, f"every CPU fallback of gpu_segment names its reason (seg_fail / seg_why); without one: {bad}")
# the walker itself: a bare return outside a lambda is caught, one inside a lambda or after a reason is not
toy = """bool gpu_segment(int c) {
    auto f = [&](int x) {
        return false;
    };
    if (c) {
        c->seg_why = "x";
        return false;
    }
    if (c > 1) {
        return false;
    }
    return seg_fail(c, "y");
}"""
okf, badt = bare_returns(toy, "bool gpu_segment(")
check(okf and [n for n, _ in badt] == [10], f"the walker flags a bare return (line 10) and skips the lambda's and the one after a reason ({badt})")
# a bare return at the function's top level, with a reason set only far above it or inside a nested block, is flagged (note 4)
toy2 = """bool gpu_segment(int c) {
    c->seg_why = "set early, at the top";
    int a = 1;
    int b = 2;
    int d = 3;
    int e = 4;
    int f = 5;
    int g = 6;
    if (a) {
        c->seg_why = "inside a nested block";
    }
    return false;
}"""
okf2, badt2 = bare_returns(toy2, "bool gpu_segment(")
check(okf2 and [n for n, _ in badt2] == [12], f"a top-level bare return is flagged even with reasons set far above or in a nested block ({badt2})")
toy3 = """bool gpu_segment(int c) {
    if (c) {
        ctx_free(c);
        c->seg_why = "x";
        if (c->n++ == 0) {
            fprintf(stderr, "said once");
        }
        return false;
    }
    return seg_fail(c, "y");
}"""
okf3, badt3 = bare_returns(toy3, "bool gpu_segment(")
check(okf3 and not badt3, f"a reason set in the same block before a nested print block still counts ({badt3})")
# note 2: every call of gpu_segment_guarded (the first try and the retry after hybrid_drop) starts with no reason and no out-of-memory flag, so a failure prints its own
comp = open(os.path.join(ROOT, "src", "mc_compute.inl"), encoding="utf-8").read().split("\n")
calls = [i for i, l in enumerate(comp) if "gpu_segment_guarded(c, s," in code_only(l)]
unreset = [i + 1 for i in calls if not ("seg_why = nullptr" in "\n".join(comp[i - 4:i]) and "seg_nomem = false" in "\n".join(comp[i - 4:i]))]
check(len(calls) >= 2 and not unreset, f"seg_why and seg_nomem are reset before each of the {len(calls)} gpu_segment_guarded calls (not reset before: {unreset})")
n_fail = len(re.findall(r'return seg_fail\(c, "[^"]+"\);', src))
check(n_fail >= 15, f"gpu_segment's exits use seg_fail with a reason ({n_fail} of them)")
sys.exit(1 if fails else 0)
# ==== end: seg_why_test ====
