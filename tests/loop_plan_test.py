"""LAUNCHER-1303 / 1284: the planner's numbers for a LOOPED model (Inkling 2 Mini today), model-free (synthetic sparse GGUF headers, no weights, no GPU).
  - KV cache + conv state (planner/gguf_plan.py loop_kv_bytes): one cache per pass through a loop layer, sliding-window layers capped at the window x slots + -ub,
    against the PC's -lv 4 buffer lines (2026-11-25, chain29, RX 9070 XT, Inkling 2 Mini UD-IQ4_XS, f16): 768 MiB KV + 14.6 MiB state at 4k, 2742.6 MiB at 64k.
  - the dense relative-position bias is counted in loop_plan's plans (the head count from the header) and when asked (loop_n_head), never twice (a measured load,
    llama-fit-params); without loop_ubs nothing is counted (the stock check, the OOM retry, fast_kv_hint: as before 2026-11-25; CUDA has no dense bias buffer);
  - loop_plan: when the launcher's looped-model rule runs a small -ub with experts on the CPU, the plan is made at that -ub (PC 4k: our plan kept 6 layers on the CPU
    where stock ran 4 at the same -ub 128 and left 3.2 GiB unused); a plan that keeps every expert on the GPU or picks a GPU cache is left alone;
  - the compute buffer estimate at -ub 128 against the PC (153.3 MiB at 4k, 1699.2 MiB at 64k).
Forecasts of the planner checked against recorded buffer sizes; no speed is measured here."""
import os
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
import shutil
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import gguf_plan   # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails += 1


MiB, GiB = 1 << 20, 1 << 30


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _val(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + _s(v)
    if isinstance(v, bool):
        return struct.pack("<I", 7) + struct.pack("<?", v)
    if isinstance(v, list):
        if all(isinstance(x, bool) for x in v):
            return struct.pack("<I", 9) + struct.pack("<IQ", 7, len(v)) + b"".join(struct.pack("<?", x) for x in v)
        return struct.pack("<I", 9) + struct.pack("<IQ", 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
    return struct.pack("<I", 4) + struct.pack("<I", v)


def write_gguf(path, meta, tensors):
    kv = [_s(k) + _val(v) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(_s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off))
        off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        sparsefile.truncate(f, len(head) + off)


PATTERN = [(i % 6) != 5 for i in range(24)]          # Inkling 2 Mini: every 6th layer full attention, the rest a 1024-token window


def inkling(path, looped=True, swa=True, big=()):
    """The header facts of Inkling-2-Mini-UD-IQ4_XS that the planner reads (read from the real file on the laptop 2026-11-25): 24 layers, 24 heads, 8 KV heads,
    128 key/value length, window 1024, loop layers 6-17 x3, shortconv l_cache 4; ~558 MiB of experts per layer, 1686 MB other weights (492 MB token_embd)."""
    a = "inkling2_loop" if looped else "plainswa"
    meta = {"general.architecture": a, f"{a}.block_count": 24, f"{a}.embedding_length": 2304, f"{a}.expert_count": 128, f"{a}.expert_used_count": 8,
            f"{a}.expert_feed_forward_length": 1152, f"{a}.attention.head_count": [24] * 24, f"{a}.attention.head_count_kv": [8] * 24,
            f"{a}.attention.key_length": 128, f"{a}.attention.value_length": 128, f"{a}.context_length": 1048576, f"{a}.shortconv.l_cache": 4}
    if swa:
        meta.update({f"{a}.attention.sliding_window": 1024, f"{a}.attention.sliding_window_pattern": PATTERN})
    if looped:
        meta.update({f"{a}.loop.count": 3, f"{a}.loop.start": 6, f"{a}.loop.end": 18})
    t = [("token_embd.weight", 492106752), ("output.weight", 492106752)]
    per = 584811349 // 3
    for i in range(24):
        pe = per * 3 // 2 if i in big else per          # big: layers whose experts are larger (as layers 20/21 of the real file: 445 MiB tensors against 364.5)
        t += [(f"blk.{i}.ffn_gate_exps.weight", pe), (f"blk.{i}.ffn_up_exps.weight", pe), (f"blk.{i}.ffn_down_exps.weight", pe),
              (f"blk.{i}.attn_q.weight", (1686304128 - 2 * 492106752) // 24)]
    write_gguf(path, meta, t)


tmp = tempfile.mkdtemp(prefix="loop-plan-")
INK = os.path.join(tmp, "inkling-loop.gguf")
inkling(INK)
PLAIN = os.path.join(tmp, "plain-swa.gguf")
inkling(PLAIN, looped=False)

# 1. KV cache + state, against the PC's buffer lines
kv4, kv64 = gguf_plan.kv_bytes(INK, 4096) / MiB, gguf_plan.kv_bytes(INK, 65536) / MiB
check(782.6 <= kv4 <= 782.6 * 1.02, f"4k f16: {kv4:.1f} MiB vs 768 KV + 14.6 state = 782.6 measured on the PC (within +2 %, never under)")
check(2742.6 <= kv64 <= 2742.6 * 1.03, f"64k f16: {kv64:.1f} MiB vs 2742.6 MiB recorded on the PC (within +3 %, never under)")
check(gguf_plan.kv_bytes(INK, 4096, True) / MiB < kv4 * 0.6, "q8_0 KV: about half")
check(gguf_plan.kv_bytes(PLAIN, 4096) is None, "a sliding-window model that is not looped keeps the old answer (None: flat 40 KB per token), unchanged")
# LAUNCHER-1983 (Codex review ded466e7 finding 11): the looped sliding-window cache follows the server's -ub and --swa-full, as the non-looped rule does
k512, k128, k2048 = (gguf_plan.kv_bytes(INK, 65536, ub=u) for u in (512, 128, 2048))
kfull = gguf_plan.kv_bytes(INK, 65536, swa_full=True)
check(k512 == gguf_plan.kv_bytes(INK, 65536) and k128 < k512 < k2048 < kfull,
      f"looped KV at 64k: -ub 128 < 512 (the default) < 2048 < --swa-full ({k128 / MiB:.1f}, {k512 / MiB:.1f}, {k2048 / MiB:.1f}, {kfull / MiB:.1f} MiB)")
check(gguf_plan.kv_bytes(INK, 4096, ub=2048) == gguf_plan.kv_bytes(INK, 4096, swa_full=True) == gguf_plan.kv_bytes(INK, 4096),
      "looped KV at 4k: the window already covers the whole context, so -ub and --swa-full change nothing")

# 2. the bias is counted when asked (loop_plan's plans pass the header's head count), never twice
free_pc = 15419 * MiB              # PC: Vulkan1 15419 MiB free at the 4k item (chain29 -lv 4)
t0 = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, ub=128, loop_n_head=24)
check(t0["loop_bias_mib"] == 96, f"loop_n_head 24: 2 x 4096 x 128 x 24 x 4 B = 96 MiB ({t0['loop_bias_mib']})")
check(gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, ub=128, loop_n_head=0)["loop_bias_mib"] == 0, "loop_n_head=0 (--exact): not counted")
tm = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, ub=128, loop_n_head=24, measured={"buffers": {128: {"compute_mib": 153}}})
check(tm["loop_bias_mib"] == 0 and tm["compute_mib"] == 153, "a measured load at that -ub already holds the bias: not added twice")
keep = (gguf_plan.plan_rule_active, gguf_plan.fit_params_buffer_mib)
try:
    gguf_plan.plan_rule_active = lambda fp: True
    gguf_plan.fit_params_buffer_mib = lambda fp, path, ctx, u, kv_q8=False: 150.0
    tf = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, ub=128, loop_n_head=24, fit_params="/fake/llama-fit-params")
finally:
    gguf_plan.plan_rule_active, gguf_plan.fit_params_buffer_mib = keep
check(tf["loop_bias_mib"] == 0 and tf["compute_mib"] == 150.0, f"llama-fit-params measured this model (it holds the bias): not added twice ({tf['compute_mib']})")
inp = {r["setting"]: r for r in t0["inputs"]}
check("loop_bias_mib" in inp and inp["loop_bias_mib"]["value"] == 96, "the plan file names the bias (its own inputs row, R17)")

# 3. compute buffer at -ub 128 against the PC
c4 = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, ub=128, loop_n_head=24)["compute_mib"]
c64 = gguf_plan.tune(INK, 65536, free=free_pc, want_cache=False, ub=128, loop_n_head=24)["compute_mib"]
check(153.3 <= c4 <= 153.3 * 1.5, f"4k -ub 128: {c4:.0f} MiB vs 153.3 measured on the PC (never under, at most +50 %)")
check(1699.2 <= c64 <= 1699.2 * 1.15, f"64k -ub 128: {c64:.0f} MiB vs 1699.2 recorded on the PC (never under, at most +15 %)")

# 4. loop_plan: the plan at the rule's -ub
old = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False)                   # the usual ladder (what the launcher planned before; the rule then ran -ub 128)
new = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, loop_ubs=(128,))
check(new["ub"] == 128 and new["n_cpu_moe"] < old["n_cpu_moe"], f"4k, 15419 MiB: planned at -ub 128 -> {new['n_cpu_moe']} CPU layers (usual ladder at -ub {old['ub']}: {old['n_cpu_moe']})")
check(new["n_cpu_moe"] <= 4, f"4k on the PC's free figure: no more CPU layers than stock's 4 ({new['n_cpu_moe']})")
lay = gguf_plan.model_layout(INK)
blk = next(r["value"] for r in new["inputs"] if r["setting"] == "long_prompt_block_mib")
at_load = gguf_plan.gpu_fixed_weights_bytes(lay) + new["kv_mib"] * MiB + new["compute_mib"] * MiB + gguf_plan.gpu_expert_bytes(lay, new["n_cpu_moe"])
check(at_load + blk * MiB + 0.5e9 <= free_pc, f"weights + KV + compute + block room ({blk} MiB) + 0.5 GB reserve fit the free figure ({(free_pc - at_load) / MiB:.0f} MiB free at load)")
check(any("looped-model rule runs -ub 128" in w for w in new["why"]) and any(r["setting"] == "loop_plan_ub" for r in new["inputs"]), "the plan says why -ub 128 and records it")
big = gguf_plan.tune(INK, 4096, free=40 * GiB, want_cache=False, loop_ubs=(128,))
check(big["n_cpu_moe"] == 0 and big["ub"] == old["ub"] if old["ub"] else True, f"every expert fits: the usual plan stands (-ub {big['ub']}, the rule does not apply with nothing on the CPU)")
cache = gguf_plan.tune(INK, 4096, free=8 * GiB, want_cache=True, loop_ubs=(128,))
check(cache["n_cpu_moe"] in (999,) or cache.get("gpu_cache_mib") == 0, "a GPU-cache plan is left to the cache stage")
fit = gguf_plan.tune(INK, 8192, free=free_pc, want_cache=False, loop_ubs=(512, 256, 128))
r128 = gguf_plan.tune(INK, 8192, free=free_pc, want_cache=False, ub=128, loop_n_head=24)
check(fit["ub"] in (512, 256, 128) and fit["n_cpu_moe"] == r128["n_cpu_moe"], f"NJAE_LOOP_FIT ladder: the fewest CPU layers, then the largest -ub (-ub {fit['ub']}, {fit['n_cpu_moe']} layers)")
for f in (7.5, 11.0, 15.06, 23.0):
    lp = gguf_plan.tune(INK, 4096, free=f * GiB, want_cache=False, loop_ubs=(128,))
    od = gguf_plan.tune(INK, 4096, free=f * GiB, want_cache=False)
    check(lp["n_cpu_moe"] <= od["n_cpu_moe"], f"{f} GiB free: never more CPU layers than the usual ladder ({lp['n_cpu_moe']} vs {od['n_cpu_moe']})")

# 4b. LAUNCHER-1303 follow-up: a recorded load at the rule's -ub 128 (PC 4k: compute 153.3 MiB with the bias, KV 768 MiB) replaces the estimates in loop_plan
mrec = {"buffers": {128: {"compute_mib": 153.3, "context_mib": 768.0}}}
lm_ = gguf_plan.tune(INK, 4096, free=free_pc, want_cache=False, loop_ubs=(128,), measured=mrec)
check(lm_["ub"] == 128 and lm_["compute_mib"] == 153.3 and lm_["loop_bias_mib"] == 0, f"loop_plan with a recorded -ub 128 load: its compute buffer {lm_['compute_mib']} MiB, bias not counted twice")
check(lm_["n_cpu_moe"] <= new["n_cpu_moe"], f"a recorded load never puts more layers on the CPU than the estimate ({lm_['n_cpu_moe']} vs {new['n_cpu_moe']})")
check(any(r["setting"] == "gpu_kv_mib" and r["source"] == "measured" for r in lm_["inputs"]), "the plan file marks the KV figure measured")

# 5. the launcher passes the rule's -ub (source check: tune_launch and inkling_loop_stage share LOOP_RULE_UB)
src = launcher_src.read_launcher_src()
check('kw["loop_ubs"] = LOOP_UBS if loop_fit_on() else (LOOP_RULE_UB,)' in src and "pick = LOOP_RULE_UB" in src, "the launcher plans at the -ub its looped-model rule runs")
check('kw["loop_n_head"] = 0' in src, "--exact / --cpu-only keep the old plan (bias not counted)")

# 6. LAUNCHER-1303 critic: the bias only in loop_plan's plans and only on Vulkan
#    a looped header with no loop_ubs (the stock check, the OOM retry tune_free, the multi-GPU probe, fast_kv_hint, a CUDA launch) plans as before c72af89: no bias
#    (pre-c72af89 default loop_n_head=0); laptop 4060 CUDA, -ub 2048, 4k: 547 MiB of compute in all where the dense bias alone would be 1536
bad = []
for ctx in (4096, 65536):
    for f in (7.5, 11.0, 15.06, 23.0):
        for kw in ({"plugin": False}, {"plugin": True}, {"plugin": True, "cut_block": False}, {"reserve_gb": 1.0, "plugin": False}, {"ub": 2048}):
            d, z = gguf_plan.tune(INK, ctx, free=f * GiB, want_cache=False, **kw), gguf_plan.tune(INK, ctx, free=f * GiB, want_cache=False, loop_n_head=0, **kw)
            if d != z or d["loop_bias_mib"]:
                bad.append((ctx, f, kw))
check(not bad, f"looped header, no loop_ubs (stock check / OOM retry / probe shapes): the plan without the bias, = loop_n_head 0 ({bad or 'all equal'})")
h0 = gguf_plan.tune(INK, 65536, free=11 * GiB, want_cache=False)
check(h0["compute_mib"] < 2 * 65536 * h0["ub"] * 24 * 4 / MiB, f"64k -ub {h0['ub']}: compute {h0['compute_mib']:.0f} MiB holds no dense bias ({2 * 65536 * h0['ub'] * 24 * 4 / GiB:.0f} GiB)")
#    loop_plan on Vulkan (the launcher passes loop_ubs and the header's head count) is unchanged: header default = explicit heads, at -ub 128 with the bias
for f in (11.0, 15.06):
    v_d = gguf_plan.tune(INK, 4096, free=f * GiB, want_cache=False, loop_ubs=(128,))
    v_x = gguf_plan.tune(INK, 4096, free=f * GiB, want_cache=False, loop_ubs=(128,), loop_n_head=24)
    check(v_d == v_x and v_d["ub"] == 128 and v_d["loop_bias_mib"] == 96, f"{f} GiB, loop_ubs (128,): loop_plan at -ub 128 with the 96 MiB bias, {v_d['n_cpu_moe']} CPU layers")
check(gguf_plan.tune(INK, 4096, free=15.06 * GiB, want_cache=False, loop_ubs=(128,))["n_cpu_moe"] == 3, "15.06 GiB 4k: 3 CPU layers, as on experimental 1ea1074 (pinned)")
#    the launcher asks for it only on a Vulkan server
import types   # noqa: E402
import moe_cache as mc   # noqa: E402
mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the looped-model rules beneath the never-slower floor; the floor itself: tests/floor_test.py
A = types.SimpleNamespace
VK, CU = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)\n", "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (7806 MiB, 7600 MiB free)\n"
check(mc.vulkan_listing(VK) and not mc.vulkan_listing(CU) and not mc.vulkan_listing(None) and not mc.vulkan_listing(VK + CU.split("\n", 1)[1]), "vulkan_listing: Vulkan only")
check(mc.loop_bias_dense(A(vulkan_listing=True)) and not mc.loop_bias_dense(A(vulkan_listing=False)) and not mc.loop_bias_dense(A()), "loop_bias_dense: the server's device list")
check(mc.loop_bias_dense(A(), ("Vulkan1", "AMD Radeon RX 9070 XT", 15419, 16304)) and not mc.loop_bias_dense(A(), ("CUDA0", "RTX 4060", 7600, 7806)), "loop_bias_dense: the Windows GPU pick")
check("if a.exact or a.cpu_only or not lm_ or not loop_bias_dense(a, gpu) or loop_compact_ub(a, ls, extra, lm_)[0]:" in src and "a.vulkan_listing = vulkan_listing(dev_listing)" in src, "tune_launch passes loop_ubs / heads only on Vulkan")

# 7. PATCH-1336: compact (indexed) bias on b12931+ (MOE_CACHE_LOOP_UB=compact): measured buffer line, never above the largest measured -ub
#    laptop 4060 Vulkan, Inkling Q2_K_XL, b12931, --no-op-offload: 198.09 MiB at -ub 128, 792.37 at 512, 1584.73 at 1024, the same at 32k and 64k
for ctx in (32768, 65536):
    for u, real in ((128, 198.09), (512, 792.37), (1024, 1584.73)):
        check(gguf_plan.loop_compact_mib(ctx, u) >= real, f"loop_compact_mib({ctx}, {u}) = {gguf_plan.loop_compact_mib(ctx, u):.0f} >= measured {real}")
check(gguf_plan.LOOP_COMPACT_MAX_UB == mc.LOOP_COMPACT_MAX_UB == 1024, "one largest measured -ub for the planner and the launcher")
bad = []
for ctx in (4096, 32768, 65536):
    for f in (7.5, 11.0, 15.06):
        c = gguf_plan.tune(INK, ctx, free=f * GiB, want_cache=False, loop_n_head=0, loop_compact=True)
        if c["ub"] > 1024 or (c["ub"] <= 1024 and c["compute_mib"] < gguf_plan.loop_compact_mib(ctx, c["ub"]) - 1):
            bad.append((ctx, f, c["ub"], c["compute_mib"]))
check(not bad, f"loop_compact plans: -ub <= 1024 and the compact estimate ({bad or 'all'})")
o, n = gguf_plan.tune(INK, 32768, free=11 * GiB, want_cache=False, loop_n_head=0), gguf_plan.tune(INK, 32768, free=11 * GiB, want_cache=False, loop_n_head=0, loop_compact=True)
check(n["compute_mib"] > 770 and o["compute_mib"] <= 990, f"32k: the compact plan counts {n['compute_mib']:.0f} MiB at -ub {n['ub']} where the generic table said {o['compute_mib']:.0f} at -ub {o['ub']} (real 1585 at 1024)")
check('kw["loop_compact"] = True' in src, "the launcher passes loop_compact when the opt-in compact rule is on")

# 8b. LAUNCHER-1303 (a) (critic-opus-8 L2): the staging room by tensor, planned on the synthetic looped file (CI has no real Inkling file)
for f in (11.0, 13.74, 15.06):
    kw = dict(free=f * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
    sc, bt = gguf_plan.tune(INK, 65536, loop_stage_mib=668, **kw), gguf_plan.tune(INK, 65536, loop_stage_mib=668, loop_stage_by_tensor=True, **kw)
    if bt.get("loop_stage_dropped") or sc.get("loop_stage_dropped") or int(bt["n_cpu_moe"]) == 0:
        check(bt.get("loop_stage_dropped") == sc.get("loop_stage_dropped") or int(bt["n_cpu_moe"]) == 0, f"by tensor at {f} GiB: the dropped / nothing-on-the-CPU cases agree with the scalar plan")
        continue
    need = gguf_plan.loop_stage_mib_for(INK, int(bt["n_cpu_moe"]))
    check(int(bt["n_cpu_moe"]) <= int(sc["n_cpu_moe"]) and need is not None and abs(bt["compute_mib"] - gguf_plan.loop_compact_mib(65536, bt["ub"]) - need) < 1.5,
          f"by tensor at {f} GiB: {bt['n_cpu_moe']} CPU layers (scalar {sc['n_cpu_moe']}), compute {bt['compute_mib']:.0f} MiB holds the room for exactly those layers ({need:.0f} MiB)")
check('kw["loop_stage_by_tensor"] = True' in src, "the launcher passes loop_stage_by_tensor with the staging room")
check(abs(gguf_plan.LOOP_STAGE_MARGIN - 1.16) < 1e-9, "staging margin 1.16 (the residual against the unmargined fit is 1.149-1.164 x the largest tensor; the fit's +15 % covers the rest)")

# 8c. critic-opus-10 L4: layers 18-23 hold bigger expert tensors (the multi-pass case: a later CPU layer needs more room than the first ones), and the scalar fallback
INK2 = os.path.join(tmp, "inkling-loop-big.gguf")
inkling(INK2, big=range(18, 24))
calls = []
real_for = gguf_plan.loop_stage_mib_for
gguf_plan.loop_stage_mib_for = lambda path, n, layers=None: (calls.append(n), real_for(path, n, layers))[1]
seen_multi = False
for f in (13.5, 14.0, 14.5, 15.0, 16.0):
    del calls[:]
    kw = dict(free=f * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
    bt = gguf_plan.tune(INK2, 65536, loop_stage_mib=668, loop_stage_by_tensor=True, **kw)
    if bt.get("loop_stage_dropped") or int(bt["n_cpu_moe"]) == 0:
        check(bt.get("loop_stage_dropped") is True and int(bt["n_cpu_moe"]) <= 12, f"big tensors at {f} GiB: room for the copies would put a loop layer on the CPU: the plan is the unstaged one, marked dropped (critic-opus-8 L1 fixed point must not return a plan with no room and all once layers on the CPU)")
        continue
    need = real_for(INK2, int(bt["n_cpu_moe"]))
    got = bt["compute_mib"] - gguf_plan.loop_compact_mib(65536, bt["ub"])
    check(need is not None and got >= need - 1.5 and abs(bt.get("loop_stage_used_mib", -1) - got) < 1.5, f"big tensors at {f} GiB: {bt['n_cpu_moe']} CPU layers, room {got:.0f} MiB covers the layers it holds ({need:.0f} MiB), printed as the room kept")
    seen_multi = seen_multi or len(calls) > 1
check(seen_multi, "at least one plan needed a second pass (room for the bigger later tensors moved the layer count)")
gguf_plan.loop_stage_mib_for = lambda path, n, layers=None: None                # no per-tensor figure: the scalar room, the old plan
fb = gguf_plan.tune(INK2, 65536, loop_stage_mib=668, loop_stage_by_tensor=True, free=16.0 * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
sc = gguf_plan.tune(INK2, 65536, loop_stage_mib=668, free=16.0 * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
check(fb["n_cpu_moe"] == sc["n_cpu_moe"] and abs(fb["compute_mib"] - sc["compute_mib"]) < 0.01, f"no per-tensor figure: the scalar plan ({fb['n_cpu_moe']} CPU layers, {fb['compute_mib']:.0f} MiB)")
_why = next((x.get("why", "") for x in fb["inputs"] if x["setting"] == "gpu_compute_mib"), "")
check("largest once-used layer" in _why and "x 1.16" not in _why, "the scalar fallback names its source in the plan line")
gguf_plan.loop_stage_mib_for = real_for
_why = next((x.get("why", "") for x in bt["inputs"] if x["setting"] == "gpu_compute_mib"), "")
check("x 1.16" in _why and "+8 %" not in _why, "the by-tensor plan line names the margin x 1.16")

# 8d. critic-opus-8 M2 / M3: the printed lines through the launcher (fake Windows + Vulkan 9070 machine of launch_plan_test, the synthetic looped file, llama-server b12969)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launch_plan_test as lpt_  # noqa: E402
_keep_b = (mc.ls_build, mc.ls_build_cached)
mc.ls_build = lambda ls: 12969
mc.ls_build_cached = lambda ls: 12969
try:
    with tempfile.TemporaryDirectory() as _t:
        _r = lpt_.run_case("win", ["--ctx", "8192", "--ram", "32", "--vram", "10"], [], INK, _t)
        _txt = _r["stdout"] + _r["stderr"]
        _n = next((int(l.split("planner's ")[1].split(" ")[0]) for l in _txt.split("\n") if "expert placement by use count" in l), None)
        _want = f"{gguf_plan.loop_stage_mib_for(INK, _n):.0f} MiB kept free for the copy" if _n else None
        _scalar = f"{mc.loop_stage_bytes(INK) / 1048576:.0f} MiB kept free"
        check(_n is not None and _want in _txt and _scalar not in _txt, f"M2: the op-offload line names the by-tensor room ({_want}), not the largest layer ({_scalar})")
        _real_for = gguf_plan.loop_stage_mib_for
        gguf_plan.loop_stage_mib_for = lambda path, n, layers=None: (_real_for(path, n, layers) + 100.0) if layers is not None else _real_for(path, n, layers)      # the final CPU set needs 100 MiB more than the plan kept
        try:
            _r = lpt_.run_case("win", ["--ctx", "8192", "--ram", "32", "--vram", "10"], [], INK, _t)
        finally:
            gguf_plan.loop_stage_mib_for = _real_for
        _txt = _r["stdout"] + _r["stderr"]
        check("the final CPU set's largest expert tensor (316 MiB with its margin) is more than the 216 MiB the plan kept free for op-offload's copies (a later stage changed the CPU layers)" in _txt and "loop layers are on the CPU: op-offload would copy" not in _txt and "MiB kept free for the copy" not in _txt, "critic-13 low: a final CPU set that needs more than the plan kept: op-offload is refused with that reason (the check can fire)")
        _r = lpt_.run_case("win", ["--ctx", "65536", "--ram", "32", "--vram", "13.58", "--always-plugin", "--ub", "4096"], [], INK, _t)
        _txt = _r["stdout"] + _r["stderr"]
        check("above the measured compact range (-ub 1024)" in _txt and "compact-bias compute-buffer sizing at -ub" not in _txt,
              "M3: a typed -ub 4096 prints the forecast line and not the 'compact sizing is not used' note")
        _r = lpt_.run_case("win", ["--ctx", "65536", "--ram", "32", "--vram", "13.58", "--always-plugin"], [], INK, _t)
        check("above the measured compact range" not in (_r["stdout"] + _r["stderr"]), "M3: no -ub of yours: no forecast line")
finally:
    mc.ls_build, mc.ls_build_cached = _keep_b

# 9. LAUNCHER-1598: a typed -ub above 1024 on a compact-bias build is planned with the compact line carried up in -ub, not the dense bias (48 GiB at 64k -ub 4096)
_kw9 = dict(free=13.58 * GiB, want_cache=False, ub=4096, plugin=True, loop_compact_fit=True)
_d = gguf_plan.tune(INK, 65536, loop_n_head=24, **_kw9)
_c = gguf_plan.tune(INK, 65536, loop_n_head=0, loop_compact=True, loop_compact_over=True, **_kw9)
check(_d["compute_mib"] > 40000 and abs(_c["compute_mib"] - gguf_plan.loop_compact_mib(65536, 4096, True)) < 2 and int(_c["n_cpu_moe"]) <= int(_d["n_cpu_moe"]),
      f"typed -ub 4096 at 64k: compute {_d['compute_mib']:.0f} MiB (dense bias) -> {_c['compute_mib']:.0f} (compact line), CPU layers {_d['n_cpu_moe']} -> {_c['n_cpu_moe']}")
_why = next((x.get("why", "") for x in _c["inputs"] if x["setting"] == "gpu_compute_mib"), "")
check("above the largest measured -ub" in _why and "forecast" in _why, "the plan line says the figure is carried above the measured -ub (forecast)")
src8 = launcher_src.read_launcher_src()
check("_over_scope" in src8 and "not _over_scope and not getattr(a, \"loop_compact_note_said\"" in src8, "the 'compact sizing is not used' note is skipped where the -ub-over branch applies (critic-opus-8 M3)")
check("loop_stage_mib_for(model_parts(model)[0], 0, layers=" in src8, "the op-offload line and its room test use the by-tensor figure (critic-opus-8 M2)")
check('kw["loop_compact_over"] = True' in src8 and "over_ok=True" in src8, "the launcher passes loop_compact_over for a typed -ub above 1024 inside the compact scope")

# 8. INKLING-1250: the compact-bias default plans at -ub <= 512 and keeps room for op-offload's copies only when layers are on the CPU
for f in (11.0, 13.74, 15.06):
    kw = dict(free=f * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
    n, c = gguf_plan.tune(INK, 65536, **kw), gguf_plan.tune(INK, 65536, loop_stage_mib=668, **kw)
    once = gguf_plan.loop_once_layers(INK)
    ok = c["ub"] <= 512 and n["ub"] <= 512 and ((n["n_cpu_moe"] == 0 and c == n) or (c.get("loop_stage_dropped") and c["n_cpu_moe"] == n["n_cpu_moe"])
        or (abs(c["compute_mib"] - gguf_plan.loop_compact_mib(65536, c["ub"]) - 668) < 1.5 and n["n_cpu_moe"] <= c["n_cpu_moe"] <= once))
    m = gguf_plan.tune(INK, 65536, loop_stage_mib=668, measured={"buffers": {512: {"compute_mib": 600.0}}}, **kw)
    check(m.get("loop_stage_dropped") or m["n_cpu_moe"] == 0 or m["compute_mib"] >= gguf_plan.loop_compact_mib(65536, 512) + 668 - 1, f"a smaller recorded buffer never removes the room for op-offload's copies ({m['compute_mib']:.0f} MiB)")
    check(ok, f"compact default at {f} GiB free: -ub {c['ub']}, {c['n_cpu_moe']} CPU layers, compute {c['compute_mib']:.0f} MiB (without staging {n['n_cpu_moe']} layers, {n['compute_mib']:.0f})")

# 9. INKLING-1250 128k cliff (12-11): a compact-bias plan capped below 512 is planned at its cap (the stock -ub 256 step; the plugin rule's -ub 128 with the compact bias, review F9)
for cap, plug in ((256, False), (128, True)):
    t = gguf_plan.tune(INK, 131072, free=13.44 * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=cap, plugin=plug)
    d = gguf_plan.tune(INK, 131072, free=13.44 * GiB, want_cache=False, ub=128, loop_n_head=24, plugin=plug)
    check(t["ub"] == cap and abs(t["compute_mib"] - gguf_plan.loop_compact_mib(131072, cap)) < 1.5 and int(t["n_cpu_moe"]) < int(d["n_cpu_moe"]),
          f"compact plan capped at -ub {cap} (plugin {plug}): planned at {t['ub']}, {t['compute_mib']:.0f} MiB, {t['n_cpu_moe']} CPU layers (dense-bias sizing: {d['n_cpu_moe']})")
t = gguf_plan.tune(INK, 131072, free=13.44 * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
check(t["ub"] == 512, "the default cap 512 still plans at 512")
# Codex critic a2f75ec2: with MOE_CACHE_PLAN_RULE=1 the rule's table has no -ub 256 / 128 row; a capped compact plan must still be planned at its cap, never fall back to 512
_old_rule = os.environ.get("MOE_CACHE_PLAN_RULE")
os.environ["MOE_CACHE_PLAN_RULE"] = "1"
try:
    for cap, plug in ((256, False), (128, True)):
        t = gguf_plan.tune(INK, 131072, free=13.44 * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=cap, plugin=plug)      # no except: any error is a failure of the test, not a pass
        check(t["ub"] == cap, f"NJAE_PLAN_RULE=1: compact plan capped at -ub {cap} (plugin {plug}) is planned at {t['ub']}")
finally:
    if _old_rule is None: os.environ.pop("MOE_CACHE_PLAN_RULE", None)
    else: os.environ["MOE_CACHE_PLAN_RULE"] = _old_rule
# critic 76a8a0d0 m2: a one-entry ladder (cap below 512) is taken even when its room is negative, as the 512 floor always was: the plan stays at the cap and puts every
# expert layer it must on the CPU (no smaller -ub is invented, no crash); the launcher's headroom check then refuses the step
for cap in (256, 128):
    t = gguf_plan.tune(INK, 131072, free=5.0 * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=cap, plugin=False)
    check(t["ub"] == cap and int(t["n_cpu_moe"]) == 24, f"one-entry ladder -ub {cap}, room negative at 5 GiB: planned at {t['ub']}, {t['n_cpu_moe']} CPU layers (all)")

# 10. INKLING-1250 critic m-4 (12-11): the compact-bias buffer on the PC (Windows AMD Vulkan) is the fit of its recorded loads, +15 %; elsewhere the older sizing stays
for ctx, u, real in ((8192, 512, 193.5), (65536, 512, 367.6), (65536, 1024, 726.0), (131072, 128, 140.4), (131072, 128, 142.31)):
    f = gguf_plan.loop_compact_mib(ctx, u, fit=True)
    check(real <= f <= real * 1.2, f"PC fit {ctx} -ub {u}: {f:.1f} MiB covers the recorded {real} by at most 20 %")
    check(abs(gguf_plan.loop_compact_fit_mib(ctx, u) / gguf_plan.LOOP_COMPACT_FIT_MARGIN / real - 1) < 0.02, f"PC fit {ctx} -ub {u}: the line itself within 2 % of {real}")
check(abs(gguf_plan.loop_compact_mib(131072, 512, fit=True) - 648.8) < 1 and abs(gguf_plan.loop_compact_mib(131072, 256, fit=True) - 324.4) < 1,
      "128k: 649 MiB at -ub 512, 324 at -ub 256 (the old sizing: 1270 / 635)")
check(gguf_plan.loop_compact_mib(131072, 512) > 1200, "without fit the older sizing is unchanged (errs high)")
for f in (12.8, 13.44):
    o = gguf_plan.tune(INK, 131072, free=f * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False)
    n = gguf_plan.tune(INK, 131072, free=f * GiB, want_cache=False, loop_n_head=0, loop_compact=True, loop_ub_max=512, plugin=False, loop_compact_fit=True)
    note_ = next((x for x in n["inputs"] if x["setting"] == "gpu_compute_mib"), {})
    check(n["ub"] == 512 and abs(n["compute_mib"] - gguf_plan.loop_compact_mib(131072, 512, fit=True)) < 1.5 and int(n["n_cpu_moe"]) <= int(o["n_cpu_moe"])
          and "our PC's fit of its recorded loads" in str(note_.get("why", "")), f"tune with the PC fit at {f} GiB: {n['compute_mib']:.0f} MiB, {n['n_cpu_moe']} CPU layers (old {o['n_cpu_moe']}); {str(note_.get('why', ''))[:120]}")
VK0 = ("Vulkan1", "AMD Radeon RX 9070 XT", 15419, 16304)
VK_8G = ("Vulkan1", "AMD Radeon RX 7600", 7600, 8176)
VK_24G = ("Vulkan1", "AMD Radeon RX 7900 XTX", 23000, 24560)
VK_16G_ARC = ("Vulkan1", "Intel Arc A770", 15000, 16000)
for env_, g, win, want in ((None, VK0, True, True), (None, VK0, False, False), (None, ("CUDA0", "NVIDIA GeForce RTX 4060 Laptop GPU", 7600, 7806), True, False),
                           (None, ("Vulkan0", "NVIDIA GeForce RTX 4060 Laptop GPU", 7600, 7806), True, False), (None, None, True, False), (None, None, False, False),
                           (None, VK_8G, True, False), (None, VK_24G, True, False), (None, VK_16G_ARC, True, False),
                           ("0", VK0, True, False), ("1", ("CUDA0", "RTX 4060", 7600, 7806), False, True), ("1", VK_24G, True, True)):
    if env_ is None:
        os.environ.pop("MOE_CACHE_LOOP_COMPACT_FIT", None)
    else:
        os.environ["MOE_CACHE_LOOP_COMPACT_FIT"] = env_
    on, why = mc.loop_compact_fit_why(g, windows=win)
    in_scope = env_ is None and want                        # the measured class: no line (the plan prints only a reason for leaving it)
    no_gpu = False
    check(on is want and (why is None) == (in_scope or no_gpu), f"loop_compact_fit_why({env_}, {g and g[1]}, windows {win}) = {on}, {why}")
    if env_ is None and not win:
        check(why is not None and "not Windows" in why and "NJAE_LOOP_COMPACT_FIT=1" in why, "Linux (gpu None, as tune_launch has it): the older sizing is chosen with a printed reason")
    elif env_ is None and g is None:
        check(why is not None and "no GPU listing" in why and "NJAE_LOOP_COMPACT_FIT=1" in why, "Windows with no GPU listing: the older sizing is chosen with a printed reason")
    elif env_ is None and g is not None and not want:     # outside the scope: the older sizing, and the line says why and how to force the fit on
        check("NJAE_LOOP_COMPACT_FIT=1" in why and "RX 9070 XT" in why, f"outside the scope the line names the measured card and the switch: {g[1]}")
os.environ.pop("MOE_CACHE_LOOP_COMPACT_FIT", None)
src_ = launcher_src.read_launcher_src()
check('kw["loop_compact_fit"], _lcf_why = loop_compact_fit_why(gpu)' in src_, "tune_launch passes the scope rule to the planner for every compact-bias plan")

# 8e. critic F1 (ENGINE-1639 N1): the -ot line names whose rule it is on the real launch path. The Inkling-like start adds its own rule (inkling_loop_stage); a user -ot after -- is the user's.
_keep_c = (mc.ls_build, mc.ls_build_cached)
mc.ls_build = lambda ls: 12969
mc.ls_build_cached = lambda ls: 12969
try:
    with tempfile.TemporaryDirectory() as _t:
        _r = lpt_.run_case("win", ["--ctx", "65536", "--ram", "32", "--vram", "13.58", "--always-plugin"], [], INK, _t)
        _l = next((l for l in (_r["stdout"] + _r["stderr"]).split("\n") if "placed on the CPU side by -ot are managed by the cache" in l), "")
        check("the launcher's own -ot rule" in _l and "your -ot rule" not in _l, f"F1: the Inkling-like start names the launcher's own rule ({_l[:150]})")
        for _vr in ("13.58", "24"):
            _r = lpt_.run_case("win", ["--ctx", "65536", "--ram", "32", "--vram", _vr, "--always-plugin"], ["-ot", r"blk\.(0|1)\.ffn_(gate_up|gate|up|down)_exps\.weight=CPU"], INK, _t)
            _txt = _r["stdout"] + _r["stderr"]
            _l = next((l for l in _txt.split("\n") if "placed on the CPU side by -ot are managed by the cache" in l), "")
            check("expert placement by use count" not in _txt and "the launcher's own -ot rule" not in _txt and (not _l or "your -ot rule" in _l),
                  f"F1/R1 at --vram {_vr}: with a typed -ot the launcher adds no rule beside it and never calls the line its own ({_l[:120] or 'the line is not printed on this path'})")
finally:
    mc.ls_build, mc.ls_build_cached = _keep_c


# 8f. LAUNCHER-1692 (rule 8): a rule given through LLAMA_ARG_OVERRIDE_TENSOR is YOUR placement. llama-server (common/arg.cpp b13565) handles variables BEFORE the command line and -ot APPENDS,
# so with both set both lists are used, the variable's first. The launcher plans exactly that, names it in the start line, and removes the variable from its own environment (the server sees each rule once).
_keep_d = (mc.ls_build, mc.ls_build_cached, mc.llama_arg_env_lines)
mc.ls_build = lambda ls: 12969
mc.ls_build_cached = lambda ls: 12969
_ENV_OT = r"blk\.(0|1)\.ffn_(gate_up|gate|up|down)_exps\.weight=CPU"
_FLAG_OT = r"blk\.(2)\.ffn_(gate_up|gate|up|down)_exps\.weight=CPU"
_seen_env = []
_real_lael = mc.llama_arg_env_lines
mc.llama_arg_env_lines = lambda cmd, environ=None: (_seen_env.append("LLAMA_ARG_OVERRIDE_TENSOR" in mc.child_environ([])), _real_lael(cmd, environ))[1]      # does the server's environment still hold the variable, read after the fold
try:
    with tempfile.TemporaryDirectory() as _t:
        def _env_run(vram, extra, env_value=_ENV_OT, opts=()):
            del _seen_env[:]
            _r = lpt_.run_case("win", ["--ctx", "65536", "--ram", "32", "--vram", vram, "--always-plugin", *opts], extra, INK, _t, call=lambda: os.environ.__setitem__("LLAMA_ARG_OVERRIDE_TENSOR", env_value))
            _txt = _r["stdout"] + _r["stderr"]
            return _txt, next((l for l in _txt.split("\n") if "placed on the CPU side by -ot are managed by the cache" in l), ""), _r
        _txt, _l = _env_run("24", [])[:2]
        check("your -ot rule" in _l and "GiB" in _l and "6 expert tensor(s) of 2 layer(s)" in _l and "nothing to manage" not in _txt and "LLAMA_ARG_OVERRIDE_TENSOR is set: taken as your -ot rule" in _txt and "do not count it" not in _txt,
              f"LAUNCHER-1692 at --vram 24: an env-only -ot is named as your rule with its size (not 'all experts fit') ({_l[:150]})")
        check(_seen_env and all(v is False for v in _seen_env), "LAUNCHER-1692 (critic F2): the variable is left out of the server environment once it is a flag (the server sees each rule once)")
        _txt, _l = _env_run("13.58", [])[:2]
        check("expert placement by use count" not in _txt and "the launcher's own -ot rule" not in _txt and "taken as your -ot rule" in _txt and "NOT used" not in _txt and "do not count it" not in _txt,
              "LAUNCHER-1692 at --vram 13.58: an env-only -ot stops the launcher adding a rule of its own, and nothing says the variable is ignored")
        _txt, _l = _env_run("24", ["-ot", _FLAG_OT])[:2]
        check("your -ot rule" in _l and "9 expert tensor(s) of 3 layer(s)" in _l and "llama-server uses both lists, the variable's rules first" in _txt and "NOT used" not in _txt,
              f"LAUNCHER-1692 (critic F1): with the variable AND -ot after --, both lists are counted (variable first) and the line says both are used ({_l[:150]})")
        for _spell in (["--override_tensor", _FLAG_OT], ["--override-tensor=" + _FLAG_OT], ["--override_tensor=" + _FLAG_OT]):
            _txt, _l = _env_run("24", _spell)[:2]
            check("your -ot rule" in _l and "9 expert tensor(s) of 3 layer(s)" in _l and "both lists" in _txt and "NOT used" not in _txt,
                  f"LAUNCHER-1692 (outside review): {_spell[0].split('=')[0]} (llama.cpp turns _ into - in a -- argument) is the same -ot flag: counted with the variable's rules, no second copy ({_l[:110]})")
        _txt, _l = _env_run("24", [], opts=("--exact",))[:2]
        check("taken as your -ot rule" not in _txt and "do not count it" in _txt and _seen_env and all(v is True for v in _seen_env),
              "LAUNCHER-1692: with --exact the variable is neither planned nor removed, and the old 'not counted' warning stays")
        _txt, _l, _r = _env_run("24", [], env_value="   ")
        check(_r["rc"] in (0, None) and "taken as your -ot rule" in _txt, f"LAUNCHER-1692 (critic N1): a whitespace-only value is passed on as llama-server would read it, the plan does not crash (rc {_r['rc']})")
finally:
    mc.ls_build, mc.ls_build_cached, mc.llama_arg_env_lines = _keep_d
check("LLAMA_ARG_OVERRIDE_TENSOR" not in os.environ, "LAUNCHER-1692 (outside review): the tests of 8f leave no LLAMA_ARG_OVERRIDE_TENSOR in the environment")

shutil.rmtree(tmp, ignore_errors=True)
print("loop plan checks: " + (f"{fails} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
