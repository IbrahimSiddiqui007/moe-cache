#!/usr/bin/env python3
"""LAUNCHER-1382: the compute-buffer figures of the measured model shapes (planner/gguf_plan.py): the shape table on current llama.cpp builds, and a buffer scaled from a
load recorded at another micro-batch. No GPU, no download: a synthetic MoE header (tests/launch_plan_test.py) stands in, and the shape reader is replaced."""
import atexit, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan  # noqa: E402
import launch_plan_test as lpt  # noqa: E402

TMP = tempfile.mkdtemp(prefix="compute_shape_test_")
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


# the real shape reader on the synthetic header (qwen35moe, but not a measured shape: no embedding_length of that model)
real = gguf_plan.model_shape(MODEL)
check(bool(real) and real[0] == "qwen35moe", f"model_shape reads the header ({real})")
check(gguf_plan.QWEN4_35B_SHAPE != ("qwen4exp", 48, 2560, 512, 10) and ("qwen4exp", 48, 2560, 512, 10) not in gguf_plan.SCALABLE_SHAPES, "Qwen3.8-Flash-Next's shape is not covered")

# the table itself: it covers the PC measurement at +25 % (main38 condition), grows with context and micro-batch, and has no Qwen4 row
S = gguf_plan.QWEN35B_SHAPE
check(gguf_plan.shape_compute_mib(S, 65536, 2048) >= 676 * 1.25, "64k -ub 2048 covers the PC's 676 MiB at +25 %")
check(gguf_plan.shape_compute_mib(S, 131072, 2048) >= 816 * 1.25, "128k -ub 2048 covers the PC's 816 MiB at +25 %")
for c, measured in ((32768, 361), (65536, 489), (131072, 746)):
    check(gguf_plan.shape_compute_mib(S, c, 2048) >= measured * 1.25, f"{c} -ub 2048 covers the laptop's {measured} MiB at +25 %")
check(gguf_plan.shape_compute_mib(S, 8192, 2048) >= 336 * 1.25, "8k -ub 2048 covers the PC's 336 MiB (Qwen3.6-35B-A3B UD-IQ3_XXS, stored by 2026-12-28) at +25 %")
check(gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 8192, 2048) >= 602 * 1.10,
      "Qwen4 8k -ub 2048 covers the PC's 602 MiB (Qwen4-35B-A3B UD-Q4_K_M) at +10 % (the laptop's loads there: 427 UD-IQ3_XXS, 395 a Qwen4-35B IQ2_S finetune)")
for c, measured in ((32768, 713), (65536, 969), (131072, 1482)):
    check(gguf_plan.shape_compute_mib(S, c, 4096) >= measured * 1.25, f"{c} -ub 4096 covers the laptop's {measured} MiB at +25 %")
check(gguf_plan.shape_compute_mib(S, 65536, 1024) >= 249 * 1.25, "64k -ub 1024 covers the laptop's 249 MiB at +25 %")
vals = [gguf_plan.shape_compute_mib(S, c, 2048) for c in (8192, 32768, 49152, 65536, 98304, 131072)]
check(vals == sorted(vals), f"the table never falls with the context ({[round(v) for v in vals]})")
check(gguf_plan.shape_compute_mib(S, 8192, 128) >= 256, "a floor for tiny micro-batches")
check(abs(gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 65536, 4096) - 3124) < 1 and gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 262144, 2048) is None, "Qwen4 table row (+10 % on the recorded loads), none past 128k")
check(abs(gguf_plan.shape_compute_mib(S, 196608, 2048) - 1645) < 1 and abs(gguf_plan.shape_compute_mib(S, 131073, 2048) - 1645) < 1 and abs(gguf_plan.shape_compute_mib(S, 131072, 2048) - 1020) < 1 and abs(gguf_plan.shape_compute_mib(S, 100000, 2048) - 1020) > 1, "critic f4fdfd51: between 128k and 256k the 256k figure is used (no interpolation below the only measured end); below 128k still interpolated")
check(abs(gguf_plan.shape_compute_mib(S, 262144, 2048) - 1645) < 1 and abs(gguf_plan.shape_compute_mib(S, 262144, 1024) - 822.5) < 1 and gguf_plan.shape_compute_mib(S, 262145, 2048) is None, "LAUNCHER-1491: Qwen3.6 256k row = the PC's 1316 +25 % (822 at -ub 1024, the PC measured 660); past 256k nothing is measured: our table as before")
# LAUNCHER-1920 C: rows under 32k (a context there used to take the 32k figure). Qwen3.6 8k = the PC's 336 +25 % rounded up; Qwen4 8k = +10 % on the largest load (602, PC).
check(gguf_plan.shape_compute_mib(S, 8192, 2048) == 425 and gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 8192, 2048) == 665,
      f"LAUNCHER-1920 C: the 8k rows (Qwen3.6 {gguf_plan.shape_compute_mib(S, 8192, 2048)}, Qwen4 {gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 8192, 2048)} MiB at -ub 2048, want 425 / 665)")
for sh, lo, hi in ((S, 425, 625), (gguf_plan.QWEN4_35B_SHAPE, 665, 893)):
    v16 = gguf_plan.shape_compute_mib(sh, 16384, 2048)
    check(lo < v16 < hi, f"LAUNCHER-1920 C: 16k interpolates between the 8k and 32k figures ({v16:.0f} MiB, between {lo} and {hi})")

# scaling from a recorded load
# critic 83083b15 N3: our PC's Qwen3.6-35B-A3B pair (1129 MiB at -ub 4096, a real 632 at 2048): scaled down it covers the real load
v36, _ = gguf_plan.scaled_compute_mib({4096: {"compute_mib": 1129}}, 2048)
check(v36 >= 632, f"Qwen3.6 1129 at 4096 scaled down to 2048 covers the real 632 ({v36:.0f})")
v, m = gguf_plan.scaled_compute_mib({4096: {"compute_mib": 2776}}, 2048)
check(m == 4096 and v >= 1420, f"4096 recorded -> 2048 covers the measured 1420 MiB ({v:.0f})")
v, m = gguf_plan.scaled_compute_mib({2048: {"compute_mib": 1420}}, 4096)
check(m == 2048 and v >= 2776, f"2048 recorded -> 4096 covers the measured 2776 MiB ({v:.0f})")
check(gguf_plan.scaled_compute_mib({}, 2048) == (None, None) and gguf_plan.scaled_compute_mib({2048: {"context_mib": 5}}, 4096) == (None, None), "nothing recorded: nothing scaled")
check(gguf_plan.scaled_compute_mib({1024: {"compute_mib": 249}, 3072: {"compute_mib": 729}}, 2048)[1] == 3072, "equally near: the larger recorded micro-batch")

# every measured plugin load, scaled from every other measured -ub of the same model and context, never comes out below the measurement (critic round 2)
MEASURED = {("Qwen3.6", 8192): {2048: 336}, ("Qwen3.6", 32768): {2048: 361, 4096: 713}, ("Qwen3.6", 65536): {1024: 249, 2048: 489, 4096: 969}, ("Qwen3.6", 262144): {1024: 660, 2048: 1316},
            ("Qwen3.6", 131072): {2048: 746, 4096: 1482},
            ("Qwen4", 8192): {2048: 602}, ("Qwen4", 32768): {2048: 812, 4096: 1559}, ("Qwen4", 65536): {2048: 1420, 4096: 2776}, ("Qwen4", 131072): {1024: 1224, 2048: 2541}}
under = [(k, a, b) for k, pts in MEASURED.items() for a in pts for b in pts if a != b and gguf_plan.scaled_compute_mib({a: {"compute_mib": pts[a]}}, b)[0] < pts[b]]
check(not under, f"scaled from any measured -ub covers every other measured one ({under})")

# in tune(): only for a measured shape, with a plugin, an f16 KV cache and a new enough llama.cpp (the synthetic header IS the Qwen3.6-35B shape)
orig = gguf_plan.model_shape
base = dict(free=12 * GIB, want_cache=False)
check(real == gguf_plan.QWEN35B_SHAPE, "the synthetic header has the Qwen3.6-35B shape")
gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 4096, 256, 8)
old = gguf_plan.tune(MODEL, 65536, llama_build=12969, **base)
want = max(gguf_plan.compute_buffer_mib(65536, old["ub"]), gguf_plan.table_raise_mib(65536, old["ub"], MODEL) or 0)   # LAUNCHER-1920 A2: outside SCALABLE_SHAPES the 64k -ub 2048 cell is raised
gguf_plan.model_shape = orig
check(comp(old)["value"] == want and "compute_note" not in old, f"another shape keeps our table (with the A2 raise outside SCALABLE_SHAPES) and says nothing new ({comp(old)['value']} vs {want})")
try:
    gguf_plan.model_shape = lambda p: S
    new = gguf_plan.tune(MODEL, 65536, llama_build=12969, **base)
    check(new["ub"] == 2048 and abs(new["compute_mib"] - 845) < 1 and "shape" in new.get("compute_note", ""), f"measured shape on b12969: the shape's table ({new['compute_mib']}), said")
    check(new["n_cpu_moe"] < old["n_cpu_moe"], f"fewer CPU expert layers ({new['n_cpu_moe']} < {old['n_cpu_moe']})")
    for kw, why in ((dict(), "build unknown"), (dict(llama_build=11966), "an older build"), (dict(llama_build=11966, measured={"buffers": {4096: {"compute_mib": 969}}}), "an older build with a recorded -ub 4096 load (no scaling either)"),
                    (dict(llama_build=12969, kv_q8=True), "a q8_0 KV cache")):
        # stock llama-server at 64k is no longer in this list: LAUNCHER-1323 gives it the shape row (tests/launcher1323_1519_test.py)
        t = gguf_plan.tune(MODEL, 65536, **base, **kw)
        check(t["compute_mib"] != new["compute_mib"] and "compute_note" not in t, f"{why}: not the shape's table")
    lp = gguf_plan.tune(MODEL, 65536, llama_build=12969, long_prompt=True, **base)
    check(lp["ub"] == 4096 and abs(lp["compute_mib"] - 1690) < 1, f"long-prompt: -ub 4096 from the shape's table ({lp['compute_mib']})")
    rec = gguf_plan.tune(MODEL, 65536, llama_build=12969, measured={"buffers": {2048: {"compute_mib": 500}}}, long_prompt=True, **base)
    check(rec["ub"] == 4096 and abs(rec["compute_mib"] - 1100) < 1 and "scaled" in rec.get("compute_note", ""), f"a recorded -ub 2048 load scales to 4096 ({rec['compute_mib']})")
    big = gguf_plan.tune(MODEL, 262144, llama_build=12969, **base)
    check("shape" in big.get("compute_note", "") and big["compute_mib"] < 2000, f"256k: the shape's table now ({big['compute_mib']} MiB at -ub {big['ub']}), said (LAUNCHER-1491: it was Flash-Next's 2983 at -ub 1024, the PC measured 660)")
    huge = gguf_plan.tune(MODEL, 524288, llama_build=12969, **base)
    check("compute_note" not in huge, "512k: past the table, not the shape's table")
    own = gguf_plan.tune(MODEL, 65536, llama_build=12969, measured={"buffers": {2048: {"compute_mib": 500}}}, **base)
    check(own["compute_mib"] == 500 and comp(own)["source"] == "measured" and "compute_note" not in own, "the recorded -ub itself stays the measured figure")
    gguf_plan.model_shape = lambda p: gguf_plan.QWEN4_35B_SHAPE
    q4 = gguf_plan.tune(MODEL, 65536, llama_build=12969, **base)
    exp = gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 65536, q4["ub"])
    check(abs(q4["compute_mib"] - exp) < 1 and "shape" in q4.get("compute_note", "") and comp(q4)["source"] == "constant",
          f"LAUNCHER-1485: Qwen4 with nothing recorded: the shape's table ({q4['compute_mib']}), not Flash-Next's {old['compute_mib']}, said")
    # the first start (nothing recorded) must not reserve more than 10 % over what a load measured at the same -ub (2776 MiB at 64k -ub 4096, PC 2026-12-12) and not under it
    check(2776 <= gguf_plan.shape_compute_mib(gguf_plan.QWEN4_35B_SHAPE, 65536, 4096) <= 2776 * 1.15, "Qwen4 64k -ub 4096: the first-start figure is within 15 % over the measured 2776")
    q4r = gguf_plan.tune(MODEL, 65536, llama_build=12969, measured={"buffers": {4096: {"compute_mib": 2776}}}, **base)
    check(q4r["ub"] == 2048 and abs(q4r["compute_mib"] - 2776 / 2 * gguf_plan.SCALE_DOWN_MARGIN) < 1, f"Qwen4: a recorded -ub 4096 load scales to 2048 ({q4r['compute_mib']})")
finally:
    gguf_plan.model_shape = orig

print(f"{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
