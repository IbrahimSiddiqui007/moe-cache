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
        lines[name] = [l for l in (r["stdout"] + r["stderr"]).splitlines() if l.startswith("moe-cache: compute buffer ") and gguf_plan.COMPUTE_TABLE_LABEL in l]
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
