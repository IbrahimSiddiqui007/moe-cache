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
    check(mc.kv_plan_type([], True) is True, "the launcher's own q8_0 (it adds -ctk / -ctv itself) wins over the environment")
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
sys.exit(1 if fails else 0)
