#!/usr/bin/env python3
"""DECODE-1424: the per-vendor default of patch 0112 (Vulkan integer-dot mat-vec for IQ2/IQ3 weights, GGML_VK_MMVQ_IQ=1).
mmvq_iq_stage on fake plans: on for a discrete NVIDIA Vulkan card with a 0112 kit; off, said, for Intel (slower in its own check) and AMD (not checked yet);
MOE_CACHE_MMVQ_IQ=0 and --exact turn it off; MOE_CACHE_MMVQ_IQ=1 asks for it on any vendor; your own GGML_VK_MMVQ_IQ decides; no 0112 in the kit = nothing.
Then the real launch path (launch_plan_test's fake Linux laptop) for the line and the plan-file row.     python3 tests/mmvq_iq_default_test.py"""
import io, json, os, sys, contextlib, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
mc = lp.mc
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# the patch is in the repo with the number the launcher looks for
pd = os.path.join(HERE, "patches", "llama.cpp")
check(any(f.startswith(mc.MMVQ_IQ_PATCH + "-") for f in os.listdir(pd)), f"patch {mc.MMVQ_IQ_PATCH} is in patches/llama.cpp")

check(mc.gpu_vendor("NVIDIA GeForce RTX 4060 Laptop GPU") == "nvidia" and mc.gpu_vendor("AMD Radeon RX 9070 XT") == "amd"
      and mc.gpu_vendor("Intel(R) Graphics (RPL-P)") == "intel" and mc.gpu_vendor("Intel(R) Arc(TM) A770 Graphics") == "intel" and mc.gpu_vendor("llvmpipe") is None,
      "gpu_vendor: NVIDIA / AMD / Intel names, unknown = None")

real_codes = mc.llama_patch_codes
state: dict = {"codes": ["0099", "0101", "0107", "0112"]}
mc.llama_patch_codes = lambda ls: list(state["codes"]) if state["codes"] is not None else None


def stage(name, dev="Vulkan0", ag=None, exact=False, env_vars=None, codes=("0099", "0112")):
    state["codes"] = list(codes) if codes is not None else None
    a = types.SimpleNamespace(ho_gpu=(dev, name, 8188, 7600) if name else None, ho_ag=ag, exact=exact)
    env = []
    old = {k: os.environ.pop(k, None) for k in ("MOE_CACHE_MMVQ_IQ", "GGML_VK_MMVQ_IQ")}
    os.environ.update(env_vars or {})
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(err):
            mc.mmvq_iq_stage(a, env, "/kit/llama-server")
    finally:
        for k in ("MOE_CACHE_MMVQ_IQ", "GGML_VK_MMVQ_IQ"):
            os.environ.pop(k, None)
            v = old[k]
            if v is not None:
                os.environ[k] = v
    return a, dict(env), err.getvalue()


NV, AMD, IG = "NVIDIA GeForce RTX 4060 Laptop GPU", "AMD Radeon RX 9070 XT", "Intel(R) Graphics (RPL-P)"
a, e, o = stage(NV)
check(a.mmvq_iq_on and e.get("GGML_VK_MMVQ_IQ") == "1" and "IQ integer mat-vec ON (default on nvidia GPUs)" in o and "MOE_CACHE_MMVQ_IQ=0 or --exact turns it off" in o,
      f"NVIDIA discrete card + 0112 kit: on, said, with its off switch: {o.strip()[:160]}")
check("decode with a model is not measured yet" in o, "the ON line says what is not measured")
a, e, o = stage(AMD)
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and "not yet checked on AMD" in o and "MOE_CACHE_MMVQ_IQ=1 turns it on" in o, f"AMD: off and said why: {o.strip()[:160]}")
a, e, o = stage(IG)
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and "slower on Intel" in o, f"Intel iGPU: off and said why (its own check was slower): {o.strip()[:160]}")
a, e, o = stage("Intel(R) Arc(TM) A770 Graphics")
check(not a.mmvq_iq_on and "slower on Intel" in o, "Intel discrete card: off and said why")
a, e, o = stage(NV, exact=True)
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and a.mmvq_iq_why == "--exact" and o == "", "--exact: off, nothing said")
a, e, o = stage(NV, env_vars={"MOE_CACHE_MMVQ_IQ": "0"})
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and a.mmvq_iq_why == "MOE_CACHE_MMVQ_IQ=0", "MOE_CACHE_MMVQ_IQ=0: off")
a, e, o = stage(AMD, env_vars={"MOE_CACHE_MMVQ_IQ": "1"})
check(a.mmvq_iq_on and e.get("GGML_VK_MMVQ_IQ") == "1" and "asked, though not yet checked on AMD" in o, f"MOE_CACHE_MMVQ_IQ=1 on AMD: on, and the line says it was not checked there: {o.strip()[:160]}")
a, e, o = stage(NV, env_vars={"MOE_CACHE_MMVQ_IQ": "maybe"})
check(a.mmvq_iq_on and "MOE_CACHE_MMVQ_IQ=maybe: not understood" in o, "a junk switch value is said and ignored (the default stays)")
a, e, o = stage(NV, env_vars={"GGML_VK_MMVQ_IQ": "0"})
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and a.mmvq_iq_why == "your own GGML_VK_MMVQ_IQ decides" and o == "", "your own GGML_VK_MMVQ_IQ: left alone, nothing added")
a, e, o = stage(NV, codes=("0099", "0101"))
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and "lacks patch 0112" in a.mmvq_iq_why and o == "", "a kit without 0112 (plain llama-server too): nothing set, nothing said")
a, e, o = stage(NV, codes=None)
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e, "no kit patch list: nothing set")
a, e, o = stage(NV, codes=("0099",), env_vars={"MOE_CACHE_MMVQ_IQ": "1"})
check(not a.mmvq_iq_on and "lacks patch 0112" in o, "MOE_CACHE_MMVQ_IQ=1 with a kit without 0112: off, and said")
a, e, o = stage(NV, dev="CUDA0")
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e and o == "", "a non-Vulkan device: nothing set, nothing said")
a, e, o = stage(None)
check(not a.mmvq_iq_on and "GGML_VK_MMVQ_IQ" not in e, "no GPU: nothing set")
a, e, o = stage(NV, ag=("Vulkan0,Vulkan1", NV, ["Vulkan0", "Vulkan1"]))
check(not a.mmvq_iq_on and "more than one GPU" in o, "two picked cards: off and said")

# --- the real launch path: the fake Linux laptop with a 0112 kit, plan-file row ---
lp.MACHINES["linux_vk_nv"] = dict(lp.MACHINES["linux"], nvidia=False, listing="Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n")
tmpd = __import__("tempfile").mkdtemp()
Q = os.path.join(tmpd, "qwen-like.gguf")
lp.make_synthetic_model(Q)
state["codes"] = ["0099", "0101", "0107", "0112"]
mc.handover_kit_why = lambda ls: None
for k in ("MOE_CACHE_MMVQ_IQ", "GGML_VK_MMVQ_IQ"):
    os.environ.pop(k, None)
r = lp.run_case("linux_vk_nv", ["--vram", "7.5", "--ram", "32", "--ctx", "65536"], [], Q, tmpd, flag="--dry-run")
out = r["stdout"] + "\n" + r["stderr"]
check("IQ integer mat-vec ON (default on nvidia GPUs)" in out and "GGML_VK_MMVQ_IQ=1" in r["stdout"], "launch path, NVIDIA laptop with a 0112 kit: the line is said and the server env has GGML_VK_MMVQ_IQ=1")
r = lp.run_case("linux_vk_nv", ["--vram", "7.5", "--ram", "32", "--ctx", "65536"], [], Q, tmpd, flag="--plan-json")
try:
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
except Exception as ex:
    rows = {}
    print("plan-json not read:", ex, r["stdout"][:300], r["stderr"][-600:])
check((rows.get("mmvq_iq") or {}).get("value") == "on", f"plan-json: an mmvq_iq row, on: {rows.get('mmvq_iq')}")
r = lp.run_case("linux_vk_nv", ["--vram", "7.5", "--ram", "32", "--ctx", "65536", "--exact"], [], Q, tmpd, flag="--plan-json")
try:
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
except Exception:
    rows = {}
check((rows.get("mmvq_iq") or {}).get("value") == "off" and "--exact" in str((rows.get("mmvq_iq") or {}).get("why", rows.get("mmvq_iq"))), f"plan-json with --exact: the row is off and says --exact: {rows.get('mmvq_iq')}")

# a user's own GGML_VK_MMVQ_IQ=1 shows as its value in the plan row, never as "off" (the 12-24 laptop A/B printed "off" for it)
os.environ["GGML_VK_MMVQ_IQ"] = "1"
try:
    r = lp.run_case("linux_vk_nv", ["--vram", "7.5", "--ram", "32", "--ctx", "65536"], [], Q, tmpd, flag="--plan-json")
finally:
    os.environ.pop("GGML_VK_MMVQ_IQ", None)
try:
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
except Exception:
    rows = {}
check((rows.get("mmvq_iq") or {}).get("value") == "1" and (rows.get("mmvq_iq") or {}).get("source") == "user", f"plan-json with your own GGML_VK_MMVQ_IQ=1: the row says 1, source user: {rows.get('mmvq_iq')}")

mc.llama_patch_codes = real_codes
print(f"{'FAIL' if fails else 'PASS'}: mmvq_iq_default_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
