#!/usr/bin/env python3
"""CACHE-1421 hand-over as a launcher default (owner box E-169 12-20; plan v2 (kept outside this repository), R21 review F1-F14).
The REAL launch path (lp.run_case = launch_plan with its real stage chain, the real device probe code and the real room / fit stages); only the machine probes are fake: the Windows PC of launch_plan_test with
an RX 9070 XT behind an integrated GPU, the raw Vulkan order, the kit's patch list and the llama-server help text. The switch goes in through a wrapper (run_case clears NJAE_* from the environment).
Forecast only: synthetic models and a fake PC, no speed is measured here.     python3 tests/handover_default_launch_test.py"""
import hashlib, io, json, types, os, re, sys, tempfile, contextlib
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
import speed_feature_probe as sfp   # noqa: E402
mc = lp.mc
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# --- the reviewed digest of the three hand-over patches is the one the launcher holds (an edited patch fails here until re-reviewed) ---
pd = os.path.join(HERE, "patches", "llama.cpp")
cat = b"".join(open(os.path.join(pd, [f for f in sorted(os.listdir(pd)) if f.startswith(n + "-")][0]), "rb").read() for n in mc.HANDOVER_PATCHES)
check(hashlib.sha256(cat).hexdigest()[:16] == mc.HANDOVER_PATCH_DIGEST, f"HANDOVER_PATCH_DIGEST is the digest of patches {'+'.join(mc.HANDOVER_PATCHES)} as they are in the repo")

# --- the kit's manifest: line parse and the kit gate with a real file ---
with tempfile.TemporaryDirectory() as kd:
    ls_fake = os.path.join(kd, "llama-server")
    man = os.path.join(kd, "PATCHES-moe-cache.txt")
    nums = "0004,0020,0099,0101,0107,0108"
    open(man, "w").write(f"llama.cpp b12969 + moe-cache patches {nums} built in, switches all off\npatch content {'a' * 16}\npatch 0108 content {'b' * 16}\npatch handover content {mc.HANDOVER_PATCH_DIGEST}\n")
    check(mc.llama_handover_digest(ls_fake) == mc.HANDOVER_PATCH_DIGEST and mc.handover_kit_why(ls_fake) is None, "a kit with 0099 + 0101 + 0107 and the reviewed digest passes the kit gate")
    open(man, "w").write(f"llama.cpp b12969 + moe-cache patches 0004,0099,0101 built in, switches all off\npatch content {'a' * 16}\npatch handover content {mc.HANDOVER_PATCH_DIGEST}\n")
    check("0107" in (mc.handover_kit_why(ls_fake) or ""), "a kit without 0107 (the NaN fix) is refused, and the reason names it")
    open(man, "w").write(f"llama.cpp b12969 + moe-cache patches {nums} built in, switches all off\npatch content {'a' * 16}\npatch handover content {'c' * 16}\n")
    check("not the reviewed" in (mc.handover_kit_why(ls_fake) or ""), "a kit whose hand-over patches have other content is refused")
    open(man, "w").write(f"llama.cpp b12969 + moe-cache patches {nums} built in, switches all off\n")
    check("digest missing" in (mc.handover_kit_why(ls_fake) or ""), "a manifest without the digest line is refused")
    os.remove(man)
    check("missing or unreadable" in (mc.handover_kit_why(ls_fake) or ""), "no manifest file: refused")

# --- the launch path ---
raw_devs = [("AMD Radeon(TM) Graphics", 512), ("AMD Radeon RX 9070 XT", 16304)]


def raw_env(devs):
    def f(env):
        want = [int(x) for x in env["GGML_VK_VISIBLE_DEVICES"].split(",")]
        if max(want) >= len(devs):
            return 134, "Invalid Vulkan device index"
        return 0, "Available devices:\n" + "".join(f"  Vulkan{k}: {devs[i][0]} ({devs[i][1]} MiB, 100 MiB free)\n" for k, i in enumerate(want))
    return f


igpu_first = "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
two_cards = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
lp.MACHINES["win_ho"] = dict(lp.MACHINES["win"], listing=igpu_first, raw_env=raw_env(raw_devs))
lp.MACHINES["win_ho2"] = dict(lp.MACHINES["win"], listing=two_cards)
lp.MACHINES["linux_vk"] = dict(lp.MACHINES["linux"], nvidia=False, listing="Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n")
lp.MACHINES["linux_igpu"] = dict(lp.MACHINES["linux"], listing="Available devices:\n  Vulkan0: Intel(R) Graphics (RPL-P) (23775 MiB, 15580 MiB free)\n  Vulkan1: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7818 MiB free)\n", raw_env=raw_env([("Intel(R) Graphics (RPL-P)", 23775), ("NVIDIA GeForce RTX 4060 Laptop GPU", 8188)]))
lp.MACHINES["win_ho_one"] = dict(lp.MACHINES["win"], listing="Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n")
src = open(os.path.join(HERE, "tests", "loop_plan_test.py")).read().split("\n")
g = {"__name__": "x", "__file__": os.path.join(HERE, "tests", "loop_plan_test.py")}
with contextlib.redirect_stdout(io.StringIO()):
    exec("\n".join(src[:92]), g)
INK, tmp = g["INK"], g["tmp"]
Q = os.path.join(tmp, "qwen-like.gguf")
lp.make_synthetic_model(Q)
mc.ls_build = lambda ls: 12969
mc.ls_build_cached = lambda ls: 12969
state = {"asked": False, "off": False, "codes": ["0099", "0101", "0107"], "digest": mc.HANDOVER_PATCH_DIGEST, "default": None}
mc.handover_switch = lambda: (state["asked"], state["off"])
mc.llama_patch_codes = lambda ls: list(state["codes"]) if state["codes"] is not None else None
mc.llama_handover_digest = lambda ls: state["digest"]
real_verify = mc.handover_scope_why


def go(model, opts, extra=(), machine="win_ho", asked=True, flag="--dry-run", **kw):
    state.update(asked=asked, off=kw.get("off", False), codes=kw.get("codes", ["0099", "0101", "0107"]), digest=kw.get("digest", mc.HANDOVER_PATCH_DIGEST))
    r = lp.run_case(machine, (["--ram", "32"] if kw.get("novram") else ["--vram", "13.5", "--ram", "32"]) + list(opts), list(extra), model, tmp, flag=flag)
    out = r["stdout"] + "\n" + r["stderr"]
    cmdl = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
    return out, (cmdl[0] if cmdl else ""), r


def has_env(out, k, v):
    return re.search(r'\$env:' + k + r'="' + re.escape(v) + '"', out) is not None


def rows_of(r):
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    return {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}


# 1. default: nothing, and the plan file says why
o, c, r = go(Q, ["--ctx", "65536"], asked=False)
check(mc.HANDOVER_DEFAULT_ON and "hand-over ON (default)" in o and has_env(o, "GGML_SCHED_HANDOVER", "1") and "--device Vulkan0" in c, f"DEFAULTS-1613: default (switch not set): the hand-over is on, said, the card pinned")
sfp.on(check, "hand-over (decode graphs handed to the plugin)", o, "default start, Windows RX 9070 XT behind an iGPU")
o, c, r = go(Q, ["--ctx", "65536"], asked=False, flag="--plan-json")
h = rows_of(r).get("handover") or {}
check(h.get("value") == "on" and h.get("class") == "placement", f"plan-json: handover row 'on' by default, class placement: {h}")
o, c, r = go(Q, ["--ctx", "65536"], asked=False, off=True)
check("GGML_SCHED_HANDOVER" not in o and "--device Vulkan1" in c, "NJAE_HANDOVER=0: off, the picked card stays --device Vulkan1")
sfp.off(check, "hand-over (decode graphs handed to the plugin)", o, "NJAE_HANDOVER=0 (what --no-handover sets)")
o, c, r = go(Q, ["--ctx", "65536", "--exact"], asked=False)
check(not has_env(o, "GGML_SCHED_HANDOVER", "1"), "--exact: off")
sfp.off(check, "hand-over (decode graphs handed to the plugin)", o, "--exact")

# 2. on at 64k, Qwen4-like hybrid MoE, plugin path (the measured case)
o, c, r = go(Q, ["--ctx", "65536"])
check("--device Vulkan0" in c and "--device Vulkan1" not in c, f"hand-over on at 64k: llama.cpp sees only the 9070, so it is --device Vulkan0 ({c[-120:]})")
check(has_env(o, "GGML_SCHED_HANDOVER", "1") and has_env(o, "GGML_SCHED_HANDOVER_MAX_NODES", "400") and has_env(o, "GGML_VK_VISIBLE_DEVICES", "1"), "the server env has GGML_SCHED_HANDOVER=1, the cap 400 and GGML_VK_VISIBLE_DEVICES=1 (the raw index of the 9070)")
check("hand-over ON (NJAE_HANDOVER=1)" in o and "this launcher path built, not measured" in o and mc.HANDOVER_MEASURED in o and "GGML_SCHED_HANDOVER_MAX_NODES=400" in o, "the start line says on, the cap, what was measured, and 'this launcher path built, not measured'")
o, c, r = go(Q, ["--ctx", "65536"], flag="--plan-json")
rw = rows_of(r)
check((rw.get("handover") or {}).get("value") == "on" and (rw.get("handover_cap") or {}).get("value") == "400" and (rw.get("handover_cap") or {}).get("source") == "constant", f"plan-json rows: handover on, handover_cap 400 constant: {rw.get('handover_cap')}")

# 3. scope: the default start (8192), agent mode, 128k, 32k
for lab, opts in (("--ctx 32768", ["--ctx", "32768"]), ("--ctx 16384", ["--ctx", "16384"]), ("--ctx 262144", ["--ctx", "262144"]), ("--agent", ["--agent"])):
    o, c, r = go(Q, opts)
    check("hand-over ON" in o and has_env(o, "GGML_SCHED_HANDOVER", "1") and "--device Vulkan0" in c, f"DEFAULTS-1613: {lab}: on (not measured there, which is said, not a gate)")
for lab, opts in (("the default start (8192)", []), ("--ctx 131072 (128k)", ["--ctx", "131072"])):
    o, c, r = go(Q, opts)
    check("hand-over ON" in o and "--device Vulkan0" in c and has_env(o, "GGML_SCHED_HANDOVER", "1"), f"{lab}: on (measured on our PC: 8k n=2, 128k n=1, forecast)")

# 4. Inkling-like looped model: n_cpu_moe 0 + the launcher's own -ot counts as experts on the CPU (R21 F2)
o, c, r = go(INK, ["--ctx", "65536"])
check(" -ot " in c, "the Inkling-like start puts its experts on the CPU with the launcher's own -ot (the premise of R21 F2)")
check("hand-over ON" in o and "--device Vulkan0" in c and has_env(o, "GGML_SCHED_HANDOVER", "1"), "Inkling-like looped model at 64k: the hand-over is on (n_cpu_moe is 0, the launcher's -ot counts)")

# 5. user choices win and are said
o, c, r = go(Q, ["--ctx", "65536"], extra=["-ot", "blk\\.1\\.ffn_.*_exps\\.weight=CPU"])
check("hand-over off: your own -ot" in o and not has_env(o, "GGML_SCHED_HANDOVER", "1"), "your own -ot after --: off, said")
for lab, ex in (("--spec-type=draft-mtp", ["--spec-type=draft-mtp"]), ("--model-draft=x.gguf", ["--model-draft=x.gguf"]), ("-md x.gguf", ["-md", "x.gguf"])):
    o, c, r = go(Q, ["--ctx", "65536"], extra=ex)
    check("hand-over ON" in o and has_env(o, "GGML_SCHED_HANDOVER", "1"), f"DEFAULTS-1613: your own {lab} (MTP / speculative decoding): the hand-over is on too (not measured with it, said)")
os.environ["GGML_SCHED_HANDOVER"] = "2"
try:
    o, c, r = go(Q, ["--ctx", "65536"])
finally:
    del os.environ["GGML_SCHED_HANDOVER"]
check("hand-over: on by your own GGML_SCHED_HANDOVER=2" in o and "hand-over off" not in o and "hand-over ON" not in o and "as you set them" not in o,
      "ENGINE-2052: your own GGML_SCHED_HANDOVER=2: yours decides and the launcher says it is ON (by yours), not off, and does not claim the devices are yours (critic 978be53d F1)")
os.environ["GGML_SCHED_HANDOVER"] = "1"
os.environ["GGML_VK_VISIBLE_DEVICES"] = "0,1"
try:
    o, c, r = go(Q, ["--ctx", "65536"])
finally:
    del os.environ["GGML_SCHED_HANDOVER"], os.environ["GGML_VK_VISIBLE_DEVICES"]
check("hand-over: on by your own GGML_SCHED_HANDOVER=1" in o and "as you set them" in o and "engaged on 0 % of decode graphs in our test PC runs" in o and "hand-over off" not in o,
      "ENGINE-2052: your own GGML_SCHED_HANDOVER=1 + GGML_VK_VISIBLE_DEVICES: on by yours, the devices are yours, the 0 % caveat is said (n0102ho2052 arm B)")
os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"
try:
    o, c, r = go(Q, ["--ctx", "65536"])
finally:
    del os.environ["GGML_VK_VISIBLE_DEVICES"]
check("hand-over off: your own" in o and "hand-over ON" not in o, "your own GGML_VK_VISIBLE_DEVICES: off, said")
o, c, r = go(Q, ["--ctx", "65536", "--exact"])
check("hand-over ON" not in o and not has_env(o, "GGML_SCHED_HANDOVER", "1"), "--exact: off")
o, c, r = go(Q, ["--ctx", "65536"], off=True)
check("hand-over ON" not in o and not has_env(o, "GGML_SCHED_HANDOVER", "1"), "NJAE_HANDOVER=0: off")
os.environ["GGML_SCHED_HANDOVER_MAX_NODES"] = "250"
try:
    o, c, r = go(Q, ["--ctx", "65536"])
finally:
    del os.environ["GGML_SCHED_HANDOVER_MAX_NODES"]
check("hand-over ON" in o and "cap GGML_SCHED_HANDOVER_MAX_NODES=250 (yours)" in o and not has_env(o, "GGML_SCHED_HANDOVER_MAX_NODES", "400"), "your own cap is kept (the launcher adds none)")

# 6. the kit gate on the launch path
o, c, r = go(Q, ["--ctx", "65536"], codes=["0099", "0101"])
check("hand-over off:" in o and "0107" in o and "hand-over ON" not in o, "a kit without 0107: off, the reason names it")
o, c, r = go(Q, ["--ctx", "65536"], digest="c" * 16)
check("not the reviewed ones" in o and "hand-over ON" not in o, "a kit with other hand-over patch content: off")
o, c, r = go(Q, ["--ctx", "65536"], codes=None)
check("missing or unreadable" in o and "hand-over ON" not in o, "an unreadable patch list: off")

# 7. hardware scope: Linux, two discrete cards, one card alone, no hand-over for an iGPU-only box
o, c, r = go(Q, ["--ctx", "65536"], machine="linux")
o2, c2, r2 = go(Q, ["--ctx", "65536"], machine="linux_vk")
check("hand-over ON" in o2 and has_env(o2, "GGML_SCHED_HANDOVER", "1") or "GGML_SCHED_HANDOVER=1" in o2, f"DEFAULTS-1613: Linux, one Vulkan card (an NVIDIA laptop): on ({[l for l in o2.splitlines() if 'hand-over' in l][:2]})")
o3, c3, r3 = go(Q, ["--ctx", "65536"], machine="linux_igpu", novram=True)
check("hand-over ON" in o3 and has_env(o3, "GGML_VK_VISIBLE_DEVICES", "1") or "GGML_VK_VISIBLE_DEVICES=1" in o3, f"DEFAULTS-1613: Linux laptop, iGPU + NVIDIA on Vulkan, the GPU figure from nvidia-smi: the launcher's pick is the card (not 'no GPU listing') ({[l for l in o3.splitlines() if 'hand-over' in l][:2]})")
_real_pin, _pin_calls = mc.vk_visible_pin, []
def _count_pin(*a_, **k_):
    _pin_calls.append(bool(k_.get("force")))
    return _real_pin(*a_, **k_)
mc.vk_visible_pin = _count_pin
try:
    _pin_calls.clear(); go(Q, ["--ctx", "65536"], machine="linux_igpu", novram=True, asked=False); nv_force = sum(_pin_calls)
    _pin_calls.clear(); go(Q, ["--ctx", "65536"], asked=False); amd_force = sum(_pin_calls)
finally:
    mc.vk_visible_pin = _real_pin
check(nv_force == 0 and amd_force >= 1, f"ENGINE-1673 (critic H2): no device-order probe (vk_visible_pin force=True) for NVIDIA on Vulkan by default ({nv_force} calls); the AMD + iGPU PC still probes ({amd_force})")
o4, c4, r4 = go(Q, ["--ctx", "65536"], machine="linux_vk", asked=False)
check("hand-over ON" not in o4 and not has_env(o4, "GGML_SCHED_HANDOVER", "1") and "GGML_SCHED_HANDOVER=1" not in o4 and "hand-over off: the picked GPU is an NVIDIA card on Vulkan" in o4 and "NJAE_HANDOVER=1 turns it on anyway" in o4,
      f"ENGINE-1673: one NVIDIA card on Vulkan, default: off, the start says why and how to turn it on ({[l for l in o4.splitlines() if 'hand-over' in l][:2]})")
o5, c5, r5 = go(Q, ["--ctx", "65536"], machine="linux_igpu", novram=True, asked=False)
check("hand-over ON" not in o5 and "GGML_VK_VISIBLE_DEVICES=1" not in o5 and not has_env(o5, "GGML_VK_VISIBLE_DEVICES", "1") and "an NVIDIA card on Vulkan" in o5,
      f"ENGINE-1673: iGPU + NVIDIA on Vulkan, default: off, no card pin ({[l for l in o5.splitlines() if 'hand-over' in l][:2]})")
o6, c6, r6 = go(Q, ["--ctx", "65536"], machine="linux_vk", asked=False, off=True)
check("hand-over ON" not in o6 and "an NVIDIA card on Vulkan" not in o6, "ENGINE-1673: NVIDIA with NJAE_HANDOVER=0: off, the guard line is not printed (the user's 0 is the reason)")
check(mc.handover_vendor_why(types.SimpleNamespace(ho_gpu=("Vulkan0", "AMD Radeon RX 9070 XT (RADV GFX1201)"))) is None and mc.handover_vendor_why(types.SimpleNamespace(ho_gpu=("Vulkan1", "NVIDIA GeForce RTX 4060 Laptop GPU"))) and mc.handover_vendor_why(types.SimpleNamespace(ho_gpu=("CUDA0", "NVIDIA GeForce RTX 4060"))) is None and mc.handover_vendor_why(types.SimpleNamespace(ho_gpu=None)) is None,
      "ENGINE-1673: the guard names NVIDIA on Vulkan only (AMD on Vulkan and a CUDA device are not it; no GPU is not it)")
check(("hand-over ON" in o) == bool(re.search(r"Vulkan\d+:", lp.MACHINES["linux"]["listing"])), "DEFAULTS-1613: Linux with one Vulkan card: on like Windows (not measured there, said)")
# ENGINE-1705 (rule 8 guard): the gated scratch growth runs out of GPU memory on every Vulkan card that is not AMD RDNA4, and with a quantized KV cache
NS = types.SimpleNamespace
for name in ("AMD Radeon RX 7900 XTX", "AMD Radeon RX 6800 XT (RADV NAVI21)", "AMD Radeon RX 5700", "Intel(R) Arc(TM) B580 Graphics", "Intel(R) Arc(TM) A770 Graphics"):
    check((mc.handover_vendor_why(NS(ho_gpu=("Vulkan0", name))) or "").endswith(mc.HANDOVER_SCRATCH_WHY) and "not an AMD RDNA4" in mc.handover_vendor_why(NS(ho_gpu=("Vulkan0", name))), f"ENGINE-1705: {name}: off by default (not RDNA4)")
for name in ("AMD Radeon RX 9070 XT", "AMD Radeon RX 9060 XT (RADV GFX1200)", "AMD Radeon AI PRO R9700", "AMD Radeon Graphics (RADV GFX1201)"):
    check(mc.handover_vendor_why(NS(ho_gpu=("Vulkan0", name))) is None, f"ENGINE-1705: {name}: RDNA4 stays on")
check(mc.handover_vendor_why(NS(ho_gpu=("Vulkan1", "NVIDIA GeForce RTX 4060 Laptop GPU"))) == mc.HANDOVER_NVIDIA_WHY, "ENGINE-1705: NVIDIA keeps the ENGINE-1673 reason (checked first)")
WINM, LINM = NS(windows=True), NS(windows=False)
check(mc.handover_vendor_why(NS(ho_gpu=("Vulkan0", "AMD Radeon RX 9070 XT")), WINM) is None, "ENGINE-1705: RDNA4 on Windows stays on (the measured class)")
check("an AMD RDNA4 card, but not on Windows" in (mc.handover_vendor_why(NS(ho_gpu=("Vulkan0", "AMD Radeon RX 9070 XT (RADV GFX1201)")), LINM) or ""),
      "ENGINE-1705: RDNA4 on Linux: off (llama-server's shared-slot row lists take the scratch path on every AMD card; only Windows was measured, and it pages instead of failing)")
check(mc.handover_vendor_why(NS(ho_gpu=("Vulkan1", "NVIDIA GeForce RTX 4060 Laptop GPU")), WINM) == mc.HANDOVER_NVIDIA_WHY and "not an AMD RDNA4" in mc.handover_vendor_why(NS(ho_gpu=("Vulkan0", "AMD Radeon RX 7900 XTX")), WINM),
      "ENGINE-1705: on Windows, NVIDIA and RDNA3 stay off")
check(mc.handover_vendor_why(NS(ho_gpu=("CUDA0", "AMD Radeon RX 7900 XTX"))) is None, "ENGINE-1705: not a Vulkan device: not this guard (the scope check says why)")
check(mc.handover_kv_why(["-ctk", "q8_0", "-ctv", "q8_0"]) == mc.HANDOVER_KV_WHY and mc.handover_kv_why(["--cache-type-v=q4_0"]) == mc.HANDOVER_KV_WHY
      and mc.handover_kv_why(["-ctk", "f16", "-ctv", "f16"]) is None and mc.handover_kv_why(["--cache-type-k", "BF16"]) is None and mc.handover_kv_why(["-ub", "2048"]) is None,
      "ENGINE-1705: a quantized K or V cache is off; f16 / bf16 / no flag is not")
check(mc.handover_kv_why(["-ctkd", "q8_0"]) == mc.HANDOVER_KV_WHY and mc.handover_kv_why(["--spec-draft-type-v", "q4_0"]) == mc.HANDOVER_KV_WHY and mc.handover_kv_why(["--cache-type-k-draft=q8_0"]) == mc.HANDOVER_KV_WHY
      and mc.handover_kv_why(["-ctkd", "f16"]) is None, "ENGINE-1705 (critic N1): the draft model's quantized KV (-ctkd / --spec-draft-type-v / --cache-type-k-draft) counts too")
os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "q8_0"
check(mc.handover_kv_why(["-ub", "2048"]) == mc.HANDOVER_KV_WHY and mc.handover_kv_why(["-ctv", "f16"]) is None, "ENGINE-1705: LLAMA_ARG_CACHE_TYPE_V=q8_0 counts when no -ctv is given; the flag wins over the env")
del os.environ["LLAMA_ARG_CACHE_TYPE_V"]
lp.MACHINES["win_rdna3"] = dict(lp.MACHINES["win"], listing="Available devices:\n  Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 23000 MiB free)\n")
o7, c7, r7 = go(Q, ["--ctx", "65536"], machine="win_rdna3", asked=False)
check("hand-over ON" not in o7 and not has_env(o7, "GGML_SCHED_HANDOVER", "1") and "hand-over off: the picked GPU is not an AMD RDNA4 card" in o7 and "HTTP 500 after about 41k tokens" in o7 and "NJAE_HANDOVER=1 turns it on anyway" in o7,
      f"ENGINE-1705: one RX 7900 XTX on Vulkan, default: off, the start says why and how to turn it on ({[l for l in o7.splitlines() if 'hand-over' in l][:2]})")
o8, c8, r8 = go(Q, ["--ctx", "65536"], machine="win_rdna3", asked=True)
check("hand-over ON" in o8 and has_env(o8, "GGML_SCHED_HANDOVER", "1"), "ENGINE-1705: RX 7900 XTX with NJAE_HANDOVER=1: on (the user's 1 wins)")
o9, c9, r9 = go(Q, ["--ctx", "65536"], ["-ctk", "q8_0", "-ctv", "q8_0"], machine="win_ho_one", asked=False)
check("hand-over ON" not in o9 and not has_env(o9, "GGML_SCHED_HANDOVER", "1") and "the KV cache is quantized" in o9,
      f"ENGINE-1705: RX 9070 XT with a q8_0 KV cache: off, said ({[l for l in o9.splitlines() if 'hand-over' in l][:2]})")
o, c, r = go(Q, ["--ctx", "65536"], machine="win_ho2")
check("hand-over ON" not in o and "more than one" in o, "two discrete cards, no integrated GPU: off, says more than one (measured with exactly one)")
o, c, r = go(Q, ["--ctx", "65536"], machine="win_ho_one")
check("hand-over ON" in o and has_env(o, "GGML_SCHED_HANDOVER", "1") and not has_env(o, "GGML_VK_VISIBLE_DEVICES", "0"), "one discrete card alone: on, no pin needed (the one visible device is the card)")

# 8. phase B check on the finished command: when a later stage leaves the scope, the hand-over and the pin are undone together
real_why = mc.handover_scope_why
mc.handover_scope_why = lambda a, cmd, ctx, ls, machine, user_argv, final=False: ("the experts left the CPU (test)" if final else real_why(a, cmd, ctx, ls, machine, user_argv, final))
try:
    o, c, r = go(Q, ["--ctx", "65536"])
finally:
    mc.handover_scope_why = real_why
check("hand-over OFF after all" in o and not has_env(o, "GGML_SCHED_HANDOVER", "1") and not has_env(o, "GGML_VK_VISIBLE_DEVICES", "1") and "--device Vulkan1" in c and "--device Vulkan0" not in c,
      "a stage that leaves the scope after the hand-over was chosen: env and pin undone together, --device back to the picked card, said")

# 9. the auto-tune key carries the hand-over (R21 F5)
src_t = launcher_src.read_launcher_src()
check('limits["moe_cache_handover"] = "1"' in src_t and 'getattr(a, "handover_on", False)' in src_t, "the auto-tune key has a hand-over entry (a pick tuned with it is kept apart)")

# 10. critic-opus-25 R5: the REAL path of LAUNCHER-1592 B' on the iGPU + 9070 machine: kit A's load is stored through load_recorder_for -> Recorder.finish -> _probe_later
#     (fake load log, fake llama-fit-params next to the server), then kit B (another build id) plans with --plan-json and the compute row must say "+0 MiB margin"
import threading, stat
import load_record as lr10
mc.llama_base_tag = lambda ls: "b12969"
LOG = [ln.replace("= 32768", "= 8192") for ln in open(os.path.join(HERE, "tests", "data", "load_logs", "laptop_35b_32k_lv4.txt"), encoding="utf-8", errors="replace").read().splitlines()]       # the default 8k start (inside the hand-over's measured band)
tool = os.path.join(tmp, "llama-fit-params")
open(tool, "w").write("#!/bin/sh\necho 'Vulkan1 2441 918 1494'\necho 'Host 30536 0 4459'\n")
os.chmod(tool, 0o755)
mc.CACHE_DIR = os.path.join(tmp, "cache")


def start_and_store(asked):
    """kit A's start: the plan of a --dry-run, then the recorder the real start would build, fed with a load log; returns the recipe stored."""
    plans = []
    real_lp = mc.launch_plan
    def grab(*a_, **k_):
        pl = real_lp(*a_, **k_)
        plans.append(pl)
        return pl
    mc.launch_plan = grab
    try:
        go(Q, ["--ctx", "8192", "--ub", "2048"], asked=asked, novram=True)
    finally:
        mc.launch_plan = real_lp
    pl = plans[-1]
    saved_cd = mc.CACHE_DIR
    mc.CACHE_DIR = os.path.join(tmp, "cache")
    try:
        rec = mc.make_load_recorder(pl)(pl.cmd)
        if rec is None:
            return None, "no recorder"
        for ln in LOG:
            rec.feed(ln)
        rec.finish()
        t = getattr(rec, "_fit_thread", None)
        if t:
            t.join(10)
        ents = [v for v in lr10._read(mc.CACHE_DIR)["buffers"].values() if isinstance(v, dict)]
        return (ents[-1].get("fit_recipe") if ents else None), ents[-1] if ents else None
    finally:
        mc.CACHE_DIR = saved_cd


for lab, asked in (("hand-over off", False), ("hand-over on", True)):
    import shutil
    shutil.rmtree(os.path.join(tmp, "cache"), ignore_errors=True)
    ls_ = os.path.join(tmp, "libllama-kit.so")          # run_case empties llama-server on every run: the build id comes from the library next to it
    open(ls_, "w").write("kit-A")
    recipe, ent = start_and_store(asked)
    check(isinstance(ent, dict) and ent.get("fit_mib") == 1494.0 and recipe == "r3|dev=Vulkan1|pin=", f"R5 {lab}: kit A's load is stored with the fit figure through the real recorder ({recipe}, {ent.get('fit_mib') if isinstance(ent, dict) else ent})")
    open(ls_, "w").write("kit-B")          # another build id, same base tag
    o, c, r = go(Q, ["--ctx", "8192", "--ub", "2048"], asked=asked, flag="--plan-json", novram=True)
    row = rows_of(r).get("gpu_compute_mib") or {}
    od, cd_, rd = go(Q, ["--ctx", "8192", "--ub", "2048"], asked=asked, novram=True)
    check(has_env(od, "GGML_SCHED_HANDOVER", "1") == (asked or mc.HANDOVER_DEFAULT_ON), f"R5 {lab}: the dry run at the 8k default {'sets' if (asked or mc.HANDOVER_DEFAULT_ON) else 'does not set'} GGML_SCHED_HANDOVER=1 (the case is inside the measured band)")
    check("+0 MiB margin" in str(row.get("why")) and "fit-figure rule not used" not in str(row.get("why")), f"R5 {lab}: kit B's first start plans with margin 0 from kit A's load ({str(row.get('why'))[:160]})")

mc.handover_scope_why = real_why
print("hand-over default launch-path checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
