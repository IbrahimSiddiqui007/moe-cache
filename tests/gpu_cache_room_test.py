#!/usr/bin/env python3
"""LAUNCHER-1844: a numeric --gpu-cache is checked against the GPU room the tuner planned with (room_mib: free memory after the rest of the model, KV, compute buffer and
reserve), not only against the Vulkan bank cap and the 512 MiB floor. A bigger cache is capped with a printed line; a room under 512 MiB refuses it (static GPU layers);
no room figure prints a "not checked" line; a cache that fits is left alone; the old "only N MiB of VRAM would be left" text is gone.
   python3 tests/gpu_cache_room_test.py   (no model: a synthetic MoE header)"""
import io, os, sys, tempfile, contextlib
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp      # noqa: E402
import moe_cache as mc             # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def stock_env():
    os.environ["MOE_CACHE_STOCK_WHEN_FITS"] = "1"

def plan(model, tmp, opts, vram=8):
    r = lp.run_case("linux", ["--vram", str(vram)] + list(opts), [], model, tmp, call=stock_env)
    out = r["stdout"]
    c = next((l for l in out.splitlines() if "llama-server" in l and " -m " in l), "")
    cache = c.split("--moe-cache-mib ")[1].split()[0] if "--moe-cache-mib " in c else None
    ncm = c.split("--n-cpu-moe ")[1].split()[0] if "--n-cpu-moe " in c else None
    return dict(cache=cache, ncm=ncm, out=out)

def helper(gcmib, tuned):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        r = mc.gpu_cache_room_check(gcmib, tuned)
    return r, buf.getvalue()

# the helper on its own: every branch
r, t = helper("14000", {"room_mib": 6000})
check(r == "6000" and "14000 MiB capped to 6000 MiB" in t, "over the room: capped to the room, with a line")
r, t = helper("14000", {"room_mib": 300})
check(r == "" and "14000 MiB refused" in t and "only 300 MiB" in t, "room under 512 MiB: refused, says the room")
r, t = helper("14000", {"room_mib": -900})
check(r == "" and "only 0 MiB" in t, "negative room: refused, says 0 MiB (not a negative size)")
r, t = helper("2000", {"room_mib": 6000})
check(r == "2000" and t == "", "fits the room: unchanged, no line")
r, t = helper("6000", {"room_mib": 6000})
check(r == "6000" and t == "", "exactly the room: unchanged")
r, t = helper("2000", None)
check(r == "2000" and "not checked against the GPU's free memory" in t, "no tuner: size stands, says it was not checked")
r, t = helper("2000", {"n_cpu_moe": 999, "gpu_cache_mib": 0, "why": []})
check(r == "2000" and "not checked" in t, "a plan without room_mib (no GPU information, multi-GPU): not checked line")

r, t = helper("8000", {"room_mib": 6000, "cache_room_mib": 5000})
check(r == "5000" and "capped to 5000 MiB" in t, "critic N1: the MTP-aware cache room (cache_room_mib) wins over room_mib")
r, t = helper("8000", {"room_mib": 6000, "cache_room_mib": 5000, "plugin": True})
check("long-prompt GPU block" in t and "fits" not in t, "critic N3: the plugin path names the long-prompt block's room; no 'fits' wording")
r, t = helper("8000", {"room_mib": 6000})
check("long-prompt" not in t and "planner estimate" in t, "stock path: no block named, said to be an estimate")

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "moe.gguf"); lp.make_synthetic_model(model, n_layers=40, ne1=256)      # about 8.7 GiB, 40 expert layers
    a = plan(model, tmp, ["--gpu-cache", "auto"])
    auto = int(a["cache"]) if a["cache"] else None
    check(auto is not None and "--gpu-cache: " not in a["out"], f"auto: sized by the tuner, no new line (cache {auto} MiB)")
    # the ledger's PC case scaled down: ask for more than the whole card
    p = plan(model, tmp, ["--stock", "--gpu-cache", "14000"])
    big = int(p["cache"]) if p["cache"] else None
    check("14000 MiB capped to" in p["out"] and big is not None and big < 8 * 1024, f"--stock --gpu-cache 14000 on an 8 GiB card: capped with a line (cache {big} MiB)")
    check("GPU expert cache of 14000 MiB" not in p["out"], "the plan no longer says a 14000 MiB cache")
    p2 = plan(model, tmp, ["--gpu-cache", "14000"])
    room = int(p2["cache"]) if p2["cache"] else None
    check(room is not None and auto is not None and room >= auto, f"the cap is the tuner's room, at least the auto cache (cap {room}, auto {auto})")
    p = plan(model, tmp, ["--gpu-cache", "1000"])
    check(p["cache"] == "1000" and "--gpu-cache: " not in p["out"], "a cache that fits the room is kept as asked")
    p = plan(model, tmp, ["--gpu-cache", "14000"], vram=2)
    check(p["cache"] is None and ("refused" in p["out"] or "capped" in p["out"] or "under the smallest" in p["out"]) and p["ncm"] not in (None, "999"),
          f"a card with almost no room: no cache, the planner's static layers (--n-cpu-moe {p['ncm']})")
    p = plan(model, tmp, ["--gpu-cache", "300"])
    check(p["cache"] is None and "under the smallest useful cache (512 MiB)" in p["out"] and "of VRAM would be left" not in p["out"],
          "a cache under 512 MiB: the floor text says so, not a VRAM check that does not exist")
    # critic N2: --multi-gpu does not split a --gpu-cache plan (the one-card plan stands), and the one card's room still caps it
    lp.MACHINES["linux_2cuda"] = dict(lp.MACHINES["linux"], listing=lp.LINUX_LIST + "  CUDA1: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n")
    r = lp.run_case("linux_2cuda", ["--vram", "8", "--multi-gpu", "--gpu-cache", "14000"], [], model, tmp, call=stock_env)
    c = next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
    mgc = c.split("--moe-cache-mib ")[1].split()[0] if "--moe-cache-mib " in c else None
    check("14000 MiB capped to" in r["stdout"] and mgc is not None and int(mgc) < 8 * 1024, f"--multi-gpu --gpu-cache 14000 on two 8 GiB cards: the one-card cap applies (cache {mgc} MiB)")
print("gpu_cache_room_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
