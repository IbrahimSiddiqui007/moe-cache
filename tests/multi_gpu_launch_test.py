#!/usr/bin/env python3
"""--multi-gpu (PROTOTYPE) through the real launcher on FAKE machines (no GPU, no model download: the synthetic MoE header of launch_plan_test).
   python3 tests/multi_gpu_launch_test.py
Checks: off by default and byte-identical (also on a 2-GPU machine); two cards give --device/-ts/--n-cpu-moe and the prototype line; an iGPU is left out;
one card, user flags, --vram and --gpu-cache paths leave the one-card plan; a Windows PC with 9070 XT + iGPU stays single-card;
Linux and Windows give the same plan for the same cards (only the command-line quoting differs)."""
import copy, os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp         # noqa: E402
lp.mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py
import multigpu                       # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TWO = "Available devices:\n  CUDA0: NVIDIA RTX A (8188 MiB, 7600 MiB free)\n  CUDA1: NVIDIA RTX B (8188 MiB, 7600 MiB free)\n"
UNEQ = "Available devices:\n  CUDA0: NVIDIA RTX A (8188 MiB, 7000 MiB free)\n  CUDA1: NVIDIA RTX B (12288 MiB, 11000 MiB free)\n"
WIN_TWO = ("Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
           "  Vulkan2: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n")

def machine(base, listing, **kw):
    m = copy.deepcopy(lp.MACHINES[base]); m["listing"] = listing; m.update(kw); return m

def plan_line(r):
    m = re.search(r"^.*llama-server\S* -m .*$", r["stdout"], re.M)
    return m.group(0) if m else ""

def flag(line, name):
    m = re.search(re.escape(name) + r" (\S+)", line)
    return m.group(1) if m else None

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf")
    lp.make_synthetic_model(model)
    lp.MACHINES["linux2"] = machine("linux", TWO)
    lp.MACHINES["linux_uneq"] = machine("linux", UNEQ)
    lp.MACHINES["win2"] = machine("win", WIN_TWO)
    run = lambda mname, opts, extra=(): lp.run_case(mname, ["--ram", "12", "--always-plugin"] + opts, list(extra), model, tmp)

    off = run("linux2", [])
    check("--device" not in plan_line(off), "default off: a 2-GPU machine gets no --device/-ts, as before")
    check("PROTOTYPE" not in off["stdout"], "default off: nothing printed about multi-GPU")
    one = run("linux", [])
    one_on = run("linux", ["--multi-gpu"])
    check(plan_line(one) == plan_line(one_on), "one card with --multi-gpu: the same command line as without")

    on = run("linux2", ["--multi-gpu"])
    ln = plan_line(on)
    check(flag(ln, "--device") == "CUDA0,CUDA1" and flag(ln, "-ts") is not None, f"two cards: --device CUDA0,CUDA1 -ts {flag(ln, '-ts')}")
    check("PROTOTYPE" in on["stdout"], "the launcher says it is a prototype")
    check("MOE_CACHE_GPU_DEV2=auto" in on["stdout"], "N3: the plugin gets NJAE_GPU_DEV2=auto when the plan uses two cards")
    check("MOE_CACHE_GPU_DEV2" not in off["stdout"] and "MOE_CACHE_GPU_DEV2" not in one_on["stdout"] and "NJAE_GPU_DEV2" not in off["stdout"] and "NJAE_GPU_DEV2" not in one_on["stdout"], "N3: not set without --multi-gpu, nor with one card")
    check(int(flag(ln, "--n-cpu-moe")) < int(flag(plan_line(off), "--n-cpu-moe")), "the second card keeps more expert layers on the GPU than the one-card plan")
    ts = [int(x) for x in flag(ln, "-ts").split(",")]
    check(sum(ts) == 41, f"-ts counts add up to layers + 1 (40 + 1): {ts}")

    un = plan_line(run("linux_uneq", ["--multi-gpu"]))
    check(flag(un, "--device") == "CUDA1,CUDA0", f"unequal cards: the larger card is listed first: {flag(un, '--device')}")

    for what, opts, extra in (("--n-cpu-moe", ["--n-cpu-moe", "20"], []), ("--vram", ["--vram", "8"], []), ("--gpu-cache", ["--vram", "8", "--gpu-cache", "auto"], []),
                              ("user -ts", [], ["-ts", "1,1"]), ("user --device", [], ["--device", "CUDA1"])):
        r = run("linux2", ["--multi-gpu"] + opts, extra)
        ln = plan_line(r)
        check("not applied" in r["stdout"] and ln.count("-ts") == (1 if what == "user -ts" else 0), f"{what}: the user's choice stands, the line says why")

    w = run("win2", ["--multi-gpu"])
    wl = plan_line(w)
    check(flag(wl, "--device") == "Vulkan1,Vulkan2", f"Windows: the 512 MiB iGPU is left out ({flag(wl, '--device')}) and the two real cards are used")
    check("left out: Vulkan0" in w["stdout"], "the iGPU is named in the GPU line")
    wo = run("win", ["--multi-gpu"])        # the standard Windows fake: 9070 XT + iGPU
    wp = plan_line(run("win", []))           # LAUNCHER-983: without --multi-gpu the launcher itself leaves the iGPU out (--device Vulkan0 = the 9070 XT in this fake); with it the prototype's one-card fallback adds nothing
    check("--device" not in plan_line(wo) and flag(wp, "--device") == "Vulkan0" and wp.replace(" --device Vulkan0", "") == plan_line(wo), "Windows 9070 XT + iGPU: one usable card, plan unchanged except the plain launch leaves the iGPU out")
    check(flag(wl, "-ts") is not None and len(flag(wl, "-ts").split(",")) == 2, "Windows plan has two shares")

    # MULTIGPU-1699 P1: a much slower card with more free memory is left out (spec-sheet bandwidth, a model); --no-mg-drop / --exact / unknown cards keep every card
    MIXSLOW = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4090 (16304 MiB, 3000 MiB free)\n  Vulkan1: NVIDIA GeForce GTX 1650 (8176 MiB, 6000 MiB free)\n"
    lp.MACHINES["mixslow"] = machine("linux", MIXSLOW)
    d = run("mixslow", ["--multi-gpu"]); ld = plan_line(d)
    check(flag(ld, "--device") == "Vulkan0" and flag(ld, "-ts") is None and "left out NVIDIA GeForce GTX 1650" in d["stdout"] and "prefill not modelled" in d["stdout"] and "not measured" in d["stdout"],
          f"slow card with more free memory left out: --device {flag(ld, '--device')}, no -ts, the line names the card and says it is a model")
    for opt in (["--multi-gpu", "--no-mg-drop"], ["--multi-gpu", "--exact"]):
        k = run("mixslow", opt); lk = plan_line(k)
        check(flag(lk, "--device") == "Vulkan1,Vulkan0" and flag(lk, "-ts") is not None and "left out" not in k["stdout"], f"{' '.join(opt[1:])}: every card kept ({flag(lk, '--device')})")
    u = run("linux2", ["--multi-gpu"])
    check(flag(plan_line(u), "--device") == "CUDA0,CUDA1" and "no bandwidth for" in u["stdout"], "cards the table does not know (RTX A / RTX B): all cards, the line says why")

    # same cards, same plan on both systems (the differences allowed: quoting, Windows commit cap)
    wm = machine("win", WIN_TWO.replace("Vulkan", "CUDA"), commit=(200e9, 190e9))
    lp.MACHINES["win2b"] = wm
    lp.MACHINES["lin2b"] = machine("linux", WIN_TWO.replace("Vulkan", "CUDA"))
    a = plan_line(run("win2b", ["--multi-gpu"])); b = plan_line(run("lin2b", ["--multi-gpu"]))
    check(flag(a, "-ts") == flag(b, "-ts") and flag(a, "--n-cpu-moe") == flag(b, "--n-cpu-moe") and flag(a, "--device") == flag(b, "--device"),
          "same cards: Linux and Windows get the same --device, -ts and --n-cpu-moe")

# pure helpers
cards = multigpu.list_cards("Available devices:\n  CUDA0: A (8000 MiB, 7000 MiB free)\n  Vulkan0: A (8000 MiB, 7000 MiB free)\n  Vulkan1: B (4000 MiB, 3900 MiB free)\n")
check([c["dev"] for c in cards] == ["CUDA0"] or [c["dev"] for c in cards] == ["Vulkan0", "Vulkan1"], f"a card listed by two backends is not counted twice: {[c['dev'] for c in cards]}")
check(multigpu.list_cards("") == [], "empty device list: no cards")

# MG3: the check summary
import moe_cache as mc
mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py
lines = []
mc.gpu_summary(WIN_TWO, lambda k, m: lines.append((k, m)))
check(len(lines) == 1 and "9070 XT" in lines[0][1] and "left out: Vulkan0" in lines[0][1], f"njae-check names the cards used and the iGPU left out: {lines}")
lines.clear(); mc.gpu_summary(lp.LINUX_LIST, lambda k, m: lines.append((k, m)))
check(lines == [], "njae-check: one device lists nothing extra")

print("FAILED: " + "; ".join(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
