#!/usr/bin/env python3
"""devices_test suite (18 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/devices_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: cpu_gpu_split_test ====
#!/usr/bin/env python3
"""DECODE-917 (patch 0091) launcher stage: --cpu-gpu-split only touches the dense FFN-in-RAM plan on a kit whose llama.cpp carries patch 0091.
   python3 tests/cpu_gpu_split_test.py"""
import os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc                # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def kit(patches):
    d = tempfile.mkdtemp()
    ls = os.path.join(d, "llama-server")
    open(ls, "w").close()
    if patches is not None:
        with open(os.path.join(d, "PATCHES-moe-cache.txt"), "w") as f:
            f.write(f"llama.cpp b12064 + moe-cache patches {patches} built in, switches all off\n")
    return ls

CMD = ["llama-server", "-m", "m.gguf", "-ngl", "99", "-c", "8192", "-fa", "on", "--load-mode", "mmap", "--no-warmup", "-ot", "blk\\.(22|23)\\.ffn_(up|down|gate)\\.weight=CPU"]
A = lambda v: types.SimpleNamespace(cpu_gpu_split=v)

env = []
out = mc.cpu_gpu_split_stage(A(None), env, CMD, kit("0004,0091"))
check(out == CMD and not env, "flag off: command and environment untouched")

env = []
out = mc.cpu_gpu_split_stage(A("auto"), env, CMD, kit("0004,0020,0091"))
check(env == [("GGML_CPU_GPU_SPLIT", "auto")], "auto: GGML_CPU_GPU_SPLIT=auto in the environment")
check(out[out.index("--load-mode") + 1] == "none" and "--no-repack" in out and CMD[-2:] == out[out.index("-ot"):out.index("-ot") + 2], "auto: --load-mode none, --no-repack, the -ot stays")
check(CMD[CMD.index("--load-mode") + 1] == "mmap", "the input command is not changed in place")

env = []
out = mc.cpu_gpu_split_stage(A("0.35"), env, CMD, kit("0091"))
check(env == [("GGML_CPU_GPU_SPLIT", "0.35")], "a fraction is passed as given")

for bad in ("0.9", "0.01", "x"):
    try:
        mc.cpu_gpu_split_stage(A(bad), [], CMD, kit("0091")); check(False, f"{bad} refused")
    except SystemExit:
        check(True, f"{bad} refused")

env = []
out = mc.cpu_gpu_split_stage(A("auto"), env, CMD, kit("0004,0090"))
check(out == CMD and not env, "kit without 0091: not applied")
env = []
out = mc.cpu_gpu_split_stage(A("auto"), env, CMD, kit(None))
check(out == CMD and not env, "official build (no patch note): not applied")
env = []
plain = [c for c in CMD[:-2]]
out = mc.cpu_gpu_split_stage(A("auto"), env, plain, kit("0091"), dense=True)
check(env == [("GGML_CPU_GPU_SPLIT", "auto")] and "--no-repack" in out, "--fit plan without -ot (hybrid dense): applied")
env = []
out = mc.cpu_gpu_split_stage(A("auto"), env, plain, kit("0091"), dense=False)
check(out == plain and not env, "not a dense model: not applied")
env = []
cpu = ["llama-server", "--device", "none", "-ngl", "0", "--load-mode", "mmap"]
out = mc.cpu_gpu_split_stage(A("auto"), env, cpu, kit("0091"), dense=True)
check(out == cpu and not env, "CPU-only: not applied")

sys.exit(1 if fails else 0)
# ==== end: cpu_gpu_split_test ====
# ==== case: gpu_cache_room_test ====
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
# ==== end: gpu_cache_room_test ====
# ==== case: gpu_cache_stock_test ====
#!/usr/bin/env python3
"""CACHE-1187 / LAUNCHER-1188: the stock-engine GPU expert cache (--gpu-cache auto / MIB). The micro-batch stays -ub 2048 while the cache still gets 1.5 GiB at that batch and drops
to 1024 below it; the plugin path keeps 1024; `--load-mode none` only when the LAUNCHER chose the cache and the file + prompt cache + reserve fit the server's RAM (not with --exact,
-ot, the user's own load flag, --stock, or a cache flag the user passed after --).   python3 tests/gpu_cache_stock_test.py   (no model: a synthetic MoE header)"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp      # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def stock_env():
    os.environ["MOE_CACHE_STOCK_WHEN_FITS"] = "1"        # the stock engine without the "partial offload" plugin rule (a fake plugin library exists in the test)

def plan(model, tmp, opts, extra=(), stock=True, vram=8):
    r = lp.run_case("linux", ["--vram", str(vram)] + list(opts), list(extra), model, tmp, call=stock_env if stock else None)
    out = r["stdout"]
    c = next((l for l in out.splitlines() if "llama-server" in l and " -m " in l), "")
    g = lambda k: c.split(k)[1].split()[0] if k in c.split() or (k in c) else None
    return dict(lm=g("--load-mode "), ub=g("-ub "), cache=g("--moe-cache-mib "), stock="without the plugin" in out, out=out)

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "moe.gguf"); lp.make_synthetic_model(model, n_layers=40, ne1=256)      # about 8.7 GiB, 40 expert layers
    p = plan(model, tmp, ["--gpu-cache", "auto"])
    check(p["stock"] and p["cache"] and p["ub"] == "2048", f"stock + --gpu-cache auto keeps -ub 2048 (cache {p['cache']} MiB)")
    check(p["lm"] == "none" and "--load-mode none" in p["out"], "stock + --gpu-cache auto + RAM room: --load-mode none, says why")
    p = plan(model, tmp, ["--gpu-cache", "auto", "--exact"])
    check(p["lm"] == "mmap", "--exact keeps mmap")
    p = plan(model, tmp, ["--gpu-cache", "auto"], ["--load-mode", "mmap"])
    check(p["lm"] == "mmap", "the user's own --load-mode after -- stands")
    p = plan(model, tmp, ["--gpu-cache", "auto"], ["-ot", "exps=CPU"])
    check(p["lm"] != "none", "-ot of your own: no --load-mode none")
    p = plan(model, tmp, [], ["--moe-cache-mib", "2000"])
    check(p["lm"] == "mmap" and p["cache"] == "2000", "a cache flag the user passed after --: mmap stays (the launcher did not choose the cache)")
    p = plan(model, tmp, ["--gpu-cache", "auto", "--max-ram", "9"])
    check(p["lm"] == "mmap", "not enough RAM for file + prompt cache + reserve: mmap stays")
    p = plan(model, tmp, ["--gpu-cache", "auto", "--always-plugin"], stock=False)      # LAUNCHER-1236: this model nearly fits the card, so only --always-plugin keeps the plugin
    check(not p["stock"] and p["ub"] == "1024" and p["lm"] == "mmap", "plugin path unchanged: -ub 1024, mmap")
    p = plan(model, tmp, ["--gpu-cache", "auto"], vram=3.4)
    check(p["stock"] and p["ub"] == "1024" and p["cache"] is not None, f"cache under 1.5 GiB at -ub 2048 (little VRAM): -ub 1024 buys the room (cache {p['cache']} MiB)")
    p = plan(model, tmp, [])
    check(p["lm"] == "mmap" and p["cache"] is None, "no --gpu-cache, llama-server without --moe-cache-mib: nothing turns on, mmap")

    # --- the default (owner 2026-11-16): on only on Linux + CUDA llama-server + stock engine MoE with experts on the CPU, a llama-server that has --moe-cache-mib
    lp.HELP_TEXT += "  --moe-cache-mib N\n"
    def dplan(opts, extra=(), machine="linux", stock=True):
        r = lp.run_case(machine, ["--vram", "8"] + list(opts), list(extra), model, tmp, call=stock_env if stock else None)
        c = next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
        g = lambda k: c.split(k)[1].split()[0] if k in c else None
        return dict(cache=g("--moe-cache-mib "), ub=g("-ub "), lm=g("--load-mode "), why="GPU expert cache on by default" in r["stdout"], ncmoe=g("--n-cpu-moe "))
    d = dplan([])
    check(d["why"] and d["cache"] and d["ncmoe"] == "999" and d["ub"] == "2048" and d["lm"] == "none", f"default on Linux + CUDA + stock MoE: cache {d['cache']} MiB, -ub 2048, --load-mode none, the plan line says why")
    for what, o, e in (("--gpu-cache off", ["--gpu-cache", "off"], []), ("--exact", ["--exact"], []), ("--stock", ["--stock"], []), ("your own --n-cpu-moe", ["--n-cpu-moe", "20"], []),
                       ("your own --moe-cache-mib after --", [], ["--moe-cache-mib", "2000"]), ("your own -ot after --", [], ["-ot", "exps=CPU"]), ("a draft model after --", [], ["-md", "draft.gguf"])):
        d = dplan(o, e)
        check(not d["why"] and (d["cache"] is None or what.startswith("your own --moe")), f"default off with {what}")
    d = dplan([], machine="win")
    check(not d["why"] and d["cache"] is None, "default off on Windows / Vulkan")
    lp.MACHINES["linux_vk"] = dict(lp.MACHINES["linux"], listing=lp.WIN_LIST)
    d = dplan([], machine="linux_vk")
    check(not d["why"] and d["cache"] is None, "default off on Linux with a Vulkan llama-server")
    d = dplan(["--gpu-cache", "auto"], machine="linux_vk")
    check(d["cache"] is not None and d["ub"] == "1024" and d["lm"] == "mmap", f"--gpu-cache auto asked on Vulkan: the old -ub 1024 rule and mmap stay (cache {d['cache']})")
    lp.MACHINES["linux_2cuda"] = dict(lp.MACHINES["linux"], listing=lp.LINUX_LIST + "  CUDA1: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n")
    d = dplan([], machine="linux_2cuda")
    check(not d["why"] and d["cache"] is None, "default off with two CUDA devices (not measured)")
    d = dplan(["--always-plugin"], stock=False)          # LAUNCHER-1236: the nearly-fitting model runs stock unless the plugin is asked for
    check(not d["why"], "default off when the plugin engine runs")
    lp.HELP_TEXT = lp.HELP_TEXT.replace("  --moe-cache-mib N\n", "")
    d = dplan([])
    check(not d["why"] and d["cache"] is None, "default off when llama-server has no --moe-cache-mib")
    # LAUNCHER-1361: the line printed when --gpu-cache gives no size says what really happened (one case per path)
    import moe_cache as mc
    cases = [("auto", None, "7", "planner unavailable"),
             ("auto", {"n_cpu_moe": 999, "gpu_cache_mib": 0, "why": ["no GPU memory information: all experts stay on the CPU"]}, "999", "no GPU memory information for this model"),
             ("auto", {"n_cpu_moe": 40, "gpu_cache_mib": 0, "static_n_cpu_moe": 0, "why": []}, "0", "under 1.5 GiB or under 4 % of the experts"),
             ("auto", {"n_cpu_moe": 40, "gpu_cache_mib": 0, "static_n_cpu_moe": 40, "why": []}, "40", "experts of 40 layers stay on the CPU side"),
             ("2G", {"n_cpu_moe": 40, "gpu_cache_mib": 900, "static_n_cpu_moe": 3, "why": []}, "3", "--gpu-cache 2G: not off, auto or a number")]
    for gc, tn, st, want in cases:
        t = mc.gpu_cache_no_size_text(gc, tn, st)
        bad = "planner unavailable" in t if want != "planner unavailable" else False
        check(want in t and not bad, f"no-size text ({gc}, {'none' if tn is None else sorted(tn)[0]}): {want}")
    p = plan(model, tmp, ["--gpu-cache", "2G"])
    check("--gpu-cache 2G: not off, auto or a number" in p["out"] and "planner unavailable" not in p["out"] and p["cache"] is None, "a --gpu-cache value that is not a number is said so, not blamed on the planner (dry run)")
    p = plan(model, tmp, ["--gpu-cache", "auto", "--vram", "8"])
    check("planner unavailable" not in p["out"], "auto with a working tuner never says the planner is unavailable (dry run)")
print("gpu_cache_stock_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: gpu_cache_stock_test ====
# ==== case: hybrid_applied_test ====
#!/usr/bin/env python3
"""LAUNCHER-1790 (rule 8, PC 2026-12-26 Inkling-2-Mini UD-IQ4_XS, raw e1652_ink_iq4_hybrid): --hybrid must never be a silent no-op. gpu_cache_stage asks for the
GPU bank (NJAE_HYBRID) only when the plan leaves expert layers to --n-cpu-moe; the looped-model rule's -ot placement (--n-cpu-moe 0) skipped it with no word.
Checks: a plan with expert layers on the CPU says hybrid is ON (stdout) and asks for the bank; an -ot placement with --n-cpu-moe 0 says "--hybrid not applied" with the
-ot reason (stderr), asks for no bank and keeps the placement; a plan with every expert on the GPU says "not applied" with that reason; no --hybrid says nothing.
No GPU, no model.   python3 tests/hybrid_applied_test.py"""
import os, sys, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


said = []
_real_say = mc.say
mc.say = lambda m, err=False: said.append((m, err))
OT = ["-ot", "blk\\.(0|1|2|3|4|5|18|19|20|21|22)\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"]          # the looped-model rule's -ot of the PC run


def stage(hybrid, ncmoe, extra, profile=__file__):
    said.clear()
    a = types.SimpleNamespace(hybrid=hybrid)
    env, ex = [], list(extra)
    out = mc.gpu_cache_stage(a, ex, env, "ls", "m.gguf", "", "off", ncmoe, None, False, profile, None)
    return a, out, env, ex


def lines(needle):
    return [(m, e) for m, e in said if needle in m]


# ---- applied: expert layers left to --n-cpu-moe ----
a, out, env, ex = stage(True, "12", [])
on = lines("--hybrid (experimental): ON")
check(out == "999" and ("MOE_CACHE_HYBRID", os.environ.get("MOE_CACHE_HYBRID", "auto")) in env and a.hybrid_applied is True,
      f"--n-cpu-moe 12: hybrid applied (every expert to the CPU side, the bank asked for) [ncmoe {out}, env {env}]")
check(len(on) == 1 and on[0][1] is False and "'njae: hybrid:' lines say what the bank holds" in on[0][0] and "GPU bank of N experts in M layers" in on[0][0], f"applied: one ON line on stdout that points at the server's bank line ({on})")
check(not lines("not applied"), "applied: no 'not applied' line")
a, out, env, ex = stage(True, "12", [], profile=os.path.join(HERE, "no-such-profile.usage"))
check(len(lines("no usage profile yet")) == 1, "applied with no usage profile: the first-session line is still said")

# ---- not applied: the -ot placement (the PC 12-26 case) ----
a, out, env, ex = stage(True, "0", OT)
na = lines("--hybrid not applied")
check(out == "0" and not any(k == "MOE_CACHE_HYBRID" for k, _ in env) and ex == OT and a.hybrid_applied is False,
      f"-ot placement with --n-cpu-moe 0: no bank asked for, the placement kept [ncmoe {out}, env {env}]")
check(len(na) == 1 and na[0][1] is True and "-ot rule" in na[0][0] and "--n-cpu-moe 999" in na[0][0], f"-ot placement: one 'not applied' line on stderr with the -ot reason ({na})")
check(not lines("): ON"), "-ot placement: no ON line")
check(a.hybrid_not_applied_why == mc.hybrid_not_applied_ot, "your own -ot (no looped-model rule): the plain -ot reason is kept for the floor line")
# ---- LAUNCHER-1866: the -ot came from the looped-model rule (PC 12-27 050): the reason names it and says how to ask for the bank ----
said.clear()
a = types.SimpleNamespace(hybrid=True, loop_ot=OT[1]); env, ex = [], list(OT)
out = mc.gpu_cache_stage(a, ex, env, "ls", "m.gguf", "", "off", "0", None, False, __file__, None)
na = lines("--hybrid not applied")
check(out == "0" and not env and a.hybrid_applied is False and len(na) == 1 and na[0][1] is True and "looped model" in na[0][0]
      and "--hybrid --n-cpu-moe 999" in na[0][0] and "not tested" in na[0][0] and "about half the decode speed" in na[0][0], f"looped-model -ot: one stderr line naming the looped-model rule and the --n-cpu-moe 999 way ({na})")
check(a.hybrid_not_applied_why == mc.hybrid_not_applied_loop and "LAUNCHER-" not in mc.hybrid_not_applied_loop, "looped-model -ot: the reason is kept for the floor line, no ticket code")
_fsrc = open(os.path.join(HERE, "bin", "mcinc_loopfloor.py")).read()
def _ns(**kw):
    d = dict(hybrid=True, stock=False, floor_twin=False, exact=False, no_floor=False, cpu_only=False, vram=None, gpu_cache="off", multi_gpu=False)
    d.update(kw)
    return types.SimpleNamespace(**d)
for kw, want, what in (({}, True, "--hybrid alone"), ({"no_floor": True}, False, "--hybrid --no-floor (your off flag wins)"),
                       ({"multi_gpu": True}, False, "--hybrid --multi-gpu (the floor's one-card twin does not apply)"),
                       ({"gpu_cache": "auto"}, False, "--hybrid with --gpu-cache auto (its own skip)"), ({"hybrid": False, "gpu_cache": "auto"}, False, "no --hybrid")):
    _a = _ns(**kw); _sk = mc.floor_skip_why(_a, [])
    check(bool(_sk is not None and mc.hybrid_only_skip(_a, [], _sk)) is want, f"critic a79f1645 F1/F2: {what}: the floor's hybrid-only path {'runs' if want else 'does not run'} ({_sk and _sk[0][:50]})")
check("if skip is not None and hybrid_only_skip(a, extra, skip):" in _fsrc and "hyb_check" not in _fsrc,
      "the floor no longer skips --hybrid before the plan: a quiet first plan decides (bank applied = the old skip; not applied = made again under the floor)")
_k = _fsrc.index("def _floor_plan_checked(")
check(_fsrc.index("a.floor_active = a0.floor_active = True", _k) > _k and _fsrc.index("if skip is not None and hybrid_only_skip(") < _k
      and "floor_active" not in _fsrc[_fsrc.index("if skip is not None and hybrid_only_skip("):_k],
      "critic a79f1645 F3: the bank-applied plan is made without floor_active (the nearly-fits rule sees no floor there, as before)")
check("--hybrid NOT applied to this start (" in _fsrc and "held to the floor like any other" in _fsrc, "a plan whose --hybrid was not applied says so after the floor line, next to the command")
_s3 = open(os.path.join(HERE, "bin", "mcinc_stages3.py")).read()
check('extra += ["-ot", rx]; a.loop_ot = rx' in _s3 and "a.loop_ot = None" in _s3, "the looped-model stage records the -ot rule it adds (and resets it)")
a, out, env, ex = stage(True, "0", ["--override-tensor=blk\\.(0|1)\\.ffn_up_exps\\.weight=CPU"])
check(len(lines("-ot rule")) == 1, "your own --override-tensor=...exps...=CPU: the same -ot reason")

# ---- not applied: every expert on the GPU ----
a, out, env, ex = stage(True, "0", [])
na = lines("--hybrid not applied")
check(out == "0" and not env and a.hybrid_applied is False, f"every expert on the GPU: no bank asked for [ncmoe {out}, env {env}]")
check(len(na) == 1 and na[0][1] is True and "every expert fits in GPU memory" in na[0][0], f"every expert on the GPU: one 'not applied' line on stderr with that reason ({na})")

# ---- no --hybrid: nothing said ----
for n, ex0 in (("12", []), ("0", OT), ("0", [])):
    a, out, env, ex = stage(False, n, ex0)
    check(not lines("hybrid") and out == n and not env and a.hybrid_applied is None, f"no --hybrid (ncmoe {n}, extra {bool(ex0)}): no hybrid line, nothing asked for")

# ---- CACHE-1835 U2b (patch 0116, rule 6): on Vulkan the GPU expert cache borrows the compute buffer by default; its own off flag; --exact; your own value kept ----
class _VkMachine:
    def __init__(self, lim): self.lim = lim
    def vk_cache_cap(self, ls, model, listing=None): return (None, None) if self.lim is None else (100000, self.lim)
def _gc(lim, own=None, **kw):
    said.clear()
    saved = os.environ.pop("LLAMA_MOE_CACHE_BORROW_LIMITED", None)
    if own is not None:
        os.environ["LLAMA_MOE_CACHE_BORROW_LIMITED"] = own
    try:
        a = types.SimpleNamespace(hybrid=False, n_cpu_moe=None, **kw); env, ex = [], []
        out = mc.gpu_cache_stage(a, ex, env, "ls", "m.gguf", "", "3000", "12", {"cache_room_mib": 6000}, True, __file__, _VkMachine(lim))
    finally:
        os.environ.pop("LLAMA_MOE_CACHE_BORROW_LIMITED", None)
        if saved is not None:
            os.environ["LLAMA_MOE_CACHE_BORROW_LIMITED"] = saved
    return out, env, ex
out, env, ex = _gc(2 << 30)
check(out == "999" and "--moe-cache-mib" in ex and ("LLAMA_MOE_CACHE_BORROW_LIMITED", "1") in env and len(lines("the compute buffer is lent to the cache")) == 1
      and "--no-gpu-cache-borrow turns it off" in lines("is lent")[0][0], f"U2b: --gpu-cache 3000 on Vulkan: borrow on by default, one line naming its off flag [env {env}]")
out, env, ex = _gc(None)
check("--moe-cache-mib" in ex and not any(k == "LLAMA_MOE_CACHE_BORROW_LIMITED" for k, _ in env) and not lines("compute buffer"),
      f"U2b: not Vulkan (no device limit, CUDA lends anyway): no switch, no line [env {env}]")
for kw, why in (({"no_gpu_cache_borrow": True}, "--no-gpu-cache-borrow"), ({"exact": True}, "--exact")):
    out, env, ex = _gc(2 << 30, **kw)
    check(not any(k == "LLAMA_MOE_CACHE_BORROW_LIMITED" for k, _ in env) and len(lines(f"is not lent to the cache ({why})")) == 1, f"U2b: {why}: off, said once [env {env}]")
out, env, ex = _gc(2 << 30, own="0")
check(not any(k == "LLAMA_MOE_CACHE_BORROW_LIMITED" for k, _ in env) and len(lines("your LLAMA_MOE_CACHE_BORROW_LIMITED='0' is kept")) == 1, "U2b: your own value is kept, said")
check("--no-gpu-cache-borrow" in open(os.path.join(HERE, "bin", "mcinc_planobj.py")).read(), "U2b: the off flag is a launcher option")

# ---- the wiring: the default order runs the looped-model stage (which can set the -ot placement) before gpu_cache_stage ----
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402  (the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
k = src.index("    else:\n        ub, ncmoe = inkling_loop_stage(")
check(src.index("ncmoe = gpu_cache_stage(", k) > k, "the default order: the looped-model stage first, then gpu_cache_stage, which therefore sees its -ot placement")
# ---- the floor line (decided before the plan) no longer claims hybrid's own placement as a fact ----
_fl = mc.floor_skip_why(types.SimpleNamespace(hybrid=True, stock=False, floor_twin=False, exact=False, no_floor=False, cpu_only=False, vram=None, gpu_cache="off", multi_gpu=False), [])
check(_fl and _fl[1] and "when it applies" in _fl[0] and "--hybrid NOT applied" in _fl[0] and "below" not in _fl[0] and "the floor checks the plan as usual" in _fl[0], f"the floor line with --hybrid says the placement is hybrid's only when it applies, and points at the not-applied line ({_fl})")
_fg = mc.floor_skip_why(types.SimpleNamespace(hybrid=False, stock=False, floor_twin=False, exact=False, no_floor=False, cpu_only=False, vram=None, gpu_cache="auto", multi_gpu=False), [])
check(_fg and "--gpu-cache auto" in _fg[0] and "not applied" not in _fg[0], f"the floor line with --gpu-cache is unchanged ({_fg})")
check("--hybrid not applied" not in mc.hybrid_not_applied_ot and "LAUNCHER-" not in mc.hybrid_not_applied_ot, "the user-facing reason carries no ticket code")

mc.say = _real_say
print("FAIL" if fails else "ok", len(fails), "failed" if fails else "")
sys.exit(1 if fails else 0)
# ==== end: hybrid_applied_test ====
# ==== case: hybrid_device_test ====
#!/usr/bin/env python3
"""--hybrid gets a GPU device even when the long-prompt GPU block is off, and nothing of the block turns on with it (rule 8).

Laptop 12-26 (RTX 4060, Inkling-2-Mini UD-IQ4_XS, NJAE_HYBRID=1024): the looped-model rule passes --no-op-offload, so gpu_min_tokens is 0, and the
plugin picked its GPU device only for the block: no device, no bank. This checks the source: the three device loops pick a device for hybrid too, a
--split-mode none start with no usable GPU at --main-gpu still gets none, and the block's own uses stay gated by gpu_min_tokens > 0 (the active line's
long_prompt_gpu / check / giveback words and the expert-sum claim), so a device picked only for hybrid changes no graph and claims no block.
"""
import os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
src = lambda f: open(os.path.join(here, "..", "src", f), encoding="utf-8").read()
st, ex, dv = src("mc_state.inl"), src("mc_exec.inl"), src("mc_device.inl")
fails = []
if 'const bool hybrid_dev = mcenv::hybrid_mib(njae_getenv("MOE_CACHE_HYBRID")) > 0;' not in st:
    fails.append("device selection does not read whether hybrid is asked")
if "auto want_dev = [&] { return gpu_min_tokens > 0 || (hybrid_dev && gpu_pick_why.empty()); };" not in st:
    fails.append("want_dev is not 'block on, or hybrid and no --split-mode none decision'")
for pat, what in ((r'if \(sa\.split_mode == "none" && want_dev\(\) && !sa\.device_none\)', "the --split-mode none pick"),
                  (r"for \(size_t k = 0; k < sa\.devices\.size\(\) && want_dev\(\) && !gpu_dev; k\+\+\)", "the --device list loop"),
                  (r"for \(size_t i = 0; i < ggml_backend_dev_count\(\) && want_dev\(\) && !sa\.device_none && sa\.devices\.empty\(\) && gpu_pick_why\.empty\(\); i\+\+\)", "the default loop")):
    if not re.search(pat, st):
        fails.append(what + " does not use want_dev()")
if re.search(r"gpu_min_tokens > 0 && !gpu_dev; k\+\+|ggml_backend_dev_count\(\) && gpu_min_tokens > 0", st):
    fails.append("a device loop still picks a device only for the block")
if "if (s.gpu_dev && s.gpu_min_tokens > 0) {          // LAUNCHER-1806" not in ex:
    fails.append("the active line's long_prompt_gpu=on no longer needs the block on")
if "if (s.gpu_dev && s.gpu_min_tokens > 0) {        // LAUNCHER-1462" not in ex:
    fails.append("the active line's block check / giveback words no longer need the block on")
if "S().gpu_dev != nullptr && S().gpu_min_tokens > 0," not in dv:
    fails.append("the expert-sum claim (PATCH-127) no longer needs the block on")
if "if (s.gpu_dev && s.gpu_min_tokens > 0) {          // critic 6389dfa9 F2" not in ex:
    fails.append("the gpu_memory=shared block-copy word no longer needs the block on")
if 'mcenv::is_on(v) && gpu_dev && gpu_min_tokens > 0) {' not in st:
    fails.append("the second card (NJAE_GPU_DEV2) is picked without the block")
if "auto igpu_ok = [&] { return gpu_min_tokens > 0; };" not in st or st.count("igpu_ok()") < 3:
    fails.append("an integrated GPU can be picked for the bank alone (block off)")
for f in fails:
    print("FAIL:", f)
print("ok" if not fails else "FAILED", len(fails))
sys.exit(1 if fails else 0)
# ==== end: hybrid_device_test ====
# ==== case: hybrid_stepaside_test ====
#!/usr/bin/env python3
"""--hybrid / NJAE_HYBRID is never dropped in silence by the executor's step-aside (rule 8).

PC 12-26: Inkling-2-Mini UD-IQ4_XS (every expert resident, weights bandwidth-bound) ran with NJAE_HYBRID=1024 and the plugin printed no
'hybrid:' line at all: the second step-aside (everything resident and bandwidth-bound) handed every graph to llama.cpp before the executor's
MUL_MAT_ID loop, where the GPU bank is built. This checks the source of be_compute_run: both step-asides keep the executor when hybrid is
asked, and the once-only 'asked for but never reached' line exists and carries no tracking code.
"""
import os, re, sys

src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "mc_compute.inl")
src = open(src_path, encoding="utf-8").read()
fails = []

start = src.find("enum ggml_status be_compute_run(")
assert start >= 0, "be_compute_run not found"
nxt = re.search(r"\n(?:enum |bool |void |static |int |size_t )[^\n]*\(", src[start + 10:])
body = src[start:start + 10 + (nxt.start() if nxt else len(src))]

# 1. the first step-aside (weights not compute-bound) keeps the executor for hybrid
if not re.search(r"if \(exec_graph && !s\.exec_force && !\(s\.route_mode \|\| s\.fewer > 0\) && !hybrid_asked\)", body):
    fails.append("first step-aside no longer keeps the executor when hybrid is asked")
# 2. the second step-aside (everything resident and bandwidth-bound) keeps it too
m = re.search(r"if \(exec_graph && exec_jobs == 0 && !exec_heavy && !s\.exec_force([^)]*)\)", body)
if not m:
    fails.append("second step-aside condition not found")
elif "!hybrid_asked" not in m.group(1):
    fails.append("second step-aside drops --hybrid in silence (no !hybrid_asked)")
# 3. hybrid_asked is defined before both uses
d = body.find("static const bool hybrid_asked = hybrid_requested();")
if d < 0 or (m and d > m.start()):
    fails.append("hybrid_asked not defined before the step-asides")
# 4. the once-only guard line: says asked-for and that the run goes without it, counts small graphs only, no tracking code in the text
g = re.search(r'fprintf\(stderr, "(njae: hybrid: asked for[^"]*)"', body)
if not g:
    fails.append("no 'hybrid: asked for ... never reached' guard line")
else:
    txt = g.group(1)
    if "goes without it" not in txt:
        fails.append("guard line does not say the run goes without the bank")
    if re.search(r"\b[A-Z]{2,}-\d{3,}\b", txt):
        fails.append("guard line carries a tracking code: " + txt)
    gi = body.find(g.group(0))
    cond = body[max(0, gi - 1800):gi]
    if "!c->hb_tried" not in cond:
        fails.append("guard does not wait for a bank that was never tried")
    if not re.search(r"exec_graph && hb_small_graphs\.fetch_add\(1\) \+ 1 >= 512", cond):
        fails.append("guard: the 512 executor-size graph count is gone or changed")
    if not re.search(r"hb_all_graphs\.fetch_add\(1\) \+ 1 >= 4096 && !hb_exec_seen\.load\(\)", cond):
        fails.append("guard: the 4096 any-graph count (executor never takes a graph) is gone or changed")
    if "!hb_never_said.exchange(true)" not in cond:
        fails.append("guard is no longer once-only (exchange(true))")
    for why in ("the executor is off", "repacked", "no executor graph reached the GPU bank"):
        if why not in cond:
            fails.append("guard reason missing: " + why)

# 5. hybrid_init says why when the bank is asked for but there is no GPU device or the GPU path failed (it sets hb_tried first, so the guard above cannot)
hpath = os.path.join(os.path.dirname(src_path), "mc_hybrid.inl")
h = open(hpath, encoding="utf-8").read()
hi = h.find("bool hybrid_init(moe_cache_backend_ctx * c, state_t & s) {")
hb = h[hi:hi + 3000]
k5 = hb.find("if (!s.gpu_dev || c->gpu_failed) {")
m5 = k5 >= 0 and re.search(r'fprintf\(stderr, "njae: hybrid: asked for[^"]*goes without it', hb[k5:k5 + 1600]) is not None and "return false;" in hb[k5:k5 + 1600]
if hi < 0 or not m5:
    fails.append("hybrid_init returns false without a line when there is no GPU device or the GPU path failed")
# 6. the no-device reason tells the block-off case (gpu_min_tokens 0: --no-op-offload, the floor's placement) apart from no GPU at all (laptop 12-26:
#    an RTX 4060 laptop was told "no usable GPU" when only the long-prompt block was off)
if "s.gpu_min_tokens == 0" not in hb or "long-prompt GPU block" not in hb:
    fails.append("the no-device reason does not tell 'long-prompt block off' apart from 'no usable GPU'")
# 7. the block-off reason names the source the rule recorded (s.gpu_min_src: MOE_CACHE_GPU_MIN_TOKENS, --no-op-offload, GGML_OP_OFFLOAD_MIN_BATCH,
#    --split-mode none) and how the device was picked (s.gpu_pick_why), never a fixed guessed list (critic 59f55ce8 F1)
if "s.gpu_min_src" not in hb or "s.gpu_pick_why" not in hb:
    fails.append("the no-device reason does not print the recorded source (gpu_min_src / gpu_pick_why)")
if "llama.cpp's own placement from the floor check" in hb:
    fails.append("the no-device reason still names a guessed cause (the floor)")
st = open(os.path.join(os.path.dirname(src_path), "mc_state.inl"), encoding="utf-8").read()
if 'gpu_min_src = "--split-mode none";' not in st or 'no usable GPU at that index' not in st:
    fails.append("the --split-mode none source no longer records itself and its 'no usable GPU at that index' reason")

for f in fails:
    print("FAIL:", f)
print("ok" if not fails else "FAILED", len(fails))
sys.exit(1 if fails else 0)
# ==== end: hybrid_stepaside_test ====
# ==== case: multi_gpu_launch_test ====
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
# ==== end: multi_gpu_launch_test ====
# ==== case: pinned_host_test ====
#!/usr/bin/env python3
"""LAUNCHER-1716: the pinned host memory lines a spill check subtracts.

Windows counts memory of the GPU device's host buffer type (pinned host memory) as the process's "Shared GPU memory". chainkit's spill tool
(TOOLS-1721) subtracts two printed figures from that counter:
  1. the launcher, once at ready: "njae: pinned host buffers (llama.cpp): <total> MiB (...)", the sum of llama.cpp's <dev>_Host buffer lines;
  2. the plugin, at each pinned allocation: "njae: pinned host buffer: +<n> MiB for <what>, plugin total <t> MiB".
The texts are fixed: the tool's regexes match them.
"""
import os
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "planner"))
import load_record as lr  # noqa: E402

fails = []


def check(name, ok, got=None):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}"))
    if not ok:
        fails.append(name)


CHAIN_RE = re.compile(r"pinned host buffers \(llama\.cpp\): ([0-9.]+) MiB")          # the regex given to chainkit (TOOLS-1721)
PLUGIN_RE = re.compile(r"plugin total ([0-9.]+) MiB")

# 1. a stock log from our test PC (RX 9070 XT, -ub 4096, 2026-12-25): Vulkan_Host compute 673.19 + output 3.79 = the 678 MiB shared peak
pc = ["0.01.546.566 I load_tensors:      Vulkan0 model buffer size =  8522.81 MiB",
      "0.19.194.712 I llama_context: Vulkan_Host  output buffer size =     3.79 MiB",
      "0.19.376.262 I llama_kv_cache:    Vulkan0 KV buffer size =  1280.00 MiB",
      "0.19.656.581 I sched_reserve:    Vulkan0 compute buffer size =  1182.13 MiB",
      "0.19.656.586 I sched_reserve: Vulkan_Host compute buffer size =   673.19 MiB"]
ln = lr.host_pinned_line(pc)
check("PC log: the line has the agreed text", ln == "njae: pinned host buffers (llama.cpp): 676.98 MiB (Vulkan_Host compute 673.19 + output 3.79)", ln)
m = CHAIN_RE.search(ln or "")
check("PC log: chainkit's regex reads 676.98", bool(m) and float(m.group(1)) == 676.98, ln)
check("device buffers (Vulkan0) are not counted", "8522" not in (ln or "") and "1182" not in (ln or ""), ln)

# 2. bytes lines, a model host buffer, two lines of one kind (summed), a CUDA build
cu = [b"I load_tensors:   CUDA_Host model buffer size =   120.50 MiB", b"I llama_context:  CUDA_Host  output buffer size =     0.95 MiB",
      b"I sched_reserve:  CUDA_Host compute buffer size =    30.00 MiB", b"I sched_reserve:  CUDA_Host compute buffer size =    10.00 MiB"]
ln = lr.host_pinned_line(cu)
check("CUDA bytes log: summed by kind", ln == "njae: pinned host buffers (llama.cpp): 161.45 MiB (CUDA_Host compute 40.00 + output 0.95 + model 120.50)", ln)

# 3. no buffer lines (a log below verbosity 4): no line, so the tool says unknown instead of 0
check("no buffer lines: None", lr.host_pinned_line(["I srv load_model: initializing", "model loaded"]) is None)
check("the plugin's own MOE_CACHE buffer is not a host buffer", lr.host_pinned_line(["I sched_reserve:  MOE_CACHE compute buffer size =   242.06 MiB"]) is None)

# 4. the plugin's line: every pinned allocation is noted and every free goes through pinned_free (source check; the C++ is built and run elsewhere)
src = {n: open(os.path.join(ROOT, "src", n)).read() for n in ("mc_buffer.inl", "mc_backend.inl")}
alloc = re.compile(r"(\w[\w>.-]*)\s*=\s*\w+\s*\?\s*ggml_backend_buft_alloc_buffer\((?:hb|hbt),")
sites = [(n, m.group(1), s[m.end():m.end() + 1500]) for n, s in src.items() for m in alloc.finditer(s)]
check("four pinned allocation sites found (hand-over compute, read-back, staging x2)", len(sites) == 4, [x[:2] for x in sites])
for n, var, after in sites:
    nxt = after.find("ggml_backend_buft_alloc_buffer(")          # the note comes before the next allocation (the hand-over's after its failure branch)
    check(f"{n}: {var} is noted after its allocation", ("pinned_note(" + var + ",") in (after if nxt < 0 else after[:nxt]), after[:120])
for n, s in src.items():
    for var in ("c->rb_buf", "c->up_buf", "c->alt.rb_buf", "c->alt.up_buf", "c->pin"):
        check(f"{n}: {var} is never freed past the counter", "ggml_backend_buffer_free(" + var + ")" not in s)
fmt = 'njae: pinned host buffer: +%.2f MiB for %s, plugin total %.2f MiB'
check("the plugin's line has the agreed text", fmt in src["mc_buffer.inl"])
check("chainkit's plugin regex reads the line", PLUGIN_RE.search(fmt.replace("%.2f", "12.00").replace("%s", "x")) is not None)

# 5. the launcher says one line at ready, always (critic 28d12a42 N1: a missing line is never read as 0)
mc = launcher_src.read_launcher_src()
i = mc.find("host_pinned_ready_line(")
check("the launcher calls host_pinned_ready_line at model loaded", i > 0 and 'b"model loaded" in line and not seen.get("host_said")' in mc[i - 600:i], i)
ln = lr.host_pinned_ready_line([], True)
check("N1: other buffer lines but no _Host: 0.00 MiB, read as 0 by chainkit", ln == lr.HOST_NONE_LINE and float(CHAIN_RE.search(ln).group(1)) == 0.0, ln)
ln = lr.host_pinned_ready_line([], False)
check("N1: no buffer lines at all (log level): 'not known', chainkit's number regex finds nothing", ln == lr.HOST_UNKNOWN_LINE and CHAIN_RE.search(ln) is None, ln)
ln = lr.host_pinned_ready_line(pc, True)
check("N1: with _Host lines the sum is said as before", ln.startswith("njae: pinned host buffers (llama.cpp): 676.98 MiB"), ln)

print(f"pinned_host_test: {len(fails)} FAIL" if fails else "pinned_host_test: all passed")
sys.exit(1 if fails else 0)
# ==== end: pinned_host_test ====
# ==== case: placement_readback_test ====
#!/usr/bin/env python3
"""LAUNCHER-1564: the plan's --n-cpu-moe is a placeholder when the plugin places the experts; the launcher reads what ran from the server's memory projection (MOE_CACHE row) and says it.
Real PC log fixture: tests/data/load_logs/pc_inkling_breakdown_20261206.txt (log lines 38-41 of a file kept outside this repository, Inkling 2 Mini UD-IQ4_XS 64k).
   python3 tests/placement_readback_test.py"""
import os, sys, io, contextlib
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import importlib.util as u
s = u.spec_from_file_location("mc", os.path.join(HERE, "bin", "moe_cache.py")); mc = u.module_from_spec(s); s.loader.exec_module(mc)
import gguf_plan

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

fx = open(os.path.join(HERE, "tests", "data", "load_logs", "pc_inkling_breakdown_20261206.txt"), encoding="utf-8").read().splitlines()
rows = [mc.MOE_ROW_RE.search(l) for l in fx]
held = [float(m.group(2)) for m in rows if m]
check(held == [7371.0], f"the MOE_CACHE row of the real PC log is read ({held})")
PER = 557.72          # MiB of one expert layer of Inkling-2-Mini-UD-IQ4_XS (the file's header, read on the laptop 12-19)
ln = mc.placement_readback_line(7371.0, PER, 24, 0)
check(ln and "about 13.2 of 24 expert layers" in ln and "plan said --n-cpu-moe 0" in ln and "placeholder" in ln, f"plan 0, server 13.2 layers: the line says both and why ({ln})")
ln2 = mc.placement_readback_line(2733.8, 547.0, 24, 5)
check(ln2 and "about 5.0 of 24" in ln2 and "placeholder" not in ln2, f"plan 5, server 5.0: agree, no 'differs' ({ln2})")
check(mc.placement_readback_line(None, PER, 24, 0) is None and mc.placement_readback_line(100.0, 0, 24, 0) is None, "a missing figure prints nothing")
# the whole pump: a child that prints the real rows and 'model loaded'
script = "import sys\n" + "".join(f"print({l!r}, file=sys.stderr, flush=True)\n" for l in fx) + "print('0.08.763.962 I srv  server_run_i: model loaded', file=sys.stderr, flush=True)\n"
real = gguf_plan.model_layout
gguf_plan.model_layout = lambda p: {"n_layers": 24, "expert_bytes_per_layer": PER * 1048576}
err = io.StringIO()
try:
    with contextlib.redirect_stderr(err):
        rc = mc.run_child_once([sys.executable, "-c", script, "-m", "x.gguf", "--n-cpu-moe", "0"], dict(os.environ), expect_plugin=True, allow_sleep=True)
finally:
    gguf_plan.model_layout = real
check("placement that ran" in err.getvalue() and "about 13.2 of 24" in err.getvalue(), "the server run prints the read-back line once the model is loaded")
check(err.getvalue().count("placement that ran") == 1, "said once")
# LAUNCHER-1561: a run without the plugin (dense model, --fit): the layers on the GPU as the server printed them (the line is llama.cpp's own, seen in the real Inkling PC log)
check(mc.OFFLOAD_RE.search("0.05.049.861 I load_tensors: offloaded 49/49 layers to GPU").groups() == ("49", "49"), "the server's 'offloaded N/M layers to GPU' line is parsed")
l1 = mc.offload_readback_line(54, 66, None)
check("54 of 66 layers on the GPU, 12 on the CPU" in l1 and "--fit" in l1, f"no -ngl in the plan: the line says --fit placed them ({l1})")
l4 = mc.offload_readback_line(41, 41, "99", "4")
check("41 of 41 layers on the GPU" in l4 and "the experts of 4 of them stay on the CPU (--n-cpu-moe 4" in l4 and "experts" not in mc.offload_readback_line(41, 41, "99", "0"),
      "LAUNCHER-1675: --n-cpu-moe 4 is named beside llama.cpp's whole-layer count; --n-cpu-moe 0 adds nothing")
check("asked for -ngl 99" in mc.offload_readback_line(66, 66, "99") and mc.offload_readback_line(None, 66, None) is None, "an -ngl in the plan is named; a missing figure prints nothing")
script2 = "import sys\nprint('0.05.049.861 I load_tensors: offloaded 54/66 layers to GPU', file=sys.stderr, flush=True)\nprint('0.08 I srv  server_run_i: model loaded', file=sys.stderr, flush=True)\n"
err2 = io.StringIO()
with contextlib.redirect_stderr(err2):
    mc.run_child_once([sys.executable, "-c", script2, "-m", "x.gguf"], dict(os.environ), expect_plugin=False, allow_sleep=True)
check(err2.getvalue().count("54 of 66 layers on the GPU") == 1, "a stock / dense run prints the read-back line once")
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
# ==== end: placement_readback_test ====
# ==== case: ot_placement_gguf_test ====
#!/usr/bin/env python3
"""ot_placement_gguf_test (ENGINE-1639 review finding 4): gguf_plan.cpu_override_bytes on a REAL GGUF, per tensor name as llama.cpp places them.
Needs a local Inkling-2-Mini-UD-IQ4_XS.gguf (NJAE_TEST_INKLING or ~/models/inkling2/); skips (exit 0, says so) when it is not there.
Figures read from the laptop's file header 2026-12-24 (24 layers, 0.534 GiB of experts a layer for layers 0-19)."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import gguf_plan  # noqa: E402

GIB = 2 ** 30
M = os.environ.get("MOE_CACHE_TEST_INKLING") or os.path.expanduser("~/models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf")
if not os.path.exists(M):
    print(f"skipped: no {M}")
    sys.exit(0)
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


L = lambda xs: "blk\\.(" + "|".join(str(i) for i in xs) + ")"
TESTER = L(list(range(14)) + list(range(18, 24))) + "\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"     # the outside tester's launcher-written rule (friend_bench_1221)
r = gguf_plan.cpu_override_bytes(M, ["-ngl", "99", "--n-cpu-moe", "0", "-ot", TESTER])
check(r and len(r["by_layer"]) == 20 and abs(r["bytes"] / GIB - 10.94) < 0.01, f"the tester's rule: 20 layers, 10.94 GiB ({r and r['bytes'] / GIB:.3f})")
check(r and all(n.endswith(".weight") for n in r["tensors"]), "the rule names .weight only: the per-expert .scale tensors stay where they were")
r = gguf_plan.cpu_override_bytes(M, ["-ot", L(range(20)) + "\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"])
check(r and abs(r["bytes"] / GIB - 10.68) < 0.01, f"layers 0-19, all expert types: 10.68 GiB ({r and r['bytes'] / GIB:.3f})")
r = gguf_plan.cpu_override_bytes(M, ["-ot", L(range(20)) + "\\.ffn_down_exps\\.weight=CPU"])
check(r and abs(r["bytes"] / GIB - 3.56) < 0.01 and len(r["tensors"]) == 20, f"layers 0-19, ffn_down_exps only: 3.56 GiB ({r and r['bytes'] / GIB:.3f})")
r = gguf_plan.cpu_override_bytes(M, ["--n-cpu-moe", "20"])
check(r and abs(r["bytes"] / GIB - 10.68) < 0.01, f"--n-cpu-moe 20: 10.68 GiB, scales included ({r and r['bytes'] / GIB:.3f})")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
# ==== end: ot_placement_gguf_test ====
# ==== case: user_device_igpu_test ====
#!/usr/bin/env python3
"""LAUNCHER-1679 (n1224kvonly, PC 12-24): a --device of yours that names the integrated GPU while a discrete card is listed is said, with both cards named.
On the PC a pin copied from an earlier command of ours (--device Vulkan0, which meant the RX 9070 XT only behind the hand-over's visible-devices filter) ran on the iGPU:
13 GB private RAM, and the RAM guard stopped every run."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp
import moe_cache as mc

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

PC = "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (24576 MiB, 24000 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
n = mc.user_device_igpu_note(["--device", "Vulkan0"], PC)
check(bool(n) and "WARNING" in n and "Vulkan0 (AMD Radeon(TM) Graphics)" in n and "Vulkan1 (AMD Radeon RX 9070 XT)" in n and "name Vulkan1" in n,
      "the PC's raw order: --device Vulkan0 is the iGPU, the line names both cards")
check(mc.user_device_igpu_note(["--device=Vulkan0"], PC) is not None, "--device=Vulkan0 form")
check(mc.user_device_igpu_note(["-dev", "Vulkan0"], PC) is not None, "-dev form")
check(mc.user_device_igpu_note(["--device", "Vulkan1"], PC) is None, "the discrete card: no line")
check(mc.user_device_igpu_note([], PC) is None, "no --device: no line (the launcher picks)")
check(mc.user_device_igpu_note(["--device", "Vulkan0"], "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (24576 MiB, 24000 MiB free)\n") is None,
      "an iGPU-only machine: no line")
check(mc.user_device_igpu_note(["--device", "Vulkan0,Vulkan1"], PC) is not None, "a list that includes the iGPU")

# through the real launch path (the fake Windows machine lists the iGPU as Vulkan1)
tmp = tempfile.mkdtemp()
m = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
r = lp.run_case("win", ["--ctx", "8192"], ["--device", "Vulkan1"], m, tmp)
out = r["stdout"] + r["stderr"]
check("WARNING: your --device Vulkan1 names Vulkan1 (AMD Radeon(TM) Graphics)" in out, "launch path: the warning is printed for the iGPU")
r = lp.run_case("win", ["--ctx", "8192"], ["--device", "Vulkan0"], m, tmp)
check("WARNING: your --device" not in r["stdout"] + r["stderr"], "launch path: the discrete card gives no warning")
# LAUNCHER-1935: a typed --device card is the card whose room is measured (pick_gpu_full), not the largest discrete one
TWO = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n  Vulkan1: AMD Radeon RX 7600 (8176 MiB, 7900 MiB free)\n"
_env = os.environ.pop("LLAMA_ARG_DEVICE", None)
check(mc.typed_device(["--device", "Vulkan1"]) == "Vulkan1" and mc.typed_device(["-dev", "Vulkan1"]) == "Vulkan1" and mc.typed_device(["--device=Vulkan1"]) == "Vulkan1", "typed_device: the three forms")
check(mc.typed_device(["--device", "Vulkan0,Vulkan1"]) is None and mc.typed_device(["--device", "none"]) is None and mc.typed_device([]) is None, "typed_device: a list, none or nothing is not one card")
os.environ["LLAMA_ARG_DEVICE"] = "Vulkan1"
check(mc.typed_device([]) == "Vulkan1" and mc.typed_device(["--device", "Vulkan0"]) == "Vulkan0", "typed_device: LLAMA_ARG_DEVICE, and the flag wins over it")
os.environ.pop("LLAMA_ARG_DEVICE")
if _env is not None:
    os.environ["LLAMA_ARG_DEVICE"] = _env
mc.USER_DEVICE[0] = None
check(mc.pick_gpu_full(TWO)[0] == "Vulkan0", "no typed card: the largest discrete card, as before")
check(mc.pick_gpu_full(TWO, want="Vulkan1") == ("Vulkan1", "AMD Radeon RX 7600", 7900, 8176), "a typed second card: that card and its own figures")
check(mc.pick_gpu_full(TWO, want="vulkan1")[0] == "Vulkan1", "the name is matched without case")
check(mc.pick_gpu_full(TWO, want="Vulkan5")[0] == "Vulkan0", "a typed card the list does not have: as before")
check(mc.pick_gpu_full(PC, want="Vulkan0")[0] == "Vulkan1", "a typed integrated card: not its shared-RAM figure; the discrete card, as before (the warning above names both)")
mc.USER_DEVICE[0] = "Vulkan1"
check(mc.pick_gpu_full(TWO)[0] == "Vulkan1", "the stage's remembered card is used by later re-reads (after a failed load)")
check(mc.pick_gpu_full(TWO, want="")[0] == "Vulkan0", "want='' (outside a plan): no typed card, even with a remembered one (critic-2 N2)")
mc.USER_DEVICE[0] = None
print("\nuser_device_igpu_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: user_device_igpu_test ====
# ==== case: vk_pipeline_cache_env_test ====
#!/usr/bin/env python3
"""PATCH-1648: the launcher sets GGML_VK_PIPELINE_CACHE_DIR (patch 0110) to <cache>/vk-pipeline-cache by default, only where the kit's note lists 0110; the user's own value
(also empty = off) wins; --no-vk-pipeline-cache and --exact leave it unset; every case with 0110 in the kit prints one start line. Mocked machine, no model, no GPU."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
GIB = 2 ** 30
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)
class M(mc.Machine):
    def __init__(self, windows): self._w = windows
    @property
    def windows(self): return self._w
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
OUT = [""]
def get(args, win=False, stock=False, ls="llama-server", cmd=None, dry=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args + (["--stock"] if stock else []))
    buf = io.StringIO()
    e = []
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.vk_pipeline_cache_stage(a, ls, e, cmd or [ls, "-m", "m.gguf", "-ngl", "99"], M(win), dry)
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_VK_PIPELINE_CACHE_DIR"]
def lines():
    return [l for l in OUT[0].splitlines() if "Vulkan pipeline cache" in l]
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server"); NOTE = os.path.join(T, "PATCHES-moe-cache.txt")
mc.CACHE_DIR = os.path.join(T, "cache", "moe-cache")          # never the real user cache in a test
WANT = os.path.join(mc.CACHE_DIR, "vk-pipeline-cache")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108,0110 built in, switches all off\n")
os.environ.pop("LOCALAPPDATA", None)
check(get([], ls=PL, dry=True) == [WANT] and not os.path.lexists(WANT) and "dry run makes no folder" in OUT[0], "--dry-run / --plan-json: the plan shows the folder, none is made")
for win in (False, True):
    nm = "Windows" if win else "Linux"
    check(get([], win, ls=PL) == [WANT] and len(lines()) == 1 and "on (default)" in lines()[0] and WANT in lines()[0] and "--no-vk-pipeline-cache" in lines()[0],
          f"{nm}, kit with 0110: set to <cache>/vk-pipeline-cache, one 'on (default)' line naming the folder and the off flag")
check(get([], stock=True, ls=PL) == [WANT], "stock engine on the kit's llama.cpp: also set (the patch is in llama.cpp, not the plugin)")
check(get(["--no-vk-pipeline-cache"], ls=PL) == [] and len(lines()) == 1 and "off (--no-vk-pipeline-cache)" in lines()[0], "--no-vk-pipeline-cache: unset, one 'off' line")
check(get(["--exact"], ls=PL) == [] and len(lines()) == 1 and "off (--exact)" in lines()[0], "--exact: unset, one 'off (--exact)' line")
check(get([], ls=PL, cmd=[PL, "-m", "m.gguf", "-ngl", "0", "--device", "none"]) == [] and len(lines()) == 1 and "not used (--device none" in lines()[0],
      "CPU-only (--device none, from --cpu-only or the user's own): no folder, one 'not used' line")
check(get([], ls=PL, cmd=[PL, "--device=None"]) == [], "--device=None (any case): not used")
check(get([], ls=PL, cmd=[PL, "--device", "Vulkan0"]) == [WANT], "--device Vulkan0: used")
if os.name != "nt":
    import shutil, stat
    check(stat.S_IMODE(os.lstat(WANT).st_mode) == 0o700, "the folder is made private (mode 0700) under the user's cache folder")
    os.chmod(WANT, 0o755)
    check(get([], ls=PL) == [WANT] and stat.S_IMODE(os.lstat(WANT).st_mode) == 0o700, "an existing folder of ours open to others is narrowed to 0700 and used")
    shutil.rmtree(WANT); os.makedirs(os.path.join(T, "elsewhere")); os.symlink(os.path.join(T, "elsewhere"), WANT)
    check(get([], ls=PL) == [] and len(lines()) == 1 and "off (" in lines()[0] and "not a folder" in lines()[0], "a link in place of the folder: not used, an 'off' line says why")
    os.remove(WANT)
    real_uid = os.getuid
    os.getuid = lambda: real_uid() + 1
    try:
        check(get([], ls=PL) == [] and "belongs to another user" in OUT[0], "a folder owned by another user: not used, said")
    finally:
        os.getuid = real_uid
    if os.getuid() != 0:
        os.chmod(WANT, 0o500)
        check(get([], ls=PL) == [] and len(lines()) == 1 and "off (" in lines()[0] and "cannot be used" in lines()[0], "a folder that cannot be written: off, said at start (not 'on')")
        os.chmod(WANT, 0o700)
    check(get([], ls=PL) == [WANT] and not [f for f in os.listdir(WANT) if f.startswith(".write-test-")], "the write test leaves no file behind")
    os.chmod(WANT, 0o755)
    check(get([], True, ls=PL) == [WANT] and stat.S_IMODE(os.lstat(WANT).st_mode) == 0o755, "mocked Windows machine: the Windows branch runs (no owner or mode check, nothing narrowed)")
    os.environ["LOCALAPPDATA"] = os.path.join(T, "lad")
    WWANT = os.path.join(T, "lad", "moe-cache", "vk-pipeline-cache")
    check(get([], True, ls=PL) == [WWANT] and os.path.isdir(WWANT), "mocked Windows machine with LOCALAPPDATA: the folder is made under it")
    check(get([], False, ls=PL) == [WANT], "Linux machine: LOCALAPPDATA ignored")
    os.environ.pop("LOCALAPPDATA", None)
    shutil.rmtree(WANT)
    open(WANT, "w").close()
    check(get([], ls=PL) == [] and "off (" in OUT[0], "a file in place of the folder: not used, said")
    os.remove(WANT)
check(mc.vk_pipeline_cache_dir(windows=True, env={"LOCALAPPDATA": r"C:\\Users\\u\\AppData\\Local"}) == os.path.join(r"C:\\Users\\u\\AppData\\Local", "moe-cache", "vk-pipeline-cache"),
      "Windows: the folder is under %LOCALAPPDATA% (per user)")
check(mc.vk_pipeline_cache_dir(windows=True, env={}) == WANT, "Windows without LOCALAPPDATA: the launcher's cache folder")
check(mc.vk_pipeline_cache_dir(windows=False, env={"LOCALAPPDATA": "x"}) == WANT, "Linux: the launcher's cache folder (LOCALAPPDATA ignored)")
os.environ["GGML_VK_PIPELINE_CACHE_DIR"] = "/my/vkc"
check(get([], ls=PL) == [] and len(lines()) == 1 and "/my/vkc" in lines()[0] and "kept" in lines()[0], "user folder: not added twice (it reaches the server from the environment), one 'kept' line")
check(get(["--exact"], ls=PL) == [] and "kept" in OUT[0], "user folder with --exact: the user's word wins")
if os.name != "nt":
    UF = os.path.join(T, "userfolder"); os.makedirs(UF); os.chmod(UF, 0o775)
    os.environ["GGML_VK_PIPELINE_CACHE_DIR"] = UF
    check(get([], ls=PL) == [] and "writable by group or others" in OUT[0] and "chmod 700" in OUT[0], "user folder open to group: the line says llama.cpp will not use it, and why")
    os.chmod(UF, 0o700)
    check(get([], ls=PL) == [] and "will not use" not in OUT[0], "user folder 0700: no warning")
os.environ["GGML_VK_PIPELINE_CACHE_DIR"] = ""
check(get([], ls=PL) == [] and len(lines()) == 1 and "off (your GGML_VK_PIPELINE_CACHE_DIR is empty)" in lines()[0], "user set empty: off, said")
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108 built in, switches all off\n")
check(get([], ls=PL) == [] and lines() == [], "kit without 0110: unset, no line")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,01100 built in, switches all off\n")
check(get([], ls=PL) == [] and lines() == [], "a patch number that only contains 0110 (01100): unset, no line")
os.remove(NOTE)
check(get([], ls=PL) == [] and lines() == [], "official llama-server (no note): unset, no line")
check(get([]) == [] and lines() == [], "no kit folder at all: unset, no line")
a, _, _ = mc.parse_server(["m.gguf", "--no-vk-pipeline-cache"])
check(a.no_vk_pipeline_cache is True, "--no-vk-pipeline-cache parses")
a, _, _ = mc.parse_server(["m.gguf"])
check(a.no_vk_pipeline_cache is False, "default: the flag is off")
P110 = os.path.join(HERE, "..", "patches", "llama.cpp", "0110-vk-pipeline-cache.patch")
check('getenv("GGML_VK_PIPELINE_CACHE_DIR")' in open(P110, encoding="utf-8").read(), "patch 0110 reads the variable this launcher sets")
# critic f6b8e5f1 F4 (rule 7 fair arms): every speed-test arm that starts the launcher runs with the cache off, so arm order gives no warm start
import types   # noqa: E402
import moe_cache_bench as mb   # noqa: E402
_ns = types.SimpleNamespace(llama_server="ls", ctx=65536, ram=None, extra=[])
check(all("--no-vk-pipeline-cache" in mb.arm_argv("m.gguf", m, _ns, 8080) for m in ("stock", "moe-cache")), "bench-report: both arms pass --no-vk-pipeline-cache")
check("--no-vk-pipeline-cache" in mb.plan_argv("m.gguf", "ls", None, 65536, []), "bench-report: the plan probe passes it too")
for f in ("tools/prefill_ab.py", "tools/agent_bench_pair.sh", "tools/conversation_bench_pair.sh", "tools/agent_bench_pair.ps1", "tools/conversation_bench_pair.ps1"):
    src = open(os.path.join(HERE, "..", f), encoding="utf-8").read()
    check("--no-vk-pipeline-cache" in src, f"{f}: its launcher arms pass --no-vk-pipeline-cache")
# PATCH-1674 G4: a kit with 0110 but no Vulkan device in llama-server's own list gets no folder and says so; an unknown list keeps the old behaviour
check(mc.vk_devices_listed("Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 (8188 MiB, 7900 MiB free)\n") is True, "device list with Vulkan0: True")
check(mc.vk_devices_listed("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 (8188 MiB, 7900 MiB free)\n") is False, "device list with only CUDA0: False")
check(mc.vk_devices_listed("") is None and mc.vk_devices_listed(None) is None and mc.vk_devices_listed("Available devices:\n") is None, "no list or an empty list: None (not known)")
os.environ.pop("GGML_VK_PIPELINE_CACHE_DIR", None)
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0020,0108,0110 built in, switches all off\n")     # the kit with 0110 again (cases above changed it)
_ga = mc.parse_server
def _no_vk(argv):
    a, x, y = _ga(argv); a.vk_devices = False; return a, x, y
mc.parse_server = _no_vk
check(get([], ls=PL) == [] and len(lines()) == 1 and "not used (this llama-server lists no Vulkan device)" in lines()[0], "a kit with 0110 and no Vulkan device: no folder, one 'not used' line")
mc.parse_server = _ga
check(get([], ls=PL) == [WANT], "vk_devices not set (no list read): used as before")
# PATCH-1670: the sweep of files of older drivers, and PATCH-1674 G2: a .write-test-* file left by a killed start
import time as _t
SW = os.path.join(T, "sweep"); os.makedirs(SW)
NOW = _t.time(); DAY = 86400
U1, U2 = "a" * 32, "b" * 32
def mk(n, age_days):
    pth = os.path.join(SW, n); open(pth, "w").write("x"); os.utime(pth, (NOW - age_days * DAY, NOW - age_days * DAY)); return pth
new_nv = mk("ggml-vk-10de-28e0-00000101-%s.cache" % U1, 1)            # current NVIDIA driver
old_nv = mk("ggml-vk-10de-28e0-00000100-%s.cache" % U2, 40)           # older driver, 40 days: goes
mid_nv = mk("ggml-vk-10de-28e0-000000ff-%s.cache" % U2, 10)           # older driver, 10 days: stays (under 30)
intel = mk("ggml-vk-8086-a7a0-00000001-%s.cache" % U1, 90)            # the only file of another card, 90 days: stays (newest of its card)
other = mk("notes.txt", 400)                                          # not 0110's: stays
wt_old = mk(".write-test-abc", 1)                                     # a killed start's test file, a day old: goes
wt_new = os.path.join(SW, ".write-test-now"); open(wt_new, "w").write("x")   # one being written now: stays
gone = sorted(mc.vk_pipeline_cache_sweep(SW, now=NOW))
check(gone == sorted([os.path.basename(old_nv), os.path.basename(wt_old)]), "sweep removes only an older driver's file over 30 days and an old .write-test file (%s)" % gone)
check(all(os.path.exists(x) for x in (new_nv, mid_nv, intel, other, wt_new)), "sweep keeps the newest file per card, a recent older one, another card's only file, other files and a fresh test file")
if os.name != "nt":
    os.symlink(new_nv, os.path.join(SW, "ggml-vk-10de-28e0-00000001-%s.cache" % U2))
    check(sorted(mc.vk_pipeline_cache_sweep(SW, now=NOW + 100 * DAY)) == sorted([os.path.basename(mid_nv), ".write-test-now"]) and os.path.exists(new_nv), "sweep never follows or removes a link; the newest real file stays")
check(mc.vk_pipeline_cache_sweep(os.path.join(T, "no-such")) == [], "sweep of a missing folder: nothing, no error")
outside = os.path.join(T, "ggml-vk-10de-28e0-00000001-%s.cache" % U1)          # main 12-26: a 0110-named file outside our folder, very old
open(outside, "w").write("x"); os.utime(outside, (NOW - 400 * DAY, NOW - 400 * DAY))
mc.vk_pipeline_cache_sweep(SW, now=NOW + 400 * DAY)
check(os.path.exists(outside), "sweep never touches a file outside its own folder (a 0110-named file in the parent folder stays)")
import launcher_src  # noqa: E402
_src = launcher_src.read_launcher_src()
check("a.vk_devices = vk_devices_listed(dev_listing)" in _src and _src.index("a.vk_devices = vk_devices_listed(dev_listing)") < _src.index("    vk_pipeline_cache_stage(a, ls, env, cmd, machine, dry)"),
      "the launch sets a.vk_devices from the server's own device list before the pipeline cache stage")
print("FAIL" if FAILS else "PASS", "vk_pipeline_cache_env_test")
sys.exit(1 if FAILS else 0)
# ==== end: vk_pipeline_cache_env_test ====
# ==== case: sycl_sysman_test ====
#!/usr/bin/env python3
"""ENGINE-048: the launcher sets ZES_ENABLE_SYSMAN=1 for llama-server when it sees a SYCL device, and leaves a value the user set alone.
No model (a synthetic header), no llama-server, nothing started.   python3 tests/sycl_sysman_test.py"""
import contextlib, io, os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

SYS = [("ZES_ENABLE_SYSMAN", "1")]
os.environ.pop("ZES_ENABLE_SYSMAN", None)
with tempfile.TemporaryDirectory() as tmp:
    ls = os.path.join(tmp, "llama-server")
    open(ls, "w").close()
    check(mc.sycl_sysman_env(ls) == [], "no SYCL listing and no SYCL library: nothing set")
    check(mc.sycl_sysman_env(ls, "Available devices:\n  CUDA0: GPU (8188 MiB, 7600 MiB free)\n") == [], "a CUDA-only listing: nothing set")
    check(mc.sycl_sysman_env(ls, "Available devices:\n  SYCL0: Intel(R) Arc(TM) A770 (16225 MiB, 15000 MiB free)\n") == SYS, "a SYCL line in --list-devices: set")
    open(os.path.join(tmp, "libggml-sycl.so"), "w").close()
    check(mc.sycl_sysman_env(ls) == SYS, "libggml-sycl.so next to llama-server: set")
    os.remove(os.path.join(tmp, "libggml-sycl.so")); open(os.path.join(tmp, "ggml-sycl.dll"), "w").close()
    check(mc.sycl_sysman_env(ls) == SYS, "ggml-sycl.dll next to llama-server: set")
    check(mc.sycl_sysman_env(os.path.join(tmp, "missing", "llama-server")) == [], "a folder that does not exist: nothing set, no error")
    os.environ["ZES_ENABLE_SYSMAN"] = "0"
    check(mc.sycl_sysman_env(ls) == [], "the user already set ZES_ENABLE_SYSMAN: left alone")
    os.environ.pop("ZES_ENABLE_SYSMAN")

    # the whole plan: with the library present the plan's environment carries it, without it does not
    model = os.path.join(tmp, "synthetic-moe.gguf")
    lpt.make_synthetic_model(model)
    open(os.path.join(tmp, "libggml-moe-cache.so"), "w").close()
    saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS)
    mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False
    mc.default_llama_server = lambda refresh=False: ls
    def plan_env():
        a, extra, argv = mc.parse_server([model, "--llama-server", ls, "--ram", "12", "--no-pin", "--always-plugin", "--plan-json"])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mc.launch_plan(a, extra, argv, machine=lpt.FakeMachine(tmp), quiet=True).env
    try:
        os.remove(os.path.join(tmp, "ggml-sycl.dll"))
        check(("ZES_ENABLE_SYSMAN", "1") not in plan_env(), "plan without SYCL: no ZES_ENABLE_SYSMAN")
        open(os.path.join(tmp, "libggml-sycl.so"), "w").close()
        env = plan_env()
        check(env.count(("ZES_ENABLE_SYSMAN", "1")) == 1, "plan with the SYCL library: ZES_ENABLE_SYSMAN=1 once in the server's environment")
    finally:
        mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved
sys.exit(1 if fails else 0)
# ==== end: sycl_sysman_test ====
# ==== case: smi_shared_test ====
#!/usr/bin/env python3
"""LAUNCHER-1752: one nvidia-smi query serves the whole plan (planner/gguf_plan.py smi_rows): the free/total figure, the free figure, the GPU identity and
nvidia_reports() share it for SMI_TTL_S seconds instead of starting nvidia-smi six times. Checks: one start for all four asks; the same answers as the
old separate queries; a reading older than SMI_TTL_S, or dropped by list_devices(ttl=0) (the launcher's "fresh numbers" ask), is read again; an
nvidia-smi that refuses the combined query (an old one) falls back to the old queries with the old answers; a failed query is not kept; a GPU name with a
comma keeps its identity text. No GPU needed.   python3 tests/smi_shared_test.py"""
import os, sys, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan as gp  # noqa: E402

fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


calls = []
GPU = {"name": "NVIDIA GeForce RTX 4060 Laptop GPU", "driver": "620.85.02", "total": 8188, "free": 7819, "used": 40, "combined": True}


def fake_run(cmd, *a, **k):
    calls.append(list(cmd))
    q = next((x.split("=", 1)[1] for x in cmd if x.startswith("--query-gpu=")), "")
    vals = {"memory.total": GPU["total"], "memory.free": GPU["free"], "memory.used": GPU["used"], "name": GPU["name"], "driver_version": GPU["driver"]}
    fields = q.split(",")
    if len(fields) > 3 and not GPU["combined"]:
        return types.SimpleNamespace(returncode=6, stdout="Field \"memory.free\" is not a valid field to query.\n", stderr="")
    return types.SimpleNamespace(returncode=0, stdout=", ".join(str(vals[f]) for f in fields) + "\n", stderr="")


real_gp, real_mc = gp.subprocess.run, mc.subprocess.run
gp.subprocess.run = mc.subprocess.run = fake_run
real_drm = gp.drm_driver_version
gp.drm_driver_version = lambda: "drm-x"
try:
    def fresh():
        gp.smi_forget()
        gp._GPU_ID.clear()
        calls.clear()

    fresh()
    a = gp.nvidia_total_free_bytes()
    b = gp.free_vram_bytes()
    c = gp.gpu_identity()
    d = mc.nvidia_reports()
    e = gp.gpu_total_free_bytes()
    check(len(calls) == 1, f"one nvidia-smi start for five asks (got {len(calls)})")
    check(a == (8188 * 1048576, 7819 * 1048576, "memory.free") and b == 7819 * 1048576 and e == (8188 * 1048576, 7819 * 1048576),
          "the free and total figures are the memory.free ones")
    check(gp.LAST_FREE_SOURCE[0] == "nvidia-smi-free", "the free figure keeps its source label")
    check(c == "nvidia:NVIDIA GeForce RTX 4060 Laptop GPU, 620.85.02", f"the identity text is the old 'NAME, DRIVER' form ({c!r})")
    check(d is True, "nvidia_reports is True")

    old_ttl = gp.SMI_TTL_S
    gp.SMI_TTL_S = 0.0
    gp.free_vram_bytes()
    check(len(calls) == 2, "a reading older than SMI_TTL_S is read again")
    gp.SMI_TTL_S = old_ttl

    gp.free_vram_bytes()
    n = len(calls)
    mc._LIST_DEVICES_CACHE.clear()
    mc.list_devices("/nonexistent/llama-server", ttl=0)
    gp.free_vram_bytes()
    check(len([x for x in calls[n:] if x[0] == "nvidia-smi"]) == 1, "list_devices(ttl=0) drops the shared reading")

    # an old nvidia-smi: the combined query fails, every ask falls back to its own query with the old answer
    GPU["combined"] = False
    fresh()
    a2, c2, d2 = gp.nvidia_total_free_bytes(), gp.gpu_identity(), mc.nvidia_reports()
    check(a2 == a and c2 == c and d2 is True, "an nvidia-smi without the combined query gives the same answers")
    n = len(calls)
    gp.nvidia_total_free_bytes()
    check(sum(1 for x in calls[n:] if len(x[1].split(",")) > 3) == 1, "a failed combined query is not kept (asked again)")
    GPU["combined"] = True

    # planner/plan.py (the planner's answer, loaded in this process) asked nvidia-smi for memory.free on its own: it now takes the shared reading
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import launch_plan_test as lp  # noqa: E402
    with tempfile.TemporaryDirectory() as td:
        model = os.path.join(td, "synthetic-moe.gguf")
        lp.make_synthetic_model(model)
        fresh()
        gp.free_vram_bytes()
        info = mc.planner_answer(model, 32768)
        check(len([x for x in calls if x[0] == "nvidia-smi"]) == 1, f"plan.py's free VRAM takes the shared reading (nvidia-smi starts: {len(calls)})")
        check(abs(info["free_vram_GiB"] - 7819 / 1024) < 1e-9, f"plan.py's free VRAM is the memory.free figure ({info['free_vram_GiB']!r} GiB)")

    GPU["name"] = "NVIDIA RTX PRO 6000 Blackwell, Max-Q"
    fresh()
    c3 = gp.gpu_identity()
    check(c3 == "nvidia:NVIDIA RTX PRO 6000 Blackwell, Max-Q, 620.85.02", f"a name with a comma keeps the old text ({c3!r})")
    # critic 76048f4a F1: the control page plans on request threads while another one calls smi_forget(); reading the shared entry must never raise
    import threading, time as _t
    errs, stop = [], _t.monotonic() + 2.0
    def reader():
        while _t.monotonic() < stop:
            try:
                gp.smi_rows()
            except Exception as ex:      # noqa: BLE001
                errs.append(type(ex).__name__)
    def forgetter():
        while _t.monotonic() < stop:
            gp.smi_forget()
    ths = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=forgetter)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    check(not errs, f"4 reader threads and 1 forgetter for 2 s: no error ({len(errs)}: {sorted(set(errs))})")
    check(len(gp._SMI) <= 1, "the shared reading is one entry at most (replaced, never appended)")
finally:
    gp.subprocess.run, mc.subprocess.run = real_gp, real_mc
    gp.drm_driver_version = real_drm
    gp.smi_forget()
    gp._GPU_ID.clear()
print(f"{'FAIL' if fails else 'PASS'}: smi_shared_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: smi_shared_test ====
# ==== case: head_cpu_test ====
#!/usr/bin/env python3
"""LAUNCHER-1067: the output head (output.weight, or a tied model's token_embd copy that llama.cpp loads as the output layer) in the dense planners, and the opt-in
--head-cpu / NJAE_HEAD_CPU=1 that keeps it in host RAM before any FFN layer when the plan does not fit the GPU.
   python3 tests/head_cpu_test.py   (no model: sparse GGUF headers)"""
import os, re, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import sparsefile                     # noqa: E402
import launch_plan_test as lp         # noqa: E402
import gguf_plan as gp                # noqa: E402
import moe_cache as mc                # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def make_dense(path, tied, n_layers=48, d=4096, vocab=152064, interval=0):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, vocab], 1, d * vocab * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    if not tied:
        add("output.weight", [d, vocab], 1, d * vocab * 2)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 8192)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 32)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 8))]
    if interval:
        kv.append(("llama.full_attention_interval", 4, struct.pack("<I", interval)))      # dense_ffn_split says no: the --fit branch places the layers
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

def cmdline(r):
    m = re.search(r"^.*llama-server\S* -m .*$", r["stdout"], re.M)
    return m.group(0) if m else ""

# output_head / head_cpu_rule on their own
h = gp.output_head([("token_embd.weight", 100), ("output.weight", 50)])
check(h == {"bytes": 50, "tensor": "output.weight", "tied": False}, "an untied model: the head is output.weight")
h = gp.output_head([("token_embd.weight", 100), ("blk.0.per_layer_token_embd.weight", 9)])
check(h == {"bytes": 100, "tensor": "token_embd.weight", "tied": True}, "a tied model: the head is the token_embd copy (per-layer tables are not it)")
check(gp.output_head([("blk.0.attn_q.weight", 5)])["bytes"] == 0, "no head tensor: 0 bytes")
rule = gp.head_cpu_rule("token_embd.weight")
check(rule == "^token_embd\\.weight$=CPU" and re.search(rule.split("=")[0], "token_embd.weight") and not re.search(rule.split("=")[0], "blk.0.per_layer_token_embd.weight"),
      "the -ot rule is anchored: it does not catch per-layer embedding tables")

with tempfile.TemporaryDirectory() as tmp:
    tied = os.path.join(tmp, "t", "tied-dense-Q4.gguf"); os.makedirs(os.path.dirname(tied)); make_dense(tied, True)
    untied = os.path.join(tmp, "u", "untied-dense-Q4.gguf"); os.makedirs(os.path.dirname(untied)); make_dense(untied, False)
    head_gib = 4096 * 152064 * 2 / GIB

    # the planners count a tied model's head on the GPU (it was taken off with the input embedding before)
    big = 64 * GIB
    ft, fu = gp.dense_gpu_fit(tied, 8192, big), gp.dense_gpu_fit(untied, 8192, big)
    check(ft and fu and abs(ft["model_gib"] - fu["model_gib"]) < 0.01, f"dense_gpu_fit: the tied and untied models weigh the same on the GPU (head counted; {ft['model_gib']:.2f} vs {fu['model_gib']:.2f} GiB)")
    st, su = gp.dense_ffn_split(tied, 8192, big), gp.dense_ffn_split(untied, 8192, big)
    check(st and su and abs(st["need_gib"] - su["need_gib"]) < 0.01, "dense_ffn_split: the same need for the tied and untied models")

    # head_cpu: only when the plan does not fit, and the head goes first
    need = fu["need_gib"] - fu["margin_gib"]
    free_short = (need - head_gib / 2) * GIB + 0.25 * GIB         # short by half a head: the head alone closes it
    off = gp.dense_gpu_fit(untied, 8192, free_short)
    on = gp.dense_gpu_fit(untied, 8192, free_short, head_cpu=True)
    check(not off["fits"] and on["fits"] and on["head_cpu"], "dense_gpu_fit: a plan short by half a head fits with --head-cpu, and says head_cpu")
    on_fit = gp.dense_gpu_fit(untied, 8192, big, head_cpu=True)
    check(on_fit["fits"] and not on_fit["head_cpu"], "dense_gpu_fit: a plan that fits keeps the head on the GPU even with --head-cpu")
    gap = big / GIB - su["free_gib"]                                # dense_ffn_split's own reporting gap and need (its constants differ from dense_gpu_fit's)
    f_short = (su["need_gib"] - head_gib / 2 + gap) * GIB
    s_off = gp.dense_ffn_split(untied, 8192, f_short)
    s_on = gp.dense_ffn_split(untied, 8192, f_short, head_cpu=True)
    check(s_off["n_off"] and s_off["n_off"] > 0, f"dense_ffn_split without --head-cpu: FFN layers go to RAM ({s_off['n_off']})")
    check(s_on["head_cpu"] and s_on["n_off"] == 0, "dense_ffn_split with --head-cpu: the head alone closes the gap, no FFN layer goes to RAM")
    free_more = (su["need_gib"] - head_gib - 0.3 + gap) * GIB      # short by a head and 0.3 GiB more
    s2 = gp.dense_ffn_split(untied, 8192, free_more, head_cpu=True)
    s2off = gp.dense_ffn_split(untied, 8192, free_more)
    check(s2["head_cpu"] and 0 < s2["n_off"] < s2off["n_off"], f"dense_ffn_split: head first, then fewer FFN layers ({s2['n_off']} vs {s2off['n_off']})")

    # LAUNCHER-1889: on by default; the FFN plan moves the head only when the FFN weights it replaces are at least its size ("auto"); --head-cpu moves it whenever the plan does not fit
    a_auto = gp.dense_ffn_split(untied, 8192, f_short, head_cpu="auto")
    check(not a_auto["head_cpu"] and a_auto["n_off"] == s_off["n_off"] and "read less from RAM per token than the head" in a_auto.get("head_skip_why", ""),
          f"auto: short by half a head, the FFN move ({s_off.get('off_gib', 0):.2f} GiB) is smaller than the head ({head_gib:.2f} GiB): FFN weights go, the head stays, and why")
    src_gp = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "planner", "gguf_plan.py")).read()
    check("with_head = head[\"bytes\"] + c1" in src_gp, "critic a42560d4 F2: the auto rule compares the FFN-only move with the head PLUS the FFN still needed after it")
    a2 = gp.dense_ffn_split(untied, 8192, free_more, head_cpu="auto")
    check(a2["head_cpu"] and a2["n_off"] == s2["n_off"], "auto: short by more than a head: the head goes first, like --head-cpu")
    # the launcher: the anchored -ot rule and its start line; --no-head-cpu, MOE_CACHE_HEAD_CPU=0 and --exact win; MoE: nothing said unless you asked
    vram = f"{(need - head_gib / 2) + 0.25:.2f}"
    run = lambda model, opts: lp.run_case("linux", ["--vram", vram, "--ram", "24"] + opts, [], model, tmp)
    r0 = run(untied, [])
    check("output\\.weight" not in cmdline(r0) and "ffn_(up|down|gate|gate_up)" in cmdline(r0) and "output head: the output head stays where llama.cpp puts it (the FFN weights that close the gap" in r0["stdout"],
          "default, short by half a head: FFN weights to RAM, the head stays, one line says why (the half-head rule)")
    r0b = lp.run_case("linux", ["--vram", f"{float(vram) - head_gib:.2f}", "--ram", "24"], [], untied, tmp)
    check("^output\\.weight$=CPU" in cmdline(r0b) and "output head in host RAM (on by default for a dense model that does not fit the GPU): output.weight" in r0b["stdout"],
          "default, short by more than a head: the head rule and the on-by-default line")
    # critic a42560d4 F1: the band where f16 spills and q8_0 fits: the KV ladder picks q8_0 and the head stays on the GPU (it was sized at the f16 rung and moved)
    nq = lambda q: gp.dense_gpu_fit(untied, 8192, 64 * GIB, q, 0.0, 0.0, 0.20)["need_gib"]
    vb = (nq(False) + nq(True)) / 2
    rq = lp.run_case("linux", ["--vram", f"{vb:.3f}", "--ram", "24", "--ctx", "8192"], [], untied, tmp)
    check("-ctk q8_0" in cmdline(rq) and "output\\.weight$=CPU" not in cmdline(rq) and "output head in host RAM" not in rq["stdout"],
          f"f16 spills, q8_0 fits (--vram {vb:.2f}): q8_0 KV and the head stays on the GPU (KV picked first)")
    rq2 = lp.run_case("linux", ["--vram", f"{vb:.3f}", "--ram", "24", "--ctx", "8192"], [], tied, tmp)
    check("-ctk q8_0" in cmdline(rq2) and "token_embd\\.weight$=CPU" not in cmdline(rq2), "the same band, tied model: q8_0 and no head rule")
    r1 = run(untied, ["--head-cpu"])
    c1 = cmdline(r1)
    check("^output\\.weight$=CPU" in c1 and "output head in host RAM (--head-cpu): output.weight" in r1["stdout"], "--head-cpu: the -ot rule for output.weight and its start line")
    check("ffn_(up|down|gate|gate_up)" not in c1, "--head-cpu: the head alone closes the gap, no FFN-in-RAM rule")
    rt = run(tied, ["--head-cpu"])
    check("^token_embd\\.weight$=CPU" in cmdline(rt) and "tied to the input embedding" in rt["stdout"], "a tied model: the rule names token_embd.weight and the line says it is tied")
    os.environ["MOE_CACHE_HEAD_CPU"] = "1"
    try:
        re_ = lp.run_case("linux", ["--vram", vram, "--ram", "24"], [], untied, tmp, call=lambda: os.environ.__setitem__("MOE_CACHE_HEAD_CPU", "1"))
    finally:
        os.environ.pop("MOE_CACHE_HEAD_CPU", None)
    check("^output\\.weight$=CPU" in cmdline(re_), "NJAE_HEAD_CPU=1 turns it on like --head-cpu")
    try:
        r_off = lp.run_case("linux", ["--vram", f"{float(vram) - head_gib:.2f}", "--ram", "24"], [], untied, tmp, call=lambda: os.environ.__setitem__("MOE_CACHE_HEAD_CPU", "0"))
    finally:
        os.environ.pop("MOE_CACHE_HEAD_CPU", None)
    check("output\\.weight$=CPU" not in cmdline(r_off), "NJAE_HEAD_CPU=0 turns the default off")
    rn = run(untied, ["--head-cpu", "--no-head-cpu"])
    check("output\\.weight$=CPU" not in cmdline(rn) and "--no-head-cpu wins" in rn["stdout"] + rn.get("stderr", ""), "--no-head-cpu wins over --head-cpu, and the conflict line says so")
    rx = run(untied, ["--head-cpu", "--exact"])
    check("output\\.weight$=CPU" not in cmdline(rx), "--exact turns it off")
    rb = lp.run_case("linux", ["--vram", "64", "--ram", "24", "--head-cpu"], [], untied, tmp)
    check("output\\.weight$=CPU" not in cmdline(rb) and "the output head stays where llama.cpp puts it (the model and its KV cache fit the GPU)" in rb["stdout"],
          "--head-cpu with room to spare: no rule, a line says why")
    # critic 9bea912e F2: the --fit branch (no FFN-in-RAM plan) sizes with dense_gpu_fit_pair, which must still return a plan with --head-cpu on
    hyb = os.path.join(tmp, "h", "hybrid-dense-Q4.gguf"); os.makedirs(os.path.dirname(hyb)); make_dense(hyb, False, interval=4)
    rf = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--head-cpu", "--ctx", "8192"], [], hyb, tmp)      # need 3.85 GiB with the head, 2.68 without
    check("^output\\.weight$=CPU" in cmdline(rf) and "no dense GPU plan was made" not in rf["stdout"], "--fit branch: --head-cpu adds the head rule (the fit pair still sizes the plan)")
    import types
    a_ = types.SimpleNamespace(vram=3.0, gpu_margin=None, ub="auto", plan_ub=None, head_cpu=True, exact=False, no_head_cpu=False)
    pair = mc.dense_gpu_fit_pair(a_, hyb, 8192, None, head=True)
    check(pair is not None and pair[0] is not None and pair[0].get("head_cpu"), "dense_gpu_fit_pair(head=True) with --head-cpu returns the ladder (no swallowed TypeError) and moves the head")
    pair0 = mc.dense_gpu_fit_pair(a_, hyb, 8192, None)
    check(pair0 is not None and not pair0[0].get("head_cpu") and not pair0[0]["fits"],
          "LAUNCHER-1889: without head=True (the KV ladder, the -ub rule, MTP, the tuner) the head stays on the GPU in the sizing: moving it never changes the KV type picked")
    rfd = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192"], [], hyb, tmp)
    check("^output\\.weight$=CPU" in cmdline(rfd) and "on by default for a dense model that does not fit the GPU" in rfd["stdout"], "--fit branch, default: the head rule (a layer split would move whole layers)")
    # LAUNCHER-1916: llama.cpp's --fit refuses to run beside any -ot (b13565 fit.cpp "tensor_buft_overrides already set by user, abort") and then loads every layer on the GPU,
    # so the head rule on this path comes only with a plan of ours that fits every layer, and with -ngl 999; otherwise no rule and --fit runs
    for rr_case, what in ((rf, "--head-cpu"), (rfd, "default")):
        c_ = cmdline(rr_case)
        check(" -ngl 999" in c_ and " -fitt " not in c_ and "every layer on the GPU (-ngl 999) with the output head in host RAM: our plan needs" in rr_case["stdout"]
              and "llama.cpp's --fit is off for this start" in rr_case["stdout"] and "llama.cpp's --fit places the layers by free GPU memory" not in rr_case["stdout"],
              f"LAUNCHER-1916, --fit branch, the head closes the gap ({what}): -ngl 999 with the head rule, no --fit-target, and the line says this plan places the layers, --fit is off")
    for opts_, what in ((["--head-cpu"], "--head-cpu"), ([], "default")):
        rs = lp.run_case("linux", ["--vram", "2.2", "--ram", "24", "--ctx", "8192"] + opts_, [], hyb, tmp)      # 2.68 GiB needed even without the head: it cannot close the gap
        c_ = cmdline(rs)
        parts = [("no head rule", "output\\.weight$=CPU" not in c_), ("no -ngl", " -ngl " not in c_), ("no -ot of ours", " -ot " not in c_),          # (the test's llama-server has no --fit-target, so no -fitt: its own margin, said in the --fit line)
                 ("--fit line", "llama.cpp's --fit places the layers by free GPU memory" in rs["stdout"]),
                 ("why line", "stays where llama.cpp's --fit puts it: even with the head in host RAM" in rs["stdout"]), ("no head-moved line", "output head in host RAM (" not in rs["stdout"])]
        bad = [n for n, ok in parts if not ok]
        lines_ = [l for l in rs["stdout"].splitlines() if "head" in l or "--fit" in l or "dense model" in l]
        check(not bad, f"LAUNCHER-1916, --fit branch, short by more than the head ({what}): no head rule (it would turn --fit off and spill), --fit runs, one line says why"
              + (f" [failed: {bad}; command: {c_[-300:]}; lines: {lines_}]" if bad else ""))
    ru = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192"], ["-ot", "blk\\.3\\.ffn_up\\.weight=CPU"], hyb, tmp)
    check("output\\.weight$=CPU" not in cmdline(ru) and "your -ot after -- turns llama.cpp's --fit off" in ru["stdout"] and "llama.cpp's --fit places the layers by free GPU memory" not in ru["stdout"],
          "LAUNCHER-1916: your own -ot on the --fit branch: no head rule of ours, and one line says your -ot turns --fit off (never 'llama.cpp's --fit places the layers')")
    # critic ffff126a F1: a vision projector sits in the same VRAM (the FFN path counts it; dense_gpu_fit does not): the head plan counts it too
    hv = os.path.join(tmp, "hv", "hybrid-dense-Q4.gguf"); os.makedirs(os.path.dirname(hv)); make_dense(hv, False, interval=4)
    pj = os.path.join(tmp, "hv", "mmproj-hybrid-f16.gguf"); open(pj, "wb").write(b"GGUF"); sparsefile.truncate_path(pj, 600 * 2**20)
    rv = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192", "--mmproj", "auto"], [], hv, tmp)      # 2.68 GiB + 0.6 GiB projector + 0.47 GiB headroom > 3.0
    check("output\\.weight$=CPU" not in cmdline(rv) and " -ngl " not in cmdline(rv) and "and the vision projector need" in rv["stdout"] and "mmproj-hybrid-f16.gguf" in cmdline(rv),
          "critic ffff126a F1: with a vision projector the head plan counts it: short with it, so no head rule and no -ngl 999; --fit places the layers, one line says why")
    # critic ffff126a N1: an out-of-memory re-plan of our head plan goes back to --fit (no FFN rule that would replace the head rule and keep -ngl 999)
    hcmd = ["ls", "-m", hyb, "-c", "8192", "-fa", "on", "-ot", "^output\\.weight$=CPU", "-ngl", "999"]
    new_, what_ = mc.dense_oom_replan(hcmd, hyb, 8192, True, 2.0 * GIB, 0.25)
    check(new_ is not None and "-ot" not in new_ and "-ngl" not in new_ and "--fit places the layers" in what_ and mc.DENSE_PLACEMENT_WATCH[0] == "llama.cpp's --fit",
          f"critic ffff126a N1: the re-plan drops the head rule and -ngl 999, --fit places the layers, the read-back says --fit ({what_})")
    mc.DENSE_PLACEMENT_WATCH[0] = False
    rn9 = lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192", "--no-head-cpu"], [], hyb, tmp)
    check("output\\.weight$=CPU" not in cmdline(rn9) and " -ngl " not in cmdline(rn9) and "llama.cpp's --fit places the layers by free GPU memory" in rn9["stdout"],
          "LAUNCHER-1916: --no-head-cpu on the --fit branch: --fit places the layers, as before")
    # LAUNCHER-1889 (rule 8): the RAM check counts what goes to RAM by rule: the head on the --fit path, FFN weights plus the head on the FFN path
    seen = []
    orig_warn = mc.dense_weights_ram_warn
    mc.dense_weights_ram_warn = lambda gib, *a, **k: seen.append(round(gib, 3))
    try:
        lp.run_case("linux", ["--vram", "3.0", "--ram", "24", "--ctx", "8192"], [], hyb, tmp)
        fit_seen = list(seen); seen.clear()
        lp.run_case("linux", ["--vram", f"{float(vram) - head_gib:.2f}", "--ram", "24"], [], untied, tmp)
        ffn_head_seen = list(seen); seen.clear()
        run(untied, [])
        ffn_seen = list(seen)
    finally:
        mc.dense_weights_ram_warn = orig_warn
    hh = 4096 * 152064 * 2 / GIB
    check(fit_seen and fit_seen[-1] >= hh - 0.01, f"RAM check, --fit path with the head rule: counts at least the head ({fit_seen} GiB, head {hh:.3f}); it was never called")
    check(ffn_head_seen and all(x > hh for x in ffn_head_seen), f"RAM check, FFN path, the head and FFN weights: counts both, more than the head alone ({ffn_head_seen}, head {hh:.3f})")
    check(ffn_seen and ffn_seen[-1] > 0, f"RAM check, FFN path with FFN weights in RAM: called with their size ({ffn_seen}; it had no RAM check)")
    # measured records (LAUNCHER-1131) stay in use with the default on: a load that kept the head in RAM stores it and the measured need adds it back
    import real_room as rr_
    rec = {"model_mib": 1000.0, "kv_mib": 100.0, "compute_mib": 300.0, "ub": 512, "head_cpu_mib": 600.0}
    check(abs(rr_.measured_need_gib(rec, 512, 0.2)[0] - (1000 + 600 + 100 + 300) / 1024) < 1e-6, "measured_need_gib adds back the head a load kept in RAM (the all-on-GPU need)")
    check(rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "^output\\.weight$=CPU"], untied) > 0 and rr_.head_cpu_mib(["ls", "-m", untied], untied) == 0
          and rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "blk\\.(3)\\.ffn_(up|down|gate|gate_up)\\.weight=CPU,^output\\.weight$=CPU"], untied) > 0,
          "head_cpu_mib: the head's MiB when the command has our head rule (alone or after an FFN rule), 0 without it")
    check(rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "output.weight=CPU"], untied) > 0 and rr_.head_cpu_mib(["ls", "-m", untied, "-ot", "blk\\.3\\.ffn_up\\.weight=CPU"], untied) == 0,
          "critic a42560d4 N1: your own unanchored -ot for the head counts too; a rule that does not match the head does not")
    check(rr_.MEASURE_VERSION >= 3, "the measurement version moved on, so a version-2 record that may hide a head-in-RAM load is not read")
    src_dw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "mcinc_draftwrap.py")).read()
    check("ms = [None] * len(rungs)" not in src_dw, "dense_gpu_fit_pair no longer throws the measured figures away when the head rule is on")
    # the placement line counts every mapped range: the token embedding and the head are two CPU_Mapped lines in one load pass
    b = rr_.parse_load_buffers(["load_tensors: offloaded 0/67 layers to GPU", "load_tensors:   CPU_Mapped model buffer size =     0.00 MiB",
                                "load_tensors: offloaded 67/67 layers to GPU", "load_tensors:   CPU_Mapped model buffer size =   682.03 MiB",
                                "load_tensors:      Vulkan0 model buffer size = 11893.00 MiB", "load_tensors:   CPU_Mapped model buffer size =   521.00 MiB"])
    check(abs(b["cpu"]["model"] - 1203.03) < 0.01 and b["gpu"]["model"] == 11893.0, f"parse_load_buffers sums the mapped ranges of the last pass ({b['cpu']}; it kept only the last line: 521)")
    moe = os.path.join(tmp, "m", "synthetic-moe.gguf"); os.makedirs(os.path.dirname(moe)); lp.make_synthetic_model(moe)
    rm = lp.run_case("linux", ["--vram", "8", "--head-cpu"], [], moe, tmp)
    check("not used on a MoE model" in rm["stdout"] and "output\\.weight$=CPU" not in cmdline(rm), "a MoE model with --head-cpu: not used, a line says why")
    rm0 = lp.run_case("linux", ["--vram", "8"], [], moe, tmp)
    check("output head" not in rm0["stdout"] and "--head-cpu" not in rm0["stdout"] and "output\\.weight$=CPU" not in cmdline(rm0), "a MoE model by default: no head rule and no head line")
print("head_cpu_test: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: head_cpu_test ====
# ==== case: l3_flags_test ====
#!/usr/bin/env python3
"""ENGINE-1873 P9a: the L3 engine launcher flags (--l3-hot, --l3-nta, --l3-cat, --large-pages, --ccd-wa) set their plugin variables, opt-in only; --exact refuses
them and keeps a value you set; --l3-nta needs --l3-hot; nothing changes without a flag (the plan goldens stay byte-identical); the flags are hidden from usage.
Mocked machine, no model, no PC."""
import contextlib, io, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
GIB = 2 ** 30
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)
class M(mc.Machine):
    @property
    def windows(self): return False
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
VARS = [v for _, _, v, _ in mc.L3_FLAGS]
OUT = [""]
def get(args, stock=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", stock, "off", M())[3]
    OUT[0] = buf.getvalue()
    return {k: v for k, v in e if k in VARS}
for v in VARS:
    os.environ.pop(v, None)
base = get([])
check(base == {} and "MOE_CACHE_L3" not in OUT[0] and "NJAE_L3" not in OUT[0] and "--l3-" not in OUT[0], "no flag: no variable and no line (default plan unchanged)")
check(get(["--l3-hot"]) == {"MOE_CACHE_L3_HOT": "1"} and "--l3-hot: NJAE_L3_HOT=1" in OUT[0] and "not measured" in OUT[0], "--l3-hot sets NJAE_L3_HOT=1 with a line")
check(get(["--l3-hot", "--l3-nta", "--l3-pf", "--l3-cat", "--large-pages", "--ccd-wa"]) == {v: "1" for v in VARS}, "every flag sets its variable")
check(get(["--l3-nta"]) == {} and "needs --l3-hot" in OUT[0], "--l3-nta alone is refused (needs the hot set)")
check(get(["--l3-pf"]) == {} and "--l3-pf not used: it needs --l3-hot" in OUT[0], "--l3-pf alone is refused (needs the hot set)")
check(get(["--l3-hot", "--l3-pf"]) == {"MOE_CACHE_L3_HOT": "1", "MOE_CACHE_L3_PF": "1"}, "--l3-hot --l3-pf: both set")
os.environ["MOE_CACHE_L3_HOT"] = "1"
check(get(["--l3-nta"]) == {"MOE_CACHE_L3_NTA": "1"}, "--l3-nta with your NJAE_L3_HOT=1: set")
check(get(["--l3-hot"]) == {} and "NJAE_L3_HOT=1 (" in OUT[0], "--l3-hot with your NJAE_L3_HOT=1: not added twice, said")
os.environ.pop("MOE_CACHE_L3_HOT")
check(get(["--exact", "--l3-hot", "--l3-cat"]) == {} and "--exact: --l3-hot not used" in OUT[0] and "--exact: --l3-cat not used" in OUT[0], "--exact refuses the flags, with a line each")
check(get(["--exact"]) == {} and "MOE_CACHE_L3" not in OUT[0] and "NJAE_L3" not in OUT[0], "--exact with nothing set: nothing")
os.environ["MOE_CACHE_LARGE_PAGES"] = "1"
check(get(["--exact"]) == {} and "your NJAE_LARGE_PAGES='1' is kept" in OUT[0], "--exact keeps a value you set, and says so")
os.environ["MOE_CACHE_LARGE_PAGES"] = "0"
check(get(["--large-pages"]) == {} and "NJAE_LARGE_PAGES='0' is kept" in OUT[0], "your 0 wins over the flag, and is said")
os.environ.pop("MOE_CACHE_LARGE_PAGES")
check(get(["--l3-hot"], stock=True) == {} and "--l3-hot not used: the stock engine" in OUT[0], "stock engine (no plugin): nothing set, and said")
u = io.StringIO()
with contextlib.redirect_stdout(u), contextlib.redirect_stderr(u):
    try:
        mc.parse_server(["--help"])
    except SystemExit:
        pass
check("--l3-hot" not in u.getvalue() and "--large-pages" not in u.getvalue(), "hidden from the usage / help text (plan goldens unchanged)")

# ENGINE-1873 P9b: the control page's L3 tile reads the plugin snapshot's "l3" object (no object = no tile)
import types  # noqa: E402
import moe_cache_ui as ui  # noqa: E402
r = types.SimpleNamespace(snap=None, prev_snap=None, cache={}, mon=types.SimpleNamespace(add_snapshot=lambda t, s: None))
ui.Runner.take_snapshot(r, {"hits": 1, "misses": 1})
check("l3" not in r.cache, "control page: no l3 object in the snapshot, no l3 entry")
ui.Runner.take_snapshot(r, {"hits": 2, "misses": 2, "l3": {"hot": 1, "nta": 0, "cat": 1, "hot_experts": 40, "hot_bytes": 50 << 20, "budget": 52 << 20,
                                                          "bytes_resident": 750, "bytes_mapped": 250, "bytes_hot": 300}})
l3 = r.cache.get("l3") or {}
check(l3.get("hot") is True and l3.get("experts") == 40 and abs((l3.get("share") or 0) - 0.3) < 1e-9 and l3.get("cat") is True and l3.get("nta") is False,
      f"control page: hot set size, share of expert bytes 300 / 1000, way split ({l3})")
ui.Runner.take_snapshot(r, {"hits": 3, "misses": 3, "l3": {"hot": 1, "hot_experts": 5, "hot_bytes": 1}})
check(r.cache["l3"]["share"] is None, "control page: no byte counts (NJAE_STATS off): share not recorded, not 0")
html = open(os.path.join(HERE, "..", "ui", "index.html"), encoding="utf-8").read()
check('id="s-l3-box" hidden' in html and "c.l3.share" in html, "control page: the L3 tile exists, hidden unless the hot set is on")
print("l3_flags_test: " + ("FAIL %d" % len(FAILS) if FAILS else "OK"))
sys.exit(1 if FAILS else 0)
# ==== end: l3_flags_test ====
# ==== case: block_buft_wiring_test ====
#!/usr/bin/env python3
"""PLUGIN-1869: the plugin's own GPU block graphs take their buffer type from block_buft() (src/mc_backend.inl): the VRAM-only one a patched llama.cpp
offers by name (ggml_backend_vk_device_local_buffer_type), else the GPU's default one; NJAE_GPU_DEVICE_LOCAL=0 turns the lookup off. Source check of src/.
   python3 tests/block_buft_wiring_test.py"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

def rd(name):
    return open(os.path.join(SRC, name), encoding="utf-8").read()

def code(text):                                   # comments off, so a call left in a comment cannot stand in for a live one
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", " ", text, flags=re.S))

srcs = {f: code(rd(f)) for f in sorted(os.listdir(SRC)) if f.endswith((".inl", ".cpp"))}
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def calls(text, name):                            # the argument text of every name( ... ) call
    out = []
    for m in re.finditer(r"(?<![\w])" + re.escape(name) + r"\s*\(", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        out.append(text[m.end():i - 1])
    return out

# (a) no allocator of ours is built straight from the default buffer type
direct = [f"{f}: {n}({a.strip()[:70]})" for f, t in srcs.items() for n in ("ggml_gallocr_new", "replace_after_failed_alloc")
          for a in calls(t, n) if "ggml_backend_get_default_buffer_type" in a]
check(not direct, "no ggml_gallocr_new / replace_after_failed_alloc call in src/*.inl, src/*.cpp takes ggml_backend_get_default_buffer_type directly: " + str(direct))
# (b) the block graphs go through block_buft()
uses = sum(t.count("block_buft(c->gpu)") for t in srcs.values())
check(uses >= 8, f"block_buft(c->gpu) is used ({uses} uses)")
# (c) block_buft_for_dev: the one name it looks up, and nothing when the switch is off
be = rd("mc_backend.inl")
i = be.find("static ggml_backend_buffer_type_t block_buft_for_dev(")
body = be[i:be.index("\n}\n", i)] if i >= 0 else ""
names = re.findall(r'ggml_backend_reg_get_proc_address\([^,]+,\s*"([^"]+)"\s*\)', body)
check(names == ["ggml_backend_vk_device_local_buffer_type"], f"block_buft_for_dev looks up exactly that one name: {names}")
check(bool(re.search(r"if \(!S\(\)\.gpu_device_local[^)]*\)\s*\{\s*return nullptr;", body)), "block_buft_for_dev returns nullptr when S().gpu_device_local is false")
# (c2) PLUGIN-1869 fit check (rule 6, PC 12-29): after the fit check said no, block_buft_for_dev gives nothing (unless forced); the check runs once at the first
# block on the first card with the driver's own free figure and other programs' use, and a not-yet-used allocator is made again with the default type
check(bool(re.search(r"if \(!offered_only && !S\(\)\.gpu_dl_forced && \(fit == 0 \|\| \(fit < 0 && !dl_others_known\(\)\)\)\)\s*\{\s*return nullptr;", code(body))),
      "block_buft_for_dev returns nullptr after a failed fit check, and before it on Windows with others not known (not forced; critic-2 F5)")
bc = code(be)
j = bc.find("gdev == s.gpu_dev && !s.gpu_dl_forced && s.gpu_dl_fit.load() < 0 && block_buft_for_dev(gdev, true)")
fit = bc[j:bc.find("size_t n_chunk = 1;", j)] if j >= 0 else ""
check(j >= 0, "the fit check runs at a block on the first card, once (gpu_dl_fit < 0), not when forced, only where a VRAM-only type is offered")
check("mcdl::device_local_fit(gpu_free_raw, gpu_tot, s.gpu_others_mib << 20" in fit, "it uses the driver's raw free figure, the card size and NJAE_GPU_OTHERS_MIB")
check("const bool oth_known = dl_others_known();" in fit and "need > held ? need - held : 0, oth_known)" in fit and "mcdl::others_known(S().gpu_others_set, true)" in bc,
      "on Windows with NJAE_GPU_OTHERS_MIB unset the check fails safe (main 12-29)")
check("s.gpu_dl_fit = f.ok ? 1 : 0;" in fit, "its result is kept for the process")
check(bool(re.search(r"if \(!f\.ok && c->galloc && held == 0\)\s*\{\s*ggml_gallocr_free\(c->galloc\);\s*c->galloc = ggml_gallocr_new\(block_buft\(c->gpu\)\);", fit)),
      "a failed check makes an unused allocator again with the default type")
check('"njae: GPU block buffer type: %s:' in fit, "one line says which type and why")
check("other programs' GPU use is not known, so the check fails safe whatever the room" in fit and 'f.left >= f.margin ? "at least" : "under"' in fit,
      "with others not known the line names that as the reason and states the room against the margin truly, not 'would not fit' (conf_fn 12-29: 5643 MiB left)")
check(bool(re.search(r': !oth_known \? "Without a measured figure for other programs the default buffer is kept; NJAE_GPU_OTHERS_MIB=<MiB> lets the check run\."\s*: "On a nearly full card', fit)),
      "the others-not-known branch ends with its own sentence; only the others-known failure keeps the nearly-full sentence")
check('gpu_tot == 0 ? "the GPU\'s default buffer type (the card\'s size is not known)"' in fit and "others not known, so counted as 0 in the room above" in fit,
      "an unknown card size is named as such, and the room says others were counted as 0 when not known")
i_raw, i_sh = bc.find("const size_t gpu_free_raw = gpu_free;"), bc.find("gpu_free = mcshared::free_for_block(gpu_free, held, shp.cap);")
check(0 <= i_raw < i_sh, "gpu_free_raw is taken before the shared-memory and cap limits")
st = rd("mc_state.inl")
check('gpu_dl_forced = gpu_device_local && mcenv::is_set(njae_getenv("MOE_CACHE_GPU_DEVICE_LOCAL"));' in st, "NJAE_GPU_DEVICE_LOCAL=1 (set on) forces VRAM-only")
check('njae_getenv("MOE_CACHE_GPU_OTHERS_MIB")' in st, "NJAE_GPU_OTHERS_MIB is read")
# main 12-29 (3): a failed allocation from the VRAM-only type sends the next blocks to the default type, says so, and the allocator is replaced from block_buft() after that
ga = bc[bc.find("static bool galloc_alloc_graph("):]
ga = ga[:ga.find("\n}\n")]
i_fit, i_rep = ga.find("dl_alloc_failed(c);"), ga.find("mcalloc::replace_after_failed_alloc(c->galloc, block_buft(c->gpu)")
check(0 <= i_fit < i_rep, "galloc_alloc_graph: the failed-allocation fallback comes before the allocator is replaced from block_buft()")
df = bc[bc.find("static void dl_alloc_failed("):]
df = df[:df.find("\n}\n")]
check("mcdl::fit_after_failed_alloc(fit_now, S().gpu_dl_forced, was_dl)" in df and "S().gpu_dl_fit = fit_new;" in df, "dl_alloc_failed applies fit_after_failed_alloc")
check('"njae: GPU block buffer type: a block buffer allocation failed (out of GPU memory, after the VRAM-only type had already tried the default memory too): ' in df, "the fallback says what happened (critic-2 F3)")
check("if (block_buft_for_dev(s.gpu_dev, true) && !s.gpu_dl_forced && !s.gpu_others_set)" in code(rd("mc_exec.inl")) and " gpu_block_buffer_others=not-known(NJAE_GPU_OTHERS_MIB unset on Windows: the driver's free figure there can leave other programs' GPU use in, so the fit check fails safe" in rd("mc_exec.inl"),
      "the start line says when other programs' GPU use is not known")
# (d) the off switch is read through the plugin's one switch parser
check(bool(re.search(r'mcenv::env_flag\("MOE_CACHE_GPU_DEVICE_LOCAL",\s*true\)', rd("mc_state.inl"))), "MOE_CACHE_GPU_DEVICE_LOCAL is read with mcenv::env_flag(..., true)")
# (e) the start line says which buffer type the blocks got
ex = rd("mc_exec.inl")
for word in (" gpu_block_buffer=device_local-if-it-fits(VRAM only, not host-visible, where the card keeps max(2048 MiB, 15 % of it) free after the first block and other programs' use, else the default buffer: Windows cannot move a VRAM-only buffer to shared memory, so on a full card it moves other GPU memory instead; one line at the first block says which; NJAE_GPU_DEVICE_LOCAL=0 turns it off, =1 skips the check)",
             " gpu_block_buffer=device_local(NJAE_GPU_DEVICE_LOCAL=1: VRAM only, no fit check)",
             " gpu_block_buffer=default(NJAE_GPU_DEVICE_LOCAL=0)",
             " gpu_block_buffer=default(no VRAM-only buffer type offered: a llama.cpp without patch 0131, not Vulkan, or GGML_VK_DISABLE_DEVICE_LOCAL_BUFT set)"):
    check(word in ex, f"start line word: {word.strip()[:70]}")
# (f) llama.cpp's own buffer check in be_cpy_tensor_async is untouched
check(bool(re.search(r"ggml_backend_buffer_get_type\(src->buffer\)\s*!=\s*ggml_backend_get_default_buffer_type\(backend_src\)", rd("mc_compute.inl"))),
      "be_cpy_tensor_async still compares with ggml_backend_get_default_buffer_type(backend_src)")
# (g) PLUGIN-1869: the placement line the spill watch reads (agreed with codexfix-1 12-28; planner/vram_watch.py parses exactly this text)
fmt = '"njae: GPU block buffer: %.1f MiB in %s memory (%s)\\n"'
check(fmt in be, "placement line format is exactly the agreed text")
WATCH_RE = re.compile(r"(?:moe-cache|njae): GPU block buffer: ([\d.]+) MiB in (device_local|host_visible|host|unknown) memory \(([^)]*)\)")
for w in ("device_local", "host_visible", "host", "unknown"):
    line = "njae: GPU block buffer: 1186.0 MiB in %s memory (Vulkan0_DeviceLocal)" % w
    check(bool(WATCH_RE.fullmatch(line)) and WATCH_RE.fullmatch(line).group(2) == w, f"the watch's regex reads the word {w}")
    check(f'"{w}"' in be, f"block_placement_word can return {w}")
pw = be[be.find("static const char * block_placement_word("):]
pw = pw[:pw.index("\n}\n")]
check('"ggml_backend_vk_buffer_memory_flags"' in pw, "the placement word comes from the allocated buffer's real memory flags (0131 query)")
check("!(f & DEVICE_LOCAL) ? \"host\" : (f & HOST_VISIBLE) ? \"host_visible\" : \"device_local\"" in pw, "flag mapping: no DEVICE_LOCAL = host, HOST_VISIBLE = host_visible, else device_local")
ga = be[be.find("static bool galloc_alloc_graph("):]
ga = ga[:ga.index("\n}\n")]
check(bool(re.search(r"if \(ok\) \{\s*say_block_placement\(c, g\);", ga)), "the line is said after every successful block allocation")
print(f"block_buft_wiring_test: {'FAIL' if fails else 'PASS'} ({len(fails)} failure(s))")
sys.exit(1 if fails else 0)
# ==== end: block_buft_wiring_test ====
# ==== case: mmvq_iq_exact_test ====
#!/usr/bin/env python3
"""DECODE-1424 (critic 274f85dd F5): patch 0112's integer mat-vec (GGML_VK_MMVQ_IQ=1, opt-in) quantizes the activations, so --exact sets it to 0 even when
you set it yourself, and says so at start; without --exact your value stays. The real launch path on launch_plan_test's fake Linux laptop, no model weights.
    python3 tests/mmvq_iq_exact_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


tmpd = tempfile.mkdtemp()
Q = os.path.join(tmpd, "qwen-like.gguf")
lp.make_synthetic_model(Q)
LINE = "njae: --exact: your GGML_VK_MMVQ_IQ=1 is set to 0"


def run(user, exact):
    old = os.environ.pop("GGML_VK_MMVQ_IQ", None)
    if user is not None:
        os.environ["GGML_VK_MMVQ_IQ"] = user
    try:
        r = lp.run_case("linux", ["--ctx", "8192"] + (["--exact"] if exact else []), [], Q, tmpd, flag="--dry-run")
    finally:
        os.environ.pop("GGML_VK_MMVQ_IQ", None)
        if old is not None:
            os.environ["GGML_VK_MMVQ_IQ"] = old
    return r["rc"], (r["stdout"] or "") + "\n" + (r["stderr"] or "")


rc, out = run("1", True)
check(rc in (0, None) and LINE in out and "GGML_VK_MMVQ_IQ=0" in out, f"--exact with your GGML_VK_MMVQ_IQ=1: the server gets 0 and the start says so (rc {rc})")
rc, out = run("1", False)
check(LINE not in out and "GGML_VK_MMVQ_IQ=0" not in out, "without --exact your GGML_VK_MMVQ_IQ=1 stays (nothing added, nothing said)")
rc, out = run(None, True)
check(LINE not in out and "GGML_VK_MMVQ_IQ" not in out, "--exact without the variable: nothing added (0112 is off already)")
rc, out = run("0", True)
check(LINE not in out and "GGML_VK_MMVQ_IQ=0" not in out, "--exact with your GGML_VK_MMVQ_IQ=0: left alone (already off)")
print(f"{'FAIL' if fails else 'PASS'}: mmvq_iq_exact_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: mmvq_iq_exact_test ====
