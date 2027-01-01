#!/usr/bin/env python3
"""dense_kv_test suite (8 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/dense_kv_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: dense_ffn_learn_test ====
#!/usr/bin/env python3
"""LAUNCHER-1839 part 3 r2: a dense model whose start spilled into shared GPU memory learns how many of its last layers get their FFN weights in RAM
(planner/real_room.py dense_learn / dense_k), and the launcher turns that count into llama-server's -ot (bin/moe_cache.py dense_ffn_override).
On our test PC (n1228abba1839 item 040, Qwen3.8-27B UD-IQ4_XS at 64k, n=1, forecast) the FFN weights of the last 24 layers in RAM ran nearly clean and
faster than llama.cpp's own layer split; the worked example here is item 090's spill (2600 MiB, 146.2 MiB per layer's FFN): 19 layers next.
   python3 tests/dense_ffn_learn_test.py"""
import os, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-dense-ffn-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402
import real_room as rr   # noqa: E402
import gguf_plan as gp   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

DEV, T0 = "AMD Radeon RX 9070 XT", 1_800_000_000.0
CFG = rr.demand_config("Qwen3.8-27B-UD-IQ4_XS.gguf", 65536, "q8_0", "q8_0", 512)
def store(name):
    return os.path.join(TMP, name)

print("the bracket")
s = store("b")
check(rr.dense_k(s, DEV, CFG, now=T0) is None, "nothing learned: no count")
check(rr.dense_learn(s, DEV, CFG, 0, 0, 146.2, now=T0) is False, "a clean start with no spill known teaches nothing")
check(rr.dense_learn(s, DEV, CFG, 0, 2600, 146.2, now=T0), "item 090's spill at our default is recorded")
k = rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 60)
check(k and k[0] == 19 and "held about 2600 MiB" in k[1] and "NJAE_REAL_ROOM=0" in k[1], f"next: 19 layers, one line that says why and how to turn it off ({k})")
check(rr.dense_learn(s, DEV, CFG, 19, 300, 146.2, now=T0 + 120), "19 layers still spilled 300 MiB: the bad record moves up")
k = rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 180)
check(k and k[0] == 19 + 4, f"then 19 + ceil((300 + 146.2) / 146.2) = 23 ({k and k[0]})")
check(rr.dense_learn(s, DEV, CFG, 23, 0, 146.2, now=T0 + 240), "23 ran clean: the ok record")
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 300)[0] == 22, "critic F2: no count under 19 + 2 (the layers that do not cover 300 MiB) can be clean, so between 21 and 23: 22")
check(rr.dense_learn(s, DEV, CFG, 22, 0, 146.2, now=T0 + 360) and rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 420)[0] == 22, "22 clean: ok - lo = 1, the stop rule keeps 22")
check(rr.dense_learn(s, DEV, CFG, 10, 500, 146.2, now=T0 + 600) is False, "a spill with less offload than the bad record says nothing new")
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0 + 31 * 86400) is None, "the bad record is forgotten after 30 days")

print("critic F3: the real bytes of the last layers, not the mean")
s = store("f3")
rr.dense_learn(s, DEV, CFG, 0, 2600, 146.2, now=T0)
big = [176.0] * 24 + [120.0] * 41          # a synthetic case (critic fb1ebf75 N2: not item 040, whose spill fell about 125 MiB a layer, under the 146.2 header mean): bigger last layers step fewer
k = rr.dense_k(s, DEV, CFG, n_layers=65, now=T0, layers_mib=big)
check(k and k[0] == 16 and "settles in about two starts" in k[1], f"2600 MiB at 176 MiB a layer: 15 cover it, plus one: 16, not 19 ({k and k[0]})")

print("caps, other configs, learning off")
s = store("c")
rr.dense_learn(s, DEV, CFG, 0, 50000, 146.2, now=T0)
check(rr.dense_k(s, DEV, CFG, n_layers=65, now=T0)[0] == 65, "never more layers than the model has")
other = rr.demand_config("Qwen3.8-27B-UD-IQ4_XS.gguf", 131072, "q8_0", "q8_0", 512)
check(rr.dense_k(s, DEV, other, now=T0) is None, "another context does not reuse the count")
rr.dense_learn(s, DEV, other, 0, 2600, 146.2, now=T0)
check(rr.dense_k(s, DEV, CFG, now=T0) is None and rr.dense_k(s, DEV, other, n_layers=65, now=T0)[0] == 19, "a new config replaces the entry")
os.environ["MOE_CACHE_REAL_ROOM"] = "0"
check(rr.dense_k(s, DEV, other, now=T0) is None and rr.dense_learn(s, DEV, other, 0, 2600, 146.2, now=T0) is False, "NJAE_REAL_ROOM=0: nothing read or written")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"

print("the -ot the launcher builds from the count (MTP block left out)")
real_ffn = gp.ffn_layers
gp.ffn_layers = lambda path: ({b: 150 * 2**20 for b in range(65)}, 65, 1)
said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
try:
    a = types.SimpleNamespace(no_ffn_ram=False, dense_ffn_k=19, vram=None, gpu_margin=None)
    ot = mc.dense_ffn_override(a, "m.gguf", 65536, True, None, None, [])
    check(ot == "blk\\.(" + "|".join(str(b) for b in range(45, 64)) + ")\\.ffn_(up|down|gate|gate_up)\\.weight=CPU", f"19 layers: blk 45-63, not the MTP block 64 ({ot})")
    a.no_ffn_ram = True
    check(mc.dense_ffn_override(a, "m.gguf", 65536, True, None, None, []) is None, "--no-ffn-ram: none")
    a.no_ffn_ram = False
    check(mc.dense_ffn_override(a, "m.gguf", 65536, True, None, None, ["-ot", "x=CPU"]) is None, "your own -ot after -- stands")
    print("critic a56dc14c F1: the record learns the count that really runs")
    a = types.SimpleNamespace(no_ffn_ram=False, dense_ffn_k=19, dense_ffn_line="njae: dense model: the FFN weights of the last 19 layers go to RAM ...")
    said.clear()
    room = {"dense_learn": True}
    check(mc.dense_k_ran(a, ot, [], room) == 19 and room["dense_k"] == 19 and said == [a.dense_ffn_line], "our learned -ot: 19, and its start line is said here")
    room = {"dense_learn": True}
    check(mc.dense_k_ran(types.SimpleNamespace(no_ffn_ram=False), None, [], room) == 0, "llama.cpp's own placement: 0")
    for what, aa, extra in (("--no-ffn-ram", types.SimpleNamespace(no_ffn_ram=True), []), ("your own -ot", types.SimpleNamespace(no_ffn_ram=False), ["-ot", "x=CPU"])):
        room = {"dense_learn": True, "dense_k": 5}
        check(mc.dense_k_ran(aa, None, extra, room) is None and "dense_k" not in room, f"{what}: no count, so no record")
    room = {"dense_k": 7}
    check(mc.dense_k_ran(a, ot, [], room) is None and "dense_k" not in room, "not a dense start of the room stage (your -ngl skips the stage's branch; CPU-only, MoE): no count")
    print("rule 8 (main 12-27): the dense spill lines count the FFN weights the learned -ot puts in RAM")
    a = types.SimpleNamespace(no_ffn_ram=False, dense_ffn_k=19)
    n_, g_ = mc.learned_ffn_ram(a, "m.gguf", extra=[])
    check(n_ == 19 and abs(g_ - 19 * 150 / 1024) < 1e-9, f"the learned count before the command: 19 layers, {19 * 150 / 1024:.2f} GiB ({n_}, {g_:.2f})")
    check(mc.learned_ffn_ram(a, "m.gguf", extra=["-ngl", "40"]) == (0, 0.0) and mc.learned_ffn_ram(types.SimpleNamespace(no_ffn_ram=True, dense_ffn_k=19), "m.gguf") == (0, 0.0),
          "your -ngl or --no-ffn-ram: the count is not applied, nothing is subtracted")
    check(mc.learned_ffn_ram(types.SimpleNamespace(dense_ffn_k=19, no_auto_fit=True, auto_fit=False), "m.gguf") == (0, 0.0)
          and mc.learned_ffn_ram(types.SimpleNamespace(dense_ffn_k=19, cpu_only=True), "m.gguf") == (0, 0.0),
          "critic 3b9e22a9 N1: --no-auto-fit or CPU-only: command_stage applies no -ot, so nothing is subtracted")
    n_, g_ = mc.learned_ffn_ram(types.SimpleNamespace(), "m.gguf", cmd=["llama-server", "-ngl", "99", "-ot", ot])
    check(n_ == 19, f"from the -ot in the command: 19 blocks ({n_})")
    real_pair, real_entry = mc.dense_gpu_fit_pair, mc.kv_fit_entry
    mc.dense_gpu_fit_pair = lambda *x, **k: ("x", "y", "z")
    mach = type("M", (), {"windows": True})()
    au = types.SimpleNamespace(exact=False, model="m.gguf", ub="auto")
    def unruled(over, cmd):
        mc.kv_fit_entry = lambda *x, **k: {"fits": False, "over_gib": over, "need_gib": 13.4, "free_gib": 13.1, "margin_gib": 0.0, "measured": False, "np1_saves_gib": 0.44}
        said.clear()
        mc.dense_spill_unruled_line(au, cmd, 65536, "ls", mach, [])
        return " ".join(said)
    try:
        base = ["llama-server", "-m", "m.gguf", "-ngl", "99"]
        check("0.3 GiB over" in unruled(0.3, base), "no -ot: the spill line as before (0.3 GiB over)")
        check(unruled(0.3, base + ["-ot", ot]) == "", "the learned -ot covers the 0.3 GiB: no spill line")
        txt = unruled(4.0, base + ["-ot", ot])
        check(f"{4.0 - 19 * 150 / 1024:.1f} GiB over" in txt, f"the learned -ot covers part: the line says what is left ({txt[:120]})")
        mc.PLAN_OVER_MIB[0] = None
        txt = unruled(2.4, base)                      # LAUNCHER-1932: the 09:22 bluescreen plan (2.4 GiB over)
        check("WARNING: this plan is 2.4 GiB over the GPU room" in txt and "bugcheck 0x133" in txt and "driver hang" not in txt and abs(mc.PLAN_OVER_MIB[0] - 2.4 * 1024) < 1,
              f"LAUNCHER-1932: over 2.0 GiB: the loud line, and the over figure kept for the spill watch ({txt[-200:]})")
        check("WARNING" not in unruled(2.0, base), "LAUNCHER-1932: at the 2.0 GiB bar: no loud line")
        check("WARNING" not in unruled(2.04, base), "critic-2 F3: 2.04 prints as 2.0: no loud line")
        import re as _re
        CK = r"dense model at \d+k, \d+ slots: the plan needs [\d.]+ GiB \(.*?\) against a GPU room of [\d.]+ GiB, ([\d.]+) GiB over"      # chainkit plan.py's regex
        said.clear(); mc.dense_spill_unruled_line(au, base + ["-np", "2"], 65536, "ls", mach, ["-np", "2"])
        own = " ".join(said)
        check(_re.search(CK, own) and "with your own -np" in own and "+959 MiB" not in own,
              f"critic-2 F4: your own -np: the plain over line in chainkit's form, not the measured paragraph ({own[:140]})")
        said.clear(); mc.dense_spill_unruled_line(au, base, 32768, "ls", mach, [])
        low = " ".join(said)
        check(_re.search(CK, low) and "under 64k" in low, f"critic-2 F4: under 64k: the plain over line ({low[:120]})")
        check(_re.search(CK, unruled(2.4, base)).group(1) == "2.4", "the measured 64k line still matches chainkit's regex")
        unruled(0.3, base + ["-ot", ot])
        check(mc.PLAN_OVER_MIB[0] is None, "critic-2 F2: a start that says no spill line leaves no over figure from an earlier plan")
    finally:
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry
finally:
    mc.say = sv
    gp.ffn_layers = real_ffn

print("dense FFN learn checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: dense_ffn_learn_test ====
# ==== case: dense_oom_test ====
#!/usr/bin/env python3
"""LAUNCHER-850: a dense model runs out of GPU memory at load (a game or browser took memory after the plan was made): the launcher plans one step smaller from the free
memory measured again, and starts once more. Synthetic dense GGUF, fake free-memory figures, no GPU, no model.
   python3 tests/dense_oom_test.py"""
import os, re, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import dense_kv_fit_test as dk    # noqa: E402,F401  (its checks run on import; its make_dense builds the model)
import moe_cache as mc            # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def layers_of(cmd):
    m = re.search(r"blk\\\.\(([0-9|]+)\)", cmd[cmd.index("-ot") + 1])
    return len(m.group(1).split("|")) if m else 0

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "dense-7b-Q4.gguf"); dk.make_dense(model, n_layers=24)
    ctx = 8192
    base = ["llama-server", "-m", model, "-ngl", "99", "-c", str(ctx), "-ub", "512", "-b", "2048"]
    # no FFN plan yet (the model fitted): 3 GiB are gone now -> some layers' FFN go to RAM, at least one
    new, what = mc.dense_oom_replan(base, model, ctx, True, 2.0 * GIB, 0.25)
    check(new is not None and "-ot" in new and layers_of(new) >= 1, f"fitted plan, memory gone: FFN of {layers_of(new) if new else 0} layers to RAM ({what})")
    check(new is not None and new[:len(base)] == base, "the rest of the command is unchanged")
    # an FFN plan with 5 layers in RAM runs out again: more layers than before, at least one more
    ot5 = "blk\\.(19|20|21|22|23)\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
    cmd5 = base + ["-ot", ot5]
    new, what = mc.dense_oom_replan(cmd5, model, ctx, True, 64 * GIB, 0.25)
    check(new is not None and layers_of(new) == 6, f"plenty free now (the estimate was wrong): exactly one more layer, 6 (got {layers_of(new) if new else None})")
    new, what = mc.dense_oom_replan(cmd5, model, ctx, True, 0.5 * GIB, 0.25)
    check(new is not None and layers_of(new) == 24 and new[new.index("-ub") + 1] == "256", f"almost nothing free: all 24 layers and -ub 256 (got {layers_of(new) if new else None})")
    new, what = mc.dense_oom_replan(cmd5, model, ctx, True, 1.3 * GIB + 2048 * 32000 * 2, 0.25)      # LAUNCHER-1067: the tied output copy of token_embd (125 MiB) is counted on the GPU
    check(new is not None and 6 < layers_of(new) < 24, f"some memory gone: several more layers (got {layers_of(new) if new else None})")
    check(new is not None and new.count("-ot") == 1, "one -ot only")
    # no free-memory figure: an eighth of the layers more (24 / 8 = 3)
    new, what = mc.dense_oom_replan(cmd5, model, ctx, True, None, 0.25)
    check(new is not None and layers_of(new) == 8, f"no memory figure: 3 layers more, 8 (got {layers_of(new) if new else None})")
    # every layer already in RAM: the micro-batch is halved, -b follows but stays at least 2048
    all24 = "blk\\.(" + "|".join(str(i) for i in range(24)) + ")\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
    new, what = mc.dense_oom_replan(base + ["-ot", all24], model, ctx, True, 1.0 * GIB, 0.25)
    check(new is not None and new[new.index("-ub") + 1] == "256" and new[new.index("-b") + 1] == "2048", f"everything in RAM already: -ub 256 ({what})")
    # --fit places the layers (no -ot): a larger --fit margin; hybrid or unknown layout: same
    fit = ["llama-server", "-m", os.path.join(tmp, "missing.gguf"), "-c", "4096", "-fitt", "256"]
    new, what = mc.dense_oom_replan(fit, fit[2], 4096, True, 8 * GIB, 0.25)
    check(new is not None and new[new.index("-fitt") + 1] == "768", f"--fit run: margin 256 -> 768 MiB ({what})")
    # your own -ot stands; nothing left to shrink -> None with a reason
    new, what = mc.dense_oom_replan(cmd5, model, ctx, True, 8 * GIB, 0.25, user_ot=True)
    check(new is None, f"own -ot: untouched ({what})")
    new, what = mc.dense_oom_replan(["llama-server", "-m", "x"], "x", 4096, True, 8 * GIB, 0.25)
    check(new is None and what, f"nothing to shrink: {what}")
    # never mutates its input
    keep = list(cmd5); mc.dense_oom_replan(cmd5, model, ctx, True, 1 * GIB, 0.25)
    check(cmd5 == keep, "the original command is not changed")

if fails:
    print(f"{len(fails)} FAILED"); sys.exit(1)
print("dense_oom_test: all passed")
# ==== end: dense_oom_test ====
# ==== case: dense_place_test ====
#!/usr/bin/env python3
"""DENSE-PLACE (R22): a dense model placed by llama.cpp's --fit gets its llama-server raised to verbosity 4 (hidden lines), so the load's buffer sizes and
'offloaded N/M layers' are read: a start line says where --fit put the model, and the LAUNCHER-983 'only N of M layers are on the GPU' warning can fire.
Before: dense plans have no load recorder, llama-server stayed at verbosity 3 and printed none of these lines (PC record rel27b_20261206, 27B 64k: 0 of 135 lines).
   python3 tests/dense_place_test.py"""
import io, os, sys, tempfile, contextlib
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc             # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# the PC's verbosity-4 load lines (format from tests/real_room_test.py, llama.cpp b12969): a projection pass (0.00 MiB) first, then the real sizes
LINES = """0.02.329.072 I load_tensors: offloaded 58/65 layers to GPU
0.02.329.080 I load_tensors:        Vulkan0 model buffer size =     0.00 MiB
0.05.100.080 I load_tensors:      Vulkan0 model buffer size = 10500.25 MiB
0.05.100.081 I load_tensors:   CPU_Mapped model buffer size =  1500.00 MiB
0.05.200.691 I llama_kv_cache:    Vulkan0 KV buffer size =  1024.00 MiB
0.05.300.100 I llama_context:    Vulkan0 compute buffer size =   280.00 MiB""".splitlines()

line = mc.dense_placement_line(LINES)
check(bool(line) and "58 of 65 layers on the GPU" in line and "weights in GPU memory 10500 MiB" in line and "in system RAM 1500 MiB" in line,
      f"dense_placement_line: layers, GPU and RAM weights from the last buffer line of each device ({line})")
check(line and "KV cache 1024 MiB" in line and "compute buffers on the GPU 280 MiB" in line, "dense_placement_line: KV cache and compute buffers named")
part = mc.dense_placement_line([LINES[-1]])
check(bool(part) and "weights in GPU memory not recorded" in part and "KV cache not recorded" in part and "compute buffers on the GPU 280 MiB" in part and " 0 MiB" not in part,
      f"dense_placement_line: a log with only a compute-buffer line says not recorded, never 0 MiB (critic 7d636f2a low 2) ({part})")
check(mc.dense_placement_line([]) is None and mc.dense_placement_line(["random text"]) is None, "dense_placement_line: no buffer line -> None")

# command_stage wiring: the flag is set for a dense --fit plan (no -ngl in the command) and cleared otherwise
src = launcher_src.read_launcher_src()
i = src.index("def command_stage(")
body = src[i:src.index("\ndef ", i + 10)]
check('else "llama.cpp\'s --fit") if dense and not cpu_only and "-ngl" not in cmd\n' in body, "command_stage sets DENSE_PLACEMENT_WATCH for a dense plan without -ngl only")
check('else "this plan (-ngl 999, the output head in host RAM; --fit off)" if head_ngl else False)' in body, "LAUNCHER-1916: the head plan's own -ngl 999 keeps the read-back, worded as this plan's")
check("your -ot turned --fit off" in body, "LAUNCHER-1916: with your own -ot the watch names llama.cpp's default placement, not --fit (llama.cpp refuses to fit beside a tensor override)")
check(mc.dense_placement_line(LINES, "llama.cpp's default placement (your -ot turned --fit off)").startswith("njae: llama.cpp's default placement (your -ot turned --fit off) placed"),
      "LAUNCHER-1916: dense_placement_line says whose placement it was")

# run_child_once with a fake llama-server: the verbosity reaches the child, the hidden lines stay off the terminal, the placement line and the offload warning are said
with tempfile.TemporaryDirectory() as tmp:
    fake = os.path.join(tmp, "fake_server.py")
    with open(fake, "w") as f:
        f.write("import os, sys\n"
                "sys.stderr.write('verbosity=' + os.environ.get('LLAMA_ARG_LOG_VERBOSITY', 'unset') + '\\n')\n"
                f"sys.stderr.write({chr(10).join(LINES)!r} + '\\n')\n"
                "sys.stderr.write('0.06.000.000 I srv  server_run_i: model loaded\\n')\n"
                "sys.stderr.flush()\n")
    def run(watch, extra_env=None, cmd_extra=()):
        mc.DENSE_PLACEMENT_WATCH[0] = watch
        mc._LOAD_RECORDER[0] = None
        mc.EXPECT_CPU_WORK[0] = False
        said, err = [], io.BytesIO()
        old_say = mc.say
        mc.say = lambda m, err=False: said.append(m)
        class E:      # stderr with a .buffer (the pump writes shown lines there)
            buffer = err
            def write(self, s): pass
            def flush(self): pass
        try:
            with contextlib.redirect_stderr(E()):
                mc.run_child_once([sys.executable, fake] + list(cmd_extra), dict(os.environ, **(extra_env or {})))
        finally:
            mc.say = old_say
        return said, err.getvalue().decode(errors="replace")
    said, shown = run(True)
    check("verbosity=4" in shown, "dense --fit plan: llama-server gets LLAMA_ARG_LOG_VERBOSITY=4")
    check(any("--fit placed this dense model: 58 of 65 layers" in m for m in said), "dense --fit plan: the placement line is said after 'model loaded'")
    check(any("only 58 of 65 layers are on the GPU" in m for m in said), "dense --fit plan: the LAUNCHER-983 offload warning fires (it never could at verbosity 3)")
    said0, shown0 = run(False)
    check("verbosity=unset" in shown0 and not any("--fit placed" in m for m in said0), "not a dense --fit plan (and no recorder): verbosity untouched, no placement line")
    said1, shown1 = run(True, cmd_extra=["-lv", "3"])
    check("verbosity=unset" in shown1, "your own -lv: the launcher does not raise the verbosity")
    check(any("printed no buffer sizes" in m for m in said1) or any("--fit placed" in m for m in said1), "your own -lv: the placement line or a line saying it is not shown")
    saidw, _ = run("llama.cpp's default placement (your -ot turned --fit off)")
    check(any("your -ot turned --fit off) placed this dense model: 58 of 65 layers" in m for m in saidw) and not any("--fit placed" in m for m in saidw),
          "LAUNCHER-1916: a plan whose -ot turned --fit off: the placement line does not say --fit placed it")
    mc.DENSE_PLACEMENT_WATCH[0] = False

print("dense placement checks", "FAILED: %d" % len(fails) if fails else "passed")
sys.exit(1 if fails else 0)
# ==== end: dense_place_test ====
# ==== case: dense_spill_margin_launch_test ====
#!/usr/bin/env python3
"""LAUNCHER-1395 (main 12-20, critic-fable-2 L7): the dense spill margin option through the REAL launch path: lp.run_case runs launch_plan with the real stage chain, the real room
calculation, the real dense fit and the real dense_spill_stage; only the machine probes are fake (the Windows AMD 16 GB machine of launch_plan_test). The switch goes in through a wrapper
of the stage, because run_case clears NJAE_* from the environment.   python3 tests/dense_spill_margin_launch_test.py"""
import os, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import sparsefile   # noqa: E402
import launch_plan_test as lp   # noqa: E402
import speed_feature_probe as sfp   # noqa: E402
mc = lp.mc
GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
def make_dense(path, n_layers=24, d=2048, nextn=0, ple_gib=0):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    if ple_gib:                                                  # LAUNCHER-1162: Gemma-style per-layer token-embedding table (f16, ple_gib GiB; a sparse file)
        add("per_layer_token_embd.weight", [256, ple_gib * 2**30 // 512], 1, ple_gib * 2**30)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    for l in range(n_layers, n_layers + nextn):               # the NextN / MTP layer(s): a whole layer past the main stack (Qwen3.8-27B: blk.64, 0.327 GiB)
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
        add(f"blk.{l}.nextn.eh_proj.weight", [2 * d, d], 12, 2 * d // 256 * 144 * d)
        add(f"blk.{l}.ffn_gate.weight", [d, 40 * d], 12, d // 256 * 144 * 40 * d)        # a layer that weighs something (real: 0.327 GiB), so the plan line has a figure
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers + nextn)), ("llama.context_length", 4, struct.pack("<I", 131072)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))] + ([("llama.nextn_predict_layers", 4, struct.pack("<I", nextn))] if nextn else [])
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)


real_stage = mc.dense_spill_stage
box = {"env": {}}
def with_switch(*a, **k):
    os.environ.update(box["env"])
    try:
        return real_stage(*a, **k)
    finally:
        for key in box["env"]:
            os.environ.pop(key, None)
mc.dense_spill_stage = with_switch
with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "dense-7b-Q4.gguf"); make_dense(model)
    def go(free_mib, env, opts=(), extra=(), ctx=65536):
        box["env"] = env
        lp.MACHINES["win_t"] = dict(lp.MACHINES["win"], listing=f"Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, {free_mib} MiB free)\n  Vulkan1: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\n", free_vram=free_mib * 2**20)
        r = lp.run_case("win_t", ["--ctx", str(ctx)] + list(opts), list(extra), model, tmp)
        return r["stderr"] + r["stdout"], r["calls"], r
    import gguf_plan
    gguf_plan.others_dedicated_mib = lambda text, **k: 1300            # the GPU probe: what the desktop and other programs hold of the card (Windows counters)
    lp.HELP_TEXT = lp.HELP_TEXT + "\n-fitt,   --fit-target MiB[,MiB,...]  target margin per device for --fit (default: 1024)\n"      # the llama-server help the fake kit prints (a probe of the binary)
    def applied(fm, env=None, **kw):
        o, c, r = go(fm, env if env is not None else {"MOE_CACHE_DENSE_SPILL_MARGIN": "1"}, **kw)
        cmdl = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
        return o, (cmdl[0] if cmdl else ""), r
    got = None
    for fm in (2000, 2200, 2500, 3000):
        o, cl, r = applied(fm)
        if "fit margin of" in o:
            got = (fm, o, cl, r); break
    check(got is not None, "real launch path, switch on, a dense model 0.4-1.2 GiB over its room on the Windows AMD 16 GB machine: the option is applied")
    if got:
        fm, o, cl, r = got
        check(" -np 1" in cl and cl.count("-fitt") == 1 and "-fitt 256" not in cl, f"the final command has -np 1 and the margin once, not the 256 MiB one: {cl[-160:]}")
        check("built, not measured" in o and "typed -np 1 --gpu-margin 1.54" in o and "replaces the 256 MiB one" in o, "the start line carries the labels")
        import json
        box["env"] = {"MOE_CACHE_DENSE_SPILL_MARGIN": "1"}
        rj = lp.run_case("win_t", ["--ctx", "65536"], [], model, tmp, flag="--plan-json")
        try:
            js = json.loads(rj["stdout"][rj["stdout"].index("{"):])
            rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])} if isinstance(js.get("settings"), (dict, list)) else {}
        except Exception as e:
            rows = {}; print("plan-json parse:", type(e).__name__, e)
        ft, sl = rows.get("fit_target_mib"), rows.get("slots")
        check(bool(ft) and ft["source"] == "probe" and "llama-server free" in ft["why"] and bool(sl) and sl["source"] == "probe" and "built, not measured" in sl["why"], f"--plan-json names the fit target and the slots with their source (critic-fable-2 L3): {ft}")
        o2, cl2, r2 = applied(fm, env={})
        check(" -np 1" in cl2 and "(on by default)" in o2 and "NJAE_DENSE_SPILL_MARGIN=1 turns it on" not in o2, "DEFAULTS-1613: the same plan without the switch: on by default (-np 1 + the margin), said")
        sfp.on(check, "dense spill margin", o2, "default start, Windows 16 GB card, dense model a little over")
        o3, cl3, r3 = applied(fm, env={"MOE_CACHE_DENSE_SPILL_MARGIN": "0"})
        check(" -np 1" not in cl3 and "-fitt 256" in cl3, "NJAE_DENSE_SPILL_MARGIN=0: unchanged command (-fitt 256, no -np)")
        sfp.off(check, "dense spill margin", o3, "NJAE_DENSE_SPILL_MARGIN=0 (what --no-dense-margin sets)")
        o3, cl3, r3 = applied(fm, extra=("-np", "2"))
        check(" -np 2" in cl3 and "-np 1" not in cl3 and "not applied (your own -np" in o3, "your own -np after --: wins, and the switch says why it was not applied")
        o4, cl4, r4 = applied(fm, opts=("--no-auto-fit",))
        check("-ngl 99" in cl4 and "-np 1" not in cl4 and "not applied" in o4, "--no-auto-fit: not applied (the launcher does not own the fit), said")
        check(ft and ft["class"] == "placement", "the fit target row is class 'placement' (critic-opus-21 L3)")
        box["env"] = {}
        rj2 = lp.run_case("win_t", ["--ctx", "65536"], ["--fit-target=512"], model, tmp, flag="--plan-json")
        js2 = json.loads(rj2["stdout"][rj2["stdout"].index("{"):])
        r2 = {x["setting"]: x for x in (js2.get("settings") or {}).get("settings", js2.get("settings") or [])}
        check(r2.get("fit_target_mib", {}).get("source") == "user" and r2["fit_target_mib"]["value"] == "512", f"a typed --fit-target=512 gives a user row (L4): {r2.get('fit_target_mib')}")
        rj3 = lp.run_case("win_t", ["--ctx", "131072"], [], model, tmp, flag="--plan-json")
        js3 = json.loads(rj3["stdout"][rj3["stdout"].index("{"):])
        r3 = {x["setting"]: x for x in (js3.get("settings") or {}).get("settings", js3.get("settings") or [])}
        sl3 = r3.get("slots") or {}
        check("agent mode" not in str(sl3.get("why")), f"the 128k spill rule's -np 1 is not labelled 'agent mode' (L6): {sl3}")
mc.dense_spill_stage = real_stage
print("dense spill margin launch-path checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: dense_spill_margin_launch_test ====
# ==== case: dense_spill_margin_test ====
#!/usr/bin/env python3
"""LAUNCHER-1395 default (owner box E-168 12-20): dense model over its GPU room at 64k-128k on Windows AMD 16 GB gets -np 1 and a fit margin = llama free - room. Every exclusion of the
scope (R19) is tested; the fit is stubbed, no model, no GPU.   python3 tests/dense_spill_margin_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp  # noqa: E402
mc = lp.mc
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

real_pair, real_entry, real_say = mc.dense_gpu_fit_pair, mc.kv_fit_entry, mc.say
SPILL = {"fits": False, "over_gib": 1.1, "need_gib": 14.6, "free_gib": 13.5, "margin_gib": 0.25, "measured": False, "np1_saves_gib": 0.44, "model_gib": 11.4, "kv_gib": 2.7, "host_side_gib": 0.5, "mtp_skipped_gib": 0.0}
GPU = ("Vulkan", "AMD Radeon RX 9070 XT", 15408, 16304)
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "dense.gguf"); lp.make_synthetic_model(m)
    mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
    mach = type("M", (), {"windows": True})()
    def run(fit=SPILL, user=(), ctx=65536, env=None, windows=True, cmd=None, optin=True, **attrs):
        env = dict({"MOE_CACHE_DENSE_SPILL_MARGIN": "1"} if optin else {}, **(env or {}))
        a = mc.parse_server([m] + list(user))[0]
        a.exact = False; a.model = m
        a.room_fresh = True; a.room_gib = 13.52; a.room_driver_mib = 15408; a.room_total_mib = 16304; a.room_gpu = GPU
        for k, v in attrs.items():
            setattr(a, k, v)
        mc.kv_fit_entry = lambda *x, **k: fit
        out = []; mc.say = lambda x, **k: out.append(x)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            cmd = cmd or ["llama-server", "-m", m, "-ub", "512", "-fitt", "256"]
            new, ub = mc.dense_spill_stage(a, cmd, "512", list(user), ctx, "ls", type("M", (), {"windows": windows})(), True)
        finally:
            mc.say = real_say
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return " ".join(out), new, a
    mc.mem_available_now = lambda: 64 * 2**30          # the RAM check reads the RAM available now: plenty, unless a case says otherwise
    txt, new, a = run()
    mg = int(15408 - 13.52 * 1024)
    check(new.count("-np") == 1 and new[new.index("-np") + 1] == "1" and new.count("-fitt") == 1 and new[new.index("-fitt") + 1] == str(mg), f"applied: -np 1 once, -fitt {mg} once (llama free 15408 - room)")
    check(getattr(a, "margin_locked", False) and not getattr(a, "spill_locked", False), "the auto-tune is locked off -np / -ub under its own flag (not the 128k rule's)")
    check("a risk, measured +959 MiB" in txt and "34 % shorter at fixed work" in txt and "n=2 per arm, forecast" in txt and "Same-meaning quality check passed" in txt and "NJAE_DENSE_SPILL_MARGIN=0" in txt and "one request at a time" in txt, "the line carries the figures with scope, the pending quality check and the off switch")
    check("-np 1 alone" not in txt, "no claim from -np 1 alone")
    _mb = sum(os.path.getsize(p) for p in mc.model_parts(m))
    mc.mem_available_now = lambda: _mb + 2**30 + 3 * 2**30          # 3 GiB would be left: under the 4 GiB floor
    t_r, n_r, a_r = run(optin=False)
    check("-np" not in n_r and "dense spill margin not applied" in t_r and "4 GiB floor" in t_r, f"DEFAULTS-1613: RAM floor: about 3 GiB would be left -> the default is not applied, said ({t_r[-200:]})")
    t_r, n_r, a_r = run()
    check("-np" in n_r and "applied although" in t_r, "RAM floor: NJAE_DENSE_SPILL_MARGIN=1 applies it anyway, with a warning")
    mc.mem_available_now = lambda: _mb + 2**30 + 5 * 2**30
    t_r, n_r, a_r = run(optin=False)
    check("-np" in n_r and "not applied" not in t_r, "RAM floor: 5 GiB left -> applied")
    mc.mem_available_now = lambda: 64 * 2**30
    def unchanged(what, **kw):
        t2, n2, a2 = run(**kw)
        check("-np" not in n2 and ("-fitt" not in n2 or n2[n2.index("-fitt") + 1] == "256") and not getattr(a2, "dense_margin_mib", None), what)
        return t2
    txt0, new0, a0 = run(optin=False)
    check(mc.DENSE_MARGIN_DEFAULT_ON and "-np" in new0 and getattr(a0, "dense_margin_mib", None) and "(on by default)" in txt0 and "NJAE_DENSE_SPILL_MARGIN=1 turns it on" not in txt0, "DEFAULTS-1613: on by default without the switch, the line says so and no longer advertises the switch")
    t_off, n_off, a_off = run(optin=False, env={"MOE_CACHE_DENSE_SPILL_MARGIN": "0"})
    check("-np" not in n_off and not getattr(a_off, "dense_margin_mib", None), "NJAE_DENSE_SPILL_MARGIN=0: off")
    unchanged("--no-auto-fit style command (-ngl 99, no -fitt)", cmd=["llama-server", "-m", m, "-ub", "512", "-ngl", "99"])
    unchanged("a builder that declined -fitt (no -fitt on the command)", cmd=["llama-server", "-m", m, "-ub", "512"])
    unchanged("--fit off on the command", cmd=["llama-server", "-m", m, "-ub", "512", "-fitt", "256", "--fit", "off"])
    unchanged("LLAMA_ARG_UBATCH", env={"LLAMA_ARG_UBATCH": "256"})
    unchanged("LLAMA_ARG_N_GPU_LAYERS", env={"LLAMA_ARG_N_GPU_LAYERS": "99"})
    unchanged("user --n-gpu-layers=99", user=("--", "--n-gpu-layers=99"))
    unchanged("user --gpu-layers=99", user=("--", "--gpu-layers=99"))
    t_nv, n_nv, a_nv = run(room_gpu=("Vulkan", "NVIDIA GeForce RTX 4070", 15408, 16304))
    check("-np" in n_nv and getattr(a_nv, "dense_margin_mib", None), "DEFAULTS-1613: another 16 GB GPU on Windows (NVIDIA): on (not measured there, the line says other GPUs are not measured)")
    unchanged("user -ot", user=("--", "-ot", "blk.0.ffn=CPU"))
    unchanged("user --device", user=("--", "--device", "Vulkan0"))
    unchanged("user --tensor-split", user=("--", "--tensor-split", "1,1"))
    tx, nx, ax = run(cmd=["llama-server", "-m", m, "-ub", "512", "-ngl", "99"])
    check("NJAE_DENSE_SPILL_MARGIN=1: not applied (the launcher does not own llama.cpp's auto-fit" in tx, "the switch set but not applied says which condition failed")
    tx, nx, ax = run(room_fresh=False)
    check("NJAE_DENSE_SPILL_MARGIN=1: not applied (the GPU room is a learned ceiling" in tx, "a learned ceiling: said")
    tx, nx, ax = run(optin=False)
    check("other models and GPUs not measured" in tx, "the default line says other GPUs are not measured")
    check("built, not measured" in run()[0] and "q8_0 KV, -ub 512" in run()[0], "the start line labels the path: PC figures from typed flags, this path built not measured")
    for what, kw, want in (("RULE=0", dict(env={"MOE_CACHE_DENSE_SPILL_RULE": "0"}), "switches the dense spill logic off"), ("RULE=1", dict(env={"MOE_CACHE_DENSE_SPILL_RULE": "1"}), "forces the 128k rule"),
                           ("128k", dict(ctx=131072), "128k and up"), ("--exact", dict(exact=True), "--exact")):
        tx, nx, ax = run(**kw)
        check("NJAE_DENSE_SPILL_MARGIN=1: not applied (" in tx and want in tx, f"switch set + {what}: the reason is said")
    tx, nx, ax = run(optin=False, env={"MOE_CACHE_DENSE_SPILL_MARGIN": "enable"})
    check("not understood" in tx and "-np" in nx, "an unknown switch value is said and ignored (the default applies)")
    tx, nx, ax = run(optin=False, env={"MOE_CACHE_DENSE_SPILL_RULE": "0"})
    check("NJAE_DENSE_SPILL_MARGIN=1 turns it on" not in tx, "RULE=0: the notice does not advertise the switch")
    for sp in (("--", "--split-mode=none"), ("--", "--main-gpu=1"), ("--", "-ts=1,1")):
        unchanged(f"user {sp[1]}", user=sp)
    for ev in ("LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_TENSOR_SPLIT"):
        unchanged(ev, env={ev: "1"})
    check(getattr(run()[2], "margin_locked", False), "margin_locked is set (the auto-tune keys its picks apart under moe_cache_dense_spill_margin)")
    unchanged("--exact: nothing", exact=True)
    unchanged("NJAE_DENSE_SPILL_MARGIN=0", env={"MOE_CACHE_DENSE_SPILL_MARGIN": "0"})
    unchanged("user -np", user=("--", "-np", "2"))
    unchanged("user --parallel=2", user=("--", "--parallel=2"))
    unchanged("LLAMA_ARG_N_PARALLEL", env={"LLAMA_ARG_N_PARALLEL": "2"})
    unchanged("user -fitt", user=("--", "-fitt", "512"))
    unchanged("user --fit off", user=("--", "--fit", "off"))
    unchanged("user -ngl", user=("--", "-ngl", "99"))
    unchanged("LLAMA_ARG_FIT_TARGET", env={"LLAMA_ARG_FIT_TARGET": "512"})
    unchanged("user --gpu-margin", gpu_margin=1.0)
    # LAUNCHER-1932 (main 12-29, owner E-554): the 09:22 bluescreen run was agent mode; --agent / --project keep their slots and get the fit margin only
    for what, kw in (("agent mode", {"agent": True}), ("project mode", {"project": "p"})):
        tk, nk, ak = run(**kw)
        fitt = nk[nk.index("-fitt") + 1] if "-fitt" in nk else None
        check("-np" not in nk and fitt not in (None, "256") and getattr(ak, "dense_margin_mib", None) == int(fitt)
              and "slots stay" in tk and "and a fit margin of" in tk and "-np 1 (one request" not in tk, f"{what}: the fit margin applies and its slots stay (no -np 1), with its own line")
        check(getattr(ak, "margin_locked", False) and getattr(ak, "margin_slots_kept", None) is True, f"{what}: margin_slots_kept marks that -np is not the margin's (critic-2 N1 on ebe29f1d)")
        import types, moe_cache_planfile as pf      # critic-2 N1 on 5967972a: the plan file's slots row is not the margin's in agent / project mode
        def _slots(aa, cc):
            rec = pf.build(types.SimpleNamespace(a=aa, cmd=cc, user_flags={}, user_extra=[], argv_in=[], commit_changed={}, autotune={}, tuned={}, planner_info={}, env={}, avail=None, ctx=65536, engine="plugin", model=m, ncmoe_user=None, port=8080, py="python3"))
            return next((r for r in rec["settings"] if r.get("setting") == "slots"), None)
        sr = _slots(ak, nk + ["-np", "4"])
        check(sr is not None and "dense spill margin" not in str(sr.get("why", "")), f"{what}: the plan file's slots row does not say the margin set -np ({sr})")
        check(sr is not None and f"({what})" in str(sr.get("why", "")), f"{what}: the slots row names {what} ({sr})")
        tk2, nk2, ak2 = run(user=("--", "-np", "2"), **kw)
        check("-fitt" not in nk2 or nk2[nk2.index("-fitt") + 1] == "256", f"{what} with your own -np: nothing (your -np wins)")
    unchanged("a learned (not fresh) room", room_fresh=False)
    unchanged("not a fresh room figure (no driver reading)", room_driver_mib=None)

    unchanged("Linux", windows=False)
    unchanged("ctx 32k", ctx=32768)
    t3 = unchanged("plan fits the room", fit=dict(SPILL, fits=True))
    # LAUNCHER-1932 (owner E-554): the margin applies up to 2.5 GiB over (the 09:22 bluescreen plan: 2.4); over it the warn-only line, as before at 1.25
    t4, n4, a4 = run(fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    check("-np" in n4 and getattr(a4, "dense_margin_mib", None) and "beyond the measured range" in t4 and "more layers stay on the CPU than were measured" in t4,
          f"LAUNCHER-1932: 2.4 GiB over: the margin applies and the line says it is beyond the measured range ({t4[:100]})")
    t1, n1, a1 = run(fit=SPILL)
    check(getattr(a1, "margin_slots_kept", None) is False, "the plain start: -np 1 is the margin's own (margin_slots_kept False)")
    import types, moe_cache_planfile as pf
    _rec = pf.build(types.SimpleNamespace(a=a1, cmd=n1, user_flags={}, user_extra=[], argv_in=[], commit_changed={}, autotune={}, tuned={}, planner_info={}, env={}, avail=None, ctx=65536, engine="plugin", model=m, ncmoe_user=None, port=8080, py="python3"))
    _sr = next((r for r in _rec["settings"] if r.get("setting") == "slots"), None)
    check(_sr is not None and "dense spill margin" in str(_sr.get("why", "")), f"the plain start: the plan file's slots row says the margin set -np 1 ({_sr})")
    check("beyond the measured range" not in t1, "1.1 GiB over (measured range): no such clause")
    # LAUNCHER-2020 (rule 8, main 12-31): above the old 2.5 GiB cap the margin applies too (it only warned there, past the crash mark), with the beyond-range line
    t7, n7, a7 = run(optin=False, fit=dict(SPILL, over_gib=2.6, need_gib=16.1))
    check("-np" in n7 and getattr(a7, "dense_margin_mib", None) and "beyond the measured range" in t7 and "not applied" not in t7,
          f"LAUNCHER-2020: 2.6 GiB over (above the old 2.5 cap): the margin applies, beyond-range line ({t7[:120]})")
    t7b, n7b, a7b = run(optin=False, fit=dict(SPILL, over_gib=4.0, need_gib=17.5))
    check("-np" in n7b and a7b.dense_margin_mib <= int(16304 * 0.20), f"LAUNCHER-2020: 4.0 GiB over: applied, margin still at most 20 % of the card ({a7b.dense_margin_mib} MiB)")
    # LAUNCHER-2022 (critic-2 C1 on 2cc84d88): under 64k the margin runs only past the 2.0 GiB crash mark; under it, the plain note as before
    t13, n13, a13 = run(optin=False, ctx=32768, fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    check("-np" in n13 and getattr(a13, "dense_margin_mib", None) and "not applied" not in t13, f"LAUNCHER-2022: 32k, 2.4 GiB over: the margin applies ({t13[:120]})")
    t14, n14, a14 = run(optin=False, ctx=32768, fit=dict(SPILL, over_gib=1.1))
    check("-np" not in n14 and "under 64k" in t14, f"LAUNCHER-2022: 32k, 1.1 GiB over (under the crash mark): the plain note only ({t14[-120:]})")
    t15, n15, a15 = run(ctx=32768, fit=dict(SPILL, over_gib=1.1))
    check("-np" not in n15 and "under 64k it runs only past the 2.0 GiB crash mark" in t15, "LAUNCHER-2022: the switch set under 64k and under the mark: says why it is not applied")
    # LAUNCHER-1932 (compact-1 Q4): the RAM floor counts the KV of the layers the margin keeps on the CPU
    mg24 = int(15408 - 13.52 * 1024); kvc = mg24 * 2**20 * (2.7 / 15.9)
    mc.mem_available_now = lambda: _mb + 2**30 + 4.1 * 2**30            # 4.1 GiB left by the old count, under 4 once the CPU layers' KV is counted
    t8, n8, a8 = run(optin=False, fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    # LAUNCHER-2020 (rule 8, main 12-31): over the 2.0 GiB crash mark the RAM floor gives way (PC plan-only 12-31: 27B UD-IQ4_XS 64k, 2.3 GiB over, 1.7 GiB of RAM left: warned only)
    check("-np" in n8 and "applied although about" in t8 and "past the 2.0 GiB that ran without a crash" in t8 and "read from the model file" in t8 and "expect it to be slow" not in t8 and "not applied" not in t8,
          f"LAUNCHER-2020: 2.4 GiB over, under the RAM floor but RAM left: the margin applies, said ({t8[-200:]})")
    t9, n9, a9 = run(optin=False, fit=dict(SPILL, over_gib=1.1))
    check("-np" not in n9 and "dense spill margin not applied" in t9, "LAUNCHER-2020: under the crash mark (1.1 GiB over) the RAM floor still holds (not applied, said)")
    # LAUNCHER-2020 (owner E-596 12-31 yes): over the crash mark with no RAM left, the context is shortened in 4k steps to at most 2.0 GiB over, with a line
    mc.mem_available_now = lambda: _mb + 2**30 - 2 * 2**30           # no RAM left for the CPU layers at all
    _sh = []; _real_sh = mc.dense_ctx_shrink
    mc.dense_ctx_shrink = lambda a_, c_, m_, l_, cmd_, o_, **k: (_sh.append((c_, o_)), mc.set_cmd_flag(list(cmd_), "-c", "49152", ("--ctx-size",)))[1]
    try:
        t10, n10, a10 = run(optin=False, fit=dict(SPILL, over_gib=2.4, need_gib=15.9), cmd=["llama-server", "-m", m, "-c", "65536", "-ub", "512", "-fitt", "256"])
        t12, n12, a12 = run(optin=False, fit=dict(SPILL, over_gib=1.1))
    finally:
        mc.dense_ctx_shrink = _real_sh
    check(_sh == [(65536, 2.4)] and n10[n10.index("-c") + 1] == "49152" and "-np" not in n10 and "applied although" not in t10,
          f"LAUNCHER-2022 (main 01-01, keeps E-596): no RAM left, 2.4 GiB over: the launcher's own ctx is shortened first, no margin ({_sh}, {n10})")
    check("-c" not in n12, "LAUNCHER-2020: no RAM left but under the crash mark: no shrink, the context is kept")
    mc.mem_available_now = lambda: 64 * 2**30
    # the shrink itself: 4k steps down to the first ctx at most 2.0 GiB over; the line names old, new and why; none fits down to 8k: unchanged, said
    _rf, _rk = mc.dense_gpu_fit_pair, mc.kv_fit_entry
    mc.dense_gpu_fit_pair = lambda a_, m_, c_, *x, **k: c_
    def _shr(over_at, argv=(), ctx=65536, tried=None, credit=0.0):
        def _kv(tr, *x, **k):
            if tried is not None: tried.append(tr)
            return dict(SPILL, fits=False, over_gib=over_at(tr), free_gib=13.5)
        mc.kv_fit_entry = _kv
        out = []; mc.say = lambda x, **k: out.append(x)
        try:
            a_h = mc.parse_server([m] + list(argv))[0]; a_h.model = m
            return mc.dense_ctx_shrink(a_h, ctx, mach, "ls", ["llama-server", "-m", m, "-c", str(ctx)], 2.4, credit=credit), " ".join(out), a_h
        finally:
            mc.say = real_say
    try:
        g1, o1, h1 = _shr(lambda c: round(2.4 - (65536 - c) / 4096 * 0.1, 2))
        g2, o2, h2 = _shr(lambda c: 2.4)
        # critic-2 2cc84d88 F1: agent mode never below the agent's 64000 window (the first 4k step, 61440, is under it): kept, said
        g3, o3, h3 = _shr(lambda c: round(2.4 - (65536 - c) / 4096 * 0.1, 2), argv=["--agent"])
        g3b, o3b, h3b = _shr(lambda c: 1.9 if c <= 64000 else 2.4, argv=["--agent"])
        # N1: a --ctx you typed is not shortened; the line names the context that would fit
        g4, o4, h4 = _shr(lambda c: round(2.4 - (65536 - c) / 4096 * 0.1, 2), argv=["--ctx", "65536"])
        # N2: a context that is not a multiple of 4096 tries the largest multiple below it first
        tried5 = []; g5, o5, h5 = _shr(lambda c: 2.0, ctx=65000, tried=tried5)
        # critic-2 F1 on ab783995: the -ub credit is signed: -ub 1024 costs 0.274 GiB, so an estimate 1.9 over is 2.17 over (refused) and 1.7 is 1.97 (taken)
        g6, o6, h6 = _shr(lambda c: 1.9, credit=-0.274)
        g7, o7, h7 = _shr(lambda c: 1.7, credit=-0.274); _po7 = mc.PLAN_OVER_MIB[0]
        g8, o8, h8 = _shr(lambda c: 2.1, credit=0.137)
    finally:
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = _rf, _rk
    check(g1 and g1[g1.index("-c") + 1] == "49152" and g1.count("-c") == 1 and h1.dense_ctx_shrunk[:2] == (65536, 49152) and "context shortened from 65536 to 49152" in o1
          and "2.0 GiB over" in o1 and "--exact keeps a context of yours" in o1, f"LAUNCHER-2020: shrink 65536 -> 49152 (2.0 GiB over), said ({g1}, {o1})")
    check(g2 is None and "no context down to 8192" in o2, f"LAUNCHER-2020: no ctx fits: None, said ({o2})")
    check(g3 is None and getattr(h3, "dense_ctx_shrunk", None) is None and "no context down to 64000" in o3 and "agent" in o3, f"critic-2 F1: agent mode, 65536, nothing fits at 64000+: kept, the line names the agent floor ({o3})")
    check(g3b and g3b[g3b.index("-c") + 1] == "64000" and "agent window" in o3b, f"critic-2 F1: agent mode: the floor 64000 itself is tried and taken ({g3b}, {o3b})")
    check(g4 is None and getattr(h4, "dense_ctx_shrunk", None) is None and "--ctx 49152 would bring this plan" in o4 and "your --ctx 65536 is kept" in o4, f"critic-2 N1: a typed --ctx is kept, the hint names 49152 ({o4})")
    check(g6 is None and "no context down to 8192" in o6, f"critic-2 F1: estimate 1.9 over, credit -0.274 (true 2.17): refused ({o6[-120:]})")
    check(g7 and h7.dense_ctx_shrunk[1] == 61440 and abs(h7.dense_ctx_shrunk[2] - 1.974) < 0.001 and "at 61440 it is 2.0 GiB over" in o7 and _po7 and abs(_po7 - 1.974 * 1024) < 1,
          f"critic-2 F1/F2: estimate 1.7, credit -0.274: taken at 61440, 1.97 over said, the spill watch keeps 1.97 GiB ({h7.dense_ctx_shrunk}, {_po7}, {o7[-160:]})")
    check(g8 and abs(h8.dense_ctx_shrunk[2] - 1.963) < 0.001, f"critic-2 F1: a positive credit (-ub 256 saves 0.137) lowers the over ({h8.dense_ctx_shrunk})")
    mc.PLAN_OVER_MIB[0] = None
    check(tried5[:1] == [61440] and g5 and g5[g5.index("-c") + 1] == "61440", f"critic-2 N2: 65000 tries 61440 first ({tried5[:3]})")
    # N3 + N4: the stage resets the shortened context of an earlier plan, and the later stages plan at the shortened one (ctx_after_dense, called right after the stage in _launch_plan)
    a_n = mc.parse_server([m])[0]; a_n.dense_ctx_shrunk = (65536, 49152); a_n.exact = True
    mc.dense_spill_stage(a_n, ["llama-server", "-m", m], "512", [], 65536, "ls", mach, True)
    check(a_n.dense_ctx_shrunk is None and mc.ctx_after_dense(a_n, 65536) == 65536, "critic-2 N3: dense_spill_stage resets an earlier plan's shortened context")
    a_n.dense_ctx_shrunk = (65536, 49152)
    import inspect
    _src = inspect.getsource(mc._launch_plan)
    _i = _src.index("dense_spill_stage(")
    check(mc.ctx_after_dense(a_n, 65536) == 49152 and _src.index("ctx = ctx_after_dense(a, ctx)") > _i and "commit_stage(" in _src[_src.index("ctx = ctx_after_dense(a, ctx)"):]
          and _src.count("\n", _i, _src.index("ctx = ctx_after_dense(a, ctx)")) == 1, "critic-2 N4: _launch_plan takes the shortened context on the line after dense_spill_stage, before commit_stage")
    # LAUNCHER-1932 (compact-1 note 3): a consistency check across 128k, not 'no jump': both sides print a plan, each names its rule
    tl, nl, al = run(ctx=131071, fit=dict(SPILL, over_gib=2.4, need_gib=15.9)); th, nh, ah = run(ctx=131072, fit=dict(SPILL, over_gib=2.4, need_gib=15.9))
    check("-np" in nl and "fit margin" in tl and "-np" in nh and "dense spill rule" in th, "128k boundary: just under it the margin, at it the 128k rule; both set -np 1 and name their rule")
    check(run(room_gib=15.4)[1].count("-np") == 0, "room not below llama free by more than 256 MiB: nothing added")
    t5, n5, a5 = run(room_gib=8.0)
    check(a5.dense_margin_mib == int(16304 * 0.20) and "capped from" in t5, f"the margin is capped at 20 % of the card and the cap is said ({a5.dense_margin_mib} MiB)")
    # LAUNCHER-2022 (main 01-01): the PC case with no RAM left (room 3.6, 11.8 over, agent 65536; the uncapped margin's CPU-layer KV takes RAM under 0): no ctx down to the
    # margin applies anyway past the mark (main A: shared GPU memory is system RAM too), said, with the cause line (other programs hold the card)
    mc.mem_available_now = lambda: _mb + 2**30 - 1 * 2**30
    t5c, n5c, a5c = run(optin=False, user=["--agent"], room_gib=3651 / 1024, room_driver_mib=15419, room_used_gib=11468 / 1024, fit=dict(SPILL, over_gib=11.8, need_gib=15.3))
    mc.mem_available_now = lambda: 64 * 2**30
    # the PC plan-only raw figures of 01-01 (kit ed98292d, kept outside this repository: free figure 15419, room 3651, others 11468 MiB; 11768 MiB wanted)
    check("no context down to 64000" in t5c and "the fit margin is applied anyway" in t5c and "applied although about" in t5c and "expect it to be slow" in t5c
          and "commit check" not in t5c and "same bytes" not in t5c and t5c.count("other programs hold 11.2 GiB of the GPU") == 1 and a5c.dense_margin_mib == 11768 and "not capped" in t5c,
          f"LAUNCHER-2022 (main 01-01): HYPOTHETICAL variant of the PC case (agent mode, RAM under 0): no ctx down to the agent floor fits, so the uncapped 11768 MiB margin is applied anyway, slow said, the cause once ({a5c.dense_margin_mib}, {t5c[-400:]})")
    # critic-2 N2 on 528bf4c6: the PC's REAL state of 01-01 (no agent, RAM left about +0.5 GiB after the uncapped margin's CPU-layer KV): the 11768 MiB margin applies, no shrink
    _kvc = 11768 * 2**20 * (2.7 / 15.3)
    mc.mem_available_now = lambda: _mb + 2**30 + _kvc + 0.5 * 2**30
    _shr_calls = []; _real_shr = mc.dense_ctx_shrink; mc.dense_ctx_shrink = lambda *x, **k: _shr_calls.append(1)
    try:
        t5r, n5r, a5r = run(optin=False, room_gib=3651 / 1024, room_driver_mib=15419, room_used_gib=11468 / 1024, fit=dict(SPILL, over_gib=11.8, need_gib=15.3))
    finally:
        mc.dense_ctx_shrink = _real_shr
    mc.mem_available_now = lambda: 64 * 2**30
    check(not _shr_calls and a5r.dense_margin_mib == 11768 and "-np" in n5r and "about 0.5 GiB of RAM will be left" in t5r and "expect it to be slow" not in t5r and "other programs hold 11.2 GiB" in t5r,
          f"critic-2 N2: the PC's real 01-01 state (no agent, +0.5 GiB RAM): the 11768 MiB margin applies, no shrink, not 'slow', the cause line ({a5r.dense_margin_mib}, {t5r[-260:]})")
    # critic-2 N1 on 528bf4c6: the under-1-GiB line on every margin route, RAM fine too
    t5f, n5f, a5f = run(optin=False, room_gib=0.8, room_driver_mib=15419, room_used_gib=14.3, fit=dict(SPILL, over_gib=14.6, need_gib=15.4))
    check("-np" in n5f and "applied although" not in t5f and "leave under 1 GiB of the GPU; this runs mostly on the CPU" in t5f, f"critic-2 N1: room 0.8, RAM fine: the line still prints ({t5f[-200:]})")
    t5g, n5g, a5g = run(optin=False, room_gib=0.0, room_driver_mib=15419, room_used_gib=15.0, fit=dict(SPILL, over_gib=15.4, need_gib=15.4))
    check("leave under 1 GiB of the GPU" in t5g and "-np" in n5g and a5g.dense_margin_mib == 15419, f"critic-2 N1 on 56498069: room 0.0 is not read as unknown: the under-1-GiB line prints when the margin applies ({t5g[-200:]})")
    # critic-2 N-b: under 1 GiB of room the line says it runs mostly on the CPU; N-c: the cause line only when the others explain most of the gap
    mc.mem_available_now = lambda: _mb + 2**30 + 1 * 2**30
    t5d, n5d, a5d = run(optin=False, room_gib=0.8, room_driver_mib=15419, room_used_gib=14.3, fit=dict(SPILL, over_gib=14.6, need_gib=15.4))
    t5e, n5e, a5e = run(optin=False, room_gib=11.0, room_driver_mib=15419, room_used_gib=2.6, fit=dict(SPILL, over_gib=6.0, need_gib=17.0))
    mc.mem_available_now = lambda: 64 * 2**30
    check("leave under 1 GiB of the GPU; this runs mostly on the CPU" in t5d, f"critic-2 N-b: room 0.8 GiB: said ({t5d[-200:]})")
    check("applied although about" in t5e and "other programs hold" not in t5e, f"critic-2 N-c: 6.0 over, others 2.6 GiB (a desktop, under half the gap): no cause line ({t5e[-160:]})")

    # LAUNCHER-2022 (PC plan-only 01-01, kit ed98292d: other programs held 11.2 GiB, room 3.6 GiB, 11.8 GiB over, margin capped at 3260 of 11768 MiB): past the crash mark no card cap
    t5b, n5b, a5b = run(room_gib=3.6, fit=dict(SPILL, over_gib=11.8, need_gib=15.4))
    check(a5b.dense_margin_mib == int(15408 - 3.6 * 1024) and "not capped at 20 % of the card" in t5b and "capped from" not in t5b,
          f"LAUNCHER-2022: 11.8 GiB over (room 3.6): the margin is the whole gap, not capped, said ({a5b.dense_margin_mib} MiB)")
    # LAUNCHER-1932 (main 12-29): --device picks the card; naming the measured card keeps the margin, another card or several still skip
    td, nd, ad = run(user=["--", "--device", "Vulkan"], cmd=["llama-server", "-m", m, "-ub", "512", "-fitt", "256", "--device", "Vulkan"])
    check("-np" in nd and getattr(ad, "dense_margin_mib", None), "--device naming the measured card (room_gpu Vulkan): the margin still applies")
    unchanged("--device naming another card (the iGPU)", user=["--", "--device", "Vulkan9"])
    unchanged("--device with several cards", user=["--", "--device", "Vulkan,Vulkan9"])
    te, ne, ae = run(env={"LLAMA_ARG_DEVICE": "Vulkan"})      # critic-2 N1 on c854ccec: the environment form
    check("-np" in ne and getattr(ae, "dense_margin_mib", None), "LLAMA_ARG_DEVICE naming the measured card: the margin still applies")
    unchanged("LLAMA_ARG_DEVICE naming another card", env={"LLAMA_ARG_DEVICE": "Vulkan9"})
    t6, n6, a6 = run(ctx=131072)
    check(not getattr(a6, "dense_margin_mib", None), "128k keeps the existing dense spill rule, not this default")
mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry
print("dense spill margin checks: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: dense_spill_margin_test ====
# ==== case: dense_spill_ub_test ====
#!/usr/bin/env python3
"""LAUNCHER-1225 (owner box 12-19): the dense spill rule's micro-batch is 1024 at 128k exactly (27B UD-IQ4_XS on the PC: prompt +24.7 %, decode -4.4 %, whole conversation -16.0 %), 256 elsewhere
and whenever -np 1 frees less memory than the bigger compute buffer costs. Fake Windows machine, dense synthetic header, the fit stubbed. No model, no GPU.
   python3 tests/dense_spill_ub_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp  # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

check(abs(mc.dense_spill_ub_saves(256) - 0.137) < 1e-9 and abs(mc.dense_spill_ub_saves(512)) < 1e-9 and abs(mc.dense_spill_ub_saves(1024) + 0.274) < 1e-9, "ub saving: +0.137 GiB at 256, 0 at 512, -0.274 at 1024 (compute buffer linear in -ub)")
check(mc.dense_spill_pick_ub(131072, 0.44) == 1024, "128k, -np 1 frees 0.44 GiB (the 27B): -ub 1024")
check(mc.dense_spill_pick_ub(131072, 0.0) == 256 and mc.dense_spill_pick_ub(131072, 0.2) == 256, "128k, -np 1 frees less than 1024 costs: -ub 256 (never a bigger spill)")
check(mc.dense_spill_pick_ub(262144, 0.44) == 256 and mc.dense_spill_pick_ub(65536, 0.44) == 256, "above 128k and at 64k (forced rule): -ub 256, as measured")

real_pair, real_entry = mc.dense_gpu_fit_pair, mc.kv_fit_entry
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "dense.gguf"); lp.make_synthetic_model(m)
    try:
        mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
        for np1, want in ((0.44, "1024"), (0.05, "256")):
            mc.kv_fit_entry = lambda *a, np1=np1, **k: {"fits": False, "over_gib": 2.0, "np1_saves_gib": np1, "model_gib": 14.0, "host_side_gib": 0.5, "mtp_skipped_gib": 0.0}
            # the stage is called directly with dense=True (the synthetic header is a MoE one)
            a = mc.parse_server([m])[0]
            a.exact = False; a.ub = "auto"; a.model = m
            mach = type("M", (), {"windows": True})()
            out = []
            real_say = mc.say; mc.say = lambda x, **k: out.append(x)
            try:
                new, ub = mc.dense_spill_stage(a, ["llama-server", "-m", m, "-ub", "512"], "512", [], 131072, "ls", mach, True)
            finally:
                mc.say = real_say
            txt = " ".join(out)
            check("slots: the plan needs" not in txt, "stub with no need/free figures: no plain over line, no error (LAUNCHER-1932)")
            check(ub == want and new.count("-ub") == 1 and new[new.index("-ub") + 1] == want and new[new.index("-np") + 1] == "1", f"-np 1 frees {np1} GiB: the stage runs -ub {want} ({ub})")
            if want == "1024":
                ot = "blk\\.(45|46)\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
                out = []; mc.say = lambda x, **k: out.append(x)
                try:
                    n2, _ = mc.dense_spill_stage(a, ["llama-server", "-m", m, "-ngl", "99", "-ot", ot, "-ub", "512"], "512", [], 131072, "ls", mach, True)
                finally:
                    mc.say = real_say
                check(n2[n2.index("-ot") + 1] == ot and n2[n2.index("-ngl") + 1] == "99" and "learned FFN-in-RAM placement in this command stays" in " ".join(out),
                      "critic a56dc14c Q3: at 128k the rule keeps the learned -ot and -ngl 99, and says its estimate does not count them")
                check("costs about 0.27 GiB more than -ub 512" in txt and "forecast n=2 per arm" in txt and "decode -4 %" in txt, "the line says the cost, the figures with their label, and that decode loses 4 %")
                check(a.dense_spill_after_gib == max(2.0 - 0.44 + 0.274, 0.0), f"the after-spill estimate counts the bigger buffer ({a.dense_spill_after_gib:.2f})")
            else:
                check("frees about 0.14 GiB" in txt, "the 256 line is the old one (frees about 0.14 GiB)")
    finally:
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry

# LAUNCHER-1395 (PC 2026-12-20): below 128k the rule is off, but a plan estimated to spill now says so (R22); no line when it fits, with -np given, or --exact
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "dense.gguf"); lp.make_synthetic_model(m)
    real_pair, real_entry = mc.dense_gpu_fit_pair, mc.kv_fit_entry
    try:
        mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
        a = mc.parse_server([m])[0]
        a.exact = False; a.ub = "auto"; a.model = m
        mach = type("M", (), {"windows": True})()
        real_say = mc.say
        def run(fit, cmd, ctx=65536, exact=False, user=(), machine=None):
            mc.kv_fit_entry = fit if callable(fit) else (lambda *x, **k: fit)
            a.exact = exact
            out = []; mc.say = lambda x, **k: out.append(x)
            try:
                new, ub = mc.dense_spill_stage(a, cmd, "512", list(user), ctx, "ls", machine or mach, True)
            finally:
                mc.say = real_say
            return " ".join(out), new, ub
        spill = {"fits": False, "over_gib": 1.1, "need_gib": 14.6, "free_gib": 13.5, "margin_gib": 0.25, "measured": False, "np1_saves_gib": 0.44, "model_gib": 11.4, "kv_gib": 2.7, "host_side_gib": 0.5, "mtp_skipped_gib": 0.0}
        base = ["llama-server", "-m", m, "-ub", "512"]
        txt, new, ub = run(spill, base + ["-fitt", "256"])
        check("1.1 GiB over" in txt and "+959 MiB" in txt and "n=1, forecast" in txt and "-- -np 1" in txt and new == base + ["-fitt", "256"] and ub == "512", "64k, estimated to spill: one line with the estimate and the labelled PC figures; the command is unchanged")
        check("needs 14.6 GiB (estimated from the GGUF header, including a 0.25 GiB reserve) against a GPU room of 13.5 GiB" in txt and "4 slots" in txt, "the line says need vs room, estimated, the reserve and the real slot count")
        check("keeps only 256 MiB of its own free figure (--fit-target)" in txt, "the fit setting is the one on the command (-fitt 256)")
        check("keeps only 1580 MiB" in run(spill, base + ["-fitt", "1580"])[0], "a larger fit target on the command (--gpu-margin) is quoted as it is")
        check("its own default margin" in run(spill, base)[0] and "256 MiB" not in run(spill, base)[0].split("figure")[0], "no -fitt on the command: no 256 MiB claim")
        check("measured on an earlier load of this plan" in run(dict(spill, measured=True), base)[0], "a measured need says measured")
        check(run(dict(spill, fits=True), base)[0] == "", "64k, fits: no line")
        check(all("with your own -np" in t and "+959 MiB" not in t for t in (run(spill, base + ["-np", "1"])[0], run(spill, base + ["--parallel=2"])[0])),
              "-np / --parallel given: the plain over line, not the measured paragraph (LAUNCHER-1932, critic-2 F4: it used to say nothing)")
        os.environ["LLAMA_ARG_N_PARALLEL"] = "1"
        try:
            check("with your own -np" in run(spill, base)[0], "LLAMA_ARG_N_PARALLEL set: the plain over line (LAUNCHER-1932)")
        finally:
            del os.environ["LLAMA_ARG_N_PARALLEL"]
        check(run(spill, base, exact=True)[0] == "", "--exact: no line")
        check(all("under 64k" in t and "+959 MiB" not in t for t in (run(spill, base, ctx=32768)[0], run(spill, base, ctx=49152)[0])), "below 64k: the plain over line (LAUNCHER-1932)")
        mach_l = mach
        mach = type("M", (), {"windows": False})()
        check(run(spill, base)[0] == "", "not Windows (the figures were measured there only): no line")
        mach = mach_l
        check("not told to place the layers" in run(spill, base + ["-ngl", "99"])[0] and "keeps only" not in run(spill, base + ["-ngl", "99"])[0], "your -ngl (fit off): no fit-margin claim")
        check("not told to place the layers" in run(spill, base + ["--fit", "off"])[0] and "not told to place the layers" in run(spill, base + ["--fit=off"])[0], "--fit off / --fit=off: no fit-margin claim")
        os.environ["LLAMA_ARG_FIT_TARGET"] = "512"
        try:
            check("keeps only 512 MiB" in run(spill, base)[0], "LLAMA_ARG_FIT_TARGET is quoted when the command has no -fitt")
        finally:
            del os.environ["LLAMA_ARG_FIT_TARGET"]
        check("may end up in shared GPU memory" in txt and "other GPUs not measured" in txt and "slower)" in txt, "the notice says 'may' and that other GPUs were not measured")
        def _boom(*x, **k): raise RuntimeError("boom")
        mc.dense_gpu_fit_pair = _boom
        os.environ["MOE_CACHE_DEBUG"] = "1"
        try:
            check("dense spill line skipped (RuntimeError: boom)" in run(spill, base)[0], "NJAE_DEBUG=1: a failure in the notice is named, not swallowed")
        finally:
            del os.environ["MOE_CACHE_DEBUG"]
        check(run(spill, base)[0] == "", "without NJAE_DEBUG the failure stays quiet")
        mc.dense_gpu_fit_pair = lambda *a, **k: ("x", "y", "z")
        check("the plan spills" in run(spill, base, ctx=131072)[0] and "+959 MiB" not in run(spill, base, ctx=131072)[0], "128k: the rule's own line, not the 64k measured paragraph")
        # LAUNCHER-1932 (critic-2 N2 / N3 / N4 on f7bfd95a): the two 128k branches
        import re as _re
        CK = r"dense model at \d+k, \d+ slots: the plan needs [\d.]+ GiB \(.*?\) against a GPU room of [\d.]+ GiB, ([\d.]+) GiB over"
        far = dict(spill, over_gib=3.0, need_gib=16.5)
        t_np, n_np, _ = run(far, base + ["-np", "2"], ctx=131072, user=["-np", "2"])
        check("your own -np / -ub win" in t_np and _re.search(CK, t_np) and _re.search(CK, t_np).group(1) == "3.0" and "WARNING" in t_np and "-- -np 1" in t_np and mc.PLAN_OVER_MIB[0] == 3.0 * 1024,
              f"128k, your own -np 2: the plain over line (chainkit form), the loud line with the -np 1 hint, the figure kept ({t_np[-160:]})")
        t_n1, _, _ = run(far, base + ["-np", "1"], ctx=131072, user=["-np", "1"])
        check("WARNING" in t_n1 and "-- -np 1" not in t_n1, "128k, your own -np 1: the loud line gives no -np 1 hint (N3)")
        t_af, n_af, _ = run(far, base, ctx=131072)
        m_af = _re.search(CK, t_af)
        check("dense spill rule" in t_af and m_af and abs(float(m_af.group(1)) - (3.0 - 0.44 - mc.dense_spill_ub_saves(int(n_af[n_af.index("-ub") + 1])))) < 0.06 and "-- -np 1" not in t_af,
              f"128k, still over after the rule: the plain line with what is left, no -np 1 hint ({t_af[-200:]})")
        # LAUNCHER-2022 (critic-2 F2 on ab783995): the real shrink at 128k runs BEFORE the over note; the note and the spill-watch figure are for the shortened plan; no stale WARNING
        _rfp = mc.dense_gpu_fit_pair
        mc.dense_gpu_fit_pair = lambda a_, m_, c_, *x, **k: c_
        _ov = lambda tr, *x, **k: dict(spill, over_gib=round(4.0 if tr == 131072 else 3.56 - (131072 - tr) / 4096 * 0.1, 3), need_gib=17.5, free_gib=13.5)
        try:
            t_f2, n_f2, ub_f2 = run(_ov, base, ctx=131072)
        finally:
            mc.dense_gpu_fit_pair = _rfp
        _cr = mc.dense_spill_ub_saves(int(ub_f2))
        _c2 = int(n_f2[n_f2.index("-c") + 1]) if "-c" in n_f2 else None
        _left = round(3.56 - (131072 - (_c2 or 0)) / 4096 * 0.1, 3) - _cr
        check(_c2 and _c2 < 131072 and round(_left, 1) <= 2.0 and "WARNING" not in t_f2 and t_f2.index("context shortened from 131072") < t_f2.index("dense model at " + str(_c2 // 1024) + "k")
              and f"rule leaves it there" in t_f2 and "no RAM is left" not in t_f2 and abs(mc.PLAN_OVER_MIB[0] - _left * 1024) < 2,
              f"critic-2 F2: 128k, 4.0 over: shortened to {_c2} first, then the note for the plan that runs ({_left:.2f} GiB, credit {_cr:+.3f}), no stale WARNING ({t_f2[:300]})")
        # critic-2 N1: NJAE_DENSE_SPILL_RULE=0 at 128k+ says the plan is over and runs as planned (it said nothing)
        os.environ["MOE_CACHE_DENSE_SPILL_RULE"] = "0"
        try:
            t_n1r, n_n1r, _ = run(dict(spill, over_gib=4.0, need_gib=17.5), base, ctx=131072)
        finally:
            del os.environ["MOE_CACHE_DENSE_SPILL_RULE"]
        check("the rule is off, the plan runs as planned" in t_n1r and "WARNING" in t_n1r and "-np" not in n_n1r, f"critic-2 N1: rule off at 128k, 4.0 over: said, with the loud line ({t_n1r[-200:]})")
        # LAUNCHER-2022 (rule 8): 128k, still past the crash mark after the rule: the shrink runs on the rule's command with the -ub saving as credit; under the mark it does not
        _sh2 = []; _real_sh2 = mc.dense_ctx_shrink
        mc.dense_ctx_shrink = lambda a_, c_, m_, l_, cmd_, o_, credit=0.0, why="": (_sh2.append((c_, round(o_, 2), round(credit, 2), "-np" in cmd_)), mc.set_cmd_flag(list(cmd_), "-c", "114688", ("--ctx-size",)))[1]
        try:
            t_s1, n_s1, _ = run(dict(spill, over_gib=4.0, need_gib=17.5), base, ctx=131072)
            t_s2, n_s2, _ = run(dict(spill, over_gib=2.0, need_gib=15.5), base, ctx=131072)
        finally:
            mc.dense_ctx_shrink = _real_sh2
        _ub1 = mc.dense_spill_ub_saves(int(n_s1[n_s1.index("-ub") + 1]))
        check(len(_sh2) == 1 and _sh2[0][0] == 131072 and _sh2[0][3] and abs(_sh2[0][2] - _ub1) < 0.01 and n_s1[n_s1.index("-c") + 1] == "114688" and "-np" in n_s1,
              f"LAUNCHER-2022: 128k, 4.0 GiB over, still past 2.0 after the rule: shrink called on the rule's command with the -ub credit, its command runs ({_sh2}, {n_s1})")
        check("-c" not in n_s2 or n_s2[n_s2.index("-c") + 1] != "114688", "LAUNCHER-2022: 128k, under the mark after the rule: no shrink")
        t_lx, _, _ = run(far, base + ["-np", "2"], ctx=131072, user=["-np", "2"], machine=type("M", (), {"windows": False})())
        check("slots: the plan needs" not in t_lx and "WARNING" not in t_lx, "not Windows: no shared-memory line (N4)")
        t_ok, _, _ = run(dict(spill, fits=True), base, ctx=131072)
        check(mc.PLAN_OVER_MIB[0] is None, "a plan that fits keeps no over figure (N1)")
    finally:
        mc.say = real_say
        mc.dense_gpu_fit_pair, mc.kv_fit_entry = real_pair, real_entry

# Opus critic of 8d355ee9 (HIGH): a plan that fits with -np 1 -ub 256 keeps 256 and the KV ladder is sized at 256 (the KV pick is not moved by -ub 1024)
check(mc.dense_spill_pick_ub(131072, 0.44, 0.5) == 256, "over 0.5 GiB, -np 1 frees 0.44 + 0.137 at 256: fits, stays -ub 256")
check(mc.dense_spill_pick_ub(131072, 0.44, 2.0) == 1024, "over 2.0 GiB: spills even at 256: -ub 1024 (owner box 12-19)")
check(mc.dense_spill_pick_ub(131072, 0.44) == 1024, "over unknown: treated as spilling")
check(mc.dense_spill_pick_ub(131072, 0.44, 2.0, True) == 256 and mc.dense_spill_pick_ub(131072, 0.44, 0.1, False) == 1024, "L1: the ladder's own verdict (fits256) wins over the default plan's estimate")
check(mc.dense_spill_pick_ub(65536, 0.44, 2.0) == 256, "not 128k exactly: 256")
import gguf_plan
FREE = 14.2
def _fake(path, ctx, free_bytes, kv_q8=False, margin_gib=0.25, gap_gib=0.0, fixed_gib=None, skip_mtp=False, measured_gib=None, one_slot=False, fixed_saves_gib=0.0, ub=None, swa_full=False, n_seq=4):
    kv = {False: 4.0, True: 2.0}.get(kv_q8, 1.5); np1 = 0.44
    fixed = 0.5 - (fixed_saves_gib if one_slot else 0.0)
    need = 10.0 + kv + fixed - (np1 if one_slot else 0)
    return {"np1_saves_gib": np1, "model_gib": 10.0, "host_side_gib": .5, "mtp_skipped_gib": 0.0, "kv_gib": kv, "fixed_gib": fixed, "margin_gib": 0, "need_gib": need, "free_gib": FREE,
            "fits": need <= FREE, "over_gib": max(need - FREE, 0), "ctx_fit": 0, "measured": False, "one_slot": one_slot, "ub": ub}
_real_fit, _real_free, _real_need = gguf_plan.dense_gpu_fit, mc.dense_fit_free, mc.measured_need
try:
    gguf_plan.dense_gpu_fit = _fake
    mc.dense_fit_free = lambda a, m: (FREE * 2**30, 0.0)
    mc.measured_need = lambda *a, **k: None
    _a = type("A", (), {"vram": None, "gpu_margin": None, "ub": "auto", "plan_ub": None})()
    _t = mc.dense_gpu_fit_pair(_a, "x", 131072, None, with_q4=True, rule=True)
    check(_t[0]["fits"] and _t[0]["one_slot"] and _t[0]["rule_ub"] == 256, f"the critic's stub (np1 0.44, free 14.2): f16 fits at -np 1 -ub 256, the KV stays f16 ({_t[0]['need_gib']:.2f} of {FREE})")
finally:
    gguf_plan.dense_gpu_fit, mc.dense_fit_free, mc.measured_need = _real_fit, _real_free, _real_need

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
# ==== end: dense_spill_ub_test ====
# ==== case: dense_swa_test ====
#!/usr/bin/env python3
"""DENSE-SWA: the KV cache of sliding-window models (Gemma 2 / 3, Cohere2, EXAONE 4, or any GGUF with a per-layer attention.sliding_window_pattern array) as llama.cpp
b12969 sizes it (src/llama-kv-cache-iswa.cpp:73: window layers keep min(ctx, pad256(window x n_seq + n_ubatch)) cells, full layers ctx cells; load_swa_pattern() in
src/llama-model.cpp:4269 and set_swa_pattern() in src/llama-hparams.cpp:8), and the start line for a dense layout the planner still cannot size (R22: no silent skip).
Before this change kv_bytes() returned None for every model with attention.sliding_window, so the dense f16 -> q8_0 KV step never ran for them.
   python3 tests/dense_swa_test.py"""
import os, struct, sys, tempfile, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import gguf_plan as gp             # noqa: E402
import moe_cache as mc             # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

U32, I32, BOOL, STR, ARR, U64 = 4, 5, 7, 8, 9, 10
def s(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b

def val(t, v):
    if t == U32: return struct.pack("<I", v)
    if t == U64: return struct.pack("<Q", v)
    if t == I32: return struct.pack("<i", v)
    if t == BOOL: return struct.pack("<B", 1 if v else 0)
    if t == STR: return s(v)
    et, items = v
    return struct.pack("<IQ", et, len(items)) + b"".join(val(et, x) for x in items)

def make(path, arch, n_layers, heads, kvh, k_len, window=None, pattern=None, pattern_t=None, extra=()):
    """A GGUF header with one small tensor: enough for kv_bytes() (metadata only) and dense_gpu_fit() (reads the tensor table)."""
    kv = [("general.architecture", STR, arch), (f"{arch}.block_count", U32, n_layers), (f"{arch}.context_length", U32, 131072),
          (f"{arch}.embedding_length", U32, heads * k_len), (f"{arch}.attention.head_count", U32, heads), (f"{arch}.attention.head_count_kv", U32, kvh),
          (f"{arch}.attention.key_length", U32, k_len), (f"{arch}.attention.value_length", U32, k_len)]
    if window is not None:
        kv.append((f"{arch}.attention.sliding_window", U32, window))
    if pattern is not None:
        kv.append((f"{arch}.attention.sliding_window_pattern", pattern_t, pattern))
    kv += list(extra)
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, t, v in kv:
        head += s(k) + struct.pack("<I", t) + val(t, v)
    head += s("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 256, 256) + struct.pack("<IQ", 1, 0)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (256 * 256 * 2))

F16 = 2 * 2     # K + V bytes per value pair at f16 (2 + 2)
pad = lambda n: -(-n // 256) * 256

with tempfile.TemporaryDirectory() as tmp:
    # --- Gemma 3 12B shape: 48 layers, 16 heads, 8 KV heads, head 256, window 1024, default pattern 6 (layers 5, 11, ... full: 8 full, 40 window) ---
    g3 = os.path.join(tmp, "gemma-3-12b.gguf"); make(g3, "gemma3", 48, 16, 8, 256, window=1024)
    per_tok_layer = 8 * 256 * F16                                  # 8 KV heads x (K 256 + V 256) x 2 bytes
    want = 8 * 131072 * per_tok_layer + 40 * pad(1024 * 4 + 512) * per_tok_layer
    got = gp.kv_bytes(g3, 131072)
    check(got == want, f"gemma3 12B 128k f16, 4 slots: {got and got / 2**30:.3f} GiB == {want / 2**30:.3f} (8 full layers x 128k + 40 window layers x 4608 cells)")
    check(abs(want / 2**30 - 9.41) < 0.01, "the Gemma 3 12B figure in the docstring (about 8 + 1.4 GiB) is what the formula gives")
    want1 = 8 * 131072 * per_tok_layer + 40 * pad(1024 + 512) * per_tok_layer
    check(gp.kv_bytes(g3, 131072, n_seq=1) == want1, "gemma3, one slot (-np 1): window layers keep pad256(1024 + 512) = 1536 cells")
    check(gp.kv_bytes(g3, 2048) == 48 * 2048 * per_tok_layer, "gemma3 at ctx 2048: a window cache never exceeds the context (all 48 layers x 2048 cells)")
    ek, ev = gp.kv_elems(True)
    q8 = gp.kv_bytes(g3, 131072, kv_q8=True)
    # critic 7d636f2a med 5: the window cache follows the -ub the server runs and --swa-full
    check(gp.kv_bytes(g3, 131072, ub=2048) == 8 * 131072 * per_tok_layer + 40 * pad(1024 * 4 + 2048) * per_tok_layer, "gemma3 at -ub 2048: window layers keep pad256(4096 + 2048) cells")
    check(gp.kv_bytes(g3, 131072, swa_full=True) == 48 * 131072 * per_tok_layer, "gemma3 with --swa-full: every layer keeps the whole context")
    # LAUNCHER-1982: a block count past llama.cpp's LLAMA_MAX_LAYERS (512) is not a model: kv_bytes and ckpt_bytes answer None at once instead of
    # building per-layer lists that long. Each count runs in its own process with a 30 s cap, so a hang fails here instead of holding the machine.
    import subprocess
    for _n, _want in ((10 ** 18, None), (2 ** 63, None), (513, None), (512, "a size")):
        _g = os.path.join(tmp, f"gemma3-{_n}.gguf"); make(_g, "gemma3", 48, 16, 8, 256, window=1024)
        with open(_g, "r+b") as _f:        # the same header with this block count (u64 in place of the u32 48)
            _b = _f.read(); _k = s("gemma3.block_count") + struct.pack("<I", U32) + struct.pack("<I", 48)
            _f.seek(0); _f.write(_b.replace(_k, s("gemma3.block_count") + struct.pack("<I", U64) + struct.pack("<Q", _n)))
        _code = ("import sys; sys.path.insert(0, sys.argv[1]); import gguf_plan as gp\n"
                 "print(gp.kv_bytes(sys.argv[2], 131072), gp.ckpt_bytes(sys.argv[2]), gp.swa_layers('gemma3', lambda k, d=None: d, int(sys.argv[3])) is None)")
        try:
            _r = subprocess.run([sys.executable, "-c", _code, os.path.join(HERE, "planner"), _g, str(_n)], capture_output=True, text=True, timeout=30)
            _out = _r.stdout.split()
            # 512 layers, default pattern 6: layers 5, 11, ..., 509 full (85 x the context), the other 427 keep pad256(1024 x 4 + 512) = 4608 cells
            _ok = len(_out) == 3 and ((_out == ["None", "None", "True"]) if _want is None else
                                      (_out[0] != "None" and float(_out[0]) == 85 * 131072 * per_tok_layer + 427 * 4608 * per_tok_layer and _out[2] == "False"))
            check(_ok, f"LAUNCHER-1982: block_count {_n}: kv_bytes, ckpt_bytes, swa_layers -> {_r.stdout.strip() or _r.stderr.strip()[-160:]} (want {_want or 'None, None, None'})")
        except subprocess.TimeoutExpired:
            check(False, f"LAUNCHER-1982: block_count {_n} still runs past 30 s")
    # LAUNCHER-2023 (Codex review b501df42 #5): a NextN count outside 0..block_count is not a layout. A negative one made blocks - nextn larger than the capped
    # block count (Gemma 3 with a zero window then built per-layer lists that long: -1e6 here is about 8 MB, the header's i32 floor would be 16 GB), one past
    # the blocks a zero or negative size. Every sizing path (plain, MLA, window, zero window, checkpoints, the MTP draft) answers None (the draft 0), in a 30 s
    # process each. -1e6 is far past 512 layers, so the old code answered a size here, not None.
    _mla = [("deepseek2.attention.kv_lora_rank", U32, 512), ("deepseek2.rope.dimension_count", U32, 64)]
    for _arch, _win, _extra in (("gemma3", 0, ()), ("gemma3", 1024, ()), ("llama", None, ()), ("deepseek2", None, _mla)):
        for _nx, _want in ((-1, None), (-10 ** 6, None), (49, None), (1, "a size")):
            _g = os.path.join(tmp, f"nx-{_arch}-{_win}-{_nx}.gguf")
            make(_g, _arch, 48, 16, 8, 256, window=_win, extra=tuple(_extra) + ((f"{_arch}.nextn_predict_layers", I32, _nx),))
            _code = ("import sys; sys.path.insert(0, sys.argv[1]); import gguf_plan as gp\n"
                     "print(gp.kv_bytes(sys.argv[2], 131072), gp.ckpt_bytes(sys.argv[2]), gp.mtp_draft_kv_bytes(sys.argv[2], 131072), gp.kv_is_mla(sys.argv[2]))")
            try:
                _r = subprocess.run([sys.executable, "-c", _code, os.path.join(HERE, "planner"), _g], capture_output=True, text=True, timeout=30)
                _out = _r.stdout.split()
                if _want is None:
                    _ok = len(_out) == 4 and _out[0] == "None" and _out[1] in ("None", "0.0") and _out[2] in ("0", "0.0") and _out[3] == "False"
                else:
                    _ok = len(_out) == 4 and _out[0] != "None" and float(_out[0]) > 0 and _out[3] == str(_arch == "deepseek2")
                check(_ok, f"LAUNCHER-2023: {_arch} window {_win} nextn {_nx}: kv_bytes, ckpt_bytes, mtp_draft_kv_bytes, kv_is_mla -> "
                           f"{_r.stdout.strip() or _r.stderr.strip()[-160:]} (want {_want or 'None, None or 0.0, 0, False'})")
            except subprocess.TimeoutExpired:
                check(False, f"LAUNCHER-2023: {_arch} window {_win} nextn {_nx} still runs past 30 s")
    # LAUNCHER-2023 N2 (critic dc7af1db): ffn_layer_mib takes the same range check: a negative NextN count counted the MTP head's FFN (block 2 here) as a main layer
    _real_ffn_layers = gp.ffn_layers
    try:
        _ffn = {0: 100 * 2**20, 1: 100 * 2**20, 2: 40 * 2**20}
        for _layout, _want in (((_ffn, 3, 1), 100.0), ((_ffn, 3, 0), 80.0), ((_ffn, 3, -1), None), ((_ffn, 3, 4), None)):
            gp.ffn_layers = lambda path, _l=_layout: _l
            _got = gp.ffn_layer_mib("x.gguf")
            check(_got == _want, f"LAUNCHER-2023 N2: ffn_layer_mib with block_count 3, nextn {_layout[2]}: {_got} (want {_want})")
    finally:
        gp.ffn_layers = _real_ffn_layers
    f_full = gp.dense_gpu_fit(g3, 131072, 64 * 2**30, swa_full=True); f_def = gp.dense_gpu_fit(g3, 131072, 64 * 2**30)
    check(f_full and f_def and f_full["kv_gib"] > 4 * f_def["kv_gib"], "dense_gpu_fit passes --swa-full to the KV size")
    # critic b16e4ae9: a stored load sized at another -ub or --swa-full mode is not used for a model with window layers; a plain model's load always is
    rec = {"ub": 512, "np": 4, "swa_full": False}
    check(mc.measured_kv_applies(g3, 131072, ("f16", "f16"), rec, 512, False), "measured load: same -ub and window mode -> used")
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), rec, 2048, False), "measured load at -ub 512 is not used for a -ub 2048 plan of a window model")
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), rec, 512, True), "measured load without --swa-full is not used for a --swa-full plan")
    # critic c355c01f: the plan's own slot count, and records that do not say their window mode
    one = {"ub": 512, "np": 1, "swa_full": False}
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), one, 512, False, 4), "a one-slot load is not used for a four-slot plan of a window model")
    check(mc.measured_kv_applies(g3, 131072, ("f16", "f16"), one, 512, False, 1), "a one-slot load is used for a one-slot plan")
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), {"ub": 512, "np": 4}, 512, False, 4), "a record without swa_full (older) is not used")
    # main 12-19 N2: a user -np N plan is sized with N slots
    ka = gp.dense_gpu_fit(g3, 131072, 64 * 1024 ** 3, n_seq=4); kb = gp.dense_gpu_fit(g3, 131072, 64 * 1024 ** 3, n_seq=2)
    check(ka and kb and kb["kv_gib"] < ka["kv_gib"], f"N2: dense_gpu_fit sizes a -np 2 plan with 2 slots (kv {kb and kb['kv_gib']:.3f} < {ka and ka['kv_gib']:.3f} GiB)")
    _ne = os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
    try:
        check((mc.np_in([]), mc.np_in(["-np", "2"]), mc.np_in(["--parallel", "-1"])) == (4, 2, 4), "N2: np_in: default 4, the user's -np, -1 = 4")
        os.environ["LLAMA_ARG_N_PARALLEL"] = "3"
        check(mc.np_in([]) == 3 and mc.np_in(["-np", "1"]) == 1, "N2: np_in reads LLAMA_ARG_N_PARALLEL, the flag wins")
    finally:
        os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
        if _ne is not None:
            os.environ["LLAMA_ARG_N_PARALLEL"] = _ne
    seen_ns = []
    _mn = mc.measured_need
    _ff = mc.dense_fit_free
    try:
        mc.measured_need = lambda *a_, **k_: seen_ns.append(a_[5] if len(a_) > 5 else k_.get("n_seq")) or None
        mc.dense_fit_free = lambda a_, m_: (64 * 1024 ** 3, 0.0)
        pr = mc.dense_gpu_fit_pair(types.SimpleNamespace(vram="64", gpu_margin=None, ub="auto", plan_ub=None), g3, 131072, None, with_q4=True, n_seq=2)
    finally:
        mc.measured_need = _mn; mc.dense_fit_free = _ff
    check(pr and seen_ns and set(seen_ns) == {2}, f"N2: dense_gpu_fit_pair asks for the record of the plan's own slots ({seen_ns})")
    # critic-2 N1 on 43b774d3: 0.0 free is a reading (nothing fits), None is no reading
    try:
        mc.measured_need = lambda *a_, **k_: None
        mc.dense_fit_free = lambda a_, m_: (0.0, 0.0)
        p0 = mc.dense_gpu_fit_pair(types.SimpleNamespace(vram="64", gpu_margin=None, ub="auto", plan_ub=None), g3, 131072, None, with_q4=True, n_seq=2)
        mc.dense_fit_free = lambda a_, m_: (None, 0.0)
        pn = mc.dense_gpu_fit_pair(types.SimpleNamespace(vram="64", gpu_margin=None, ub="auto", plan_ub=None), g3, 131072, None, with_q4=True, n_seq=2)
    finally:
        mc.measured_need = _mn; mc.dense_fit_free = _ff
    check(p0 is not None and pn is None, f"critic-2 N1 on 43b774d3: dense_gpu_fit_pair plans with 0.0 free and returns None only with no reading ({p0}, {pn})")
    _kb = gp.kv_bytes
    try:
        gp.kv_bytes = lambda *a_, **k_: None          # a layout whose KV size is unknown
        check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), {"ub": 512, "np": 4, "swa_full": False}, 512, False, 4),
              "critic bf6c89db low: an unknown KV size (None on both sides) never matches")
    finally:
        gp.kv_bytes = _kb
    import real_room as _rr
    check(_rr.MEASURE_VERSION >= 2, "the measurement version moved on, so version-1 records are not read")
    check(mc.swa_full_in(["-c", "4096", "--swa-full"]) and not mc.swa_full_in(["-c", "4096"]), "swa_full_in reads --swa-full from the server arguments")
    check(q8 == 8 * 131072 * 8 * 256 * (ek + ev) + 40 * pad(4608) * 8 * 256 * (ek + ev), "gemma3 q8_0: the same cells at q8_0 bytes per value")
    full_would_be = 48 * 131072 * per_tok_layer
    check(got < full_would_be / 4, f"gemma3: the window layers make the cache {full_would_be / got:.1f}x smaller than 48 full layers")
    # the GGUF's integer pattern overrides the default (load_swa_pattern reads the key first)
    g3p = os.path.join(tmp, "gemma-3-p4.gguf"); make(g3p, "gemma3", 48, 16, 8, 256, window=1024, pattern=4, pattern_t=U32)
    check(gp.kv_bytes(g3p, 131072) == 12 * 131072 * per_tok_layer + 36 * pad(4608) * per_tok_layer, "gemma3 with sliding_window_pattern = 4 in the GGUF: 12 full, 36 window")
    # gemma3 with window 0: no sliding window (gemma3.cpp: found_swa && n_swa > 0)
    g30 = os.path.join(tmp, "gemma-3-nowin.gguf"); make(g30, "gemma3", 26, 4, 1, 256, window=0)
    check(gp.kv_bytes(g30, 32768) == 26 * 32768 * 1 * 256 * F16, "gemma3 with sliding_window 0: every layer full")
    # --- Gemma 2: pattern 2 (even layers window), window 4096 ---
    g2 = os.path.join(tmp, "gemma-2-9b.gguf"); make(g2, "gemma2", 42, 16, 8, 256, window=4096)
    check(gp.kv_bytes(g2, 65536) == 21 * 65536 * per_tok_layer + 21 * pad(4096 * 4 + 512) * per_tok_layer, "gemma2 9B 64k: 21 full + 21 window layers of 16896 cells")
    # --- a per-layer pattern array in the GGUF wins over the default (cohere2 here) ---
    arr = [True, True, True, False] * 8
    gx = os.path.join(tmp, "cohere2-arr.gguf"); make(gx, "cohere2", 32, 32, 8, 128, window=4096, pattern=(BOOL, arr), pattern_t=ARR)
    check(gp.kv_bytes(gx, 32768) == 8 * 32768 * 8 * 128 * F16 + 24 * pad(4096 * 4 + 512) * 8 * 128 * F16, "a GGUF per-layer pattern array: 8 full + 24 window layers")
    gxa = os.path.join(tmp, "other-arr.gguf"); make(gxa, "someswa", 32, 32, 8, 128, window=4096, pattern=(BOOL, arr), pattern_t=ARR)
    check(gp.kv_bytes(gxa, 32768) is None, "an architecture not read at the source stays None even with a pattern array (Gemma 4 style KV sharing is not modelled)")
    g4 = os.path.join(tmp, "gemma4-like.gguf"); make(g4, "gemma3", 48, 16, 8, 256, window=1024, extra=[("gemma3.attention.shared_kv_layers", U32, 8)])
    check(gp.kv_bytes(g4, 32768) is None, "shared KV layers in the header: None (not modelled)")
    # --- what stays unknown: an architecture not read at the source, chunked windows (llama4), a too-short array ---
    gu = os.path.join(tmp, "olmo2-swa.gguf"); make(gu, "olmo2", 32, 32, 8, 128, window=4096)
    check(gp.kv_bytes(gu, 32768) is None, "an SWA architecture without a known default pattern and no pattern key: still None (not guessed)")
    gl4 = os.path.join(tmp, "llama4.gguf"); make(gl4, "llama4", 48, 40, 8, 128, window=8192, pattern=4, pattern_t=U32)
    check(gp.kv_bytes(gl4, 32768) is None, "llama4 (chunked attention, not a sliding window): None")
    gs = os.path.join(tmp, "short.gguf"); make(gs, "gemma3", 32, 32, 8, 128, window=4096, pattern=(BOOL, [True] * 10), pattern_t=ARR)
    check(gp.kv_bytes(gs, 32768) is None, "a pattern array shorter than the layer count: None")
    # --- a model without a window is unchanged (the old path) ---
    gn = os.path.join(tmp, "plain.gguf"); make(gn, "llama", 32, 32, 8, 128)
    check(mc.measured_kv_applies(gn, 32768, ("f16", "f16"), rec, 2048, True), "a model without window layers: the stored load holds at any -ub")
    check(gp.kv_bytes(gn, 32768) == 32 * 32768 * 8 * 128 * F16 + 0, "a plain dense model: unchanged (32 layers x ctx)")
    # --- dense_gpu_fit now answers for gemma3 (it returned None before), and the f16 / q8_0 pair differs ---
    f16 = gp.dense_gpu_fit(g3, 131072, 16 * 2**30, False); f8 = gp.dense_gpu_fit(g3, 131072, 16 * 2**30, True)
    check(f16 is not None and f8 is not None and f8["kv_gib"] < f16["kv_gib"], "dense_gpu_fit: a Gemma 3 header gets a fit answer (f16 and q8_0) instead of None")
    # --- the start line (R22) ---
    note = mc.dense_kv_unknown_note(gu, 32768)
    check(bool(note) and "olmo2" in note and "cannot size the KV cache" in note and "-ctk q8_0" in note, "dense_kv_unknown_note: an unmodelled layout gets a start line naming the architecture")
    check(mc.dense_kv_unknown_note(g3, 32768) is None and mc.dense_kv_unknown_note(gn, 32768) is None, "dense_kv_unknown_note: no line when the layout is modelled")
    check(mc.dense_kv_unknown_note(os.path.join(tmp, "missing.gguf"), 32768) is None, "dense_kv_unknown_note: an unreadable file gives no line (no crash)")
    # --- the wiring: kv_stage prints the note when the fit is unknown ---
    src = launcher_src.read_launcher_src()
    i = src.index("def kv_stage(")
    body = src[i:src.index("\ndef ", i + 10)]
    check("if triple is None:" in body and "dense_kv_unknown_note(a.model, ctx)" in body, "kv_stage calls dense_kv_unknown_note when the dense fit is unknown")

print("dense SWA checks", "FAILED: %d" % len(fails) if fails else "passed")
sys.exit(1 if fails else 0)
# ==== end: dense_swa_test ====
# ==== case: kv_plan_fit_test ====
#!/usr/bin/env python3
"""LAUNCHER-1676 (q4kv pair, PC 12-24): your own KV type sizes the engine check and its line, and a first start with a new KV type reuses the compute
buffer of a load measured with another KV type (plus a margin) instead of our larger table.

1. The "nearly fits the GPU" line names the expert layers the command really keeps on the CPU, with q4_0 KV as with f16 (the line used to be sized with f16).
2. planner/load_record.lookup: a stored f16 load gives a q4_0 plan its compute buffer + max(10 %, 128 MiB), labelled; not across engine, flash attention, MTP,
   build, context or -ub; a load with the plan's own KV type wins.
3. The plan row gpu_compute_mib says "measured with KV type f16/f16" through the real launch path."""
import json, os, re, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp
import load_record as lr

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

Q4 = ["-ctk", "q4_0", "-ctv", "q4_0"]

# 1. the nearly-fits line against the command, through the real launch path
tmp = tempfile.mkdtemp()
model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
for vram in ("19", "20"):
    for kv in ([], Q4):
        r = lp.run_case("win", ["--ctx", "65536", "--vram", vram], kv, model, tmp)
        out = r["stdout"] + r["stderr"]
        nf = [l for l in out.splitlines() if "nearly fits the GPU" in l]
        cmd = next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
        n = re.search(r"--n-cpu-moe (\d+)", cmd)
        said = re.search(r"(?:stock llama-server keeps|plain llama.cpp's) (\d+)", nf[0]) if nf else None
        label = f"--vram {vram} {'q4_0' if kv else 'f16'}"
        check(bool(nf) and bool(n) and bool(said), f"1 {label}: a nearly-fits line and a command ({len(nf)} line(s), command {'found' if n else 'missing'})")
        if nf and n and said:
            # LAUNCHER-1728 fix 1: the plugin may keep the long-prompt block's room on top of llama.cpp's placement (the floor line names it, in layers), never more
            fl = re.search(r"floor: .*?layers (\d+) vs (\d+) on the CPU", out)
            room = re.search(r"the long-prompt block's room \((\d+) layers", out)
            k = int(room.group(1)) if room else 0
            ns, nc = int(said.group(1)), int(n.group(1))
            check(bool(fl) and int(fl.group(2)) == ns and int(fl.group(1)) == nc and ns <= nc <= ns + k and (nc == ns or k > 0),
                  f"1 {label}: the line's stock count {ns} = the floor line's; the command's --n-cpu-moe {nc} is that plus at most the block's room ({k} layers)")

# 2. lookup with a stored load of another KV type
def store(entries):
    d = tempfile.mkdtemp()
    data = {"schema": lr.SCHEMA, **{k: {} for k in lr.KINDS}}
    for key, e in entries:
        data["buffers"][lr._key(*key)] = e
    with open(lr.store_path(d), "w", encoding="utf-8") as f:
        json.dump(data, f)
    return d

F16 = ("pc", "b1", "m", 65536, 2048, "f16/f16")
E = {"compute_mib": 632.0, "context_mib": 1222.0, "engine": "stock", "mtp": False, "fa": "on", "at": "2026-12-24T12:43"}
def look(d, kv="q4_0", engine="stock", fa="on", mtp=False, build="b1", ctx=65536, ub=2048):
    return lr.lookup(d, "pc", build, "m", ctx, ub, kv, engine, mtp, fa=fa)

d = store([(F16, E)])
m = look(d)
check(m.get("compute_mib") == 632.0 + 128.0, f"2 q4_0 plan, f16 load: compute 632 + 128 MiB margin (got {m.get('compute_mib')})")
check((m.get("compute_from_kv") or {}).get("kv") == "f16/f16", f"2 the source is labelled f16/f16 ({m.get('compute_from_kv')})")
check("context_mib" not in m, "2 the KV cache size is NOT taken from another KV type")
check(lr.kv_other_margin(5000) == 500.0, "2 margin is 10 % above 1280 MiB")
for what, kw in (("engine", {"engine": "plugin"}), ("flash attention", {"fa": "off"}), ("MTP", {"mtp": True}), ("build", {"build": "b2"}),
                 ("context", {"ctx": 32768}), ("micro-batch", {"ub": 4096}), ("no fa given", {"fa": None})):
    check("compute_mib" not in look(d, **kw), f"2 not reused across {what}")
d2 = store([(F16, E), (("pc", "b1", "m", 65536, 2048, "q4_0/q4_0"), dict(E, compute_mib=700.0))])
m2 = look(d2)
check(m2.get("compute_mib") == 700.0 and "compute_from_kv" not in m2, f"2 a load with the plan's own KV type wins ({m2.get('compute_mib')})")
check(look(d, kv=False).get("compute_mib") == 632.0, "2 the f16 plan still reads its own load")

# 3. the plan row through measured_loads -> tune
import gguf_plan
inp = {"non_expert_mib": 1597.0, "buffers": {2048: {"compute_mib": 760.0, "from_kv": {"kv": "f16/f16", "at": "2026-12-24T12:43", "raw_mib": 632.0, "margin_mib": 128.0}}}}
t = gguf_plan.tune(model, 65536, free=19 * 2**30, kv_q8="q4_0", want_cache=False, plugin=False, ub=2048, measured=inp)
txt = json.dumps(t, default=str)
check("measured with KV type f16/f16" in txt, "3 the gpu_compute_mib row says 'measured with KV type f16/f16'")

print("\nkv_plan_fit_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: kv_plan_fit_test ====
