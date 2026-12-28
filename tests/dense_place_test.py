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
check('else "llama.cpp\'s --fit") if dense and not cpu_only and "-ngl" not in cmd else False)' in body, "command_stage sets DENSE_PLACEMENT_WATCH for a dense plan without -ngl only")
check('else "this plan (-ngl 999, the output head in host RAM; --fit off)" if head_ngl else False)' in body, "LAUNCHER-1916: the head plan's own -ngl 999 keeps the read-back, worded as this plan's")
check("your -ot turned --fit off" in body, "LAUNCHER-1916: with your own -ot the watch names llama.cpp's default placement, not --fit (llama.cpp refuses to fit beside a tensor override)")
check(mc.dense_placement_line(LINES, "llama.cpp's default placement (your -ot turned --fit off)").startswith("moe-cache: llama.cpp's default placement (your -ot turned --fit off) placed"),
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
