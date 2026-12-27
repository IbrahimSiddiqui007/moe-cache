#!/usr/bin/env python3
"""bin/moe_cache_cwdguard.py (Codex review cfc5c2fa #3, critic N1/N3): which current folders are refused for a llama.cpp child, and the wiring at every start.
   python3 tests/cwd_guard_test.py"""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_cwdguard as g  # noqa: E402

FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


def folder(root, name, files):
    d = os.path.join(root, name)
    os.makedirs(d)
    for f in files:
        open(os.path.join(d, f), "w").close()
    return d


with tempfile.TemporaryDirectory() as root:
    srv = os.path.join(folder(root, "srv", ["llama-server"]), "llama-server")
    kit = folder(root, "kit", ["ggml-moe-cache-api2.dll", "ggml-moe-cache-api3.dll", "ggml-moe-cache-api4.dll", "ggml-base.dll", "README_WINDOWS.txt"])
    build = folder(root, "build", ["libggml-moe-cache.so", "libggml-base.so.0", "libggml.so", "libllama.so"])
    cuda_w = folder(root, "cuda_w", ["ggml-cuda.dll", "model.gguf"])
    cpu_l = folder(root, "cpu_l", ["libggml-cpu-x64.so", "libggml-vulkan.so"])
    plain = folder(root, "plain", ["config.json", "model.safetensors", "ggml-notes.txt", "libggml-cudax.txt"])
    check(g.cwd_backend_libs(srv, kit, windows=True) == [], "N1: the Windows kit top folder (ggml-moe-cache-api*.dll, ggml-base.dll) is not refused")
    check(g.cwd_backend_libs(srv, build, windows=False) == [], "N1: a Linux build folder (libggml-moe-cache.so, libggml-base.so.0) is not refused")
    check(g.cwd_backend_libs(srv, cuda_w, windows=True) == ["ggml-cuda.dll"], "N1: a folder with ggml-cuda.dll is refused on Windows")
    check(g.cwd_backend_libs(srv, cpu_l, windows=False) == ["libggml-cpu-x64.so", "libggml-vulkan.so"], "N1: libggml-cpu-x64.so and libggml-vulkan.so are refused on Linux")
    check(g.cwd_backend_libs(srv, cpu_l, windows=True) == [] and g.cwd_backend_libs(srv, cuda_w, windows=False) == [], "N1: the prefix and the extension are the OS's own (ggml scans only those)")
    check(g.cwd_backend_libs(srv, plain, windows=False) == [] and g.cwd_backend_libs(srv, plain, windows=True) == [], "N1: names that only look similar are not backends")
    srv_dir = os.path.dirname(srv)
    open(os.path.join(srv_dir, "libggml-cpu-x64.so"), "w").close()
    check(g.cwd_backend_libs(srv, srv_dir, windows=False) == [], "N1: the server's own folder is never refused")
    try:
        g.refuse_cwd_backends(srv, cpu_l, windows=False)
        check(False, "refuse_cwd_backends stops a start from a folder with a backend")
    except SystemExit as e:
        check("libggml-cpu-x64.so" in str(e) and "nothing was started" in str(e), "refuse_cwd_backends stops with one plain line naming the file")
    g.refuse_cwd_backends(srv, kit, windows=True)
    check(True, "refuse_cwd_backends lets the kit folder through")

# N3: every start of a llama.cpp child goes through the guard (or starts in the tool's own folder when it takes no path)
def src(n):
    return open(os.path.join(HERE, "bin", n), encoding="utf-8").read()

for fn, needle in [("mcinc_loadrec.py", "refuse_cwd_backends(cmd[0])"), ("mcinc_argenv.py", "refuse_cwd_backends(cmd[0])"),
                   ("moe_cache_subcmds.py", "_mc.refuse_cwd_backends(cmd[0])"), ("moe_cache_approx.py", "refuse_cwd_backends(cmd[0])")]:
    n = len(re.findall(re.escape(needle), src(fn)))
    want = 3 if fn == "moe_cache_subcmds.py" else 1
    check(n == want, f"N3: {fn} has the guard before each of its {want} server / tool start(s) (found {n})")
for fn, needles in [("moe_cache_ui.py", 2), ("moe_cache_bench.py", 2), ("mcinc_lsbuild.py", 2), ("mcinc_sysinfo.py", 2)]:
    n = len(re.findall(r"cwd=os\.path\.dirname\(os\.path\.abspath\(", src(fn)))
    check(n >= needles, f"N3: {fn} runs its --help / --version / --list-devices probes in the tool's own folder ({n} of {needles})")

print("FAIL: %d" % len(FAILS) if FAILS else "all ok")
sys.exit(1 if FAILS else 0)
