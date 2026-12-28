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


PIN_ONLY = os.environ.get("CWD_GUARD_PIN_ONLY") == "1"       # the release workflow's Windows step: only the pinned-list comparison
with tempfile.TemporaryDirectory() as root:
    if not PIN_ONLY:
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

# R2: a bare name is looked up on the PATH, not exempted; not found = not exempt. R3: a symlinked server file is exempt in its real folder
        real_dir = folder(root, "real", ["llama-diffusion-cli", "libggml-cpu-x64.so"])
        other = folder(root, "other", ["libggml-cpu-x64.so"])
        WIN = os.name == "nt"
        CLI = "llama-diffusion-cli" + (".exe" if WIN else "")       # shutil.which finds an extensionless file only on POSIX
        pathdir = folder(root, "pathdir", [CLI, "libggml-cpu-x64.so" if not WIN else "ggml-cpu-x64.dll"])
        old_path = os.environ.get("PATH", "")
        os.chmod(os.path.join(pathdir, CLI), 0o755)
        os.environ["PATH"] = pathdir + os.pathsep + old_path
        try:
            check(g.cwd_backend_libs("llama-diffusion-cli", other, windows=False) == ["libggml-cpu-x64.so"], "R2: a bare name found on the PATH is NOT exempt in a folder that holds a backend (the old code exempted every bare name)")
            check(g.cwd_backend_libs("llama-diffusion-cli", pathdir, windows=WIN) == [], "R2: a bare name found on the PATH, cwd = the folder it was found in (which holds a backend file): exempt")
            check(g.cwd_backend_libs("no-such-program-xyz", other, windows=False) == ["libggml-cpu-x64.so"], "R2: a bare name that cannot be found is not exempt")
        finally:
            os.environ["PATH"] = old_path
        link = os.path.join(folder(root, "binlink", []), "llama-server")
        try:
            os.symlink(os.path.join(real_dir, "llama-diffusion-cli"), link)
        except OSError:
            link = None        # Windows without the symlink privilege
            print("skip the symlink rows (no privilege)")
        if link:
            check(g.cwd_backend_libs(link, real_dir, windows=False) == [], "R3: a server reached through a symlinked file is exempt in the real folder")
            check(g.cwd_backend_libs(link, other, windows=False) == ["libggml-cpu-x64.so"], "R3: and not exempt elsewhere")
        os.environ["PATH"] = pathdir + os.pathsep + old_path
        try:
            check(os.path.realpath(g.tool_dir("llama-diffusion-cli")) == os.path.realpath(pathdir), "probes: a bare tool name starts in the folder the PATH finds it in, not in the current folder")
            check(g.tool_dir("no-such-program-xyz") == os.path.abspath("."), "probes: a name that cannot be found falls back to the current folder only to fail there (no program is started)")
            if link:
                check(g.tool_dir(link) == os.path.dirname(link), "probes: a path is its own folder")
        finally:
            os.environ["PATH"] = old_path
        zd = folder(root, "zd", ["libggml-zdnn.so", "libggml-hrx-x.so"])
        check(g.cwd_backend_libs(srv, zd, windows=False) == ["libggml-hrx-x.so", "libggml-zdnn.so"], "R1: zdnn and hrx backends are refused")

# P2: a relative --llama-server from another folder: the probes start the resolved program (POSIX resolves a relative program against the CHILD's folder)
if os.name != "nt" and not PIN_ONLY:
    import subprocess
    with tempfile.TemporaryDirectory() as r2:
        b = os.path.join(r2, "build", "bin")
        os.makedirs(b)
        ls_ = os.path.join(b, "llama-server")
        open(ls_, "w").write("#!/bin/sh\necho version-ok\n")
        os.chmod(ls_, 0o755)
        old = os.getcwd()
        old_vc = os.environ.get("MOE_CACHE_LS_VERSION_CACHE")
        os.environ["MOE_CACHE_LS_VERSION_CACHE"] = "0"        # never write the real ~/.cache
        os.chdir(r2)
        try:
            rel = os.path.join("build", "bin", "llama-server")
            out = subprocess.run([g.probe_prog(rel), "--version"], capture_output=True, text=True, cwd=g.tool_dir(rel)).stdout
            check(out.strip() == "version-ok" and os.path.isabs(g.probe_prog(rel)), "P2: a relative --llama-server path: the probe starts the absolute program and runs in its folder")
            sys.path.insert(0, os.path.join(HERE, "bin"))
            import moe_cache as mc
            mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
            check("version-ok" in (mc.ls_version_text(rel) or ""), "P2: ls_version_text with a relative path returns the text (not '')")
        finally:
            os.chdir(old)
            if old_vc is None:
                os.environ.pop("MOE_CACHE_LS_VERSION_CACHE", None)
            else:
                os.environ["MOE_CACHE_LS_VERSION_CACHE"] = old_vc

if not PIN_ONLY:
    # I1: on-demand saves --llama-server as an absolute path
    import moe_cache_on_demand as od
    check(od.absolute_llama_server(["--llama-server", "build/bin/llama-server", "-c", "4096"], "/abs/x/llama-server") == ["--llama-server", "/abs/x/llama-server", "-c", "4096"]
      and od.absolute_llama_server(["--llama-server", "a", "--llama-server", "b"], "/abs/x/ls") == ["--llama-server", "a", "--llama-server", "/abs/x/ls"]
      and od.last_llama_server_arg(["--llama-server", "a", "--llama-server=b"]) == "b" and od.last_llama_server_arg(["-c", "1"]) is None
          and od.absolute_llama_server(["--llama-server=./ls", "-c", "1"], "/abs/x/llama-server") == ["--llama-server=/abs/x/llama-server", "-c", "1"]
          and od.absolute_llama_server(["-c", "1"], "/abs/x/llama-server") == ["-c", "1"], "I1: on-demand saves a relative --llama-server (either spelling) as the absolute path found; other args are untouched")


# R1: the list is the pinned tree's (CI: LLAMA_SRC=llama.cpp, the checkout of the pin)
pin = os.environ.get("LLAMA_SRC")
if pin:
    reg = open(os.path.join(pin, "ggml", "src", "ggml-backend-reg.cpp"), encoding="utf-8").read()
    names = set(re.findall(r'ggml_backend_load_best\("([a-z0-9_]+)"', reg))
    check(names and names == set(g.BACKENDS), f"R1: BACKENDS is exactly the backends the pinned tree loads (pin {sorted(names)} vs ours {sorted(g.BACKENDS)})")
else:
    print("skip the pinned-tree check of BACKENDS (set LLAMA_SRC=<llama.cpp checkout>)")

# N3: every start of a llama.cpp child goes through the guard (or starts in the tool's own folder when it takes no path)
def src(n):
    return open(os.path.join(HERE, "bin", n), encoding="utf-8").read()

for fn, needle in [("mcinc_loadrec.py", "refuse_cwd_backends(cmd[0])"), ("mcinc_argenv.py", "refuse_cwd_backends(cmd[0])"),
                   ("moe_cache_subcmds.py", "_mc.refuse_cwd_backends(cmd[0])"), ("moe_cache_approx.py", "refuse_cwd_backends(cmd[0])")]:
    n = len(re.findall(re.escape(needle), src(fn)))
    want = 3 if fn == "moe_cache_subcmds.py" else 1
    check(n == want, f"N3: {fn} has the guard before each of its {want} server / tool start(s) (found {n})")
for fn, needles in [("moe_cache_ui.py", 2), ("moe_cache_bench.py", 2), ("mcinc_lsbuild.py", 2), ("mcinc_sysinfo.py", 2)]:
    n = len(re.findall(r"cwd=(_cwdguard\.)?tool_dir\(", src(fn)))
    check(n >= needles, f"N3: {fn} runs its --help / --version / --list-devices probes in the tool's own folder, resolved as the OS will ({n} of {needles})")
    check("cwd=os.path.dirname(os.path.abspath(" not in src(fn), f"N3: {fn} has no probe left that treats a bare name as living in the current folder")

print("FAIL: %d" % len(FAILS) if FAILS else "all ok")
sys.exit(1 if FAILS else 0)
