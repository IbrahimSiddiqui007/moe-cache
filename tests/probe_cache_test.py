#!/usr/bin/env python3
"""PACKAGING-027: `llama-server --help` and `ldd` are not asked again on every launch. No llama-server is started: a fake runner counts the calls.
   python3 tests/probe_cache_test.py"""
import os, sys, tempfile, time, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-probe-test-")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

mc.CACHE_DIR = os.path.join(TMP, "cache")
# critic fda6e34e L5: hermetic. The launcher reads llama-server's config.ini, the HF cache and the LLAMA_ARG_* variables: none of the real ones may reach this test, on Linux or on Windows
for _k in [k for k in os.environ if k.startswith(("LLAMA_ARG_", "LLAMA_"))] + ["HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"]:
    os.environ.pop(_k, None)
for _k in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME", "PROGRAMDATA"):
    os.environ[_k] = os.path.join(TMP, "home-" + _k.lower())
mc.LLAMA_SYSTEM_CONFIG = os.path.join(TMP, "no-system-config.ini")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

calls = []
def runner(text):
    def run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=text, stderr="")
    return run

HELP_PAD = "usage: llama-server [options]\n  -c, --ctx-size N  size of the prompt context\n" + ("  --flag-pad " + "x" * 160 + "\n")
ls = os.path.join(TMP, "llama-server")
open(ls, "w").write("x")
h1 = HELP_PAD + "--cache-ram N\n"
a = mc.ls_help(ls, runner(h1))
b = mc.ls_help(ls, runner("SHOULD NOT RUN"))
check(a == b == h1 and len(calls) == 1, "the second ask is answered from the cache file; llama-server ran once")
check(os.path.isfile(os.path.join(mc.CACHE_DIR, mc.PROBE_CACHE_NAME)), "the answer is in probe-cache.json")

# the binary changes: asked again
os.utime(ls, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
c = mc.ls_help(ls, runner(HELP_PAD + "--cache-ram N\n--spec-type draft-mtp\n"))
check("draft-mtp" in c and len(calls) == 2, "a new build of llama-server (changed file time) is asked again")

# a ggml library next to it changes: asked again
lib = os.path.join(TMP, "libggml-base.so")
open(lib, "w").write("1")
mc.ls_help(ls, runner(HELP_PAD + "v1"))            # fingerprint now includes the library
n = len(calls)
mc.ls_help(ls, runner("ignored"))
check(len(calls) == n, "with the library present the answer is cached again")
os.utime(lib, ns=(time.time_ns(), time.time_ns() + 9_000_000_000))
mc.ls_help(ls, runner(HELP_PAD + "v2"))
check(len(calls) == n + 1, "a changed ggml library next to llama-server invalidates the answer")

# a fake path is never cached
mc.ls_help(os.path.join(TMP, "nothing-here"), runner("fake"))
mc.ls_help(os.path.join(TMP, "nothing-here"), runner("fake"))
check(calls[-1] == [os.path.join(TMP, "nothing-here"), "--help"] and sum(1 for c in calls if c[0].endswith("nothing-here")) == 2, "a llama-server that does not exist is not cached")

# a broken or unwritable cache file does not stop a launch
open(os.path.join(mc.CACHE_DIR, mc.PROBE_CACHE_NAME), "w").write("{not json")
n = len(calls)
check(mc.ls_help(ls, runner("fresh")) in ("fresh", "v2") and len(calls) == n + 1, "a damaged cache file is ignored and rewritten")
mc.CACHE_DIR = os.path.join(TMP, "file-not-folder"); open(mc.CACHE_DIR, "w").write("x")
try:
    mc.ls_help(ls, runner("fresh2")); ok = True
except Exception as e:
    ok = False
check(ok, "a cache folder that cannot be created does not raise")

# the cache keeps at most PROBE_CACHE_KEEP binaries
mc.CACHE_DIR = os.path.join(TMP, "cache2")
for i in range(mc.PROBE_CACHE_KEEP + 3):
    p = os.path.join(TMP, f"ls{i}"); open(p, "w").write(str(i))
    mc.ls_help(p, runner(HELP_PAD + f"h{i}"))
import json
check(len(json.load(open(os.path.join(mc.CACHE_DIR, mc.PROBE_CACHE_NAME)))) == mc.PROBE_CACHE_KEEP, f"the file keeps the newest {mc.PROBE_CACHE_KEEP} binaries only")
# LAUNCHER-1615: tiny stub strings (e.g. '--fit-target ') are never cached or trusted from disk, and a stub run= never writes DEFAULT_CACHE_DIR
ls_stub = os.path.join(TMP, "llama-server-stub"); open(ls_stub, "w").write("stub")
n_stub = len(calls)
mc.ls_help(ls_stub, runner("--fit-target "))
mc.ls_help(ls_stub, runner("--fit-target "))
check(len(calls) - n_stub == 2, "LAUNCHER-1615: tiny stub help ('--fit-target ') is never cached on disk")
saved_def = mc.DEFAULT_CACHE_DIR
try:
    def_dir = os.path.join(TMP, "default-cache")
    mc.CACHE_DIR = mc.DEFAULT_CACHE_DIR = def_dir
    mc.ls_help(ls_stub, runner(HELP_PAD + "--fit-target N\n"))
    check(not os.path.exists(os.path.join(def_dir, mc.PROBE_CACHE_NAME)), "LAUNCHER-1615: a stub run= never writes into DEFAULT_CACHE_DIR")
finally:
    mc.DEFAULT_CACHE_DIR = saved_def
    mc.CACHE_DIR = os.path.join(TMP, "cache2")

# critic F1 on 0fec64fd: the launcher's own calls pass Machine().run; with the default cache folder they must use the file (one --help start for two asks)
saved_def, saved_sub = mc.DEFAULT_CACHE_DIR, mc.subprocess.run
try:
    def_dir = os.path.join(TMP, "default-cache-machine")
    mc.CACHE_DIR = mc.DEFAULT_CACHE_DIR = def_dir
    starts = []
    mc.subprocess.run = lambda cmd, **kw: (starts.append(cmd), types.SimpleNamespace(returncode=0, stdout=HELP_PAD + "--cache-ram N\n", stderr=""))[1]
    ls_m = os.path.join(TMP, "llama-server-machine"); open(ls_m, "w").write("m")
    mach = mc.Machine()
    h_a = mc.ls_help(ls_m, mach.run)
    h_b = mc.ls_help(ls_m, mach.run)
    n_help = sum(1 for c in starts if c[-1:] == ["--help"])
    check(h_a == h_b and "--cache-ram" in h_a and n_help == 1 and os.path.isfile(os.path.join(def_dir, mc.PROBE_CACHE_NAME)),
          f"critic F1: two asks with Machine().run and the default cache folder start llama-server --help once ({n_help}) and write probe-cache.json")
finally:
    mc.subprocess.run = saved_sub
    mc.DEFAULT_CACHE_DIR = saved_def
    mc.CACHE_DIR = os.path.join(TMP, "cache2")

# ldd: one call for several asks inside the memo time (Linux only: Windows has no ldd)
if os.name != "nt":
    import subprocess
    seen = []
    real = subprocess.run
    subprocess.run = lambda cmd, **kw: (seen.append(cmd), types.SimpleNamespace(stdout="libggml-base.so => /x/libggml-base.so.0.27.0 (0x1)\n"))[1]
    try:
        mc._LDD_MEMO.clear()
        outs = [mc.ldd(ls) for _ in range(3)]
        check(len(seen) == 1 and outs[0] == outs[2], "ldd runs once for three asks")
        mc._LDD_MEMO[mc.which(ls)] = (time.time() - mc.LDD_MEMO_SECONDS - 1, "old")
        mc.ldd(ls)
        check(len(seen) == 2, "after the memo time ldd runs again (a long-lived control page)")
    finally:
        subprocess.run = real
# critic 0c0c8e32: a failed `--help` (non-zero exit, partial output) is used now but never remembered
ls2 = os.path.join(TMP, "llama-server-bad")
open(ls2, "w").write("y")
n0 = len(calls)
def bad_run(cmd, **kw):
    calls.append(cmd)
    return types.SimpleNamespace(returncode=139, stdout="--cache-ram N\n(partial", stderr="crash")
x1 = mc.ls_help(ls2, bad_run)
x2 = mc.ls_help(ls2, bad_run)
check(x1 == "--cache-ram N\n(partial" and len(calls) - n0 == 2, "a failed help is not cached: the second ask runs llama-server again")
# critic 86226883 L1: the partial output of a failed help carries no decision: not even "draft-mtp" in its text
bad_run2 = lambda cmd, **kw: types.SimpleNamespace(returncode=139, stdout="--spec-type draft-mtp\n", stderr="")
h = mc.ls_help(ls2, bad_run2)
class _M: run = staticmethod(bad_run2)
check("draft-mtp" not in h and mc.mtp_head_always_loaded(ls2, _M) is True and mc.mtp_layer_skipped(ls2, [], _M) is False, "a failed help: head counted as loaded (safe side), layer not claimed skipped")
good = lambda cmd, **kw: types.SimpleNamespace(returncode=0, stdout="--spec-type draft-mtp\n", stderr="")
ls3 = os.path.join(TMP, "llama-server-good"); open(ls3, "w").write("z")
class _G: run = staticmethod(good)
check(mc.mtp_head_always_loaded(ls3, _G) is False and mc.mtp_layer_skipped(ls3, [], _G) is True, "a good help: unchanged answers")
# critic 86226883 L2: env-only MTP is MTP for the dense-fit guard, and the env + flag warning says they add up
os.environ["LLAMA_ARG_SPEC_TYPE"] = "draft-mtp"
try:
    check(mc.mtp_layer_skipped(ls3, [], _G) is False, "env-only draft-mtp: the dense fit does not skip the layer")
    ln = mc.llama_arg_env_lines(["llama-server", "--spec-type", "ngram-simple"])
    check(ln and "adds the two lists together" in ln[0] and "NOT used" not in ln[0], "the env + flag line says both are used")
finally:
    del os.environ["LLAMA_ARG_SPEC_TYPE"]
sys.exit(1 if fails else 0)
