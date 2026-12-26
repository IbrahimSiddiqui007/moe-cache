#!/usr/bin/env python3
"""LAUNCHER-1752: `llama-server --version` is kept on disk per (path, size, mtime_ns) (bin/moe_cache.py ls_version_text), so a launch does not spawn
llama-server for it when the binary has not changed. Checks: the second ask reads the file (no spawn); a changed binary (size or mtime) is asked
again; a failed or empty run is not kept; MOE_CACHE_LS_VERSION_CACHE=0 always asks; a broken cache file is ignored; ls_build gives the same answer
from the cache as from the spawn. No llama-server needed.   python3 tests/ls_version_cache_test.py"""
import os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


VER = "version: 1.1.0-dev (build 13565, commit 223a76a1f)\nbuilt with cc\n"
calls = []
state = {"rc": 0, "out": VER}


def fake_run(cmd, *a, **k):
    calls.append(list(cmd))
    return types.SimpleNamespace(returncode=state["rc"], stdout=state["out"], stderr="")


real_run, real_cache = mc.subprocess.run, mc.CACHE_DIR
saved_env = os.environ.get("MOE_CACHE_LS_VERSION_CACHE")
os.environ.pop("MOE_CACHE_LS_VERSION_CACHE", None)
with tempfile.TemporaryDirectory() as d:
    mc.CACHE_DIR = os.path.join(d, "cache")
    mc.subprocess.run = fake_run
    ls = os.path.join(d, "llama-server")
    open(ls, "w").write("x")
    try:
        t1 = mc.ls_version_text(ls)
        t2 = mc.ls_version_text(ls)
        check(t1 == VER and t2 == VER and len(calls) == 1, f"the second ask reads the cache file (spawns: {len(calls)})")
        b_cached = mc.ls_build(ls)
        os.environ["MOE_CACHE_LS_VERSION_CACHE"] = "0"
        n = len(calls)
        b_spawn = mc.ls_build(ls)
        check(len(calls) == n + 1 and b_cached == b_spawn == 13565, f"ls_build from the cache = from a spawn ({b_cached} / {b_spawn})")
        mc.ls_version_text(ls)
        check(len(calls) == n + 2, "MOE_CACHE_LS_VERSION_CACHE=0 asks every time")
        del os.environ["MOE_CACHE_LS_VERSION_CACHE"]
        open(ls, "a").write("y")                      # rebuilt: new size
        n = len(calls)
        mc.ls_version_text(ls)
        check(len(calls) == n + 1, "a changed size asks again")
        st = os.stat(ls)
        os.utime(ls, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))      # replaced with the same size: new mtime
        mc.ls_version_text(ls)
        check(len(calls) == n + 2, "a changed mtime asks again")
        st = os.stat(ls)
        open(ls, "a").write("w")                      # critic 76048f4a N1: a bigger file with its old mtime put back is still a new binary
        os.utime(ls, ns=(st.st_atime_ns, st.st_mtime_ns))
        mc.ls_version_text(ls)
        check(len(calls) == n + 3, "a changed size with the same mtime asks again")
        ls2 = os.path.join(d, "llama-server-2")
        open(ls2, "w").write("z")
        state.update(rc=1, out="error: boom\n")
        n = len(calls)
        mc.ls_version_text(ls2)
        mc.ls_version_text(ls2)
        check(len(calls) == n + 2, "a failed run is not kept")
        state.update(rc=0, out="")
        mc.ls_version_text(ls2)
        mc.ls_version_text(ls2)
        check(len(calls) == n + 4, "an empty run is not kept")
        state.update(rc=0, out=VER)
        open(os.path.join(mc.CACHE_DIR, "ls_version_v1.json"), "w").write("{not json")
        n = len(calls)
        t = mc.ls_version_text(ls)
        check(t == VER and len(calls) == n + 1, "a broken cache file is ignored and rewritten")
        check(mc.ls_version_text(ls) == VER and len(calls) == n + 1, "the rewritten file is read")
        for i in range(mc.LS_VERSION_CACHE_MAX + 5):
            p = os.path.join(d, f"ls{i}")
            open(p, "w").write("q")
            mc.ls_version_text(p)
        import json
        check(len(json.load(open(os.path.join(mc.CACHE_DIR, "ls_version_v1.json")))) == mc.LS_VERSION_CACHE_MAX, "the file keeps at most LS_VERSION_CACHE_MAX entries")
        check(not [f for f in os.listdir(mc.CACHE_DIR) if f.endswith(".tmp")], "no temp file left behind")
    finally:
        mc.subprocess.run, mc.CACHE_DIR = real_run, real_cache
        if saved_env is None:
            os.environ.pop("MOE_CACHE_LS_VERSION_CACHE", None)
        else:
            os.environ["MOE_CACHE_LS_VERSION_CACHE"] = saved_env
print(f"{'FAIL' if fails else 'PASS'}: ls_version_cache_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
