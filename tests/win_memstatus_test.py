#!/usr/bin/env python3
"""CLEANUP-1087: the Windows memory query lives once per module (bin/moe_cache.py, bin/moe_cache_record.py) instead of five copies. This fakes ctypes.windll so
the shared helper runs on Linux: the fields it reads, the failure path and the callers' return shapes are checked.
   python3 tests/win_memstatus_test.py"""
import ctypes, os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc            # noqa: E402
import moe_cache_record as rec    # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GiB = 2**30
def fake_windll(ok=True):
    def gmse(ref):
        m = ref._obj
        assert m.dwLength == ctypes.sizeof(m), "dwLength must be set before the call"
        m.ullTotalPhys, m.ullAvailPhys, m.ullTotalPageFile, m.ullAvailPageFile = 32 * GiB, 20 * GiB, 48 * GiB, 30 * GiB
        return 1 if ok else 0
    return types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=gmse))

had = hasattr(ctypes, "windll"); old = getattr(ctypes, "windll", None); old_w = mc.WINDOWS
try:
    ctypes.windll = fake_windll(True); mc.WINDOWS = True
    check(mc.win_memory() == (32.0 * GiB, 20.0 * GiB), "win_memory: (total, available) physical")
    check(mc.win_commit() == (48.0 * GiB, 30.0 * GiB), "win_commit: (commit limit, commit free)")
    wp = rec.WindowsProbe.__new__(rec.WindowsProbe)
    check(wp.mem() == {"total": 32 * GiB, "available": 20 * GiB} and wp.commit_free() == 30 * GiB, "record: WindowsProbe.mem() and commit_free()")
    ctypes.windll = fake_windll(False)
    check(mc.win_memory() == (None, None) and mc.win_commit() == (None, None), "a failed call gives (None, None)")
    check(wp.mem() == {"total": None, "available": None} and wp.commit_free() is None, "record: a failed call gives None figures")
    mc.WINDOWS = False
    check(mc.win_memory() == (None, None) and mc.win_commit() == (None, None), "off Windows: (None, None)")
    check(not hasattr(mc, "vram_for_commit"), "vram_for_commit (unused) is gone")
finally:
    mc.WINDOWS = old_w
    if had: ctypes.windll = old
    else: del ctypes.windll
sys.exit(1 if fails else 0)
