#!/usr/bin/env python3
"""LAUNCHER-1758 (critic F5): the Windows half of the drive-figure fixes, on the windows CI runner: GetDriveTypeW on the system drive, the kind cache with a fake disk_kind."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin"))
import moe_cache as mc
import moe_cache_pick as pk

fails = []
def check(c, m):
    print(("  ok   " if c else "  FAIL ") + m)
    if not c:
        fails.append(m)

if not mc.WINDOWS:
    print("not Windows: nothing to check")
    sys.exit(0)
import ctypes
root = os.path.splitdrive(os.path.abspath(sys.executable))[0] + "\\"
check(ctypes.windll.kernel32.GetDriveTypeW(root) == 3, f"GetDriveTypeW({root!r}) is DRIVE_FIXED (3)")
check(mc._win_remote(sys.executable) is None, "_win_remote: the system drive is not a share or a RAM disk")
tmp = tempfile.mkdtemp(prefix="moe-dk-")
mc.CACHE_DIR = tmp
calls = []
pk.disk_kind = lambda p: calls.append(p) or "HDD"
f = os.path.abspath(sys.executable)
check(mc.cached_disk_kind(f) == "HDD" and mc.cached_disk_kind(f) == "HDD" and len(calls) == 1, "cached_disk_kind: asked once, then kept")
calls.clear()
pk.disk_kind = lambda p: calls.append(p) or None
os.remove(os.path.join(tmp, "drive-kind.json"))
check(mc.cached_disk_kind(f) is None and mc.cached_disk_kind(f) is None and len(calls) == 1, "cached_disk_kind: an unknown answer is kept too (PowerShell asked once)")
# the cache folder cannot be made: the kind found is still returned (critic 7b5a8538 L7)
import shutil
shutil.rmtree(tmp, ignore_errors=True)
mc.CACHE_DIR = os.path.join(tmp, "x")
pk.disk_kind = lambda p: "HDD"
_mk = os.makedirs
def _boom(*a, **k): raise OSError("read-only")
os.makedirs = _boom
try:
    check(mc.cached_disk_kind(f) == "HDD", "cached_disk_kind: the cache folder cannot be made: the kind is still returned")
finally:
    os.makedirs = _mk
sys.exit(1 if fails else 0)
