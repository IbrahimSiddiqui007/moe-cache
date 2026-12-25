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
pk.disk_kind = lambda p: None
os.remove(os.path.join(tmp, "drive-kind.json"))
calls.clear()
pk.disk_kind = lambda p: calls.append(p) or None
os.remove(os.path.join(tmp, "drive-kind.json"))
check(mc.cached_disk_kind(f) is None and mc.cached_disk_kind(f) is None and len(calls) == 1, "cached_disk_kind: an unknown answer is kept too (PowerShell asked once)")
sys.exit(1 if fails else 0)
