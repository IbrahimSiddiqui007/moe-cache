#!/usr/bin/env python3
"""LAUNCHER-1758 (critic F5): the wiring of the `check` "drive speed" line: a normal figure, a slow one, a figure above any drive, a network share (no 4 s read at all).
Stub drive_read_speed; no real drive, model or llama-server.   python3 tests/drive_check_test.py"""
import contextlib, io, os, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TMP = tempfile.mkdtemp(prefix="moe-drive-check-")
def s(x): return struct.pack("<Q", len(x)) + x.encode()
m = os.path.join(TMP, "m.gguf")
open(m, "wb").write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1) + s("general.architecture") + struct.pack("<I", 8) + s("qwen3moe") + b"\0" * 64)

calls, seen = [], []
def run(speed, mounts=None, remote=None):
    calls.clear(); seen.clear()
    mc.drive_read_speed = lambda path, **k: calls.append(path) or speed
    real = mc.__dict__["_real_fs_problem"]
    mc.drive_fs_problem = lambda path, gbs=None, mounts_text=None, remote=None: seen.append(remote) or real(path, gbs, mounts_text=mounts, remote=remote)
    mc._win_remote = lambda path: remote
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.check([m, "--llama-server", os.path.join(TMP, "none")])
    return [l for l in buf.getvalue().splitlines() if "drive speed" in l][:1]      # the summary at the end repeats every WARN; the first line is the check itself

mc._real_fs_problem = mc.drive_fs_problem
here = "/dev/nvme0n1p2 / ext4 rw 0 0\n"
l = run(3.2, here)
check(len(l) == 1 and "[ OK ]" in l[0] and "3.2 GB/s" in l[0] and len(calls) == 1, f"check: a normal figure is an OK line, one read ({l})")
l = run(0.4, here)
check(len(l) == 1 and "[WARN]" in l[0] and "slow drive" in l[0], f"check: under 1 GB/s is the slow-drive warning ({l})")
l = run(40.0, here)
check(len(l) == 1 and "[WARN]" in l[0] and "not measured" in l[0] and "memory" in l[0] and "assumed" in l[0] and "40.0 GB/s" not in l[0], f"check: 40 GB/s is not shown as a drive speed ({l})")
l = run(3.2, "server:/m / nfs4 rw 0 0\n") if os.name != "nt" else run(3.2, None, "a network share")
check(len(l) == 1 and "[WARN]" in l[0] and "network share" in l[0] and calls == [], f"check: a network share gives no figure and no read ({l}, reads: {calls})")
l = run(None, here)
check(len(l) == 1 and "[WARN]" in l[0] and "not measured" in l[0] and "bypass" in l[0], f"check: unbuffered reads impossible keeps its own line ({l})")
l = run(3.2, here, "a network share")
check(len(l) == 1 and "network share" in l[0] and calls == [] and seen[0] == "a network share", f"check: the remote value _win_remote gives reaches drive_fs_problem ({seen})")
check("slower than a local drive" in (run(3.2, "server:/m / nfs4 rw 0 0\n")[0] if os.name != "nt" else run(3.2, None, "a network share")[0]), "check: a share's line says its misses are read over the network (also on Windows)")
sys.exit(1 if fails else 0)
