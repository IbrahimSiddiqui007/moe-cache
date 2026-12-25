#!/usr/bin/env python3
"""LAUNCHER-1429 #13: slot saves of OTHER model tags older than 30 days are deleted at start (one line per file + a total); the current tag's saves, new files, anything
that is a symlink or points out of the folder, and a --slot-save-path outside the launcher's cache are never touched; --exact and MOE_CACHE_SLOT_SAVE_DAYS=0 turn it off."""
import importlib.util, os, sys, tempfile, time
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("mc", os.path.join(R, "bin", "moe_cache.py")); mc = importlib.util.module_from_spec(sp); sp.loader.exec_module(mc)
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
def mk(d, name, days_old, size=1000):
    f = os.path.join(d, name); open(f, "wb").write(b"x" * size)
    t = time.time() - days_old * 86400; os.utime(f, (t, t)); return f
T = tempfile.mkdtemp(); D = os.path.join(T, "slots"); os.makedirs(D); OUT = os.path.join(T, "outside"); os.makedirs(OUT)
old = mk(D, "other-aaa-s0.bin", 40); oldnew = mk(D, "other-aaa-s1.new.bin", 40); new = mk(D, "other-bbb-s0.bin", 5)
cur = mk(D, "cur-xyz-s0.bin", 90); cur_new = mk(D, "cur-xyz-s2.new.bin", 90); notsave = mk(D, "notes.txt", 90)
victim = mk(OUT, "victim-s0.bin", 90); os.symlink(victim, os.path.join(D, "link-s0.bin"))
odir = os.path.join(OUT, "dir-s0.bin"); os.makedirs(odir); os.symlink(odir, os.path.join(D, "dirlink-s0.bin"))
lines = []
n, freed = mc.prune_old_slot_saves(D, "cur-xyz", days=30, emit=lines.append)
check(not os.path.exists(old) and not os.path.exists(oldnew), "old files of another tag removed")
check(os.path.exists(new), "new file of another tag kept")
check(os.path.exists(cur) and os.path.exists(cur_new), "current tag kept, however old")
check(os.path.exists(notsave), "a file that is not a slot save kept")
check(os.path.exists(victim) and os.path.islink(os.path.join(D, "link-s0.bin")) and os.path.isdir(odir), "symlink out of the folder refused: target and link untouched")
check(n == 2 and freed == 2000, f"count {n}, bytes {freed}")
check(sum("deleted other-aaa-s0.bin" in l and "1 KiB" not in l and "40 days" in l for l in lines) == 1 and any("2 file(s)" in l for l in lines), "one line per file (name, size, age) and a total")
check(sum("left alone" in l for l in lines) == 2, "the two refused links are named")
# a link whose real path is inside the folder is still a link: refused
mk(D, "real-s9.bin", 90); os.symlink(os.path.join(D, "real-s9.bin"), os.path.join(D, "alias-s9.bin"))
mc.prune_old_slot_saves(D, "cur-xyz", days=30, emit=lambda m: None)
check(os.path.islink(os.path.join(D, "alias-s9.bin")), "a symlink inside the folder is not followed")
# off switches
mk(D, "other-ccc-s0.bin", 99)
os.environ["MOE_CACHE_SLOT_SAVE_DAYS"] = "0"
check(mc.prune_old_slot_saves(D, "cur-xyz", emit=lambda m: None) == (0, 0) and os.path.exists(os.path.join(D, "other-ccc-s0.bin")), "MOE_CACHE_SLOT_SAVE_DAYS=0 turns it off")
os.environ["MOE_CACHE_SLOT_SAVE_DAYS"] = "100"
check(mc.prune_old_slot_saves(D, "cur-xyz", emit=lambda m: None)[0] == 0, "MOE_CACHE_SLOT_SAVE_DAYS=100: a 99-day file stays")
os.environ["MOE_CACHE_SLOT_SAVE_DAYS"] = "50"
check(mc.prune_old_slot_saves(D, "cur-xyz", emit=lambda m: None)[0] >= 1 and not os.path.exists(os.path.join(D, "other-ccc-s0.bin")), "MOE_CACHE_SLOT_SAVE_DAYS=50 changes the days")
del os.environ["MOE_CACHE_SLOT_SAVE_DAYS"]
check(mc.slot_save_days() == 30, "default is 30 days")
# wiring: only the folder the launcher chose itself, never under --exact (the launch path itself is run in slot_prune_launch_test.py)
src = launcher_src.read_launcher_src()
i = src.index("prune_old_slot_saves(slotdir")
check("not a.exact" in src[i - 300:i] and "SLOT_DIR_OURS[0] == slotdir" in src[i - 300:i], "the call is skipped under --exact and for any folder the user gave")
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
