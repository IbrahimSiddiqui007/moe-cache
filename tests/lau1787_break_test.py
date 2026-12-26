#!/usr/bin/env python3
"""LAUNCHER-1787: on Windows the launcher takes Ctrl+Break as Ctrl+C (a handler that raises KeyboardInterrupt), so its exit work runs; off Windows
nothing is set. A stand-in signal module, no process is signalled (the live half is tests/lau1787_win_break_live.py in windows.yml)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc  # noqa: E402
import launcher_src  # noqa: E402
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
class Sig:
    SIGBREAK = 21
    SIGINT = 2
    @staticmethod
    def default_int_handler(n, f):
        raise KeyboardInterrupt
    def __init__(self, fail=None): self.set, self.fail = {}, fail
    def signal(self, n, h):
        if self.fail: raise self.fail
        self.set[n] = h
s = Sig()
check(mc.win_break_as_ctrl_c(s) is True and 21 in s.set, "a SIGBREAK handler is set")
try:
    s.set[21](21, None); raised = False
except KeyboardInterrupt:
    raised = True
check(raised, "the handler raises KeyboardInterrupt: the Ctrl+C path (stop, wait, exit line, atexit)")
try:
    s.set[21](21, None); raised2 = False
except KeyboardInterrupt:
    raised2 = True
check(raised2, "a second Ctrl+Break raises again: the second-Ctrl+C escalation path gets it (the escalation itself is that path's, not tested live)")
class NoBreak:
    def signal(self, n, h): raise AssertionError("must not be called")
check(mc.win_break_as_ctrl_c(NoBreak()) is False, "no SIGBREAK in the signal module (Linux, macOS): nothing set")
check(mc.win_break_as_ctrl_c(Sig(fail=ValueError("not main thread"))) is False, "not the main thread: left alone, no error")
# critic c18560aa F1: the spawn hold (LAUNCHER-1431) sets SIGINT through _sig_int, which on Windows sets SIGBREAK to the same handler
hs = Sig(); _w, _s = mc.WINDOWS, mc.signal
mc.WINDOWS, mc.signal = True, hs
try:
    hold = lambda n, f: None
    mc._sig_int(hold)
    check(hs.set.get(2) is hold and hs.set.get(21) is hold, "Windows: the spawn hold counts a Ctrl+Break like a Ctrl-C (same handler on SIGINT and SIGBREAK)")
    mc._sig_int(hs.default_int_handler)
    check(hs.set.get(21) is hs.default_int_handler, "Windows: after the hold both raise again")
    mc.WINDOWS = False; hs.set.clear(); mc._sig_int(hold)
    check(21 not in hs.set and hs.set.get(2) is hold, "off Windows only SIGINT is set")
finally:
    mc.WINDOWS, mc.signal = _w, _s
check(launcher_src.read_launcher_src().count("signal.signal(signal.SIGINT, ") == 2, "SIGINT is set only in _sig_int and restore_sigint (every other place goes through _sig_int)")
if not mc.WINDOWS:
    check(mc.win_break_as_ctrl_c() is False, "the real call off Windows sets nothing")
src = launcher_src.read_launcher_src()
i = src.index("def main():")
check("win_break_as_ctrl_c()" in src[i:i + 200], "main() sets it at the start, next to restore_sigint()")
print("FAIL" if FAILS else "PASS", "lau1787_break_test")
sys.exit(1 if FAILS else 0)
