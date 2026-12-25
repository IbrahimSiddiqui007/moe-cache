#!/usr/bin/env python3
"""SERVER-1375 Windows half. The mechanism itself runs in setup_job_win_test.sh under wine. Here the Python code is run with a fake kernel32 that CHECKS ITS ARGUMENTS
like ctypes on Windows does (critic 644ebfd7 H2): every handle argument must be a wintypes.HANDLE (a bare Python int > 32 bit raises, as a 32-bit C long does), argtypes
must be set. Also: install_setup_sigterm ties only on a real start (not --dry-run / --plan-json / --print-systemd), is silent off Windows, a refusal prints ONE line,
and release_setup_job_windows clears KILL_ON_JOB_CLOSE after setup (M1)."""
import ctypes, importlib.util, os, signal, sys, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
from ctypes import wintypes
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load():
    sp = importlib.util.spec_from_file_location("mc", os.path.join(R, "bin", "moe_cache.py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)

class Fn:
    """A kernel32 function that converts its arguments the way ctypes does on Windows: with argtypes a HANDLE argument must be a HANDLE or an int that fits; without
    argtypes a Python int is converted to a 32-bit C long (ArgumentError when it does not fit)."""
    def __init__(self, k, name, impl, handles=()): self.k, self.name, self.impl, self.handles, self.argtypes, self.restype = k, name, impl, handles, None, None
    def __call__(self, *args):
        if self.argtypes is None:
            for x in args:
                if isinstance(x, int) and not (-2**31 <= x < 2**32): raise ctypes.ArgumentError(f"argument: int too long to convert ({self.name})")
        else:
            if len(args) != len(self.argtypes): raise ctypes.ArgumentError(f"{self.name}: wrong argument count")
            for i, (x, t) in enumerate(zip(args, self.argtypes)):
                if i in self.handles and t is not wintypes.HANDLE: raise ctypes.ArgumentError(f"{self.name}: argument {i} must be declared HANDLE")
                if i in self.handles and not isinstance(x, wintypes.HANDLE): raise ctypes.ArgumentError(f"{self.name}: argument {i} is not a wintypes.HANDLE")
        return self.impl(*args)
class K32:
    def __init__(self, assign_ok=1):
        self.assign_ok, self.closed, self.flags, self.assigned = assign_ok, [], [], []
        self.CreateJobObjectW = Fn(self, "CreateJobObjectW", lambda *a: 1234)
        self.GetCurrentProcess = Fn(self, "GetCurrentProcess", lambda: 2**64 - 1)       # the pseudo-handle -1
        self.SetInformationJobObject = Fn(self, "SetInformationJobObject", self._set, (0,))
        self.AssignProcessToJobObject = Fn(self, "AssignProcessToJobObject", self._assign, (0, 1))
        self.CloseHandle = Fn(self, "CloseHandle", lambda h: self.closed.append(h) or 1, (0,))
    def _set(self, h, cls, buf, size):
        self.flags.append(buf._obj.Basic.LimitFlags); return 1
    def _assign(self, job, proc):
        self.assigned.append((job, proc)); return self.assign_ok

# the old call shape fails the way a real 64-bit Windows would (this is what the fake is for)
bare = Fn(None, "AssignProcessToJobObject", lambda *a: 1)
try:
    bare(wintypes.HANDLE(1234), 2**64 - 1); check(False, "control: a bare pseudo-handle int must be refused by the fake")
except ctypes.ArgumentError:
    check(True, "control: a bare 64-bit int without argtypes is refused (the 644ebfd7 bug)")

m = load(); lines = []; m.say = lambda msg, err=False: lines.append(msg)
k = K32()
check(m.tie_setup_children_to_launcher_windows(k) is True and not lines, "real ctypes path with the argument-checking fake: tied, nothing printed")
check(k.assigned and k.assigned[0][1].value == 2**64 - 1 and isinstance(k.assigned[0][0], wintypes.HANDLE), "handles reached the API as wintypes.HANDLE (pseudo-handle intact)")
check(k.flags == [0x2000] and k.AssignProcessToJobObject.argtypes == [wintypes.HANDLE, wintypes.HANDLE], "KILL_ON_JOB_CLOSE set; argtypes set")
check(m.release_setup_job_windows() is True and k.flags == [0x2000, 0], "after setup the flag is cleared (a browser started by --open outlives the launcher)")
check(m.release_setup_job_windows() is True, "clearing again is harmless")
# L-a: tied, but Windows refuses to clear the flag afterwards: ONE line, False
m = load(); lines = []; m.say = lambda msg, err=False: lines.append(msg); k = K32()
m.tie_setup_children_to_launcher_windows(k); k.set_ok = 0
k._set = lambda h, cls, buf, size: 0
k.SetInformationJobObject = Fn(k, "SetInformationJobObject", lambda h, cls, buf, size: 0, (0,)); k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
m._SETUP_JOB_STATE["k32"] = k
check(m.release_setup_job_windows() is False and len(lines) == 1 and "could not release" in lines[0], "release refused after a tie: False and exactly one line")
# a refusal
m = load(); lines = []; m.say = lambda msg, err=False: lines.append(msg); k = K32(assign_ok=0)
check(m.tie_setup_children_to_launcher_windows(k) is False and len(lines) == 1 and "could not tie" in lines[0] and "\n" not in lines[0], "refused assign: False, exactly one line")
check(k.closed and m._SETUP_JOB is None and m.release_setup_job_windows() is False, "refused assign: handle closed, nothing kept, release does nothing")
# off Windows without a stand-in: silent
m = load(); lines = []; m.say = lambda msg, err=False: lines.append(msg)
check(m.tie_setup_children_to_launcher_windows() is False and not lines, "not Windows (no API): False and silent")
# when the API itself raises
class Boom:
    def __getattr__(self, n): raise OSError("boom")
check(m.tie_setup_children_to_launcher_windows(Boom()) is False and len(lines) == 1, "an exception inside: one line, False")
# install_setup_sigterm: only a real start ties
m = load(); calls = []
m.tie_setup_children_to_launcher_windows = lambda: calls.append(1) or True
before = signal.getsignal(signal.SIGTERM)
A = lambda **kw: types.SimpleNamespace(**{"dry_run": False, "plan_json": False, "print_systemd": False, **kw})
m.WINDOWS = True
check(m.install_setup_sigterm(A()) is True and calls == [1], "Windows real start: tied")
for kw in ({"dry_run": True}, {"plan_json": True}, {"print_systemd": True}):
    calls.clear()
    check(m.install_setup_sigterm(A(**kw)) is False and not calls, f"Windows {list(kw)[0]}: not tied")
check(m.install_setup_sigterm() is False and signal.getsignal(signal.SIGTERM) == before, "Windows, no args: not tied, no SIGTERM handler")
m.WINDOWS = False; calls.clear()
try:
    check(m.install_setup_sigterm(A()) is True and signal.getsignal(signal.SIGTERM) is not before and not calls, "Linux: handler installed, job helper not called")
finally:
    signal.signal(signal.SIGTERM, before)
src = launcher_src.read_launcher_src()
check("release_setup_job_windows()" in src[src.index("return run_child(cmd, child_environ(env + key_env), port=port, expect_plugin=method") - 400:src.index("return run_child(cmd, child_environ(env + key_env), port=port, expect_plugin=method")], "release is called right before the server starts")
c = open(os.path.join(R, "tests", "setup_job_win_test.c")).read()
check(all(x in c for x in ("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", "AssignProcessToJobObject(job, GetCurrentProcess())")), "the C test uses the same flag and call")
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
