#!/usr/bin/env python3
"""bench-report starts `moe_cache.py server` for every run. When the control page cancels "Share my numbers" it sends SIGTERM to bench-report alone
(Python dies without running its finally), so on Linux each server it started must carry the parent-death signal (SERVER-1465: set by _own_group_child, which also gives it its own session), or the launcher and llama-server stay
running on the benchmark port. Fake process, no server.
   python3 tests/bench_orphan_test.py"""
import io, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache_bench as mb  # noqa: E402

seen = []
class FakeProc:
    def __init__(self, cmd, **kw):
        seen.append(kw)
        self.stdout = io.BytesIO(b"")
        self.pid = 0
    def poll(self): return 1
    def wait(self, timeout=None): return 1
    def terminate(self): pass
    def kill(self): pass
mb.subprocess.Popen = FakeProc
mb.mc.healthy = lambda port, key=None: False
mb.mc.port_busy = lambda port: False
a = types.SimpleNamespace(llama_server="x", ctx=2048, ram=None, extra=[], load_timeout=5, prompt_tokens=100, tokens=8, scenario="chat")
res = mb.run_one("m.gguf", "stock", a, 9)
# SERVER-1465: the bench's servers now start through _own_group_child (own session + PR_SET_PDEATHSIG); check the hook and that it really sets both
fails = 0
linux = sys.platform.startswith("linux")
ok = bool(seen) and (not linux or seen[0].get("preexec_fn") == mb.mc._own_group_child)
print(("  ok   " if ok else "  FAIL ") + "the server bench-report starts gets the launcher's child hook (_own_group_child on Linux)")
fails += not ok
if linux:
    calls = []
    real_setsid, real_prctl = mb.mc.os.setsid, mb.mc._PRCTL
    mb.mc.os.setsid = lambda: calls.append("setsid")
    mb.mc._PRCTL = lambda opt, sig: calls.append(("prctl", opt, sig))
    try:
        mb.mc._own_group_child()          # run in this process with both calls faked (the real ones would detach the test)
    finally:
        mb.mc.os.setsid, mb.mc._PRCTL = real_setsid, real_prctl
    ok = calls == ["setsid", ("prctl", 1, mb.mc.signal.SIGTERM)]
    print(("  ok   " if ok else "  FAIL ") + "that hook puts it in its own session and sets the parent-death signal (prctl PR_SET_PDEATHSIG, SIGTERM): " + repr(calls))
    fails += not ok
sys.exit(1 if fails else 0)
