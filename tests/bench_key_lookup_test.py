#!/usr/bin/env python3
"""TOOLS-1779: a bench whose API-key lookup fails must say so and stop (it used to send requests with no key: a silent 401 against an --agent server, PC 12-26 item 060).
   python3 tests/bench_key_lookup_test.py"""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools")); sys.path.insert(0, os.path.join(HERE, "bin"))
import conversation_bench as cb  # noqa: E402
import agent_bench as ab  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def exits(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:
        return str(e.code)
    return None

check(cb._key("http://127.0.0.1:1", "given") == "given", "a given key is used as it is")
real = ab._key_for
ab._key_for = lambda url: (_ for _ in ()).throw(ImportError("No module named moe_cache"))
m = exits(cb._key, "http://127.0.0.1:1", "")
check(m is not None and "ImportError" in m and "--api-key" in m and "above" not in m and "any text works" in m, "conversation_bench._key: a failed lookup stops with the exception and --api-key (got %r)" % m)
ab._key_for = lambda url: "k-from-launcher"
check(cb._key("http://127.0.0.1:1", "") == "k-from-launcher", "conversation_bench._key: a working lookup still returns the key")
ab._key_for = real
saved = sys.modules.pop("moe_cache", None)
fake = types.ModuleType("moe_cache")
def boom(url): raise RuntimeError("record file unreadable")
fake.launcher_owns = boom
sys.modules["moe_cache"] = fake
m = exits(ab._key_for, "http://127.0.0.1:1")
check(m is not None and "RuntimeError" in m and "--api-key" in m, "agent_bench._key_for: launcher_owns failing stops with the exception (got %r)" % m)
fake.launcher_owns = lambda url: False
check(ab._key_for("http://127.0.0.1:1") == "", "agent_bench._key_for: a server the launcher does not own gets no key, no stop")
# F1: a launcher-owned server that does not answer the key check, or has no stored key: one line says no key was sent
import io, contextlib, socket
fake.launcher_owns = lambda url: True
s0 = socket.socket(); s0.bind(("127.0.0.1", 0)); dead = s0.getsockname()[1]      # bound and never listening, kept open during the check: the OS refuses the connection and no other program can take the port
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    k = ab._key_for(f"http://127.0.0.1:{dead}")
s0.close()
check(k == "" and "no API key is sent" in buf.getvalue() and "did not answer" in buf.getvalue(), "agent_bench._key_for: an owned server that does not answer says no key was sent (got %r)" % buf.getvalue())
if saved is not None:
    sys.modules["moe_cache"] = saved
print("bench key lookup test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
