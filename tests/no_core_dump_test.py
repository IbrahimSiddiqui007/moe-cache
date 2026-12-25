#!/usr/bin/env python3
"""tests/no_core_dump.py: a test fake that kills itself with SIGSEGV or SIGABRT writes no core dump, so its death does not wait on the machine's
core handler (CI: a fake server's wait timed out after 10 s, quick 51834275696). Checks: with PRELUDE the fake is not dumpable and still dies with
-11 / -6; and every Python test whose fake kills itself with a core-dump signal uses PRELUDE (a new fake without it brings the flake back).
   python3 tests/no_core_dump_test.py"""
import os, re, signal, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from no_core_dump import PRELUDE  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


if sys.platform.startswith("linux"):
    for sig in ("SIGSEGV", "SIGABRT"):
        src = PRELUDE + ("import ctypes, os, signal, sys\n"
                         "sys.stdout.write(str(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0)) + '\\n'); sys.stdout.flush()     # PR_GET_DUMPABLE\n"
                         f"os.kill(os.getpid(), signal.{sig})\n")
        p = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, timeout=30)
        check(p.stdout.strip() == "0", f"{sig}: the fake is not dumpable (PR_GET_DUMPABLE {p.stdout.strip()!r})")
        check(p.returncode == -getattr(signal, sig), f"{sig}: it still dies of {sig} (rc {p.returncode})")
else:
    print("  skip the dumpable check (Linux only)")

# every fake that kills itself with a core-dump signal carries PRELUDE
KILL = re.compile(r"os\.kill\(os\.getpid\(\), *signal\.SIG(?:SEGV|ABRT|BUS|FPE|ILL|QUIT|TRAP)\)|os\.abort\(\)")
for name in sorted(os.listdir(HERE)):
    if not name.endswith(".py") or name in ("no_core_dump.py", "no_core_dump_test.py"):
        continue
    text = open(os.path.join(HERE, name), encoding="utf-8", errors="replace").read()
    if KILL.search(text):
        check("PRELUDE" in text, f"{name}: its self-killing fake starts with no_core_dump.PRELUDE")

print(f"no core dump tests: {'%d FAILED' % len(fails) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
