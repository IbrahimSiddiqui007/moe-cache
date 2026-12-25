#!/usr/bin/env python3
"""tests/no_core_dump.py: a test fake that kills itself with SIGSEGV or SIGABRT writes no core dump, so its death does not wait on the machine's
core handler (CI: a fake server's wait timed out after 10 s, quick 51834275696). Checks: with PRELUDE the fake is not dumpable and still dies with
-11 / -6; every self-kill with a core-dump signal in a test file has PRELUDE just before it, and no shell fake kills itself so.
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

# every self-kill with a core-dump signal in a test file has PRELUDE in the text just before it (the fake's own source); a self-kill by a
# variable or a number counts; a shell fake that kills itself so cannot carry PRELUDE, so it fails (write it in Python with PRELUDE)
PY_KILL = re.compile(r"os\.kill\(os\.getpid\(\), *(?! )(?!signal\.SIG(?:TERM|INT|KILL|HUP|USR1|USR2|ALRM|CHLD|CONT|STOP|PIPE)\b)[^)]+\)"
                     r"|os\.abort\(\)|signal\.raise_signal\(|faulthandler\._sig")
SH_KILL = re.compile(r"kill +-(?:SIG)?(?:SEGV|ABRT|BUS|ILL|FPE|QUIT|TRAP|SYS|XCPU|XFSZ|3|4|5|6|7|8|11) +\$\$")
NEAR = 1500
for name in sorted(os.listdir(HERE)):
    if not name.endswith((".py", ".sh")) or name == "no_core_dump.py":
        continue
    text = open(os.path.join(HERE, name), encoding="utf-8", errors="replace").read()
    for m in PY_KILL.finditer(text):
        line = text.count("\n", 0, m.start()) + 1
        check("PRELUDE" in text[max(0, m.start() - NEAR):m.start()], f"{name}:{line}: the self-killing fake starts with no_core_dump.PRELUDE")
    for m in SH_KILL.finditer(text):
        check(False, f"{name}:{text.count(chr(10), 0, m.start()) + 1}: a shell fake kills itself with a core-dump signal (write it in Python with PRELUDE)")

print(f"no core dump tests: {'%d FAILED' % len(fails) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
