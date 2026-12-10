#!/usr/bin/env python3
"""TEST-1468: two launch_plan_test runs at the same time must not delete each other's temp folders. A decoy `launch-plan-xxxx` folder with a file in it stands
for a second run's folder; the whole launch_plan_test runs as a child process and must leave the decoy alone and pass.
   python3 tests/launch_plan_parallel_test.py"""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

decoy = tempfile.mkdtemp(prefix="launch-plan-")
keep = os.path.join(decoy, "llama-server")
try:
    open(keep, "w").close()
    try:
        r = subprocess.run([sys.executable, os.path.join("tests", "launch_plan_test.py")], cwd=HERE, capture_output=True,
                           text=True, timeout=600)          # the same python3 that runs this test
        rc = r.returncode
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    except subprocess.TimeoutExpired:
        rc, tail = None, ["timeout after 600 s"]
    check(os.path.isdir(decoy), f"another run's folder is left in place ({os.path.basename(decoy)})")
    check(os.path.isfile(keep), "the file in another run's folder is left in place")
    check(rc == 0, "launch_plan_test passes beside it" + ("" if rc == 0 else f"   exit {rc}: {tail}"))
finally:
    shutil.rmtree(decoy, ignore_errors=True)
sys.exit(1 if fails else 0)
