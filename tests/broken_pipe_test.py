#!/usr/bin/env python3
"""LAUNCHER-1710: launcher output piped into a reader that closes early (`moe_cache.py --version | head -1`) must not print a BrokenPipeError traceback.
Each case runs the launcher with stdout on a pipe whose read end is already closed.   python3 tests/broken_pipe_test.py"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = []
for args in (["--version"], ["--help"], ["server", "--help"]):
    r, w = os.pipe()
    os.close(r)                                   # the reader is gone before the launcher writes
    p = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py")] + args, stdout=w, stderr=subprocess.PIPE, text=True, timeout=120)
    os.close(w)
    if "Traceback" in p.stderr or "BrokenPipe" in p.stderr or "Exception ignored" in p.stderr:
        bad.append(f"{' '.join(args)}: stderr shows {p.stderr.strip().splitlines()[-1][:120]!r}")
    if p.returncode not in (1, 141):
        bad.append(f"{' '.join(args)}: exit code {p.returncode}, expected 141 (1 on Windows) for a closed reader")
    q = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py")] + args, capture_output=True, text=True, timeout=120)
    if q.returncode != 0 or not q.stdout.strip():
        bad.append(f"{' '.join(args)}: the normal run changed (rc {q.returncode})")
for args, want in ((["nosuchcmd"], 1), (["server", "--bogus-flag"], 2)):          # error exits keep their codes and their stderr text
    q = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py")] + args, capture_output=True, text=True, timeout=120)
    if q.returncode != want or not (q.stderr.strip() or q.stdout.strip()) or "Traceback" in q.stderr:
        bad.append(f"{' '.join(args)}: rc {q.returncode} (want {want}), stderr {q.stderr.strip()[-120:]!r}")
for b in bad:
    print("  FAIL " + b)
print(("  ok   " if not bad else "  FAIL ") + "a closed reader gets no traceback and a quiet SIGPIPE exit (--version, --help, server --help)")
sys.exit(1 if bad else 0)
