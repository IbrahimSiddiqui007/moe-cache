#!/bin/bash
# SERVER-1375 Windows half: runs tests/setup_job_win_test.c (a launcher stand-in that puts itself in a KILL_ON_JOB_CLOSE job; its child dies when it is terminated)
# under wine; skips (exit 0, says so) without mingw or wine. Negative control done by hand 2026-12-13: without AssignProcessToJobObject the child outlives the launcher.
set -u
cd "$(dirname "$0")/.."
M=x86_64-w64-mingw32-gcc
command -v $M >/dev/null && command -v wine >/dev/null || { echo "skip: mingw gcc or wine missing"; exit 0; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
$M -O1 -o "$T/t.exe" tests/setup_job_win_test.c || { echo "FAIL: build"; exit 1; }
out=$(cd "$T" && WINEDEBUG=-all timeout 120 wine t.exe 2>/dev/null | tr -d "\r"); echo "$out"
echo "$out" | grep -q "^ok: the child died with its launcher" && echo "$out" | grep -q "^ok: a child started after the release survives its launcher" && { echo "setup_job: ok"; exit 0; }
echo "setup_job: FAIL"; exit 1
