#!/bin/bash
# SERVER-1375 Windows half: runs tests/setup_job_win_test.c (a launcher stand-in that puts itself in a KILL_ON_JOB_CLOSE job). Two scenarios: (1) a child started
# inside the job dies when the launcher is terminated; (2) after the job is released (flag cleared, as release_setup_job_windows does) a child started later survives.
# Runs under wine; skips (exit 0, says so) without mingw or wine. LOCAL ONLY: the CI runner has neither, so CI skips this test (critic 24a25897 L2); run it on a laptop with both. Negative control done by hand 2026-12-13: without AssignProcessToJobObject the child outlives the launcher.
set -u
cd "$(dirname "$0")/.."
M=x86_64-w64-mingw32-gcc
command -v $M >/dev/null && command -v wine >/dev/null || { echo "skip: mingw gcc or wine missing"; exit 0; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
$M -O1 -o "$T/t.exe" tests/setup_job_win_test.c || { echo "FAIL: build"; exit 1; }
out=$(cd "$T" && WINEDEBUG=-all timeout 120 wine t.exe 2>/dev/null | tr -d "\r"); echo "$out"
echo "$out" | grep -q "^ok: the child died with its launcher" && echo "$out" | grep -q "^ok: a child started after the release survives its launcher" && { echo "setup_job: ok"; exit 0; }
echo "setup_job: FAIL"; exit 1
