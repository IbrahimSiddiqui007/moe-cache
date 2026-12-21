#!/bin/bash
# PATCH-1336 (main 12-21): tools/run_quick_tests.sh runs every test even after one fails, lists every failure at the end and exits red.
# A copy of the runner runs on a fake tree: Python tests a (pass), b (FAIL), c (pass) and shell tests d (FAIL), e (pass); no C++ tests.
#   bash tests/quick_runner_test.sh
HERE="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d "${TMPDIR:-/tmp}/quick_runner_test.XXXXXX")"; trap 'rm -rf "$T"' EXIT
fails=0
check() { if eval "$1"; then echo "  ok   $2"; else echo "  FAIL $2"; fails=$((fails+1)); fi; }

mkdir -p "$T/tools" "$T/tests" "$T/bin" "$T/planner"
python3 - "$HERE/tools/run_quick_tests.sh" "$T/tools/run_quick_tests.sh" <<'PYEOF'
import re, sys
s = open(sys.argv[1]).read()
for k, v in (("PY_TESTS", "a_test b_test c_test"), ("SH_TESTS", "d_test e_test"), ("CPP_TESTS", ""), ("NOT_QUICK", "")):
    s, n = re.subn(r'^%s="[^"]*"' % k, '%s="%s"' % (k, v), s, count=1, flags=re.M)     # a list may span lines inside its quotes
    assert n == 1, k
open(sys.argv[2], "w").write(s)
PYEOF
for f in bin/x.py planner/x.py; do echo "x = 1" > "$T/$f"; done
printf 'import sys\nsys.exit(0)\n' > "$T/tools/env_names_check.py"
M="$T/ran"
for n in a c; do printf 'open("%s", "a").write("%s\\n")\n' "$M" "$n" > "$T/tests/${n}_test.py"; done
printf 'open("%s", "a").write("b\\n")\nraise SystemExit(1)\n' "$M" > "$T/tests/b_test.py"
printf 'echo d >> %q; exit 1\n' "$M" > "$T/tests/d_test.sh"
printf 'echo e >> %q\n' "$M" > "$T/tests/e_test.sh"

out="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh 2>&1)"; rc=$?
[ -n "$QUICK_RUNNER_DEBUG" ] && echo "$out"
check '[ $rc -ne 0 ]' "a run with red tests exits red (rc $rc)"
check '[ "$(tr "\n" " " < "$M")" = "a b c d e " ]' "every test ran, also the ones after the first red one (ran: $(tr '\n' ' ' < "$M"))"
check 'echo "$out" | grep -q "quick tests: 2 FAILED: b_test d_test"' "the end line lists every failure"
check '! echo "$out" | grep -q "all passed"' "a red run never says all passed"

# all green: exit 0 and 'all passed'
printf 'x = 1\n' > "$T/tests/b_test.py"; echo 'exit 0' > "$T/tests/d_test.sh"; rm -f "$M"
out="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh 2>&1)"; rc=$?
check '[ $rc -eq 0 ] && echo "$out" | grep -q "quick tests: all passed"' "a green run exits 0 and says all passed (rc $rc)"

[ $fails = 0 ] && echo "quick_runner_test: PASS" || { echo "quick_runner_test: $fails FAILED"; exit 1; }
