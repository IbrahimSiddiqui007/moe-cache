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
for k, v in (("PY_TESTS", "a_test b_test c_test"), ("SH_TESTS", "d_test e_test"), ("CPP_TESTS", ""), ("CPP_FLAGGED", ""), ("NOT_QUICK", "")):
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

out="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 1 2>&1)"; rc=$?
[ -n "$QUICK_RUNNER_DEBUG" ] && echo "$out"
check '[ $rc -ne 0 ]' "a run with red tests exits red (rc $rc)"
check '[ "$(tr "\n" " " < "$M")" = "a b c d e " ]' "every test ran, also the ones after the first red one (ran: $(tr '\n' ' ' < "$M"))"
check 'echo "$out" | grep -q "quick tests: 2 FAILED: b_test d_test"' "the end line lists every failure"
check '! echo "$out" | grep -q "all passed"' "a red run never says all passed"

# owner E-418: a local run defaults to 4 at once; -j 4 and the default give the same pass/fail and the same failures as -j 1 (order may differ)
fails_of() { echo "$1" | grep -o "quick tests: [0-9]* FAILED:.*" | sed 's/.*FAILED://' | tr ' ' '\n' | grep . | sort | tr '\n' ' '; }
rm -f "$M"; out4="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 4 2>&1)"; rc4=$?
check '[ $rc4 -eq $rc ] && [ "$(fails_of "$out4")" = "$(fails_of "$out")" ] && [ "$(fails_of "$out")" = "b_test d_test " ]' "-j 4 gives the same exit and failures as -j 1 (rc $rc4 vs $rc, failures: $(fails_of "$out4"))"
check '[ "$(sort "$M" | tr "\n" " ")" = "a b c d e " ]' "-j 4 runs every test once (ran: $(sort "$M" | tr '\n' ' '))"
rm -f "$M"; outd="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh 2>&1)"; rcd=$?
check 'echo "$outd" | grep -q "quick tests: 4 at once (the local default" && [ $rcd -eq $rc ] && [ "$(fails_of "$outd")" = "$(fails_of "$out")" ]' "no -j outside CI runs 4 at once, with the same result (rc $rcd)"
outc="$(cd "$T" && CI=true REQUIRE_NODE= bash tools/run_quick_tests.sh 2>&1)"
check 'echo "$outc" | grep -q "quick tests: 1 at once (the default in CI"' "in CI (CI set) the default stays 1 at once"
check '[ "$(cd "$T" && env -u CI bash tools/run_quick_tests.sh --list)" = "a_test b_test c_test d_test e_test" ]' "--list prints no start line"

# all green: exit 0 and 'all passed'
printf 'x = 1\n' > "$T/tests/b_test.py"; echo 'exit 0' > "$T/tests/d_test.sh"; rm -f "$M"
out="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 1 2>&1)"; rc=$?
check '[ $rc -eq 0 ] && echo "$out" | grep -q "quick tests: all passed"' "a green run exits 0 and says all passed (rc $rc)"

# TOOLS-1654 N2: --shard I/N runs test k (PY, then SH, counted from 0) in shard k%N+1; together the shards run every test once
printf 'open("%s", "a").write("b\\n")\nraise SystemExit(1)\n' "$M" > "$T/tests/b_test.py"; printf 'echo d >> %q\n' "$M" > "$T/tests/d_test.sh"; rm -f "$M"
out1="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 1 --shard 1/2 2>&1)"; rc1=$?
check '[ $rc1 -eq 0 ] && [ "$(tr "\n" " " < "$M")" = "a c e " ]' "shard 1/2 runs a, c, e and passes (rc $rc1, ran: $(tr '\n' ' ' < "$M"))"
check 'echo "$out1" | grep -q "quick tests (shard 1/2: 3 tests): all passed"' "shard 1/2 names its shard in the end line"
rm -f "$M"
out2="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 1 --shard 2/2 2>&1)"; rc2=$?
check '[ $rc2 -ne 0 ] && [ "$(tr "\n" " " < "$M")" = "b d " ]' "shard 2/2 runs b and d and exits red on b (rc $rc2, ran: $(tr '\n' ' ' < "$M"))"
check 'echo "$out2" | grep -q "quick tests (shard 2/2: 2 tests): 1 FAILED: b_test"' "shard 2/2 lists its failure"
check '! echo "$out2" | grep -q "py_compile"' "the whole-tree checks (py_compile) run in shard 1 only"
check '[ "$(cd "$T" && bash tools/run_quick_tests.sh --shard 1/2 --list) $(cd "$T" && bash tools/run_quick_tests.sh --shard 2/2 --list)" = "a_test c_test e_test b_test d_test" ]' "--shard I/N --list prints the shard's tests"
check '[ "$(cd "$T" && bash tools/run_quick_tests.sh --list)" = "a_test b_test c_test d_test e_test" ]' "no --shard lists every test, as before"
# critic cef1c2e8 Q3: a shard with no test fails instead of saying "all passed" (5 tests, 6 shards: shard 6 is empty)
out6="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh --shard 6/6 2>&1)"; rc6=$?
check '[ $rc6 -ne 0 ] && echo "$out6" | grep -q "has no test to run" && ! echo "$out6" | grep -q "all passed"' "an empty shard fails, never 'all passed' (rc $rc6)"
for bad in 0/2 3/2 x 2; do
  (cd "$T" && bash tools/run_quick_tests.sh --shard "$bad" >/dev/null 2>&1); r=$?
  check '[ $r -eq 2 ]' "--shard $bad is refused (rc $r)"
done
# the real list: the 3 shards quick.yml runs cover every test exactly once
all="$(bash "$HERE/tools/run_quick_tests.sh" --list | tr ' ' '\n' | sort)"
sh3="$(for i in 1 2 3; do bash "$HERE/tools/run_quick_tests.sh" --shard $i/3 --list; done | tr ' ' '\n' | sort)"
check '[ -n "$all" ] && [ "$all" = "$sh3" ]' "the 3 shards of the real list run every test exactly once ($(echo $all | wc -w) tests)"
check 'grep -q -- "--shard \${{ matrix.shard }}/3" "$HERE/.github/workflows/quick.yml" && grep -q "shard: \[1, 2, 3\]" "$HERE/.github/workflows/quick.yml"' "quick.yml runs shards 1, 2 and 3 of 3"

[ $fails = 0 ] && echo "quick_runner_test: PASS" || { echo "quick_runner_test: $fails FAILED"; exit 1; }
