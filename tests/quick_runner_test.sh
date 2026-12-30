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

# CLEANUP-1882: a PY_TESTS word `suite_test:case` runs one case of tests/suite_test.py through tests/suite_loader.py. The case text stays byte for byte
# the old file, so a case sees what a file saw: module scope (globals(), unittest.main()), argv, __file__, the exit code, real line numbers in a traceback.
cp "$HERE/tests/suite_loader.py" "$T/tests/suite_loader.py"
{ printf '%s\n' '#!/usr/bin/env python3' '"""s"""' '__import__("suite_loader").run(__file__)'
  printf '%s\n' '# ==== case: g_test ====' 'import sys' 'X = 5' 'def f(): return "X" in globals()' 'open(sys.argv[0] + ".out", "a").write("g %s %s %s\n" % (f(), __name__, len(sys.argv)))' '# ==== end: g_test ===='
  printf '%s\n' '# ==== case: u_test ====' 'import sys, unittest' 'class T(unittest.TestCase):' '    def test_a(self): self.assertEqual(1, 1)' '    def test_b(self): self.assertEqual(1, 2)' 'unittest.main()' '# ==== end: u_test ===='
  printf '%s\n' '# ==== case: a_test ====' 'import sys' 'open(sys.argv[0] + ".out", "a").write("a " + " ".join(sys.argv[1:]) + "\n")' 'sys.exit(0)' '# ==== end: a_test ===='
  printf '%s\n' '# ==== case: e_test ====' 'raise RuntimeError("boom")' '# ==== end: e_test ===='
} > "$T/tests/s_test.py"
printf 'x = 1\n' > "$T/tests/b_test.py"
S="$T/tests/s_test.py"; rm -f "$S.out"
check '[ "$(cd "$T" && python3 tests/s_test.py --list | tr "\n" " ")" = "g_test u_test a_test e_test " ]' "a suite lists its cases in file order"
(cd "$T" && python3 tests/s_test.py --case g_test); check '[ "$(cat "$S.out")" = "g True __main__ 1" ]' "a case runs at module scope of __main__ (globals() sees its names, argv is [suite])"
(cd "$T" && python3 tests/s_test.py --case a_test -- --x 7 >/dev/null); check 'grep -q "^a --x 7$" "$S.out"' "arguments after -- reach the case as sys.argv[1:]"
(cd "$T" && python3 tests/s_test.py --case u_test >/dev/null 2>&1); r=$?; check '[ $r -eq 1 ]' "unittest.main() in a case runs the case's tests and its failure is the exit code (rc $r)"
tb="$(cd "$T" && python3 tests/s_test.py --case e_test 2>&1)"; check 'echo "$tb" | grep -q "s_test.py\", line 23, in <module>"' "a traceback names the suite's real line number"
(cd "$T" && python3 tests/s_test.py >/dev/null 2>&1); r=$?; check '[ $r -eq 1 ]' "a whole-suite run exits 1 when a case fails (rc $r)"
(cd "$T" && python3 tests/s_test.py --case nope >/dev/null 2>&1); r=$?; check '[ $r -ne 0 ]' "an unknown case is an error (rc $r)"
sed 's/$/\r/' "$S" > "$T/tests/crlf_test.py"; (cd "$T" && python3 tests/crlf_test.py --list | tr -d "\r" | tr "\n" " " | grep -q "^g_test u_test a_test e_test $"); r=$?; check '[ $r -eq 0 ]' "a suite checked out with CRLF line ends still lists its cases"
rm -f "$T/tests/crlf_test.py"
# the runner: a suite whose cases and PY_TESTS words differ fails, and a word runs its case
python3 - "$T/tools/run_quick_tests.sh" <<'PYEOF'
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'^PY_TESTS="[^"]*"', 'PY_TESTS="a_test b_test c_test s_test:g_test s_test:a_test s_test:u_test s_test:e_test"', s, count=1, flags=re.M)
open(sys.argv[1], "w").write(s)
PYEOF
rm -f "$S.out"; outs="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 1 2>&1)"
[ -n "$QUICK_RUNNER_DEBUG" ] && { echo "$outs"; cat "$S.out"; }
check 'echo "$outs" | grep -q "FAILED: s_test:u_test s_test:e_test" && [ "$(sort "$S.out" | tr "\n" ";")" = "a ;g True __main__ 1;" ]' "a suite word runs exactly its case; failures name suite:case"
sed -i 's/ s_test:e_test"/"/' "$T/tools/run_quick_tests.sh"
outs="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 1 2>&1)"
check 'echo "$outs" | grep -q "tests/s_test.py cases \[.*\] differ from its PY_TESTS words"' "a suite case that no PY_TESTS word names fails the run"

# critic-3 B1 (f68a198c): the parallel runner (-j N, the local default) named a case's TMPDIR after its word; a ':' in it split a PATH entry made from TMPDIR
printf '%s\n' '#!/usr/bin/env python3' '__import__("suite_loader").run(__file__)' '# ==== case: p_test ====' 'import os, sys' 'open(sys.argv[0] + ".tmpdir", "a").write(os.environ.get("TMPDIR", "") + "\n")' '# ==== end: p_test ====' > "$T/tests/t_test.py"
python3 - "$T/tools/run_quick_tests.sh" <<'PYEOF'
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'^PY_TESTS="[^"]*"', 'PY_TESTS="a_test b_test c_test t_test:p_test"', s, count=1, flags=re.M)
open(sys.argv[1], "w").write(s)
PYEOF
rm -f "$T/tests/t_test.py.tmpdir" "$T/tests/s_test.py"; outp="$(cd "$T" && env -u CI -u REQUIRE_NODE bash tools/run_quick_tests.sh -j 2 2>&1)"; rcp=$?
check '[ $rcp -eq 0 ] && [ -s "$T/tests/t_test.py.tmpdir" ] && ! grep -q ":" "$T/tests/t_test.py.tmpdir"' "-j 2 runs a suite word with no ':' in the case's TMPDIR (rc $rcp, TMPDIR $(head -c 80 "$T/tests/t_test.py.tmpdir" 2>/dev/null))"

[ $fails = 0 ] && echo "quick_runner_test: PASS" || { echo "quick_runner_test: $fails FAILED"; exit 1; }
