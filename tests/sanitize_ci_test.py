#!/usr/bin/env python3
"""QUALITY-017: the slow sanitize workflow has a concurrency group per ref that queues instead of cancelling a running build. Text check, no yaml library.
   python3 tests/sanitize_ci_test.py"""
import os, re, sys

p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "workflows", "sanitize.yml")
t = open(p, encoding="utf-8").read()
HERE = os.path.dirname(os.path.abspath(__file__))  # tests/
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

m = re.search(r"^concurrency:\n((?:[ ]+.*\n)+)", t, re.M)
body = m.group(1) if m else ""
check(bool(m), "sanitize.yml has a top-level concurrency block")
check(re.search(r"^\s+group:\s*\S*\$\{\{\s*github\.ref\s*\}\}", body, re.M) is not None, "the group includes the ref (a push to another branch is not held back)")
check(re.search(r"^\s+cancel-in-progress:\s*false\s*$", body, re.M) is not None, "a running build is not cancelled by a newer run (they queue)")
check(t.index("concurrency:") < t.index("\njobs:"), "the block is above the jobs")
# TOOLS-1715 (ENGINE-1712): the job also covers pass-through mode and llama-bench (cache mode and pass-through), and a crash by signal or a glibc heap
# message fails it; the identity script keeps the pass-through switch the job uses
check("--target llama-server llama-bench" in t, "llama-bench is built with the sanitizer")
check(re.search(r'IDENT_PASSTHROUGH:\s*"1"', t) is not None, "a pass-through identity run (no cache size)")
check(re.search(r"for mode in cache passthrough", t) is not None and "llama-bench" in t, "llama-bench runs in cache mode and in pass-through")
check(re.search(r"san_report\.py \$log --rc \$rc --need-active", t) is not None, "llama-bench's exit code is judged (death by signal fails)")
check(re.search(r"\|\| rc=\$\?", t) is not None, "the exit code is kept under bash -e (|| rc=$?)")
ident = open(os.path.join(HERE, "identity.sh"), encoding="utf-8").read()
check('[ -z "$IDENT_PASSTHROUGH" ] && ENVV+=(MOE_CACHE_SIZE_GIB=auto)' in ident, "tests/identity.sh: IDENT_PASSTHROUGH=1 leaves MOE_CACHE_SIZE_GIB out")
check('grep "moe-cache: executor ran" "$TMP/plugin.log" || echo' in ident, "tests/identity.sh: a log with no executor line (pass-through) does not end the script under set -e before the comparison")
check(t.count('| tee identity_san_pt.txt || echo "identity.sh exit') == 1, "the pass-through step prints identity.sh's own exit code")
sys.exit(1 if fails else 0)
