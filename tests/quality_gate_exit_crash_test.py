#!/usr/bin/env python3
"""tools/quality_gate.py: a llama-perplexity that crashes only at exit, after it printed all of its results, does not fail the gate
(the NVIDIA Linux driver 620.85 exit bug, PATCH-1336 P5); a crash before the last result line, or any other non-zero exit, still fails."""
import os, shutil, stat, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg      # noqa: E402
from no_core_dump import PRELUDE  # noqa: E402  (fakes that kill themselves write no core dump: tests/no_core_dump.py)

fails = 0
def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what); fails += not ok

KL = "Mean    KLD:   0.006 ±   0.0005\nSame top p: 95.4 ± 0.7 %\n"
BASE = "0.55.774.435 I Final estimate: PPL = 11.0690 +/- 1.16270\n"
check(qg.exit_crash_after_results(-11, KL, True), "SIGSEGV after the KL statistics: results used")
check(qg.exit_crash_after_results(134, KL, True), "SIGABRT through a shell (134) after the KL statistics: results used")
check(qg.exit_crash_after_results(-6, BASE, False), "SIGABRT after a base run's final estimate: results used")
check(not qg.exit_crash_after_results(-11, "Mean    KLD:   0.006\n", True), "SIGSEGV before 'Same top p': still a failure")
check(not qg.exit_crash_after_results(-11, KL, False), "a base run needs its own final line: still a failure")
check(not qg.exit_crash_after_results(1, KL, True), "exit 1 (an ordinary error): still a failure")
check(not qg.exit_crash_after_results(-9, KL, True), "SIGKILL: still a failure")

# through run_ppl with a fake binary that prints the KL block and then kills itself with SIGSEGV
d = tempfile.mkdtemp(prefix="qg-exit-")
fake = os.path.join(d, "llama-perplexity")
for crash_first in (False, True):
    body = (PRELUDE + "import os, signal, sys\n" + ("os.kill(os.getpid(), signal.SIGSEGV)\n" if crash_first else "") +
            f"sys.stdout.write({KL!r}); sys.stdout.flush()\nos.kill(os.getpid(), signal.SIGSEGV)\n")
    open(fake, "w").write(f"#!{sys.executable}\n" + body)
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    a = types.SimpleNamespace(perplexity=fake, model="m.gguf", text="t.txt", chunks=3, ngl="99", n_cpu_moe="999", common_args="")
    qg.EXIT_CRASHES.clear(); qg.EXIT_CRASH_ARMS.clear()
    log = os.path.join(d, "kl.log")
    try:
        out = qg.run_ppl(a, "base.kld", True, {}, [], log)
        got = "used" if "Same top p" in out and qg.EXIT_CRASHES == ["kl.log"] else "wrong"
    except SystemExit as e:
        got = f"exit {e.code}"
    want = "exit 2" if crash_first else "used"
    check(got == want, f"run_ppl, fake binary {'crashes before printing' if crash_first else 'prints, then crashes'}: {got} (want {want})")
# critic 94a80126 F3: crashes are counted per arm with a ceiling, and a candidate-only crash is not reported as the driver's
body = PRELUDE + f"import os, signal, sys\nsys.stdout.write({KL!r}); sys.stdout.flush()\nos.kill(os.getpid(), signal.SIGSEGV)\n"
open(fake, "w").write(f"#!{sys.executable}\n" + body); os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
qg.EXIT_CRASHES.clear(); qg.EXIT_CRASH_ARMS.clear(); qg.EXIT_CRASH_MAX = 1
qg.run_ppl(a, "base.kld", True, {}, [], os.path.join(d, "kl_candidate.log"))
check(qg.EXIT_CRASH_ARMS == {"candidate": 1}, f"the crash is counted for the candidate arm [{qg.EXIT_CRASH_ARMS}]")
check(qg.exit_crash_verdict(qg.EXIT_CRASH_ARMS).startswith("candidate only"), "candidate crashed, base and floor did not: the verdict says it cannot be told from a candidate bug")
try:
    qg.run_ppl(a, "base.kld", True, {}, [], os.path.join(d, "kl_candidate.log")); got = "used"
except SystemExit as e:
    got = f"exit {e.code}"
check(got == "exit 2", f"a second exit crash of the same arm passes the ceiling of 1: {got} (want exit 2)")
check(qg.exit_crash_verdict({"floor": 1}).startswith("seen in a non-candidate"), "a floor-arm crash alone: consistent with the driver's exit crash")
check(qg.exit_crash_verdict({"candidate": 1, "base": 1}).startswith("seen in a non-candidate"), "candidate and base crashed: consistent with the driver's exit crash")
check(qg.exit_crash_verdict({}) == "none", "no crash: none")
check(qg.exit_crash_arm("/x/kl_stock.log") == "base" and qg.exit_crash_arm("kl_plugin_base.log") == "base" and qg.exit_crash_arm("kl_floor.log") == "floor", "arm names from the log names")
shutil.rmtree(d, ignore_errors=True)
print("quality_gate exit-crash checks:", "all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
