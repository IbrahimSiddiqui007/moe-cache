#!/usr/bin/env python3
"""DECODE-1424 (critic 274f85dd F5): patch 0112's integer mat-vec (GGML_VK_MMVQ_IQ=1, opt-in) quantizes the activations, so --exact sets it to 0 even when
you set it yourself, and says so at start; without --exact your value stays. The real launch path on launch_plan_test's fake Linux laptop, no model weights.
    python3 tests/mmvq_iq_exact_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


tmpd = tempfile.mkdtemp()
Q = os.path.join(tmpd, "qwen-like.gguf")
lp.make_synthetic_model(Q)
LINE = "moe-cache: --exact: your GGML_VK_MMVQ_IQ=1 is set to 0"


def run(user, exact):
    old = os.environ.pop("GGML_VK_MMVQ_IQ", None)
    if user is not None:
        os.environ["GGML_VK_MMVQ_IQ"] = user
    try:
        r = lp.run_case("linux", ["--ctx", "8192"] + (["--exact"] if exact else []), [], Q, tmpd, flag="--dry-run")
    finally:
        os.environ.pop("GGML_VK_MMVQ_IQ", None)
        if old is not None:
            os.environ["GGML_VK_MMVQ_IQ"] = old
    return r["rc"], (r["stdout"] or "") + "\n" + (r["stderr"] or "")


rc, out = run("1", True)
check(rc in (0, None) and LINE in out and "GGML_VK_MMVQ_IQ=0" in out, f"--exact with your GGML_VK_MMVQ_IQ=1: the server gets 0 and the start says so (rc {rc})")
rc, out = run("1", False)
check(LINE not in out and "GGML_VK_MMVQ_IQ=0" not in out, "without --exact your GGML_VK_MMVQ_IQ=1 stays (nothing added, nothing said)")
rc, out = run(None, True)
check(LINE not in out and "GGML_VK_MMVQ_IQ" not in out, "--exact without the variable: nothing added (0112 is off already)")
rc, out = run("0", True)
check(LINE not in out and "GGML_VK_MMVQ_IQ=0" not in out, "--exact with your GGML_VK_MMVQ_IQ=0: left alone (already off)")
print(f"{'FAIL' if fails else 'PASS'}: mmvq_iq_exact_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
