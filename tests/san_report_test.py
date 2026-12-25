#!/usr/bin/env python3
"""TOOLS-1715: tools/ci/san_report.py, the sanitize job's verdict on a log."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "ci"))
import san_report  # noqa: E402

ACTIVE = "moe-cache: pass-through mode (no cache), layers all\n"
OURS = "==123==ERROR: AddressSanitizer: heap-buffer-overflow\n    #0 0x1 in exec_run_prepared src/mc_exec.inl:400\n"
THEIRS = "==123==ERROR: AddressSanitizer: heap-use-after-free\n    #0 0x1 in llama_free llama.cpp/src/llama.cpp:10\n"
TSAN_THEIRS = "WARNING: ThreadSanitizer: data race\n    #0 ggml_graph_compute ggml-cpu.c:1\n"
fails = 0


def check(name, want_ok, txt, rc=None, need_active=False):
    global fails
    ok, out = san_report.verdict(txt, rc, need_active)
    if ok != want_ok:
        fails += 1
        print(f"FAIL {name}: ok={ok}, wanted {want_ok}: {out}")
    else:
        print(f"ok   {name}")


check("clean active log", True, ACTIVE, 0, True)
check("report in plugin code fails", False, ACTIVE + OURS, 1)
check("report only in llama.cpp passes", True, ACTIVE + THEIRS, 1)
check("tsan llama-only report with tsan's exit 66 passes", True, ACTIVE + TSAN_THEIRS, 66)
check("death by signal 134 fails (ENGINE-1712)", False, ACTIVE, 134)
check("glibc heap message fails, whoever wrote it", False, ACTIVE + "corrupted size vs. prev_size while consolidating\n", 0)
check("double free fails", False, ACTIVE + "free(): double free detected in tcache 2\n" + "double free or corruption (out)\n", 0)
check("inactive plugin fails with --need-active", False, "llama-bench output only\n", 0, True)
check("disabled plugin fails with --need-active", False, ACTIVE + "moe-cache: X - plugin disabled, the model loads the normal way\n", 0, True)
check("inactive plugin passes without --need-active", True, "nothing\n", 0, False)
check("cache mode counts as active", True, "moe-cache: cache mode, 0.20 GiB, 72 tensors in g.gguf, layers all\n", 0, True)
check("platform.h frame counts as ours", False, "==9==ERROR: AddressSanitizer: SEGV\n    #0 x in f src/platform.h:12\n", 1)
sys.exit(1 if fails else 0)
