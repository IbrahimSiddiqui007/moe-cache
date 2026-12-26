#!/usr/bin/env python3
"""TOOLS-1715: the sanitize job's verdict on one log (was inline in .github/workflows/sanitize.yml).

usage: san_report.py LOG [--rc N] [--need-active]
A sanitizer report fails only when one of its stack frames is plugin code (reports only inside llama.cpp are printed, not ours to fix).
--rc N: the program's exit code; a death by signal (N >= 128, e.g. 134 = abort, glibc heap check) or a glibc heap message fails too,
        whoever wrote it (ENGINE-1712: 'corrupted size vs. prev_size' at llama-bench exit). TSan's own exit code 66 alone is not a failure.
--need-active: the log must show the plugin active ('moe-cache: cache mode' or 'moe-cache: pass-through mode', and not 'plugin disabled').
"""
import re
import sys

OURS = re.compile(r"mc_[a-z_]+\.(?:inl|h)|moe_cache_plugin\.cpp|platform\.h|libggml-moe-cache")
GLIBC = re.compile(r"corrupted size vs\. prev_size|double free or corruption|free\(\): invalid|malloc\(\): |munmap_chunk\(\): invalid|corrupted double-linked list")


def verdict(txt, rc=None, need_active=False):
    """returns (ok, lines)"""
    out = []
    reports = re.split(r"(?=WARNING: ThreadSanitizer|==\d+==ERROR: AddressSanitizer)", txt)[1:]
    ours = [r for r in reports if OURS.search(r)]
    out.append(f"{len(reports)} sanitizer reports, {len(ours)} in plugin code")
    for r in ours[:5]:
        out.append(r[:3000])
        out.append("....")
    ok = not ours
    heap = GLIBC.findall(txt)
    if heap:
        out.append("FAIL: glibc heap check: " + "; ".join(sorted(set(heap))))
        ok = False
    if rc is not None and rc >= 128:
        out.append(f"FAIL: the program died by signal (exit code {rc})")
        ok = False
    if need_active and ("plugin disabled" in txt or not re.search(r"moe-cache: (cache mode|pass-through mode)", txt)):
        out.append("FAIL: the plugin was not active in this run")
        ok = False
    return ok, out


def main(argv):
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    rc = None
    if "--rc" in argv:
        rc = int(argv[argv.index("--rc") + 1])
    ok, out = verdict(open(argv[0], errors="replace", encoding="utf-8").read(), rc, "--need-active" in argv)
    print("\n".join(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
