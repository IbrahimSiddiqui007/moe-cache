#!/usr/bin/env python3
"""LAUNCHER-1641 (upstream note, so a pin bump is noticed): at the pinned llama.cpp (b13565) llama-server does not parse per-request drafting parameters
(tools/server/server-schema.cpp: speculative.n_max / n_min / p_min sit inside `#if 0`, "TODO: ... disable speculative parameter adjustments for now"). The MTP default is
therefore a per-machine rule at start, not a run-time probe that turns drafting off per request. This test reads the pinned server source and FAILS when that block is
enabled, so a pin bump revisits the probe. No source tree on disk (LLAMA_SRC, ../llama-<pin> or ../llama-<pin>-plain next to this checkout): skipped, said."""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def inside_if0(text, needle):
    """True when the first line holding `needle` sits inside an `#if 0` block (nested #if counted)."""
    depth, zero = 0, []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            depth += 1
            zero.append(re.match(r"#if\s+0\b", s) is not None)
        elif s.startswith("#endif") and depth:
            depth -= 1
            zero.pop()
        elif s.startswith("#else") and zero:
            zero[-1] = not zero[-1]
        if needle in line:
            return any(zero)
    return None          # not found


# the detector itself
check(inside_if0("a\n#if 0\nx(\"speculative.n_max\")\n#endif\n", "speculative.n_max") is True, "detector: inside #if 0")
check(inside_if0("a\n#if 1\nx(\"speculative.n_max\")\n#endif\n", "speculative.n_max") is False, "detector: an enabled block")
check(inside_if0("#if 0\n#else\nx(\"speculative.n_max\")\n#endif\n", "speculative.n_max") is False, "detector: the #else half of #if 0 is enabled")
check(inside_if0("x(\"speculative.n_max\")\n", "speculative.n_max") is False and inside_if0("y\n", "speculative.n_max") is None, "detector: plain code, and not found")

readme = open(os.path.join(HERE, "patches", "llama.cpp", "README.md")).read()
m = re.search(r"\*\*Pinned base:\*\* release `(b\d+)`", readme)
pin = m.group(1) if m else None
check(pin is not None, f"patches/llama.cpp/README.md names the pinned base ({pin})")
up = os.path.dirname(HERE)
cands = [os.environ.get("LLAMA_SRC")] + ([os.path.join(up, f"llama-{pin}"), os.path.join(up, f"llama-{pin}-plain")] if pin else [])
src = next((c for c in cands if c and os.path.isfile(os.path.join(c, "tools", "server", "server-schema.cpp"))), None)
if src is None:
    print(f"  skip: no llama.cpp {pin} tree with tools/server/server-schema.cpp (set LLAMA_SRC); the per-request drafting block is not checked here")
else:
    text = open(os.path.join(src, "tools", "server", "server-schema.cpp"), encoding="utf-8", errors="replace").read()
    r = inside_if0(text, '"speculative.n_max"')
    check(r is not None, f"{src}: server-schema.cpp still names speculative.n_max (if it moved, find where per-request drafting is parsed now)")
    check(r is not False, "the per-request drafting block is still compiled out at this pin" + ("" if r is not False else ": per-request drafting params are ON now, revisit the LAUNCHER-1641 run-time probe (a request could turn drafting off when it loses)"))

print("mtp_pin_spec_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
