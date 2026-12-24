#!/usr/bin/env python3
"""Rule 6 helper (critic 0d3ff60e F4): a speed feature's own test matches the launcher's SPEED_FEATURES start-line pattern against REAL launcher output.
default_plan_features_test.py runs its dry runs on two synthetic models only, where most features never switch on; for those, the feature's own test (which builds
the machine, model and server the feature needs) calls on() where the feature is on and off() under its own flag / --exact, and default_plan_features_test.py checks that
every feature it never saw on is covered this way. Not a test by itself."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache as mc


def feature(name):
    f = [x for x in mc.SPEED_FEATURES if x["name"] == name]
    if len(f) != 1:
        raise KeyError(f"no SPEED_FEATURES entry named {name!r}")
    return f[0]


def matches(name, out):
    """The launcher lines of `out` (or a list of lines) that match the feature's start-line pattern."""
    lines = out if isinstance(out, (list, tuple)) else str(out).splitlines()
    pat = feature(name)["on"]
    return [s for l in lines for s in [l[l.find("moe-cache:"):] if "moe-cache:" in l else ""] if s and re.search(pat, s)]


def count(name, out):
    return len(matches(name, out))


def _shown(m):
    return "" if len(m) == 1 or not m else ": " + " | ".join(x[:110] for x in m)


def on(check, name, out, what):
    m = matches(name, out)
    check(len(m) == 1, f"rule 6: {name}: its SPEED_FEATURES start line matches the real output exactly once ({what}; {len(m)} matches{_shown(m)})")


def off(check, name, out, what):
    m = matches(name, out)
    check(not m, f"rule 6: {name}: no start line saying it is on ({what}; {len(m)} matches{_shown(m)})")
