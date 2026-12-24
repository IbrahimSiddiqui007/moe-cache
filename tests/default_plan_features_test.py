#!/usr/bin/env python3
"""Rule 6 (owner 12-21 "Yes, all ON"): every built speed feature is ON for users where its own check passes, prints one line at start, has its own
off flag, and --exact turns all of them off. Driven by the launcher's own list (bin/moe_cache.py SPEED_FEATURES), so a new feature fails here
until it is listed with its flag and its start line:
  1. every *_DEFAULT_ON = True constant in bin/moe_cache.py is a listed feature
  2. every listed flag is a real launcher flag with a help line; every listed start line is printed somewhere in bin/moe_cache.py
  3. a flag that stands for an environment switch sets it (the feature reads one switch)
  4. dry runs on the synthetic MoE and looped models (linux, win; 8k and 64k): each feature's ON line at most once; never under its own flag;
     none under --exact
CPU only, no model weights.   python3 tests/default_plan_features_test.py"""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import launch_plan_test as lpt
import floor_test as ft
mc = lpt.mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

MC_FILE = str(mc.__file__)
SRC = open(MC_FILE, encoding="utf-8").read()
FEATS = mc.SPEED_FEATURES

# 1. every default-on switch is a listed feature
consts = sorted(set(re.findall(r"^([A-Z0-9_]+_DEFAULT_ON)\s*=\s*True\b", SRC, re.M)))
listed = {f["const"] for f in FEATS if f["const"]}
check(bool(consts), f"the launcher has default-on switches ({', '.join(consts)})")
for c in consts:
    check(c in listed, f"{c} is a listed speed feature (SPEED_FEATURES: flag + start line)")
for c in listed:
    check(c in consts, f"{c} named in SPEED_FEATURES exists as a default-on switch")

# 2. flags are real and documented; start lines are printed
h = subprocess.run([sys.executable, MC_FILE, "server", "--help"], capture_output=True, text=True, timeout=60)
help_text = h.stdout + h.stderr
names = [f["name"] for f in FEATS]
check(len(names) == len(set(names)), "feature names are unique")
flags = [f["flag"] for f in FEATS]
check(len(flags) == len(set(flags)), "every feature has its own off flag (no two share one)")
literals = [m.group(1) for m in re.finditer(r'f?"(moe-cache: [^"]*)"', SRC)]
for f in FEATS:
    check(bool(f["flag"]) and f["flag"].startswith("--no-"), f"{f['name']}: its own off flag ({f['flag']})")
    check(re.search(r"(?m)^" + re.escape(f["flag"]) + r"\s", help_text) is not None or f"\n{f['flag']} " in help_text or f" {f['flag']}  " in help_text,
          f"{f['name']}: {f['flag']} has a help line")
    # the start line is built from pieces: compare the regex's fixed head (up to its first special) with the source literals
    head = re.split(r"\\[bdsS(]|\.\*|\(\?|\[", f["on"].lstrip("^"), maxsplit=1)[0].replace("\\", "")
    tail = head[len("moe-cache: "):]
    check(any(l.startswith(head) for l in literals) or (len(tail) > 20 and tail in SRC), f"{f['name']}: its start line ({head!r}) is printed in bin/moe_cache.py")

# 3. flags that stand for an environment switch set it
for flag, (dest, env, val) in mc.FEATURE_OFF_FLAGS.items():
    check(any(f["flag"] == flag for f in FEATS), f"{flag} belongs to a listed feature")
    saved = os.environ.get(env)
    os.environ.pop(env, None)
    try:
        ap_ok = True
        try:
            mc.parse_server([flag, "m.gguf"])
        except SystemExit:
            ap_ok = False
        got = os.environ.get(env)
    finally:
        if saved is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = saved
    check(ap_ok and got == val, f"{flag} sets {env}={val} (got {got})")

# 4. dry runs: ON lines at most once, never under the feature's own flag, none under --exact
tmpd = tempfile.mkdtemp(prefix="feat-test-")
moe = os.path.join(tmpd, "synthetic-moe.gguf"); lpt.make_synthetic_model(moe)
loop = os.path.join(tmpd, "Inkling-2-Mini-twin.gguf"); ft.make_looped_model(loop)


def on_lines(r):
    out = (r.get("stdout") or "") + "\n" + (r.get("stderr") or "")
    lines = [l for l in out.splitlines() if l.startswith("moe-cache:")]
    return {f["name"]: sum(1 for l in lines if re.search(f["on"], l)) for f in FEATS}


seen_on = set()
with tempfile.TemporaryDirectory() as tmp:
    for mname in ("linux", "win"):
        for mlabel, model in (("MoE", moe), ("looped", loop)):
            for ctx in ("8192", "65536"):
                base = ["--ctx", ctx]
                r = lpt.run_case(mname, base, [], model, tmp)
                if r["rc"] not in (0, None):
                    check(False, f"{mname} {mlabel} {ctx}: the default dry run runs (rc {r['rc']})")
                    continue
                d = on_lines(r)
                for n, k in d.items():
                    check(k <= 1, f"{mname} {mlabel} {ctx}: {n}: its ON line at most once ({k})")
                    if k:
                        seen_on.add(n)
                ex = on_lines(lpt.run_case(mname, base + ["--exact"], [], model, tmp))
                on_ex = [n for n, k in ex.items() if k]
                check(not on_ex, f"{mname} {mlabel} {ctx}: --exact turns every speed feature off" + (f" (still on: {', '.join(on_ex)})" if on_ex else ""))
                for f in FEATS:
                    if not d.get(f["name"]):
                        continue
                    off = on_lines(lpt.run_case(mname, base + [f["flag"]], [], model, tmp))
                    check(not off[f["name"]], f"{mname} {mlabel} {ctx}: {f['flag']} turns {f['name']} off")
print("features seen ON in these fixtures: " + (", ".join(sorted(seen_on)) or "none"))
# 5. critic 0d3ff60e F4: a feature these two fixtures never switch on is covered by its own test, which matches the start-line pattern against REAL output
#    (speed_feature_probe.on where it is on, .off under its flag / --exact); the quick suite runs those tests
OWN_TESTS = {"MTP drafting": "mtp_default_test.py", "n-gram drafting": "ngram_default_test.py", "hand-over (decode graphs handed to the plugin)": "handover_default_launch_test.py",
             "looped-model compact bias": "inkling_loop_test.py", "dense spill margin": "dense_spill_margin_launch_test.py", "long-prompt mode (-ub 4096)": "long_prompt_test.py",
             "auto-tune": "autotune_test.py"}
quick = open(os.path.join(HERE, "..", "tools", "run_quick_tests.sh"), encoding="utf-8").read()
for f in FEATS:
    if f["name"] in seen_on:
        continue
    t = OWN_TESTS.get(f["name"])
    src = open(os.path.join(HERE, t), encoding="utf-8").read() if t and os.path.exists(os.path.join(HERE, t)) else ""
    n_on = len(re.findall(r"\.on\(check, " + re.escape(repr(f["name"]).replace("'", '"')), src))
    n_off = len(re.findall(r"\.off\(check, " + re.escape(repr(f["name"]).replace("'", '"')), src))
    check(bool(t) and n_on >= 1 and n_off >= 1 and re.search(r"(?<![\w])" + re.escape(t[:-3]) + r"(?![\w])", quick) is not None,
          f"{f['name']}: never on in these fixtures, so its own test ({t}) matches its start line on real output (on {n_on}, off {n_off}) and runs in the quick suite")
check(bool(seen_on), "at least one feature is ON in the fixtures (the dynamic part checks something)")

print("default plan features test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
