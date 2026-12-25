#!/usr/bin/env python3
"""A workflow step name with ": " (or " #") in it must be quoted: unquoted it is invalid YAML, GitHub then ignores the whole file (no workflow_dispatch, every
push run fails in 0 s). 53caa47 did this to windows.yml. Text check, no yaml library; uses PyYAML as well when it is installed.
   python3 tests/workflow_yaml_test.py"""
import glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = []
files = sorted(glob.glob(os.path.join(ROOT, ".github", "workflows", "*.yml")))
for f in files:
    text = open(f, encoding="utf-8").read()
    for n, line in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*(?:-\s+)?(name|run-name|description):\s+(.*)$", line)
        if not m:
            continue
        v = m.group(2).strip()
        if v and v[0] not in "\"'|>[{&*!" and (": " in v or " #" in v or v.endswith(":")):
            bad.append(f"{os.path.basename(f)}:{n}: unquoted '{m.group(1)}' value with ': ' or ' #' in it")
    try:
        import yaml
        yaml.safe_load(text)
    except ImportError:
        pass
    except Exception as e:
        bad.append(f"{os.path.basename(f)}: not valid YAML ({str(e).splitlines()[-1]})")
for b in bad:
    print("  FAIL " + b)
print(("  ok   " if not bad else "  FAIL ") + f"{len(files)} workflow files: step names are valid YAML")
# audit rows 17 + 30 (source-text guards, cheap): quick runs on claude/** pushes (R13: merge after CI is green); a tag is checked against the launcher's VERSION and the plugin banner
q = open(os.path.join(os.path.dirname(files[0]), "quick.yml"), encoding="utf-8").read(); rl = open(os.path.join(os.path.dirname(files[0]), "release.yml"), encoding="utf-8").read()
for ok, what in (("claude/**" in q, "quick.yml runs on claude/** pushes"), ("bin/moe_cache.py VERSION is" in rl and "banner does not say" in rl, "release.yml checks the tag against VERSION and the plugin banner")):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok: bad.append(what)
# TOOLS-1654 N2: quick.yml runs its checks as several jobs; the job named "quick" (the required check on experimental and main) must run after ALL of them,
# also when one failed, was cancelled or was skipped (if: always()), and pass only when each one's result is success (a skipped shard is no pass)
def quick_gate_problems(text):
    import yaml
    jobs = (yaml.safe_load(text) or {}).get("jobs") or {}
    g = jobs.get("quick")
    if not g:
        return ["quick.yml has no job named quick (the required check)"]
    out = []
    others = sorted(k for k in jobs if k not in ("quick", "record"))
    needs = g.get("needs") or []
    needs = [needs] if isinstance(needs, str) else list(needs)
    if sorted(needs) != others:
        out.append("job quick needs %s, not every other job %s" % (sorted(needs), others))
    if str(g.get("if", "")).replace(" ", "") not in ("always()", "${{always()}}"):
        out.append("job quick has no 'if: always()' (it would be skipped, not failed, when a job it needs is red)")
    script = "\n".join(str(st.get("run", "")) for st in g.get("steps") or [])
    for n in others:
        if not re.search(r'"\$\{\{\s*needs\.%s\.result\s*\}\}"\s*=\s*success' % re.escape(n), script):
            out.append("job quick does not require needs.%s.result = success" % n)
    # critic 6d6bfb00 F1: a matrix job's plain output keeps one leg's value, so each shard writes its own sha_<i> and the gate compares every one
    for n in others:
        shards = ((jobs[n].get("strategy") or {}).get("matrix") or {}).get("shard")
        if not shards:
            continue
        outs = jobs[n].get("outputs") or {}
        for i in shards:
            if "sha_%s" % i not in outs:
                out.append("job %s has no output sha_%s for shard %s" % (n, i, i))
            if not re.search(r"needs\.%s\.outputs\.sha_%s\b" % (re.escape(n), i), script):
                out.append("job quick does not compare shard %s's commit (needs.%s.outputs.sha_%s)" % (i, n, i))
    rn = (jobs.get("record") or {}).get("needs")
    if rn not in ("quick", ["quick"]):
        out.append("job record needs %r, not quick" % (rn,))
    return out
try:
    import yaml  # noqa: F401
    have_yaml = True
except ImportError:
    have_yaml = False
if have_yaml:
    p = quick_gate_problems(q)
    for b in p:
        print("  FAIL " + b)
    print(("  ok   " if not p else "  FAIL ") + "quick.yml: the job quick fails unless every quick job succeeded (skipped, cancelled and failed count as red)")
    bad += p
    # the check itself catches a gate that would pass a skipped job
    for broken, what in ((q.replace("    if: always()\n", "", 1), "no if: always()"),
                         (q.replace('[ "${{ needs.quick-cpp.result }}" = success ] && ', "", 1), "a need's result not checked"),
                         (q.replace("needs: [quick-cpp, quick-tests, quick-py38, quick-rust]", "needs: [quick-cpp]", 1), "a job left out of needs"),
                         (q.replace("needs: [quick-cpp, quick-tests, quick-py38, quick-rust]", "needs: [quick-cpp, quick-tests, quick-rust]", 1), "quick-py38 left out of needs"),
                         (q.replace("needs: [quick-cpp, quick-tests, quick-py38, quick-rust]", "needs: [quick-cpp, quick-tests, quick-py38]", 1), "quick-rust left out of needs (TEST-1775)"),
                         (q.replace(' "${{ needs.quick-tests.outputs.sha_3 }}"', "", 1), "a shard's commit not compared")):
        ok = broken != q and bool(quick_gate_problems(broken))
        print(("  ok   " if ok else "  FAIL ") + "the quick-gate check refuses a quick.yml with " + what)
        if not ok: bad.append("quick-gate check misses: " + what)
else:
    print("  skip quick-gate check (no PyYAML)")
    if os.environ.get("CI"):
        bad.append("PyYAML missing in CI: the quick-gate check did not run")
sys.exit(1 if bad else 0)
