#!/usr/bin/env python3
"""TOOLS-1878 (owner E-509): quick, windows, identity and llama_patched cancel a branch's older run when a newer one starts, and never
cancel a run of experimental, main, a tag, a schedule or a release (each of those gets its own group: the run id). The concurrency
groups are read from the workflow files and evaluated here with a small evaluator of GitHub expressions (==, !=, &&, ||, !, parens,
startsWith, contains; && and || return an operand, as GitHub does; string compares ignore case). No yaml library needed."""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, ".github", "workflows")
fails = []

def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TOK = re.compile(r"\s*(?:('(?:[^']|'')*')|(==|!=|&&|\|\||[()!,])|([A-Za-z_][\w.\-]*))")

def tokens(s):
    out, i = [], 0
    while i < len(s):
        if s[i:].strip() == "":
            break
        m = TOK.match(s, i)
        if not m:
            raise ValueError(f"cannot read expression at {s[i:]!r}")
        i = m.end()
        lit, op, name = m.groups()
        out.append(("s", lit[1:-1].replace("''", "'")) if lit else ("o", op) if op else ("n", name))
    return out

def evaluate(expr, ctx):
    t = tokens(expr)
    pos = [0]
    def peek():
        return t[pos[0]] if pos[0] < len(t) else (None, None)
    def take(v=None):
        k = peek()
        if v is not None and k[1] != v:
            raise ValueError(f"expected {v} in {expr!r}")
        pos[0] += 1
        return k
    def eq(a, b):
        return (a.lower() == b.lower()) if isinstance(a, str) and isinstance(b, str) else a == b
    def primary():
        k = take()
        if k[0] == "s":
            return k[1]
        if k == ("o", "("):
            v = orx()
            take(")")
            return v
        if k == ("o", "!"):
            return not primary()
        if k[0] == "n":
            if peek() == ("o", "("):
                take("(")
                args = [orx()]
                while peek() == ("o", ","):
                    take(",")
                    args.append(orx())
                take(")")
                f = k[1].lower()
                if f == "startswith":
                    return str(args[0]).lower().startswith(str(args[1]).lower())
                if f == "contains":
                    return str(args[1]).lower() in str(args[0]).lower()
                raise ValueError(f"function {k[1]} not known to this test")
            if k[1] in ("true", "false"):
                return k[1] == "true"
            return ctx.get(k[1], "")
        raise ValueError(f"unexpected {k} in {expr!r}")
    def cmp():
        a = primary()
        while peek() in (("o", "=="), ("o", "!=")):
            op = take()[1]
            b = primary()
            a = eq(a, b) if op == "==" else not eq(a, b)
        return a
    def andx():
        a = cmp()
        while peek() == ("o", "&&"):
            take()
            b = cmp()
            a = b if a else a
        return a
    def orx():
        a = andx()
        while peek() == ("o", "||"):
            take()
            b = andx()
            a = a if a else b
        return a
    v = orx()
    if pos[0] != len(t):
        raise ValueError(f"left over in {expr!r}")
    return v

def concurrency(name):
    text = open(os.path.join(W, name + ".yml"), encoding="utf-8").read()
    m = re.search(r"^concurrency:\n  group: (.*)\n  cancel-in-progress: (\S+)\n", text, re.M)
    if not m:
        return None, None
    return m.group(1), m.group(2)

def group(tmpl, ctx):
    return re.sub(r"\$\{\{(.*?)\}\}", lambda m: str(evaluate(m.group(1), ctx)), tmpl)

def ctx(**kw):
    c = {"github.ref": "", "github.workflow": "", "github.event_name": "push", "github.run_id": "0", "inputs.ref": ""}
    c.update({k.replace("__", "."): v for k, v in kw.items()})
    return c

def run(wf, rid, **kw):
    return group(G[wf], ctx(github__run_id=rid, **kw))

G = {}
for wf in ("quick", "windows", "identity", "llama_patched"):
    g, cancel = concurrency(wf)
    check(g is not None, f"{wf}.yml has a top-level concurrency block (group + cancel-in-progress)")
    if g is None:
        continue
    check(cancel == "true", f"{wf}.yml: cancel-in-progress: true (protected runs are exempt through their own group)")
    G[wf] = g
if len(G) == 4:
    # quick
    a = run("quick", "1", github__ref="refs/heads/claude/x"); b = run("quick", "2", github__ref="refs/heads/claude/x")
    check(a == b == "quick-refs/heads/claude/x", f"quick: two pushes to one claude/ branch share a group, so the newer cancels the older ({a})")
    check(run("quick", "1", github__ref="refs/heads/claude/y") != a, "quick: another branch has another group")
    for br in ("experimental", "main"):
        x, y = run("quick", "11", github__ref="refs/heads/" + br), run("quick", "12", github__ref="refs/heads/" + br)
        check(x != y and x.endswith("11"), f"quick: two {br} runs get their own groups (never cancelled): {x} / {y}")
    pr1 = run("quick", "1", github__ref="refs/pull/7/merge", github__event_name="pull_request")
    check(pr1 == run("quick", "2", github__ref="refs/pull/7/merge", github__event_name="pull_request"), "quick: a PR's newer run cancels its older one")
    # windows and identity
    for wf in ("windows", "identity"):
        d1 = run(wf, "1", github__ref="refs/heads/experimental", github__event_name="workflow_dispatch", inputs__ref="claude/x")
        d2 = run(wf, "2", github__ref="refs/heads/experimental", github__event_name="workflow_dispatch", inputs__ref="claude/x")
        check(d1 == d2 == f"{wf}-claude/x", f"{wf}: two dispatches for the same ref input share a group ({d1})")
        e1 = run(wf, "3", github__ref="refs/heads/claude/x", github__event_name="workflow_dispatch")
        check(e1 == run(wf, "4", github__ref="refs/heads/claude/x", github__event_name="workflow_dispatch"), f"{wf}: a dispatch with no ref input groups by its branch ({e1})")
        s1, s2 = run(wf, "5", github__ref="refs/heads/main", github__event_name="schedule"), run(wf, "6", github__ref="refs/heads/main", github__event_name="schedule")
        check(s1 != s2, f"{wf}: scheduled runs are never cancelled ({s1} / {s2})")
        for r in ("experimental", "main", "refs/heads/experimental"):
            p1 = run(wf, "7", github__ref="refs/heads/claude/z", github__event_name="workflow_dispatch", inputs__ref=r)
            p2 = run(wf, "8", github__ref="refs/heads/claude/z", github__event_name="workflow_dispatch", inputs__ref=r)
            check(p1 != p2, f"{wf}: dispatches for ref input '{r}' are never cancelled")
        p1 = run(wf, "9", github__ref="refs/heads/experimental", github__event_name="workflow_dispatch")
        check(p1 != run(wf, "10", github__ref="refs/heads/experimental", github__event_name="workflow_dispatch"), f"{wf}: a dispatch on experimental with no ref input is never cancelled")
    # llama_patched (direct and as a called workflow: github.workflow is the caller's name there)
    r1 = run("llama_patched", "1", github__workflow="release", github__ref="refs/tags/v0.4.0")
    r2 = run("llama_patched", "2", github__workflow="release", github__ref="refs/tags/v0.4.0")
    check(r1 != r2, f"llama_patched called by release on a tag: never cancelled ({r1} / {r2})")
    r3 = run("llama_patched", "3", github__workflow="release", github__ref="refs/heads/claude/x", github__event_name="workflow_dispatch")
    r4 = run("llama_patched", "4", github__workflow="release", github__ref="refs/heads/claude/x", github__event_name="workflow_dispatch")
    check(r3 != r4, "llama_patched called by a release dispatch on a branch: never cancelled")
    c1 = run("llama_patched", "5", github__workflow="patch-check", github__ref="refs/heads/claude/x")
    check(c1 == run("llama_patched", "6", github__workflow="patch-check", github__ref="refs/heads/claude/x"), f"llama_patched called by patch-check: a newer push cancels the older ({c1})")
    pg, _ = concurrency("patch_check")
    check(pg is not None and group(pg, ctx(github__workflow="patch-check", github__ref="refs/heads/claude/x")) != c1,
          "llama_patched's group never equals its caller patch-check's own group (no deadlock)")
    k1 = run("llama_patched", "7", github__workflow="llama-patched", github__ref="refs/heads/ci/llama-patched")
    check(k1 == run("llama_patched", "8", github__workflow="llama-patched", github__ref="refs/heads/ci/llama-patched"), "llama_patched: two pushes to ci/llama-patched share a group")
    for br in ("experimental", "main"):
        check(run("llama_patched", "9", github__workflow="kit-patched", github__ref="refs/heads/" + br) != run("llama_patched", "10", github__workflow="kit-patched", github__ref="refs/heads/" + br),
              f"llama_patched on {br}: never cancelled")
    rel = open(os.path.join(W, "release.yml"), encoding="utf-8").read()
    check(re.search(r"^name: release$", rel, re.M) is not None and "uses: ./.github/workflows/llama_patched.yml" in rel,
          "release.yml is named 'release' (the name llama_patched's group exempts) and still calls llama_patched.yml")
    check("concurrency:" not in rel, "release.yml has no concurrency of its own (nothing cancels a release)")
# the evaluator itself
check(evaluate("'a' == 'A' && 'x' || 'y'", {}) == "x" and evaluate("!('a' != 'a') && startsWith('refs/tags/v1', 'refs/tags/')", {}) is True,
      "self-check: the evaluator follows GitHub's && / || / == rules")
q = open(os.path.join(W, "quick.yml"), encoding="utf-8").read()
check("do NOT also dispatch quick after a push" in q, "quick.yml says not to dispatch quick after a push (a push to claude/** already runs it)")
print("all ok" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
