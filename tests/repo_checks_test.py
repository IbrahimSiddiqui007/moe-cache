#!/usr/bin/env python3
"""repo_checks_test suite (29 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/repo_checks_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: doc_links_test ====
#!/usr/bin/env python3
"""Every relative link in the repository's Markdown files points at a file or folder that exists (tools/check_doc_links.py), and the README stays short.
   python3 tests/doc_links_test.py"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "check_doc_links.py")], capture_output=True, text=True)
print(r.stdout.strip())
m = __import__("re").search(r"link check: (\d+) files", r.stdout)
if not m or int(m.group(1)) < 10:      # audit row 16: an empty file list used to print "0 files, 0 broken" and pass
    print("FAIL: the link check saw fewer than 10 Markdown files"); sys.exit(1)
n = len(open(os.path.join(HERE, "README.md"), encoding="utf-8").read().split("\n"))
print(f"README.md: {n} lines (limit: under 200)")
# audit row 16: outside a git checkout the check walks the folder (a copy of the tool in a temp tree with one good and one broken link), and an empty tree is an error
import shutil, tempfile
T = tempfile.mkdtemp(prefix="moe-doclinks-")
os.makedirs(os.path.join(T, "tools")); shutil.copy(os.path.join(HERE, "tools", "check_doc_links.py"), os.path.join(T, "tools"))
open(os.path.join(T, "A.md"), "w").write("[ok](B.md) [bad](nope.md)\n"); open(os.path.join(T, "B.md"), "w").write("x\n"); open(os.path.join(T, "C.md"), "w").write("see `docs/gone.md` and `tools/check_doc_links.py` and `docs/*.md`\n")
r2 = subprocess.run([sys.executable, os.path.join(T, "tools", "check_doc_links.py")], capture_output=True, text=True, env=dict(os.environ, GIT_DIR=os.path.join(T, "no-such")))
ok2 = r2.returncode == 1 and "nope.md" in r2.stdout and "3 files" in r2.stdout and "docs/gone.md" in r2.stdout and "*.md" not in r2.stdout.replace("check", "")
print(("  ok   " if ok2 else "  FAIL ") + f"no git: the folder is walked and the broken link is found ({r2.returncode}, {r2.stdout.strip()[:80]})")
shutil.rmtree(T, ignore_errors=True)
# DOCS-1546: anchors are checked the way GitHub spells headings (the README's old "#get-started" link went unnoticed)
T = tempfile.mkdtemp(prefix="moe-doclinks-")
os.makedirs(os.path.join(T, "tools")); shutil.copy(os.path.join(HERE, "tools", "check_doc_links.py"), os.path.join(T, "tools"))
open(os.path.join(T, "A.md"), "w").write("[ok](B.md#quick-start) [ok2](B.md#modes-that-change-tokens-on-by-default-when-measured-as-a-win---exact-turns-all-off) [ok3](B.md#faq-1) [ok4](E.md#faq-2)\n[bad](B.md#get-started)\n")
open(os.path.join(T, "B.md"), "w").write("## Quick start\n## Modes that change tokens: on by default when measured as a win, `--exact` turns all off\n## FAQ\n## FAQ\n")
open(os.path.join(T, "C.md"), "w").write("# A title\n[self](#a-title) [self-bad](#nothing)\n")
open(os.path.join(T, "D.md"), "w").write("# x\n")
open(os.path.join(T, "E.md"), "w").write("## FAQ\n## FAQ-1\n## FAQ\n")      # GitHub: faq, faq-1, faq-2 (a repeat skips a slug that is taken)
r3 = subprocess.run([sys.executable, os.path.join(T, "tools", "check_doc_links.py"), "A.md", "C.md"], capture_output=True, text=True, cwd=T)
ok3 = r3.returncode == 1 and "B.md#get-started" in r3.stdout and "#nothing" in r3.stdout and "2 broken" in r3.stdout and "quick-start" not in r3.stdout and "faq-1" not in r3.stdout and "faq-2" not in r3.stdout
print(("  ok   " if ok3 else "  FAIL ") + f"a missing heading anchor is reported, real ones (punctuation, repeats, a repeat that meets a taken slug, same file) pass ({r3.stdout.strip()[-60:]})")
shutil.rmtree(T, ignore_errors=True)
# a release kit has no .git and ships only part of the docs: its links into benchmarks/ and archive/ are not there, so outside a checkout only "files were seen" counts
in_checkout = os.path.exists(os.path.join(HERE, ".git"))
if not in_checkout and r.returncode != 0:
    print("  note: no git checkout (a release kit): broken links to folders that are not shipped are not an error here")
sys.exit(0 if (r.returncode == 0 or not in_checkout) and n < 200 and ok2 and ok3 else 1)
# ==== end: doc_links_test ====
# ==== case: text_encoding_test ====
#!/usr/bin/env python3
"""TOOLS-1780: every text-mode open() / os.fdopen() / io.open() / Path.read_text / write_text in the shipped Python (bin, tools, planner, ui, packaging) names its encoding.
On Windows the default is cp1252, so writing U+2248 (the almost-equal sign) crashed a bench with UnicodeEncodeError and a file written there could not be read back on Linux.
   python3 tests/text_encoding_test.py"""
import ast, os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "work", "node_modules", "__pycache__", "build", "vendor", "archive", "tests", "third_party", "patches", "rust", "src"}
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def unnamed_encoding(src):
    """-> [(line, kind)] of text-mode file calls without encoding= (a dynamic mode counts as text; binary modes and os.open do not)."""
    out = []
    for n in ast.walk(ast.parse(src)):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Name) and f.id == "open":
            kind, pos = "open", 1
        elif isinstance(f, ast.Attribute) and f.attr == "open" and isinstance(f.value, ast.Name) and f.value.id == "io":
            kind, pos = "io.open", 1
        elif isinstance(f, ast.Attribute) and f.attr == "fdopen":
            kind, pos = "fdopen", 1
        elif isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
            kind, pos = f.attr, None
        else:
            continue
        if any(k.arg == "encoding" or k.arg is None for k in n.keywords):
            continue
        mode = "r"
        if pos is not None:
            node = n.args[pos] if len(n.args) > pos else None
            for k in n.keywords:
                if k.arg == "mode":
                    node = k.value
            if node is not None:
                if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                    out.append((n.lineno, kind + " (dynamic mode)"))
                    continue
                mode = node.value
        if "b" in mode or (kind == "open" and not n.args and not n.keywords):
            continue
        out.append((n.lineno, kind))
    return out


# the checker itself
check(unnamed_encoding('open("a", "w")') == [(1, "open")], "the checker finds open(path, 'w') without an encoding")
check(unnamed_encoding('open("a")') == [(1, "open")], "the checker finds a plain read")
check(unnamed_encoding('open("a", "w", encoding="utf-8")') == [], "the checker accepts encoding=")
check(unnamed_encoding('open("a", "wb")') == [] and unnamed_encoding("os.open(p, os.O_RDONLY)") == [], "binary modes and os.open are not text")
check(unnamed_encoding('os.fdopen(fd, "w")') == [(1, "fdopen")] and unnamed_encoding('p.write_text("x")') == [(1, "write_text")], "fdopen and write_text are found")

# the repository: the tracked .py files of the shipped folders (git ls-files; without git the folders are walked)
SHIPPED = ("bin/", "tools/", "planner/", "ui/", "packaging/")
try:
    files = subprocess.run(["git", "ls-files", "*.py"], cwd=HERE, capture_output=True, text=True, timeout=60, check=True).stdout.split("\n")
except Exception:
    files = [os.path.relpath(os.path.join(dp, f), HERE) for dp, dn, fn in os.walk(HERE) if not set(dp.split(os.sep)) & SKIP_DIRS for f in fn if f.endswith(".py")]
bad = []
for rel in files:
    rel = rel.replace(os.sep, "/")
    p = os.path.join(HERE, rel)
    if rel.endswith(".py") and rel.startswith(SHIPPED) and os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            for ln, kind in unnamed_encoding(fh.read()):
                bad.append(f"{rel}:{ln} {kind}")
check(not bad, "no text-mode open / fdopen / read_text / write_text without encoding= in bin, tools, planner, ui, packaging" + ("" if not bad else ": " + ", ".join(bad[:20])))

# a forced non-UTF-8 locale really breaks a plain open (so the test above guards something) and not one with encoding=
env = dict(os.environ, PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="C", PYTHONIOENCODING="ascii")
code = ("import sys, tempfile, os\n"
        "p = os.path.join(tempfile.mkdtemp(), 'x.txt')\n"
        "try:\n    open(p, 'w').write('a \\u2248 b'); print('plain-ok')\nexcept UnicodeEncodeError: print('plain-fails')\n"
        "open(p, 'w', encoding='utf-8').write('a \\u2248 b'); print(open(p, encoding='utf-8').read() == 'a \\u2248 b')\n")
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=30)
check(r.stdout.split() == ["plain-fails", "True"], "under a forced ASCII locale a plain open() fails on U+2248 and open(encoding='utf-8') round-trips it (got %r %s)" % (r.stdout, r.stderr[-120:]))
print("text encoding test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
# ==== end: text_encoding_test ====
# ==== case: workflow_yaml_test ====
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
# ==== end: workflow_yaml_test ====
# ==== case: readme_margin_test ====
#!/usr/bin/env python3
"""PREFILL-103: the README tells how to reserve GPU memory for the desktop, and the option it names exists in the launcher. Text check.
   python3 tests/readme_margin_test.py"""
import os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

readme = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
ok1 = "`--gpu-margin GiB`" in readme
a, _, _ = mc.parse_server(["m.gguf", "--gpu-margin", "3"])
ok2 = a.gpu_margin == 3.0
ok3 = "--gpu-margin GiB" in mc.SERVER_HELP
print(("  ok   " if ok1 else "  FAIL ") + "README names --gpu-margin GiB")
print(("  ok   " if ok2 else "  FAIL ") + "the launcher parses --gpu-margin 3")
print(("  ok   " if ok3 else "  FAIL ") + "the server help describes it")
sys.exit(0 if ok1 and ok2 and ok3 else 1)
# ==== end: readme_margin_test ====
# ==== case: no_handover_test ====
#!/usr/bin/env python3
"""DEFAULTS-1613 (rule 6): the hand-over's own off flag. --no-handover turns it off like NJAE_HANDOVER=0 and wins over NJAE_HANDOVER=1;
without it the environment decides as before; --exact also keeps it off (handover_scope_why). No process is started."""
import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
saved = os.environ.get("MOE_CACHE_HANDOVER")
try:
    os.environ.pop("MOE_CACHE_HANDOVER", None)
    a, extra, _ = mc.parse_server(["m.gguf", "--no-handover"])
    check(a.no_handover is True and "--no-handover" not in extra, "--no-handover is the launcher's flag, not passed to llama-server")
    check(mc.handover_switch() == (False, True), "--no-handover: off")
    os.environ["MOE_CACHE_HANDOVER"] = "1"
    check(mc.handover_switch() == (False, True), "--no-handover wins over NJAE_HANDOVER=1")
    a2 = types.SimpleNamespace()
    cmd = ["llama-server", "-m", "m.gguf"]
    out = mc.handover_stage(a2, list(cmd), {}, 65536, "llama-server", None, [])
    check(out == cmd and a2.handover_on is False and a2.handover_why == "--no-handover", "handover_stage: command unchanged, off, why '--no-handover'")
    mc.parse_server(["m.gguf"])
    check(mc.handover_switch() == (True, False), "without the flag NJAE_HANDOVER=1 asks for it again (the flag is per start)")
    os.environ["MOE_CACHE_HANDOVER"] = "0"
    check(mc.handover_switch() == (False, True), "NJAE_HANDOVER=0 still turns it off")
    os.environ.pop("MOE_CACHE_HANDOVER", None)
    check(mc.handover_switch() == (False, False), "no flag, no variable: the default decides")
    a3, _, _ = mc.parse_server(["m.gguf", "--exact"])
    check(mc.handover_scope_why(a3, cmd, 65536, "llama-server", None, []) == "--exact", "--exact keeps the hand-over off (handover_scope_why)")
finally:
    if saved is None:
        os.environ.pop("MOE_CACHE_HANDOVER", None)
    else:
        os.environ["MOE_CACHE_HANDOVER"] = saved
    mc.HANDOVER_FLAG_OFF[0] = False
print("no_handover_test: " + ("all passed" if not FAILS else f"{len(FAILS)} FAILED"))
sys.exit(1 if FAILS else 0)
# ==== end: no_handover_test ====
# ==== case: min_python_syntax_test ====
#!/usr/bin/env python3
"""TOOLS-1780 (critic G1): every shipped .py must still parse on the oldest Python we support (3.8+: README, the launcher's docstring). The checking Python is newer, so this cannot just
compile the files: it parses with feature_version=(3, 8) (no match, no parenthesised with, ...) and checks f-strings by hand, because PEP 701 (3.12+) lets an f-string expression reuse
the string's own quote, contain a backslash or a comment, and older Pythons raise SyntaxError for each of those. The launcher imports most of bin/ on every start, so one such line breaks it for users on 3.8-3.11.
   python3 tests/min_python_syntax_test.py"""
import ast, os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN = (3, 8)
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def problems(src, name="x"):
    """-> [(line, why)] for syntax newer than MIN: parse errors with feature_version, and PEP 701 f-strings."""
    try:
        tree = ast.parse(src, feature_version=MIN)
    except SyntaxError as e:
        return [(e.lineno or 0, "SyntaxError for Python %d.%d: %s" % (MIN + (e.msg,)))]
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.JoinedStr):
            continue
        seg = ast.get_source_segment(src, n)
        if not seg:
            continue
        i = 0
        while i < len(seg) and seg[i] not in "'\"":
            i += 1
        q = seg[i:i + 3] if seg[i:i + 3] in ('"""', "'''") else seg[i:i + 1]
        for v in n.values:
            if not isinstance(v, ast.FormattedValue):
                continue
            expr = ast.get_source_segment(src, v.value) or ""
            if "\\" in expr:
                out.append((v.lineno, "a backslash inside an f-string expression (3.12+ only)"))
            for sub in ast.walk(v.value):
                if isinstance(sub, ast.Constant) and not isinstance(sub.value, str):
                    continue
                if isinstance(sub, (ast.Constant, ast.JoinedStr)):
                    s = (ast.get_source_segment(src, sub) or "").lstrip("rbfRBF")
                    if len(q) == 1 and s[:1] == q:
                        out.append((sub.lineno, "the f-string's own quote reused inside {} (3.12+ only)"))
    return out


# the checker itself
check(problems('x = f"a {d["k"]} b"\n') != [], "the checker finds an f-string that reuses its own double quote inside {}")
check(problems("x = f'a {d['k']} b'\n") != [], "the checker finds an f-string that reuses its own single quote inside {}")
check(problems('x = f"a {d[\'k\']} b"\n') == [] and problems("x = f'a {d[\"k\"]} b'\n") == [], "the other quote inside {} is fine")
check(problems('x = f"a {chr(10)} b"\nprint(f"{x!r:>5}")\n') == [], "plain f-strings are fine")
check(problems('x = f"a {"\\n".join(y)} b"\n') != [], "a backslash inside {} is found")
check(problems('match x:\n    case 1: pass\n') != [], "a match statement (3.10+) is found")
check(problems('x = f"""a {d["k"]} b"""\n') == [], "a triple-quoted f-string may hold a single double quote inside {}")

try:
    files = subprocess.run(["git", "ls-files", "*.py"], cwd=HERE, capture_output=True, text=True, timeout=60, check=True).stdout.split("\n")
except Exception:
    files = [os.path.relpath(os.path.join(dp, f), HERE) for dp, dn, fn in os.walk(HERE) if ".git" not in dp and "work" not in dp.split(os.sep) for f in fn if f.endswith(".py")]
bad = []
n = 0
for rel in files:
    p = os.path.join(HERE, rel)
    if not rel.endswith(".py") or not os.path.isfile(p):
        continue
    with open(p, encoding="utf-8") as fh:
        src = fh.read()
    n += 1
    for ln, why in problems(src, rel):
        bad.append(f"{rel}:{ln} {why}")
check(n > 100 and not bad, f"all {n} tracked .py files parse on Python {MIN[0]}.{MIN[1]}" + ("" if not bad else ": " + "; ".join(bad[:15])))
print("min python syntax test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
# ==== end: min_python_syntax_test ====
# ==== case: undefined_names_test ====
#!/usr/bin/env python3
"""A name used inside a function of bin/moe_cache.py that is neither local, nor a parameter, nor defined at module level, nor a builtin would raise NameError only
on the path that reaches it. ENGINE-029 moves code into stage functions; this finds a variable that was left behind in the old function, on every path, without
running them. No pyflakes needed: the compiler's symbol table tells which names a function takes from outside.   python3 tests/undefined_names_test.py"""
import builtins, os, symtable, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = []
for rel in ("bin/moe_cache.py", "bin/moe_cache_connect.py", "bin/moe_cache_subcmds.py", "bin/moe_cache_draft.py", "bin/moe_cache_probe_util.py", "bin/moe_cache_ui.py", "bin/moe_cache_on_demand.py", "bin/moe_cache_launch.py"):
    path = os.path.join(HERE, rel)
    # CLEANUP-1697, CLEANUP-1709: moe_cache.py and a split module run their include files in their globals: check the spliced whole as one namespace
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import launcher_src
    src = launcher_src.read_bin(os.path.basename(rel))
    top = symtable.symtable(src, path, "exec")
    module_names = set(top.get_identifiers()) | set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
    def walk(t):
        for c in t.get_children():
            if c.get_type() == "function" or c.get_type() == "class":
                if c.get_type() == "function":
                    for s in c.get_symbols():
                        if s.is_global() and s.is_referenced() and s.get_name() not in module_names:
                            bad.append(f"{rel}: {c.get_name()}() uses '{s.get_name()}', which is not defined anywhere it can see")
                walk(c)
    walk(top)
# CLEANUP-812: the extracted modules read launcher names as _mc.NAME (attribute access, which the symbol table cannot see): each one must exist in moe_cache
import ast  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as _mc  # noqa: E402
_mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
for rel in ("bin/moe_cache_subcmds.py", "bin/moe_cache_connect.py", "bin/moe_cache_draft.py"):
    tree = ast.parse(launcher_src.read_bin(os.path.basename(rel)))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "_mc" and isinstance(n.ctx, ast.Load) and not hasattr(_mc, n.attr):
            bad.append(f"{rel}:{n.lineno}: _mc.{n.attr} does not exist in moe_cache")
for b in bad:
    print("  FAIL " + b)
print(("  ok   " if not bad else "  FAIL ") + "no function uses a name that does not exist (bin/moe_cache*.py), and every _mc.NAME of the extracted modules exists")
sys.exit(1 if bad else 0)
# ==== end: undefined_names_test ====
# ==== case: env_bool_lint_test ====
#!/usr/bin/env python3
"""TRAPS-D: every boolean MOE_CACHE_* switch in src/ is read through mcenv::flag_value / env_flag / env_on / is_off / is_on (src/mc_env.h),
so 0 / off / false / no (any case) mean off everywhere. Before this many switches tested strcmp(v, "0") only (MOE_CACHE_DISABLE=false disabled
the plugin, MOE_CACHE_GUARD=off turned the guard on) or only that the variable existed (MOE_CACHE_E1_SAMPLE=0 turned the sampler on).

Fails on:
  1. strcmp(<expr>, "0" | "off" | "false" | "no") where <expr> is getenv("MOE_CACHE_X") or a variable assigned from it in the same file;
  2. getenv("MOE_CACHE_X") used as a boolean on its own: `if (getenv(..))`, `!getenv(..)`, `getenv(..) ?`, `getenv(..) &&`, `getenv(..) ||`.
A name in ALLOW (name -> reason) is a legitimate non-boolean use (a number whose presence picks the default, a mode word).
Limit: a text lint over src/*.h / *.inl / *.cpp / *.c with // comments removed; it does not follow a value passed into another function
(those functions are checked where they compare), and it reads only the two forms above.
   python3 tests/env_bool_lint_test.py"""
import glob, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALLOW = {
    # numbers: presence picks the default, the value is read with atoi/atol right after (a blank value is a separate, numeric question)
    "MOE_CACHE_POOL_CLAIM": "number (claim size), `getenv ? atoi(..) : 1`",
    "MOE_CACHE_GPU_SHARED_CAP_MIB": "number (MiB), `getenv ? atol(..) : 0`",
    "MOE_CACHE_GPU_KEEP_MIB": "number (MiB), `getenv && atoi(..) > 0` / `getenv ? atoi(..) : 0`",
    "MOE_CACHE_GPU_CHUNKS": "number, `getenv ? atoi(..) : -1`",
    "MOE_CACHE_GPU_BLOCK_CAP_MIB": "number (MiB), `getenv ? atol(..) : 0`",
    "MOE_CACHE_GPU_BUCKET": "number, `getenv ? max(1, atoi(..)) : 1`",
    "MOE_CACHE_RAM_GIB": "a size: set = the user fixed the memory limit (parsed as a number where it is used)",
    "MOE_CACHE_MARGIN_GIB": "a size: set = the user fixed the margin (parsed as a number where it is used)",
    "MOE_CACHE_MAX_RAM_GB": "a size: only labels the cap line 'set' (parsed as a number in mc_common.inl)",
    # mode words
    "MOE_CACHE_LINUX_VIEW_DROP": "mode: only the word 'pageout' changes anything (`getenv && strcmp(.., \"pageout\")`)",
}

def strip_comments(text):
    out, i, n = [], 0, len(text)
    in_str = None
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1]); i += 2; continue
            if c == in_str:
                in_str = None
            i += 1; continue
        if c in "\"'":
            in_str = c; out.append(c); i += 1; continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            seg = text[i:(n if j < 0 else j + 2)]
            out.append("\n" * seg.count("\n"))
            i = n if j < 0 else j + 2
            continue
        out.append(c); i += 1
    return "".join(out)

GETENV = r'getenv\(\s*"(MOE_CACHE_\w+)"\s*\)'
ASSIGN = re.compile(r'(\w+)\s*=\s*' + GETENV)
STRCMP = re.compile(r'strcmp\(\s*([^,()]+(?:\([^()]*\))?)\s*,\s*"(0|off|false|no)"\s*\)')
BARE = [re.compile(r'if\s*\(\s*' + GETENV + r'\s*\)'), re.compile(r'!\s*' + GETENV),
        re.compile(GETENV + r'\s*(\?|&&|\|\|)')]

def lint(files):
    found = []
    for path in files:
        text = strip_comments(open(path, encoding="utf-8", errors="replace").read())
        assigns = [(m.start(), m.group(1), m.group(2)) for m in ASSIGN.finditer(text)]
        def var_env(var, pos):      # the variable's nearest assignment from getenv before the comparison
            name = None
            for at, v, env in assigns:
                if at < pos and v == var:
                    name = env
            return name
        rel = os.path.relpath(path, HERE)
        for m in STRCMP.finditer(text):
            expr = m.group(1).strip()
            g = re.search(GETENV, expr)
            name = g.group(1) if g else var_env(expr, m.start())
            if name and name not in ALLOW:
                line = text.count("\n", 0, m.start()) + 1
                found.append(f"{rel}:{line}: strcmp({expr}, \"{m.group(2)}\") on {name}: use mcenv::flag_value / env_flag / is_off (src/mc_env.h)")
        for rx in BARE:
            for m in rx.finditer(text):
                name = m.group(1)
                if name not in ALLOW:
                    line = text.count("\n", 0, m.start()) + 1
                    found.append(f"{rel}:{line}: getenv(\"{name}\") used as a boolean: use mcenv::env_on / env_flag / is_set (src/mc_env.h), or add it to ALLOW with a reason")
    return sorted(set(found))

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# the lint itself catches the old forms (a regression test on fixed text, so it cannot rot into "always passes")
import tempfile
with tempfile.TemporaryDirectory() as td:
    bad = os.path.join(td, "bad.inl")
    open(bad, "w").write('''
        if (const char * dis = getenv("MOE_CACHE_DISABLE"); dis && *dis && strcmp(dis, "0") != 0) { }
        static const bool on = [] { const char * e = getenv("MOE_CACHE_GUARD"); return e && strcmp(e, "0") != 0; }();
        if (getenv("MOE_CACHE_E1_SAMPLE")) { }
        if (!getenv("MOE_CACHE_X_FLAG")) { }
        const char * off = getenv("MOE_CACHE_CPU_PIN"); if (off && strcmp(off, "off") == 0) { }
        bool k = getenv("MOE_CACHE_Y") && strcmp(getenv("MOE_CACHE_Y"), "0");
        // if (getenv("MOE_CACHE_IN_COMMENT")) { }
        static const int n = getenv("MOE_CACHE_POOL_CLAIM") ? atoi(getenv("MOE_CACHE_POOL_CLAIM")) : 1;
        if (mcenv::env_on("MOE_CACHE_FINE")) { }
    ''')
    got = lint([bad])
    for name in ("MOE_CACHE_DISABLE", "MOE_CACHE_GUARD", "MOE_CACHE_E1_SAMPLE", "MOE_CACHE_X_FLAG", "MOE_CACHE_CPU_PIN", "MOE_CACHE_Y"):
        check(any(name + ":" in g or '"' + name + '"' in g for g in got), f"the lint catches the old form on {name}")
    check(not any("IN_COMMENT" in g or "POOL_CLAIM" in g or "MOE_CACHE_FINE" in g for g in got), "comments, allowed names and env_on pass")

files = sorted(f for ext in ("h", "inl", "cpp", "c") for f in glob.glob(os.path.join(HERE, "src", "*." + ext)))
check(len(files) > 20, f"{len(files)} source files read")
problems = lint(files)
for p in problems:
    print("    " + p)
check(not problems, "no boolean NJAE_* switch in src/ bypasses src/mc_env.h")
# every ALLOW entry is still used (a stale entry would hide a new boolean read of that name)
alltext = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
for name in ALLOW:
    check(re.search(r'getenv\(\s*"' + name + r'"\s*\)', alltext) is not None, f"ALLOW entry {name} is still read in src/")

if fails:
    print(f"env_bool_lint_test: {len(fails)} failure(s)")
    sys.exit(1)
print("env_bool_lint_test: all checks passed")
# ==== end: env_bool_lint_test ====
# ==== case: sanitize_ci_test ====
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
check('[ -z "$IDENT_PASSTHROUGH" ] && ENVV+=(MOE_CACHE_SIZE_GIB=auto)' in ident, "tests/identity.sh: IDENT_PASSTHROUGH=1 leaves NJAE_SIZE_GIB out")
check('grep "njae: executor ran" "$TMP/plugin.log" || echo' in ident, "tests/identity.sh: a log with no executor line (pass-through) does not end the script under set -e before the comparison")
check(t.count('| tee identity_san_pt.txt || echo "identity.sh exit') == 1, "the pass-through step prints identity.sh's own exit code")
sys.exit(1 if fails else 0)
# ==== end: sanitize_ci_test ====
# ==== case: lost_work_check_test ====
#!/usr/bin/env python3
"""lost_work_check_test (TOOLS-1309 a): a failed git call must fail the check, never read as an empty, clean result. Temp repo only.
   python3 tests/lost_work_check_test.py"""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import lost_work_check as lw

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok: fails.append(what)

T = tempfile.mkdtemp(prefix="moe-lostwork-")
def git(*a): subprocess.run(["git", "-c", "commit.gpgsign=false", "-C", T, *a], check=True, capture_output=True, env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t"))
git("init", "-q", "-b", "base"); open(os.path.join(T, "a"), "w").write("x\n"); git("add", "a"); git("commit", "-q", "-m", "one")
args = ["--repo", T, "--base", "base", "--no-claims", "--accept", os.path.join(T, "none.tsv")]

check(lw.main(args) == 0, "a healthy repo with nothing unmerged: OK (exit 0)")
g = lw.Git(T)
try:
    g.out("rev-parse", "--verify", "no-such-ref"); raised = False
except lw.GitError:
    raised = True
check(raised, "Git.out raises on a failed git call")
check(lw.Git(T).out("rev-parse", "--short", "base").strip() != "", "Git.out still returns the output of a good call")
# git fails on the ref listing: the check must not call that clean
real = lw.Git.run
def failing(self, *a):
    return (128, "") if a and a[0] == "for-each-ref" else real(self, *a)
lw.Git.run = failing
try:
    rc = lw.main(args)
finally:
    lw.Git.run = real
check(rc == 2, f"git for-each-ref failing: exit 2, not a clean 0 (got {rc})")
print("FAIL (%d failed)" % len(fails) if fails else "OK"); sys.exit(1 if fails else 0)
# ==== end: lost_work_check_test ====
# ==== case: abort_sites_test ====
#!/usr/bin/env python3
"""CACHE-164 / CACHE-693 (R22): every abort() left in src/ is a deliberate stop, listed here with its reason. A failed expert READ never aborts the server (it fails
one request: src/mc_readfail.h, tests/read_fail_test.cpp). A new abort() in src/ fails this test until it is added below with a reason, so a new read path cannot
quietly end every session again. Model-free, no build."""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# file -> (number of abort() calls, why stopping is right)
ALLOWED = {
    "mc_buffer.inl": (1, "internal error: a buffer the plugin never made (wrong tensors would follow)"),
    "mc_common.inl": (1, "Windows refused memory (commit_fatal): the message names the page file / --ram; writing into memory that does not exist is worse"),
    "mc_interpose.inl": (1, "the CPU backend is not visible to a preloaded plugin: stops at the first call of an interposed function with the fix in the message"),
    "mc_stable_vec.h": (1, "capacity programming error"),
    "mc_state_io.inl": (1, "inside the CI-only NJAE_TEST_MUTANT_DIRECT_SHARED block (never in a shipped build); the read-buffer stops became failed requests (CACHE-693)"),
    "platform.h": (1, "the address reservation could not be restored after a failed file mmap: continuing would overlap buffers (wrong tokens)"),
    "mc_exec.inl": (2, "memory-safety invariants of the expert executor (column count, output bounds): stop before memory is overwritten. A bad expert id is a failed request, not a stop (CACHE-693)"),
    "mc_compute.inl": (1, "ids tensor computed inside the same split: an unsupported graph shape, stops with the reason"),
    "mc_backend.inl": (1, "no CPU backend is loaded"),
    "mc_uring.h": (1, "opt-in NJAE_IO_URING only: reads the kernel still owns 120 s after an io_uring error; their buffers cannot be handed back to a reader that writes the same memory (ENGINE-2062)"),
    "mc_retry.h": (1, "comment text only (the word abort() in a comment)"),
    "mc_readfail.h": (1, "comment text only"),
}
bad = 0
seen = {}
for p in sorted(glob.glob(os.path.join(ROOT, "src", "*"))):
    if not p.endswith((".inl", ".h", ".cpp")):
        continue
    n = len(re.findall(r"\babort\(\)", open(p, errors="replace").read()))
    if n:
        seen[os.path.basename(p)] = n
for f, n in seen.items():
    want = ALLOWED.get(f)
    ok = want is not None and want[0] == n
    print(("  ok   " if ok else "  FAIL ") + f"{f}: {n} abort() call(s)" + ("" if ok else f" (allowed: {want[0] if want else 0}; add the reason in tests/abort_sites_test.py or fix the call)"))
    bad += not ok
# CACHE-693 part 2: a stop that stays must say WHY and WHAT TO DO. Every shipped abort() has a stderr message in the 14 lines before it (or in the [[noreturn]] helper it calls)
# that names a next step: report it, run --stock, a lower --ram / larger page file, load with --load-method path, free memory, or an instruction on what to change.
NEXT_STEP = re.compile(r"report|--stock|--ram|page file|load-method|free memory|use a llama\.cpp build|run this model", re.I)
SKIP_FILES = {"mc_retry.h", "mc_readfail.h"}      # comment text only
for f in sorted(seen):
    if f in SKIP_FILES:
        continue
    txt = open(os.path.join(ROOT, "src", f), errors="replace").read().splitlines()
    for i, ln in enumerate(txt):
        if re.search(r"\babort\(\)", ln) and not ln.lstrip().startswith("//"):
            ctx = " ".join(txt[max(0, i - 14):i])
            if "MOE_CACHE_TEST_MUTANT" in " ".join(txt[max(0, i - 25):i]):
                continue      # the CI-only mutant block is never shipped
            ok = "fprintf(stderr" in ctx and NEXT_STEP.search(ctx)
            print(("  ok   " if ok else "  FAIL ") + f"{f}:{i + 1}: abort() has a message with a next step")
            bad += not ok
for f in ALLOWED:
    if f not in seen:
        print(f"  FAIL {f}: listed but has no abort() any more: remove it from the list"); bad += 1
print(f"abort sites: {bad} problem(s)")
sys.exit(1 if bad else 0)
# ==== end: abort_sites_test ====
# ==== case: claims_gate_test ====
#!/usr/bin/env python3
"""tools/claims_gate.py: a waiver must name claim ids and an expiry; expired, unnamed or too-broad waivers are refused (no model needed)."""
import datetime, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import claims_gate as g

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok: fails.append(what)

TODAY = datetime.date(2026, 11, 10)
LINT = ("README.md:119: claim stale: chain1103-iq3xxs: njae is now 0.3.6, the claim is valid up to 0.3.5\n"
        "README.md:92: unclaimed: 2.0x\n"
        "README.md: 9 lines show performance numbers; 0 with a current claim; 2 problems\n")
W = "waived: owner 2026-11-05; expires 2026-11-12; claims chain1103-*; files README.md; reason: v0.3.6 not re-measured yet"
rc, msg = g.run(LINT, 1, W, TODAY)
check(rc == 0 and "waiver" in msg, "a waiver naming the claims, the file and an unexpired date passes (with a warning)")
check(g.run("", 0, None, TODAY)[0] == 0, "clean lint passes without a waiver")
check(g.run(LINT, 1, None, TODAY)[0] == 1, "problems and no waiver fail")
check(g.run(LINT, 1, W.replace("expires 2026-11-12", "expires 2026-11-09"), TODAY)[0] == 1, "an expired waiver is refused")
check(g.run(LINT, 1, W.replace("chain1103-*", "*"), TODAY)[0] == 1, "a bare * claim list is refused")
check(g.run(LINT, 1, W.replace("claims chain1103-*; ", ""), TODAY)[0] == 1, "a waiver with no claims field is refused")
check(g.run(LINT, 1, W.replace("expires 2026-11-12", "expires 2026-12-30"), TODAY)[0] == 1, "more than 30 days is refused")
check(g.run(LINT, 1, W.replace("chain1103-*", "card-decode-*"), TODAY)[0] == 1, "a stale id the waiver does not name still fails")
check(g.run(LINT, 1, W.replace("files README.md", "files docs/results/benchmark-card.html"), TODAY)[0] == 1, "an unclaimed number in a file the waiver does not name still fails")
check(g.run(LINT, 1, W + "\nsecond line", TODAY)[0] == 1, "a second line is refused")
check(g.run(LINT, 1, W.replace("reason: v0.3.6 not re-measured yet", "reason: x"), TODAY)[0] == 1, "a reason shorter than 8 characters is refused")
check(g.run("docs/x.md:3: withdrawn: claim foo\n", 1, W, TODAY)[0] == 1, "other kinds of problem are not waivable")
# rule 2 drafting problems (critic 0d3ff60e F1, main ruling 12-24): the gate knows them and no waiver covers them
DL = ("README.md:72: no drafting label: a public speed number needs the label \"drafting off\"\n"
      "README.md:0: no drafting line: README shows speed numbers but no line says drafting adds more on top\n"
      "README.md:72: claim drafting: q: no `drafting:` field\n"
      "README.md: 3 lines show performance numbers; 0 with a current claim; 3 problems\n")
_rc, _msg = g.run(DL, 1, W, TODAY)
check(_rc == 1 and "3 of them are rule-2 drafting problems, which no waiver covers" in _msg, f"drafting problems fail the gate even with a valid waiver, and the message says why ({_msg[-160:]!r})")
check(g.parse_waiver(W.replace("; reason:", "; drafting README.md; reason:"), TODAY)[0] is None, "a waiver line with a drafting field does not parse (there is no such field)")
check([g.PROBLEM.match(l).group("kind") for l in DL.split("\n")[:3]] == list(g.DRAFTING_KINDS),
      "the gate parses the three drafting kinds from lint lines")
print("claims gate test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: claims_gate_test ====
# ==== case: claims_lint_wide_test ====
#!/usr/bin/env python3
"""tests/claims_lint_wide_test.py: `lint --wide` number forms and file set, no model needed (standard library only)."""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache_claims as m

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok: fails.append(what)

def wide(line):
    return m.perf_numbers(line, wide=True)

# -- new number forms (wide=True): each finds its number (lookahead context is not part of the match)
check(wide("12.5 GB/s of host RAM read") == ["12.5 GB/s"], "throughput GB/s")
check(wide("about 4.2 MB/s") == ["4.2 MB/s"], "throughput MB/s")
check(wide("reads 3.1 GiB/s here") == ["3.1 GiB/s"], "throughput GiB/s")
check(wide("the next turn is 0.4 s faster") == ["0.4 s"], "duration s followed by faster")
check(wide("it saves 250 ms per token") == ["250 ms"], "ms followed by per token")
check(wide("startup is 1.2 minutes slower") == ["1.2 minutes"], "minutes followed by slower")
check(wide("3.9 sec to first token") == ["3.9 sec"], "sec followed by to first token")
check(wide("TTFT 3.9 s on the laptop") == ["TTFT 3.9 s"], "duration preceded by TTFT")
check(wide("latency 250 ms measured") == ["latency 250 ms"], "duration preceded by latency")
check(wide("time to first token 4.4 s") == ["time to first token 4.4 s"], "duration preceded by time to first token")
check(wide("30% faster than stock") == ["30%"], "unsigned percent followed by faster")
check(wide("20 % lower memory use") == ["20 %"], "unsigned percent with space followed by lower")
check(wide("a 45% reduction in prompt time") == ["45%"], "unsigned percent followed by reduction")
check(wide("30% less RAM for the cache") == ["30%"], "unsigned percent followed by less")
check(wide("a 10% improvement") == ["10%"], "unsigned percent followed by improvement")
check(wide("a 3-fold speedup") == ["3-fold"], "N-fold")
check(wide("decode is 2 times faster") == ["2 times faster"], "N times faster")
# -- existing PERF forms still found in wide mode
check(wide("<td>12 tok/s</td><!-- 5 tok/s --> +3.5 % 2x") == ["12 tok/s", "+3.5 %", "2x"], "wide keeps the default forms (tok/s, signed percent, Nx) and skips comments")

# -- negatives: wide still does not match plain sizes, versions, dates, ports, context lengths, hex
check(wide("24 GB VRAM") == [], "no plain size 24 GB VRAM")
check(wide("8 GB RAM and a 12.5 GB file") == [], "no plain sizes in RAM or file text")
check(wide("64k context") == [], "no context length 64k")
check(wide("njae v0.3.9") == [], "no version v0.3.9")
check(wide("the mask 0x1f") == [], "no hex 0x1f")
check(wide("port 8080") == [], "no port 8080")
check(wide("it took 5 minutes") == [], "no bare duration without a comparison word")
check(wide("30% of users") == [], "no unsigned percent without a comparison word")
check(wide("2026-11-03, 4 slots") == [], "no dates or bare counts")

# -- default behaviour unchanged
check(m.perf_numbers("12.5 GB/s") == [], "default perf_numbers ignores 12.5 GB/s (no hit without wide)")
check(m.perf_numbers("<td>12 tok/s</td><!-- 5 tok/s --> +3.5 % 2x 16 GB") == ["12 tok/s", "+3.5 %", "2x"], "default perf_numbers unchanged on the bench_record_test line")

# -- markers, tags and fences still clear/skip
check(wide("<td>12.5 GB/s</td>") == ["12.5 GB/s"], "HTML tags are stripped, the number inside counts")
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "sample.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("12.5 GB/s faster\n```\n12.5 GB/s faster\n```\n<!-- claim:x --> 30% faster (drafting off)\n")
    probs, shown, ok = m.lint_file(p, {"x": {"id": "x"}}, {"x": ("current", "")}, wide=True)
    check(probs == [(1, "unclaimed", "12.5 GB/s")], "lint_file wide: fenced code skipped, marker clears, unclaimed line reported")
    check(shown == 2 and ok == 1, "lint_file wide: 2 lines show numbers, 1 with a current claim")

# -- --wide file set: sorted, public only, current release notes only
import tempfile
with tempfile.TemporaryDirectory() as d:
    cl = os.path.join(d, "CHANGELOG.md")
    open(cl, "w").write("# Changelog\n## 0.3.9\n- 12 tok/s, drafting off\n## 0.3.8\n- 99 tok/s, drafting off\n")
    pr, sh, _ = m.lint_file(cl, {}, {}, wide=True)
    check(pr == [(3, "unclaimed", "12 tok/s")], "wide reads only the newest CHANGELOG section")
    check(len(m.lint_file(cl, {}, {})[0]) == 2, "default lint_file reads the whole file")

files = [os.path.relpath(f, m.ROOT).replace(os.sep, "/") for f in m.wide_files()]
check(files == sorted(files), "wide file list is sorted")
check(m.wide_files() == m.wide_files(), "wide file list is deterministic")
check("README.md" in files, "wide includes README.md")
check("CHANGELOG.md" in files and "CONTRIBUTING.md" in files and "benchmarks/README.md" in files, "wide includes CHANGELOG, CONTRIBUTING, benchmarks/README")
check("docs/results/benchmark-card.html" in files, "wide includes the docs html files")
check("docs/guides/faq.md" in files and "docs/reference/exactness.md" in files and "docs/results/results-current.md" in files, "wide includes the docs guides, reference and results pages")
check(not any("/archive/" in f for f in files), "wide excludes docs/results/archive")
check(not any(f.startswith(("docs/internal/", "docs/results-archive/", "archive/", "third_party/", "benchmarks/claims/", "tests/")) for f in files), "wide excludes internal, results-archive, archive, third_party, claims, tests")
check("benchmarks/BOARD.md" not in files and "benchmarks/JOURNAL.md" not in files, "wide excludes the generated board and journal")
check("docs/releases/RELEASE_NOTES_v" + m.current_version() + ".md" in files, "wide keeps the release notes of the current version")
# older release notes are left out: a made-up tree (the repository keeps only the current notes file since DOCS-1735)
with tempfile.TemporaryDirectory() as t:
    os.makedirs(os.path.join(t, "bin")); os.makedirs(os.path.join(t, "docs", "releases"))
    open(os.path.join(t, "bin", "moe_cache.py"), "w").write('VERSION = "0.3.10.3"\n')
    for v in ("0.3.8", "0.3.10.3", "0.4.0"):
        open(os.path.join(t, "docs", "releases", "RELEASE_NOTES_v" + v + ".md"), "w").write("notes\n")
    tf = [os.path.relpath(f, t).replace(os.sep, "/") for f in m.wide_files(t)]
    check("docs/releases/RELEASE_NOTES_v0.3.8.md" not in tf, "wide excludes older release notes")
    check("docs/releases/RELEASE_NOTES_v0.3.10.3.md" in tf and "docs/releases/RELEASE_NOTES_v0.4.0.md" in tf, "wide keeps the current and newer release notes")

# -- command line: --warn exits 0; default lint reads exactly the default three files; --wide reads the wide set
def lint(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bin", "moe_cache_claims.py"), "lint", "--warn"] + args,
                       capture_output=True, text=True, cwd=ROOT)
    return r.returncode, r.stdout

rc, out = lint([])
check(rc == 0, "default lint --warn exits 0")
default_files = sorted(l.split(": ", 1)[0] for l in out.splitlines() if " lines show performance numbers" in l)
check(default_files == ["README.md", "docs/results/benchmark-card.html", "docs/results/results-current.md"], "default lint reads exactly the default three files")
rc, out = lint(["--wide"])
check(rc == 0, "wide lint --warn exits 0")
wide_out = sorted(l.split(": ", 1)[0] for l in out.splitlines() if " lines show performance numbers" in l)
check("README.md" in wide_out and "benchmarks/README.md" in wide_out, "wide lint reports on README.md and benchmarks/README.md")
check(not any(f.startswith("docs/internal/") or f.startswith("docs/results-archive/") for f in wide_out), "wide lint never reads internal or archived files")
check(not any(f.startswith("docs/releases/RELEASE_NOTES_v") and not f.endswith("_v" + m.current_version() + ".md") for f in wide_out), "wide lint never reads older release notes")

print("claims lint wide test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: claims_lint_wide_test ====
# ==== case: build_label_test ====
#!/usr/bin/env python3
"""build_label_test (LAUNCHER-1281): `njae --version` and the check header name the version AND the commit; a release kit reads BUILD_COMMIT, a checkout asks git,
no source of a commit = the plain version. build.sh passes the commit to the plugin's start-up line (the line keeps its "plugin vX (ggml backend API" prefix).
   python3 tests/build_label_test.py"""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok: fails.append(what)

T = tempfile.mkdtemp(prefix="moe-buildlabel-")
def kit(text=None):
    d = tempfile.mkdtemp(dir=T)
    if text is not None: open(os.path.join(d, "BUILD_COMMIT"), "w").write(text)
    return d

check(mc.build_commit(kit("abc1234def\n")) == "abc1234def", "kit with BUILD_COMMIT: the commit")
check(mc.build_commit(kit("abc1234def-dirty\n")) == "abc1234def-dirty", "...a -dirty mark survives")
check(mc.build_commit(kit("not a commit; rm -rf\n")) is None, "garbage in BUILD_COMMIT: ignored (no .git either -> None)")
check(mc.build_commit(kit()) is None, "no BUILD_COMMIT and no .git: None")
g = kit()
run = lambda *a: subprocess.run(["git", "-C", g, *a], capture_output=True, text=True, env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"})
run("init", "-q"); open(os.path.join(g, "f"), "w").write("1"); run("add", "f"); run("commit", "-q", "-m", "x")
c = mc.build_commit(g); head = run("rev-parse", "HEAD").stdout.strip()
check(bool(c) and head.startswith(c), f"checkout: git's short commit ({c})")
open(os.path.join(g, "f"), "w").write("2")
check(mc.build_commit(g) == c + "-dirty", "checkout with a local change: -dirty")
out = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "--version"], capture_output=True, text=True).stdout.strip()
check(re.fullmatch(r"moe-cache " + re.escape(mc.VERSION) + r"(\ncommit [0-9a-f]{7,40}(-dirty)?)?", out) is not None, f"--version prints the version, and on line 2 the commit when known ({out!r})")
src = open(os.path.join(HERE, "src", "mc_state.inl")).read()
check("plugin v" + mc.VERSION + " (ggml backend API" in src and "MC_BUILD_COMMIT_STR" in src, "plugin banner keeps the set_version.sh prefix and names the build")
bs = open(os.path.join(HERE, "build.sh")).read()
check("-DMC_BUILD_COMMIT=" in bs, "build.sh passes the commit to the compiler")
# build.sh in a kit unpacked INSIDE another git repo: BUILD_COMMIT, not the outer repo's commit (critic 2026-11-23). Only the commit part of build.sh is run.
outer = kit(); subprocess.run(["git", "-C", outer, "init", "-q"], capture_output=True)
inner = os.path.join(outer, "kit"); os.makedirs(inner); open(os.path.join(inner, "BUILD_COMMIT"), "w").write("abc123456\n")
snip = "".join(l for l in bs.splitlines(True) if l.startswith(("MC_COMMIT", "[ -n \"$MC_COMMIT", "if [ -n \"$MC_COMMIT", "case \"$MC_COMMIT")))
got = subprocess.run(["bash", "-c", snip + 'echo "$MC_COMMIT"'], cwd=inner, capture_output=True, text=True).stdout.strip()
check(got == "abc123456", f"build.sh in a kit inside another repo uses BUILD_COMMIT ({got})")
io = open(os.path.join(HERE, "src", "mc_state_io.inl")).read()
check("auto cache at exit: final budget" in io and "cache_on && !stats && auto_mode" in io, "stop-time budget/grow counter is printed without NJAE_STATS (LAUNCHER-1279 can be read from the plain log)")
pf = open(os.path.join(HERE, "src", "platform.h")).read()
check("view_drop_stats().calls++" in pf and "file-view drops:" in io, "CACHE-972: the file-view drop is counted and printed at exit")
calls = []
_orig = mc.build_commit; mc.build_commit = lambda *a, **k: calls.append(1) or "abc1234"; mc._VERSION_LABEL = None
l1, l2 = mc.version_label(), mc.version_label(); mc.build_commit = _orig; mc._VERSION_LABEL = None
check(l1 == l2 == mc.VERSION + " (commit abc1234)" and len(calls) == 1, "version_label asks git once per process (the control page polls every second)")
print("FAILED: " + "; ".join(fails) if fails else "all ok"); sys.exit(1 if fails else 0)
# ==== end: build_label_test ====
# ==== case: check_ggml_headers_test ====
#!/usr/bin/env python3
"""TEST-1235 audit row 26: tools/check_ggml_headers.py exits 1 for a header that is missing at the commit and for lines inserted inside one of our structs (a layout change);
a new declaration between structs stays a safe addition (exit 0). Temporary git repo, no llama.cpp checkout, no network."""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(HERE, "tools", "check_ggml_headers.py")
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what); fails += 0 if ok else 1
BASE = "struct a {\n    int x;\n    int y;\n};\n\nint f(void);\n"
def run(upstream, extra_vendored=()):
    with tempfile.TemporaryDirectory() as d:
        tree, vend = os.path.join(d, "tree"), os.path.join(d, "vend")
        os.makedirs(os.path.join(tree, "ggml/include")); os.makedirs(os.path.join(vend, "include")); os.makedirs(os.path.join(vend, "src"))
        open(os.path.join(tree, "ggml/include/ggml.h"), "w").write(upstream)
        open(os.path.join(vend, "include/ggml.h"), "w").write(BASE)
        for f in extra_vendored:
            open(os.path.join(vend, "include", f), "w").write(BASE)
        g = lambda *a: subprocess.run(["git", "-C", tree, "-c", "user.email=t@t", "-c", "user.name=t", *a], capture_output=True, text=True, check=True)
        g("init", "-q"); g("add", "-A"); g("commit", "-qm", "x")
        r = subprocess.run([sys.executable, TOOL, "--tree", tree, "--commit", "HEAD", "--vendored", vend], capture_output=True, text=True)
        return r.returncode, r.stdout
rc, out = run(BASE); check(rc == 0, "identical header: exit 0")
rc, out = run(BASE + "int g(void);\n"); check(rc == 0 and "add " in out, "a new declaration after our lines: safe, exit 0")
rc, out = run(BASE.replace("    int y;\n", "    int y;\n    int z;\n") ); check(rc == 1 and "INSIDE" in out, f"a member inserted inside our struct: exit 1 ({out.strip().splitlines()[0][:60]})")
rc, out = run(BASE.replace("};\n\nint f(void);\n", "};\nint newfn(void);\n\nint f(void);\n")); check(rc == 0, "a declaration right after '};' (no blank line) is not inside the struct")
rc, out = run(BASE.replace("struct a {", "struct a\n{").replace("    int y;\n", "    int y;\n    int z;\n")); check(rc == 1, "a brace on the next line is tracked")
rc, out = run(BASE.replace("int x;", "long x;")); check(rc == 1 and "DIFF" in out, "a changed line: exit 1")
rc, out = run(BASE, extra_vendored=("ggml-gone.h",)); check(rc == 1 and "not available" in out, "a vendored header missing at the commit: exit 1 (was 0)")
print("check_ggml_headers: " + (f"{fails} failed" if fails else "all passed")); sys.exit(1 if fails else 0)
# ==== end: check_ggml_headers_test ====
# ==== case: compile_commands_test ====
#!/usr/bin/env python3
"""tools/gen_compile_commands.py (the clangd database): every part gets an entry whose prefix gives it the context the plugin does."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        shutil.copytree(os.path.join(ROOT, "src"), os.path.join(d, "src"))
        os.makedirs(os.path.join(d, "tests"))
        shutil.copy(os.path.join(ROOT, "tests", "args_test.cpp"), os.path.join(d, "tests"))
        shutil.copytree(os.path.join(ROOT, "third_party", "ggml-v4"), os.path.join(d, "third_party", "ggml-v4"))
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gen_compile_commands.py"), "--root", d], check=True)
        with open(os.path.join(d, "build", "compile_commands.json")) as f:
            db = {os.path.relpath(e["file"], d).replace(os.sep, "/"): e["arguments"] for e in json.load(f)}

        for name in os.listdir(os.path.join(d, "src")):
            if name.endswith((".inl", ".h", ".cpp")):
                assert "src/" + name in db, "no entry for src/" + name
        assert "tests/args_test.cpp" in db

        def prefix(part):
            args = db["src/" + part]
            with open(args[args.index("-include") + 1]) as f:
                return f.read()

        text = prefix("mc_compute.inl")
        assert '#include "mc_state.inl"' in text and '#include "mc_compute.inl"' not in text
        assert "struct state_t" in prefix("mc_state_io.inl")          # a part included inside the class body
        for name in os.listdir(os.path.join(d, "build", "clangd")):
            depth = 0
            with open(os.path.join(d, "build", "clangd", name)) as f:
                for line in f:
                    s = line.lstrip().replace("# ", "#", 1)
                    depth += 1 if s.startswith("#if") else -1 if s.startswith("#endif") else 0
            assert depth == 0, name + ": unbalanced #if"

        if shutil.which("g++") and sys.platform.startswith("linux"):     # a part really compiles in the context written for it
            args = [a for a in db["src/mc_compute.inl"] if a != "-c"]
            subprocess.run(args[:-1] + ["-fsyntax-only", args[-1]], check=True, cwd=d)
    print("compile_commands_test: ok")


if __name__ == "__main__":
    main()
# ==== end: compile_commands_test ====
# ==== case: install_ps1_wiring_test ====
#!/usr/bin/env python3
"""WINDOWS-193 (Codex fd421d2c): install.ps1 source checks that run on Linux too (the behaviour runs in tests/install_ps1_test.ps1 on the Windows CI):
the proxy credentials are scoped to one download and never replace the process-wide proxy; the long-path guard is skipped only on PowerShell 7 with the
registry flag, and the path length is checked before GetFullPath (which throws a raw PathTooLongException on an old host)."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(R, "install.ps1"), encoding="utf-8").read()
code = "\n".join(l.split("#", 1)[0] if not l.lstrip().startswith("#") else "" for l in src.splitlines())
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
check("DefaultWebProxy =" not in code and "GetSystemWebProxy" not in code, "the process-wide proxy is never replaced")
gf = code[code.index("function Get-File"):code.index("function Expand-Kit")]
check("-ProxyUseDefaultCredentials" in gf and "-not $dp.Credentials" in gf and "-Proxy $px" in gf, "Get-File: default credentials only for this request, only when the proxy has none")
ek = code[code.index("function Expand-Kit"):code.index("function Install-MoeCache")]
check(re.search(r"\$longOk = \(\$PSVersionTable\.PSVersion\.Major -ge 6\) -and", ek) is not None, "the long-path guard is skipped only on PowerShell 6+ with LongPathsEnabled")
i_len, i_full = ek.find("($stageFull.Length + $sub.Length) -ge $maxPath"), ek.find("[IO.Path]::GetFullPath((Join-Path $stage $sub))")
check(0 <= i_len < i_full and "catch [IO.PathTooLongException] { throw $deep }" in ek, "the length is checked before GetFullPath, and its PathTooLongException becomes the same refusal")
# critic 7d636f2a low 3: the refusal text names both limits and the PowerShell 7 need, and both refusals use it
check("260 characters for a file and 248 for a folder" in src and "keeps every path under $maxPath" in src, "install.ps1: the too-deep text names the 260 / 248 limits and the guard's own figure")
check(src.count("throw ($deep -replace 'too deep:'") == 2 and "Windows stops at 260. Use a shorter" not in src, "install.ps1: both length refusals give the same text (PowerShell 7 named in both)")

# LAUNCHER-1945: the zip is downloaded under the njae name when SHA256SUMS-windows lists it, else the old name; the line check and the attestation use the same $name
i_pick, i_get = code.find('$njaeName = "njae-v$Version-windows-x64"'), code.find('Get-File $BaseUrl "$name.zip"')
check(0 <= i_pick < i_get and '$name = $njaeName' in code and 'Get-File $BaseUrl \'SHA256SUMS-windows\'' in code[:i_get], "install.ps1: the njae zip name is picked from SHA256SUMS-windows before the zip is downloaded")
print(f"install.ps1 wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: install_ps1_wiring_test ====
# ==== case: install_sh_test ====
#!/usr/bin/env python3
"""install.sh as the release's stand-alone installer: a fake release (tarball + SHA256SUMS) served from a folder through file://, no network.
Checks: a wrong hash is refused and installs nothing, a good one installs, a second run is idempotent, an update replaces the old version,
--uninstall removes exactly what was added (a file of the user's in the same folders stays). Linux only.
   python3 tests/install_sh_test.py"""
import hashlib, io, os, re, shutil, subprocess, sys, tarfile, tempfile

if not sys.platform.startswith("linux"):
    print("install.sh test: Linux only, skipped"); sys.exit(0)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = tempfile.mkdtemp(prefix="moe-install-sh-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# RELEASE-686: a fake `gh` (FAKE_GH_AUTH / FAKE_GH_VERIFY = exit codes; calls are logged in FAKE_GH_LOG) first on PATH, and a PATH without any gh
FAKEBIN = os.path.join(T, "fakebin"); os.makedirs(FAKEBIN)
GH_LOG = os.path.join(T, "gh.log")
open(os.path.join(FAKEBIN, "gh"), "w").write('''#!/bin/sh
case "$1 $2" in
  "auth status") exit ${FAKE_GH_AUTH_STATUS:-0};;   # exits 1 when ANY saved account is bad, whatever the active one can do: never the gate
  "attestation verify") echo "$@" >> "${FAKE_GH_LOG:-/dev/null}"
    [ "${FAKE_GH_AUTH:-0}" = 0 ] || { echo "To get started with GitHub CLI, please run:  gh auth login" >&2; exit 4; }   # no working login
    echo "Loaded digest sha256:abc for file (progress text on stderr, as the real gh prints)" >&2
    [ -z "${FAKE_GH_MSG:-}" ] || echo "$FAKE_GH_MSG" >&2; exit ${FAKE_GH_VERIFY:-0};;
esac
exit 1
'''); os.chmod(os.path.join(FAKEBIN, "gh"), 0o755)
NOGH = os.path.join(T, "nogh"); os.makedirs(NOGH)
for tool in "bash sh python3 tar gzip sha256sum awk sed grep cut head tail tr cat ls mkdir mktemp rm mv cp ln chmod readlink dirname basename uname id sort curl wget ldconfig rmdir nproc env printf test find xargs date".split():
    w = shutil.which(tool)
    if w and not os.path.exists(os.path.join(NOGH, tool)):
        os.symlink(w, os.path.join(NOGH, tool))
assert not os.path.exists(os.path.join(NOGH, "gh"))
GOOD_ENV = dict(PATH=FAKEBIN + ":" + os.environ["PATH"], FAKE_GH_LOG=GH_LOG)

def release(ver, tamper=False):
    """A release folder: moe-cache-v<ver>-ggml0.26-linux-x86_64.tar.gz with bin/moe_cache.py, and SHA256SUMS (wrong hash when tamper)."""
    d = os.path.join(T, "rel-" + ver + ("-bad" if tamper else "")); os.makedirs(d, exist_ok=True)
    n = f"moe-cache-v{ver}-ggml0.26-linux-x86_64"
    py = f'# own_cache_base (the real kit reads the flag)\nimport sys\nprint("moe-cache {ver}" if sys.argv[1:2] == ["--version"] else "args: " + " ".join(sys.argv[1:]))\n'.encode()
    with tarfile.open(os.path.join(d, n + ".tar.gz"), "w:gz") as tf:
        ti = tarfile.TarInfo(n + "/bin/moe_cache.py"); ti.size = len(py); ti.mode = 0o755; tf.addfile(ti, io.BytesIO(py))
        so = tarfile.TarInfo(n + "/llama/libllama.so.0.8.0"); so.size = 3; tf.addfile(so, io.BytesIO(b"elf"))      # RELEASE-686: the real tarball ships llama.cpp's libraries with symlinks
        for ln_, tg in (("libllama.so.0", "libllama.so.0.8.0"), ("libllama.so", "libllama.so.0")):
            sl = tarfile.TarInfo(n + "/llama/" + ln_); sl.type = tarfile.SYMTYPE; sl.linkname = tg; tf.addfile(sl)
    h = hashlib.sha256(open(os.path.join(d, n + ".tar.gz"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "w").write(("0" * 64 if tamper else h) + f"  {n}.tar.gz\n" + "1" * 64 + "  other-file.tar.gz\n")
    return d

inst = os.path.join(T, "dl", "install.sh"); os.makedirs(os.path.dirname(inst))
open(inst, "w").write(open(os.path.join(HERE, "install.sh")).read())      # alone in its folder, as downloaded
prefix, bindir = os.path.join(T, "data", "moe-cache"), os.path.join(T, "home", "bin")
os.makedirs(bindir); open(os.path.join(bindir, "mine.sh"), "w").write("keep me\n")
def run(rel, ver, *args, **extra):
    env = dict(os.environ, MOE_CACHE_BASE_URL="file://" + rel, MOE_CACHE_REF="v" + ver, HOME=os.path.join(T, "home"), **GOOD_ENV); env.update(extra)
    r = subprocess.run(["sh", inst, "--prefix", prefix, "--bin-dir", bindir, "--no-apt", *args], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120)
    return r.returncode, r.stdout + r.stderr
shim = os.path.join(bindir, "moe-cache")

rc, out = run(release("9.9.1", tamper=True), "9.9.1")
check(rc != 0 and "REFUSED" in out and "sha256" in out, "a wrong hash is refused")
check(not os.path.exists(prefix) and not os.path.exists(shim), "...and nothing was installed")

rc, out = run(release("9.9.1"), "9.9.1", "--dry-run")
check(rc == 0 and "would download" in out and not os.path.exists(prefix), "--dry-run prints the plan and installs nothing")

# ---- RELEASE-686 (2026-11-12): hardening: the tag shape, a plain-http mirror, a link inside the tarball
rc, out = run(release("9.9.1"), "9.9.1", MOE_CACHE_REF="v9.9.1/../../x")
check(rc != 0 and "does not look like a release tag" in out and not os.path.exists(prefix), "NJAE_REF with a path in it is refused")
rc, out = run(release("9.9.1"), "9.9.1", MOE_CACHE_BASE_URL="http://example.invalid/mirror")
check(rc != 0 and "not https" in out and not os.path.exists(prefix), "a plain-http mirror is refused")
rc, out = run(release("9.9.1"), "9.9.1", MOE_CACHE_BASE_URL="http://localhost:80@example.invalid/mirror")
check(rc != 0 and "user part" in out and not os.path.exists(prefix), "a plain-http address with a user part (localhost:80@evil) is refused")
dl = release("9.9.3"); nl = "moe-cache-v9.9.3-ggml0.26-linux-x86_64"
with tarfile.open(os.path.join(dl, nl + ".tar.gz"), "a:") if False else tarfile.open(os.path.join(dl, nl + ".tar.gz"), "w:gz") as tf:
    py = b'print("x")\n'; ti = tarfile.TarInfo(nl + "/bin/moe_cache.py"); ti.size = len(py); ti.mode = 0o755; tf.addfile(ti, io.BytesIO(py))
    ln = tarfile.TarInfo(nl + "/bin/evil"); ln.type = tarfile.SYMTYPE; ln.linkname = "/etc/passwd"; tf.addfile(ln)
open(os.path.join(dl, "SHA256SUMS"), "w").write(hashlib.sha256(open(os.path.join(dl, nl + ".tar.gz"), "rb").read()).hexdigest() + f"  {nl}.tar.gz\n")
rc, out = run(dl, "9.9.3", MOE_CACHE_ALLOW_UNVERIFIED="1")
check(rc != 0 and "link to a file name beside it" in out and not os.path.exists(prefix), "a tarball with a symlink member is refused before it is unpacked")

# ---- RELEASE-686 / PACKAGING-1627: the build attestation. A check that could not run (no gh) no longer stops the install (owner box E-242): the sha256 is checked either way and the
# output says what was not checked; --require-attestation / MOE_CACHE_REQUIRE_ATTESTATION=1 is the strict mode; a verification that ran and FAILED always refuses.
rA = release("9.9.1")
def refused(label, strict=True, **extra):
    rc, out = run(rA, "9.9.1", *(["--require-attestation"] if strict else []), **extra)
    check(rc != 0 and "REFUSED" in out and "NOT checked: who built the file" in out and "checked:     sha256" in out
          and not os.path.exists(prefix) and not os.path.exists(shim), f"{label}: refused, says what was and was not checked, nothing installed")
    return out
out = refused("gh not installed (strict)", PATH=NOGH)
check("is not installed" in out and "--require-attestation" in out, "...reason named: gh not installed")
out = refused("gh not logged in (strict)", FAKE_GH_AUTH="1")
check("not logged in" in out, "...reason named: not logged in")
out = refused("gh verify fails", strict=False, FAKE_GH_VERIFY="1")
check("verify FAILED" in out, "...reason named: verify failed")
rc, out = run(rA, "9.9.1", PATH=NOGH)
check(rc == 0 and "installing on the sha256 check alone" in out and "NOT checked: who built the file" in out and "checked:     sha256" in out and "sha256 matches" in out and os.access(shim, os.X_OK),
      "PACKAGING-1627: no gh and no flag: installs on the sha256 check, and the output says the attestation was not checked and how to check it")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0, "...(uninstalled again)")
rc, out = run(rA, "9.9.1", MOE_CACHE_REQUIRE_ATTESTATION="1", PATH=NOGH)
check(rc != 0 and "REFUSED" in out and not os.path.exists(prefix), "NJAE_REQUIRE_ATTESTATION=1 is the strict mode as well")
rc, out = run(rA, "9.9.1", "--require-attestation", "--yes-unverified", PATH=NOGH)
check(rc != 0 and "REFUSED" in out and not os.path.exists(prefix), "--require-attestation wins over --yes-unverified")
rc, out = run(release("9.9.1", tamper=True), "9.9.1", PATH=NOGH)
check(rc != 0 and "REFUSED" in out and "sha256" in out and not os.path.exists(prefix), "PACKAGING-1627: no gh does NOT mean no sha256: a wrong hash is refused")
open(GH_LOG, "w").close()
rc, out = run(rA, "9.9.1", "--dry-run")
check(rc == 0 and open(GH_LOG).read() == "", "--dry-run asks gh nothing and installs nothing")
rc, out = run(rA, "9.9.1")          # a mirror (MOE_CACHE_BASE_URL is set) is NOT a reason to skip: gh is asked, verifies the downloaded file
check(rc == 0 and "build attestation verified" in out and "tar.gz" in open(GH_LOG).read() and "-R IbrahimSiddiqui007/moe-cache" in open(GH_LOG).read(), "a mirror folder with a working gh: the file is verified (not skipped)")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0 and not os.path.exists(prefix), "...(uninstalled again)")
# the PC bug (2026-11-06): `gh auth status` exits 1 because a SECOND saved account has a bad token, while the active login works and verify passes
rc, out = run(rA, "9.9.1", FAKE_GH_AUTH_STATUS="1")
check(rc == 0 and "build attestation verified" in out, f"gh auth status failing (a bad second account) does not stop an install whose verify passes ({out.strip()[-120:]})")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0, "...(uninstalled again)")
rc, out = run(rA, "9.9.1", "--yes-unverified", PATH=NOGH)
check(rc == 0 and "WARNING: continuing without the build attestation" in out and "NOT checked" in out and os.access(shim, os.X_OK), "--yes-unverified with no gh: installs, with a warning that says what was not checked")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0, "...(uninstalled again)")
rc, out = run(rA, "9.9.1", MOE_CACHE_ALLOW_UNVERIFIED="1", FAKE_GH_VERIFY="1")
check(rc != 0 and "REFUSED" in out and "FAILED" in out and "nothing overrides it" in out and not os.path.exists(prefix), "NJAE_ALLOW_UNVERIFIED=1 does NOT override a verification that ran and FAILED")
rc, out = run(rA, "9.9.1", "--yes-unverified", FAKE_GH_VERIFY="1")
check(rc != 0 and "nothing overrides it" in out and not os.path.exists(prefix) and not os.path.exists(shim), "--yes-unverified does NOT override a failed verification either")
rc, out = run(rA, "9.9.1", "--require-attestation", FAKE_GH_VERIFY="1", FAKE_GH_MSG="dial tcp: lookup api.github.com: no such host")
check(rc != 0 and "REFUSED" in out and "could not reach GitHub" in out and not os.path.exists(prefix), "GitHub unreachable (the check could not run), strict: refused")
rc, out = run(rA, "9.9.1", FAKE_GH_VERIFY="1", FAKE_GH_MSG="dial tcp: lookup api.github.com: no such host")
check(rc == 0 and "installing on the sha256 check alone" in out and "could not reach GitHub" in out and os.access(shim, os.X_OK), "PACKAGING-1627: GitHub unreachable, no flag: installs on the sha256 check")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0, "...(uninstalled again)")
rc, out = run(rA, "9.9.1", "--yes-unverified", FAKE_GH_VERIFY="1", FAKE_GH_MSG="dial tcp: lookup api.github.com: no such host")
check(rc == 0 and "WARNING" in out and "could not reach GitHub" in out and os.access(shim, os.X_OK), "a verify that could not run (GitHub unreachable) + --yes-unverified: installs, with a warning")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0, "...(uninstalled again)")
open(GH_LOG, "w").close()
rc, out = run(rA, "9.9.1")
check(rc == 0 and "--signer-workflow IbrahimSiddiqui007/moe-cache/.github/workflows/release.yml" in open(GH_LOG).read(), "gh attestation verify is called with the pinned --signer-workflow")
rc, out = run(rA, "9.9.1", "--uninstall"); check(rc == 0, "...(uninstalled again)")
rc, out = run(release("9.9.1", tamper=True), "9.9.1", "--yes-unverified", PATH=NOGH)
check(rc != 0 and "REFUSED" in out and "sha256" in out and not os.path.exists(prefix), "--yes-unverified never skips the sha256: a wrong hash is still refused")

r1 = release("9.9.1")
rc, out = run(r1, "9.9.1")
check(rc == 0 and "sha256 matches" in out and "installed: moe-cache 9.9.1" in out, f"install: version printed ({out.strip().splitlines()[-9:-6]})")
check(os.access(shim, os.X_OK) and subprocess.run([shim, "launch", "--x"], capture_output=True, text=True).stdout.strip() == "args: launch --x", "the njae command runs the kit's moe_cache.py with its arguments")
check("undo:" in out and "--uninstall" in out, "it says how to undo")
rc, out = run(r1, "9.9.1")
check(rc == 0 and "already unpacked" in out and "installed: moe-cache 9.9.1" in out, "second run: idempotent, same version")
check(os.listdir(os.path.join(prefix, "versions")) == ["moe-cache-v9.9.1-ggml0.26-linux-x86_64"], "...one version folder")
rc, out = run(release("9.9.2"), "9.9.2")
check(rc == 0 and "installed: moe-cache 9.9.2 (was 9.9.1)" in out, "update in place says what it replaced")
check(os.listdir(os.path.join(prefix, "versions")) == ["moe-cache-v9.9.2-ggml0.26-linux-x86_64"], "...the old version folder is gone")
# ---- LAUNCHER-1222 item 5: a new install under --prefix keeps its own launcher cache; an install without the flag keeps what it had
rec_path = os.path.join(prefix, ".installed")
check("own_cache=1" in open(rec_path).read() and f"{prefix}/cache/moe-cache" in out, "a new install under --prefix records own_cache=1 and says where the cache is")
check("own_cache=1" in open(rec_path).read(), "...the update kept it")
open(rec_path, "w").write("".join(l for l in open(rec_path) if not l.startswith("own_cache=")))      # what an install made before the flag looks like
rc, out = run(release("9.9.2"), "9.9.2")
check(rc == 0 and "own_cache=0" in open(rec_path).read() and "cache:   " in out and "/cache/moe-cache   (this install" not in out, "an install without the flag stays on the user cache after an update (nothing moves)")

# ---- LAUNCHER-1222 item 5 (critic J): a new install at the DEFAULT prefix is not isolated: no --prefix at all, and --prefix naming the default folder, both record own_cache=0
def run_default(pfx, xdg=None):
    h = tempfile.mkdtemp(dir=T); bd = os.path.join(h, "bin"); os.makedirs(bd)
    env = dict(os.environ, MOE_CACHE_BASE_URL="file://" + release("9.9.2"), MOE_CACHE_REF="v9.9.2", HOME=h, **GOOD_ENV); env.pop("XDG_DATA_HOME", None)
    if xdg: env["XDG_DATA_HOME"] = xdg
    r = subprocess.run(["sh", inst, *pfx(h), "--bin-dir", bd, "--no-apt"], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120)
    return h, r.returncode, r.stdout + r.stderr
h, rc, out = run_default(lambda h: [])
rec = os.path.join(h, ".local", "share", "moe-cache", ".installed")
check(rc == 0 and os.path.exists(rec) and "own_cache=0" in open(rec).read() and "/cache/moe-cache   (this install" not in out, "no --prefix: the default folder, own_cache=0, the user cache is named")
h, rc, out = run_default(lambda h: ["--prefix", os.path.join(h, ".local", "share", "moe-cache")])
rec = os.path.join(h, ".local", "share", "moe-cache", ".installed")
check(rc == 0 and os.path.exists(rec) and "own_cache=0" in open(rec).read(), "--prefix naming the default folder: own_cache=0")
xd = tempfile.mkdtemp(dir=T)
h, rc, out = run_default(lambda h: ["--prefix", os.path.join(xd, "moe-cache")], xdg=xd)
check(rc == 0 and "own_cache=0" in open(os.path.join(xd, "moe-cache", ".installed")).read(), "--prefix naming the XDG_DATA_HOME default folder: own_cache=0")

# TOOLS-1309 (b): the default-prefix compare is on real paths, not strings: a trailing slash and a '..' naming the default folder are still the default (own_cache=0)
h, rc, out = run_default(lambda h: ["--prefix", os.path.join(h, ".local", "share", "moe-cache") + "/"])
check(rc == 0 and "own_cache=0" in open(os.path.join(h, ".local", "share", "moe-cache", ".installed")).read(), "TOOLS-1309: --prefix <default>/ (trailing slash): own_cache=0")
h, rc, out = run_default(lambda h: ["--prefix", os.path.join(h, ".local", "share", "x", "..", "moe-cache")])
check(rc == 0 and "own_cache=0" in open(os.path.join(h, ".local", "share", "moe-cache", ".installed")).read(), "TOOLS-1309: --prefix <share>/x/../moe-cache: own_cache=0")
h, rc, out = run_default(lambda h: ["--prefix", os.path.join(h, ".local", "share", "other")])
check(rc == 0 and "own_cache=1" in open(os.path.join(h, ".local", "share", "other", ".installed")).read(), "TOOLS-1309: a really different --prefix still gets own_cache=1")

# LAUNCHER-1222 critic G (Linux half): the "cache:" line names the folder the launcher reads: XDG_CACHE_HOME when set, else ~/.cache (bin/moe_cache.py CACHE_DIR)
xc = tempfile.mkdtemp(dir=T)
_saved_xch = os.environ.pop("XDG_CACHE_HOME", None)
try:
    os.environ["XDG_CACHE_HOME"] = xc
    h, rc, out = run_default(lambda h: [])
    os.environ.pop("XDG_CACHE_HOME")
    check(rc == 0 and f"cache:   {xc}/moe-cache   (settings, key and chats)" in out, "no --prefix, XDG_CACHE_HOME set: the cache line names $XDG_CACHE_HOME/moe-cache")
    h, rc, out = run_default(lambda h: [])
    check(rc == 0 and "cache:   ~/.cache/moe-cache   (settings, key and chats)" in out, "no --prefix, XDG_CACHE_HOME unset: the cache line names ~/.cache/moe-cache")
finally:
    if _saved_xch is not None: os.environ["XDG_CACHE_HOME"] = _saved_xch

# ---- failure midway (AUD-049): a failed update keeps the old install, a failed first install leaves nothing
def state():
    return sorted(os.listdir(prefix)) if os.path.isdir(prefix) else None
def snapshot():
    return (state(), sorted(os.listdir(os.path.join(prefix, "versions"))) if os.path.isdir(os.path.join(prefix, "versions")) else None,
            os.readlink(os.path.join(prefix, "current")) if os.path.islink(os.path.join(prefix, "current")) else None,
            open(os.path.join(prefix, ".installed")).read() if os.path.exists(os.path.join(prefix, ".installed")) else None,
            open(shim).read() if os.path.exists(shim) else None, sorted(os.listdir(bindir)))
r3 = release("9.9.3")
before = snapshot()
for fp in ("unpack", "swap", "link", "shim", "record"):
    rc, out = run(r3, "9.9.3", MOE_CACHE_INSTALL_FAIL_AT=fp)
    check(rc != 0 and "injected at " + fp in out and snapshot() == before, f"update fails at '{fp}': the 9.9.2 install is exactly as before (no .part / .old / temp files)")
    check(subprocess.run([shim, "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", "...and the command still runs 9.9.2")
# a tarball whose hash matches but whose content is not a kit: refused, old install untouched
bad = os.path.join(T, "rel-9.9.4"); os.makedirs(bad)
nm = "moe-cache-v9.9.4-ggml0.26-linux-x86_64"
with tarfile.open(os.path.join(bad, nm + ".tar.gz"), "w:gz") as tf:
    ti = tarfile.TarInfo(nm + "/README"); ti.size = 2; tf.addfile(ti, io.BytesIO(b"x\n"))
open(os.path.join(bad, "SHA256SUMS"), "w").write(hashlib.sha256(open(os.path.join(bad, nm + ".tar.gz"), "rb").read()).hexdigest() + f"  {nm}.tar.gz\n")
rc, out = run(bad, "9.9.4")
check(rc != 0 and "no bin/moe_cache.py" in out and snapshot() == before, "a tarball without bin/moe_cache.py is refused, old install untouched")
# a truncated tarball with a matching hash (tar fails midway)
tr = os.path.join(T, "rel-9.9.5"); os.makedirs(tr)
nm5 = "moe-cache-v9.9.5-ggml0.26-linux-x86_64"
data = open(os.path.join(release("9.9.5"), nm5 + ".tar.gz"), "rb").read()[:-40]
open(os.path.join(tr, nm5 + ".tar.gz"), "wb").write(data)
open(os.path.join(tr, "SHA256SUMS"), "w").write(hashlib.sha256(data).hexdigest() + f"  {nm5}.tar.gz\n")
rc, out = run(tr, "9.9.5")
check(rc != 0 and snapshot() == before, "a truncated tarball (hash matches) fails with the old install untouched")
# a command of the user's: refused before anything is downloaded or unpacked
os.rename(shim, shim + ".keep"); open(shim, "w").write("#!/bin/sh\necho user\n")
rc, out = run(r3, "9.9.3")
check(rc != 0 and "not ours" in out and sorted(os.listdir(os.path.join(prefix, "versions"))) == before[1] and before[3] == open(os.path.join(prefix, ".installed")).read(), "a foreign command is refused before anything is unpacked (update keeps 9.9.2)")
os.remove(shim); os.rename(shim + ".keep", shim)
# successful update after all those failures still works
rc, out = run(r3, "9.9.3")
check(rc == 0 and "installed: moe-cache 9.9.3 (was 9.9.2)" in out and os.listdir(os.path.join(prefix, "versions")) == ["moe-cache-v9.9.3-ggml0.26-linux-x86_64"], "the update after the failures works")
# first install failing at every step leaves nothing behind
import shutil
rc, out = run(r3, "9.9.3", "--uninstall"); check(rc == 0 and not os.path.exists(prefix), "uninstall leaves no empty prefix")
for fp in ("unpack", "swap", "link", "shim", "record"):
    rc, out = run(r3, "9.9.3", MOE_CACHE_INSTALL_FAIL_AT=fp)
    check(rc != 0 and not os.path.exists(prefix) and sorted(os.listdir(bindir)) == ["mine.sh"], f"first install failing at '{fp}' leaves nothing (no prefix, no command, no temp files)")
rc, out = run(r3, "9.9.3"); check(rc == 0, "...and the next run installs normally")

open(os.path.join(prefix, "versions", "..", "user-note.txt"), "w").write("not ours\n")
rc, out = run(r1, "9.9.3", "--uninstall")
check(rc == 0 and not os.path.exists(shim) and not os.path.exists(os.path.join(prefix, "versions")) and not os.path.exists(os.path.join(prefix, "current")), "--uninstall removes the command, versions and current")
check(os.path.isfile(os.path.join(bindir, "mine.sh")) and os.path.isfile(os.path.join(prefix, "user-note.txt")), "...and only those: the user's files next to them stay")
rc, out = run(r1, "9.9.2", "--uninstall")
check(rc == 0 and "nothing to remove" in out, "uninstall twice is harmless")

open(shim, "w").write("#!/bin/sh\necho someone else's\n")
rc, out = run(r1, "9.9.1")
check(rc != 0 and "not ours" in out and "someone else's" in open(shim).read(), "a njae command that is not ours is never overwritten")

# ---- shared prefix, other --bin-dir, non-ASCII / quote in the path (AUD-053, 054, 055)
os.environ["LC_ALL"] = "C"
sp = os.path.join(T, "data2", "Jos\u00e9's apps"); sb = os.path.join(T, "other bin")
os.makedirs(os.path.join(sp, "versions", "my-own-tool")); os.makedirs(sb)
def run2(rel, ver, *args):
    env = dict(os.environ, MOE_CACHE_BASE_URL="file://" + rel, MOE_CACHE_REF="v" + ver, HOME=os.path.join(T, "home"), **GOOD_ENV)
    r = subprocess.run(["sh", inst, "--prefix", sp, "--bin-dir", sb, "--no-apt", *args], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120)
    return r.returncode, r.stdout + r.stderr
rc, out = run2(r1, "9.9.1")
shim2 = os.path.join(sb, "moe-cache")
check(rc == 0 and subprocess.run(["/bin/sh", shim2, "x"], capture_output=True, text=True).stdout.strip() == "args: x", f"a prefix with a non-ASCII letter and an apostrophe: the command runs under /bin/sh ({out.strip().splitlines()[-4:-3]})")
rc, out = run2(r3, "9.9.3")
check(rc == 0 and os.path.isdir(os.path.join(sp, "versions", "my-own-tool")), "an update does not delete folders in versions/ that are not ours")
rc, out = subprocess.run(["sh", inst, "--prefix", sp, "--uninstall"], capture_output=True, text=True, env=dict(os.environ, HOME=os.path.join(T, "home"), MOE_CACHE_REF="v9.9.3", **GOOD_ENV), stdin=subprocess.DEVNULL).returncode, ""
check(rc == 0 and not os.path.exists(shim2) and os.path.isdir(os.path.join(sp, "versions", "my-own-tool")), "uninstall without --bin-dir removes the command the install recorded, and still leaves folders that are not ours")

# PACKAGING-1193: the commit install.sh builds by default (--build, no LLAMA_SHA) is the llama.cpp commit the release kits bundle (llama_patched.yml LLAMA_COMMIT);
# the old default 7fe450e19 had no --moe-cache-mib, so --gpu-cache failed for users who built from source
_sh = open(os.path.join(HERE, "install.sh")).read()
_wf = open(os.path.join(HERE, ".github", "workflows", "llama_patched.yml")).read()
_m1, _m2 = re.search(r'^LLAMA_SHA="\$\{LLAMA_SHA:-([0-9a-f]{40})\}"', _sh, re.M), re.search(r"^\s+LLAMA_COMMIT: ([0-9a-f]{40})\b", _wf, re.M)
check(bool(_m1 and _m2 and _m1.group(1) == _m2.group(1)), f"install.sh's default build commit equals the bundled pin ({_m1 and _m1.group(1)[:9]} vs {_m2 and _m2.group(1)[:9]})")
check(bool(_m1) and re.search(r"case \"\$LLAMA_SHA\" in .*\b" + _m1.group(1)[:9] + r"\*\) export GGML_API=4", _sh) is not None, "the default build commit selects GGML_API=4 (the bundled build's backend API)")

rc, out = run2(r3, "9.9.3")
# ---- PACKAGING-832 item 16: `curl ... | bash` has $0 = "bash": the script must not take the folder you stand in for its own folder (a build.sh there is not ours)
mine = os.path.join(T, "my-checkout"); os.makedirs(os.path.join(mine, "src"))
open(os.path.join(mine, "build.sh"), "w").write("#!/bin/sh\necho MY-OWN-BUILD-RAN\n"); os.chmod(os.path.join(mine, "build.sh"), 0o755)
env16 = dict(os.environ, MOE_CACHE_REF="v9.9.3", HOME=os.path.join(T, "home"), **GOOD_ENV)
r = subprocess.run(["bash", "-s", "--", "--prefix", sp, "--bin-dir", sb, "--no-apt", "--dry-run"], stdin=open(inst), capture_output=True, text=True, env=env16, cwd=mine, timeout=60)
check(r.returncode == 0 and "release install into" in r.stdout and "MY-OWN-BUILD-RAN" not in r.stdout + r.stderr, f"piped into bash from a folder with a build.sh: still the release install, the folder's build.sh is not used ({(r.stdout + r.stderr).strip()[-120:]})")
# ---- item 19: a re-run of the same version only refreshes the command; --force unpacks again and repairs a damaged tree
rc, out = run2(r3, "9.9.3")      # the uninstall above removed it
kit = os.path.join(sp, "versions", "moe-cache-v9.9.3-ggml0.26-linux-x86_64", "bin", "moe_cache.py"); good = open(kit).read()
open(kit, "w").write("# damaged\n")
rc, out = run2(r3, "9.9.3"); check(rc == 0 and "already unpacked" in out and open(kit).read() == "# damaged\n", "same version again: only the command is refreshed (a damaged tree stays damaged)")
rc, out = run2(r3, "9.9.3", "--force"); check(rc == 0 and "already unpacked" not in out and open(kit).read() == good, "--force unpacks the release again and repairs the damaged tree")
# ---- item 9: an https download address keeps curl on https through redirects
check("--proto '=https' --proto-redir '=https'" in _sh and 'case "$REL_BASE" in https://*) CURLP=' in _sh, "curl is told to stay on https (--proto / --proto-redir) for an https download address")

# ---- PACKAGING-1627 review F3 / F7 / F8: real gh 2.107 failure strings (captured 12-21), the failed text wins, the tag is pinned, a mirror is named as trusted
REAL = {
    "no attestation (HTTP 404)": ('Error: HTTP 404: Not Found (https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891?per_page=30)', "failed"),
    "offline (proxy)": ('Error: Get "https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891": proxyconnect tcp: dial tcp 127.0.0.1:9: connect: connection refused', "skipped"),
    "bad token (401)": ('Error: HTTP 401: Bad credentials (https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891)', "skipped"),
    "old gh without --source-ref": ('unknown flag: --source-ref', "skipped"),
    "wrong tag (real gh 2.107, captured by the critic)": ('Error: expected SourceRepositoryRef to be refs/tags/v0.4.0, got refs/tags/v0.3.10.2', "failed"),
    "wrong workflow (real gh 2.107, captured by the critic)": ('Error: verifying with issuer "sigstore.dev"', "failed"),
    "old gh": ('unknown command "attestation verify x -R y" for "gh"', "skipped"),
    "failed text that also has a network word": ('Error: HTTP 404: Not Found; the request timed out once before', "failed"),
    "explicit verification failure": ('Error: verification failed: the attestation does not match the file', "failed"),
}
shutil.rmtree(prefix, ignore_errors=True)
for _p in (shim,):
    if os.path.lexists(_p): os.remove(_p)      # a leftover of the earlier cases in this test folder (a command that is not ours is left alone)
for label, (msg, want) in REAL.items():
    rc, out = run(rA, "9.9.1", FAKE_GH_VERIFY="1", FAKE_GH_MSG=msg)
    if want == "failed":
        check(rc != 0 and "verify FAILED" in out and "nothing overrides it" in out and not os.path.exists(prefix), f"F3: real gh text '{label}' is a FAILED check: refused, nothing installed")
    else:
        check(rc == 0 and "installing on the sha256 check alone" in out and os.access(shim, os.X_OK), f"F3: real gh text '{label}' is a check that could not run: installs on the sha256")
        run(rA, "9.9.1", "--uninstall")
rc, out = run(rA, "9.9.1", FAKE_GH_VERIFY="1", FAKE_GH_MSG="unknown flag: --source-ref")
check("too old for --source-ref" in out, "L3: install.sh: a gh without --source-ref gets its own wording")
run(rA, "9.9.1", "--uninstall")
open(GH_LOG, "w").close()
rc, out = run(rA, "9.9.1")
check("--source-ref refs/tags/v9.9.1" in open(GH_LOG).read(), "F7: gh attestation verify is called with --source-ref refs/tags/<NJAE_REF>")
check("that server is trusted" in out, "F8: a mirror (NJAE_BASE_URL) is named as trusted")
run(rA, "9.9.1", "--uninstall")
# ---- LAUNCHER-1945 (v0.4.1): a release lists its package under two names, njae-v... and moe-cache-v... (same bytes); the folder inside stays moe-cache-v...
def twin_release(ver, names):
    """names: 'njae' (only the njae file), 'old' (only the old one), 'both' (SHA256SUMS lists both; the old FILE is absent, so only the njae download can work)."""
    d = release(ver); old = f"moe-cache-v{ver}-ggml0.26-linux-x86_64"; new = f"njae-v{ver}-ggml0.26-linux-x86_64"
    h = hashlib.sha256(open(os.path.join(d, old + ".tar.gz"), "rb").read()).hexdigest()
    if names != "old":
        os.rename(os.path.join(d, old + ".tar.gz"), os.path.join(d, new + ".tar.gz"))
    lines = {"njae": [new], "old": [old], "both": [new, old]}[names]
    open(os.path.join(d, "SHA256SUMS"), "w").write("".join(f"{h}  {n}.tar.gz\n" for n in lines) + "1" * 64 + "  other-file.tar.gz\n")
    return d
for names, ver in (("njae", "9.9.7"), ("both", "9.9.8"), ("old", "9.9.9")):
    rel_t = twin_release(ver, names)
    rc, out = run(rel_t, ver)
    vdir = os.path.join(prefix, "versions")
    check(rc == 0 and os.path.isdir(vdir) and os.listdir(vdir) == [f"moe-cache-v{ver}-ggml0.26-linux-x86_64"] and "sha256 matches SHA256SUMS" in out,
          f"twin names ({names}): installs; the version folder keeps the moe-cache-v name")
    run(rel_t, ver, "--uninstall")
rel_t = twin_release("9.9.7", "njae")
rc, out = run(rel_t, "9.9.7", "--dry-run")
check(rc == 0, "twin names: --dry-run still works")
# tools/release_twins.sh: the twins are byte-identical, listed in SHA256SUMS / SHA256SUMS-windows with the same hash, safe to run twice, and it fails on a missing hash line
dist = os.path.join(T, "dist"); os.makedirs(dist)
for fn_, data_ in (("moe-cache-v9.9.6-linux-x86_64.tar.gz", b"A"), ("moe-cache-v9.9.6-ggml0.26-linux-x86_64.tar.gz", b"B"), ("moe-cache-v9.9.6-windows-x64.zip", b"C")):
    open(os.path.join(dist, fn_), "wb").write(data_)
hx = lambda b: hashlib.sha256(b).hexdigest()
open(os.path.join(dist, "SHA256SUMS"), "w").write(f"{hx(b'A')}  moe-cache-v9.9.6-linux-x86_64.tar.gz\n{hx(b'B')}  moe-cache-v9.9.6-ggml0.26-linux-x86_64.tar.gz\n")
open(os.path.join(dist, "SHA256SUMS-windows"), "w").write(f"{hx(b'C')}  moe-cache-v9.9.6-windows-x64.zip\n")
tw = os.path.join(HERE, "tools", "release_twins.sh")
r1 = subprocess.run(["bash", tw, dist, "9.9.6"], capture_output=True, text=True)
sums = open(os.path.join(dist, "SHA256SUMS")).read(); sumw = open(os.path.join(dist, "SHA256SUMS-windows")).read()
check(r1.returncode == 0 and open(os.path.join(dist, "njae-v9.9.6-linux-x86_64.tar.gz"), "rb").read() == b"A" and open(os.path.join(dist, "njae-v9.9.6-windows-x64.zip"), "rb").read() == b"C"
      and f"{hx(b'B')}  njae-v9.9.6-ggml0.26-linux-x86_64.tar.gz" in sums and f"{hx(b'C')}  njae-v9.9.6-windows-x64.zip" in sumw, "release_twins.sh: byte-identical twins, same hash lines in both SHA256SUMS files")
r2 = subprocess.run(["bash", tw, dist, "9.9.6"], capture_output=True, text=True)
check(r2.returncode == 0 and open(os.path.join(dist, "SHA256SUMS")).read() == sums and open(os.path.join(dist, "SHA256SUMS-windows")).read() == sumw, "release_twins.sh: a second run changes nothing")
open(os.path.join(dist, "SHA256SUMS"), "w").write(f"{hx(b'A')}  moe-cache-v9.9.6-linux-x86_64.tar.gz\n")
r3 = subprocess.run(["bash", tw, dist, "9.9.6"], capture_output=True, text=True)
check(r3.returncode != 0 and "has no line for moe-cache-v9.9.6-ggml0.26-linux-x86_64.tar.gz" in r3.stdout, "release_twins.sh: a file with no hash line fails the release build")
# ---- LAUNCHER-1947: the shims say which command name started the program; the njae command is its own shim; the installer prints the notice (the old updaters run this script)
rel_n = release("9.9.1")
rc, out = run(rel_n, "9.9.1")
njs = open(os.path.join(bindir, "njae")).read(); ols = open(shim).read()
check(rc == 0 and "NJAE_INVOKED_AS=" + "moe-cache" + "; export" in ols and "NJAE_INVOKED_AS=njae; export" in njs and "exec '" + shim + "'" not in njs and "moe_cache_entry.py" in njs, "shims: the old command says its own name, the njae command says njae and does not exec the old one")
check("is now njae" not in out, "install.sh: a first install prints no notice (there is nothing old to migrate)")
rc, out = run(release("9.9.2"), "9.9.2")
check(rc == 0 and "is now njae; run `njae migrate`" in out and "NJAE_NO_NOTICE=1" in out, "install.sh prints the notice at the end of an update (the old updaters run this script)")
run(rel_n, "9.9.1", "--uninstall")
rc, out = run(rel_n, "9.9.1")
rc, out = run(release("9.9.2"), "9.9.2", NJAE_NO_NOTICE="1")
check(rc == 0 and "is now njae" not in out, "NJAE_NO_NOTICE=1 silences the installer's notice")
run(rel_n, "9.9.1", "--uninstall")
rc, out = run(rel_n, "9.9.1")
r_ = subprocess.run([os.path.join(bindir, "njae"), "--version"], capture_output=True, text=True, env=dict(os.environ, **GOOD_ENV), timeout=60)
check(r_.returncode == 0 and "moe-cache 9.9.1" in r_.stdout, "the njae shim runs the launcher")
run(rel_n, "9.9.1", "--uninstall")
check(subprocess.run(["bash", "-n", os.path.join(HERE, "install.sh")]).returncode == 0, "install.sh parses")
print("FAIL" if fails else "PASS", f"({len(fails)} failed)"); sys.exit(1 if fails else 0)
# ==== end: install_sh_test ====
# ==== case: k512_kit_check_test ====
#!/usr/bin/env python3
"""tools/k512_kit_check.py (ENGINE-1879): reads the exports of Windows and Linux CPU libraries and judges a kit.

Synthetic PE32+ DLLs (built here byte by byte, so the test needs no compiler) and, when the compilers are on the machine, real
ones: a mingw DLL with __declspec(dllexport) and a gcc .so. The cases: a patched kit passes; a kit whose VNNI variants lack the
symbol (an official build: what kit 847ceea8 was) fails; a non-VNNI variant with it fails; --expect none on an official kit
passes and on a patched kit fails; a kit with no VNNI variant fails; a variant the check does not know fails; no CPU library, a non-folder and a broken file exit 2.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import k512_kit_check as kc  # noqa: E402


def make_pe(names):
    """A minimal PE32+ DLL whose export directory names `names` (no code: only the headers and one .edata section)."""
    sec_rva, sec_raw, align = 0x1000, 0x200, 0x200
    names = sorted(names)
    # export section layout: directory (40) | address table | name pointers | ordinals | dll name | names
    dll = b"x.dll\0"
    n = len(names)
    eat = 40
    npt = eat + 4 * n
    ords = npt + 4 * n
    dname = ords + 2 * n
    strs = dname + len(dll)
    blob = bytearray(strs)
    pos = strs
    name_rvas = []
    for s in names:
        name_rvas.append(sec_rva + pos)
        blob += s.encode() + b"\0"
        pos += len(s) + 1
    struct.pack_into("<IIHHIIIIIII", blob, 0, 0, 0, 0, 0, sec_rva + dname, 1, n, n, sec_rva + eat, sec_rva + npt, sec_rva + ords)
    for i in range(n):
        struct.pack_into("<I", blob, eat + 4 * i, sec_rva)          # every export points at the section start: never run
        struct.pack_into("<I", blob, npt + 4 * i, name_rvas[i])
        struct.pack_into("<H", blob, ords + 2 * i, i)
    raw_size = (len(blob) + align - 1) // align * align
    blob += b"\0" * (raw_size - len(blob))
    dos = bytearray(0x40)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    opt = bytearray(240)                                             # PE32+ optional header, 16 data directories
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<I", opt, 108, 16)
    struct.pack_into("<II", opt, 112, sec_rva if n else 0, len(blob) if n else 0)
    coff = struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, len(opt), 0x2022)
    sect = b".edata\0\0" + struct.pack("<IIIIIIHHI", len(blob), sec_rva, raw_size, sec_raw, 0, 0, 0, 0, 0x40000040)
    head = bytes(dos) + b"PE\0\0" + coff + bytes(opt) + sect
    return head + b"\0" * (sec_raw - len(head)) + bytes(blob)


VNNI = sorted(kc.VNNI_VARIANTS)
WIN_VARIANTS = ["x64", "sse42", "sandybridge", "haswell", "skylakex", "cannonlake", "cascadelake", "icelake", "cooperlake", "zen4", "alderlake", "sapphirerapids"]


class K512KitCheck(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="k512kit_")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def kit(self, with_symbol, variants=WIN_VARIANTS):
        for v in variants:
            names = {"ggml_backend_init", "ggml_backend_score"}
            if v in with_symbol:
                names.add(kc.SYMBOL)
            with open(os.path.join(self.d, "ggml-cpu-%s.dll" % v), "wb") as f:
                f.write(make_pe(names))
        with open(os.path.join(self.d, "ggml-base.dll"), "wb") as f:   # not a CPU variant: not judged
            f.write(make_pe({"ggml_init"}))

    def run_check(self, *args):
        return kc.main(list(args) + [self.d])

    def test_pe_reader(self):
        p = os.path.join(self.d, "a.dll")
        with open(p, "wb") as f:
            f.write(make_pe({"alpha", kc.SYMBOL, "zeta"}))
        self.assertEqual(kc.exports(p), {"alpha", kc.SYMBOL, "zeta"})
        with open(p, "wb") as f:
            f.write(make_pe(set()))
        self.assertEqual(kc.exports(p), set())

    def test_patched_kit_passes(self):
        self.kit(set(VNNI))
        self.assertEqual(self.run_check(), 0)

    def test_official_kit_fails(self):
        # kit 847ceea8 (windows.yml's CI kit bundles the official release): no variant exports it
        self.kit(set())
        self.assertEqual(self.run_check(), 1)
        self.assertEqual(self.run_check("--expect", "none"), 0)

    def test_one_vnni_variant_missing_fails(self):
        self.kit(set(VNNI) - {"zen4"})
        self.assertEqual(self.run_check(), 1)

    def test_symbol_in_a_non_vnni_variant_fails(self):
        self.kit(set(VNNI) | {"skylakex"})
        self.assertEqual(self.run_check(), 1)

    def test_expect_none_on_patched_fails(self):
        self.kit(set(VNNI))
        self.assertEqual(self.run_check("--expect", "none"), 1)

    def test_no_vnni_variant_fails(self):
        self.kit(set(), variants=["x64", "haswell", "skylakex"])
        self.assertEqual(self.run_check(), 1)

    def test_unknown_variant_fails_loudly(self):
        # rule 8: a variant the lists do not name fails, with or without the symbol (it may be a new AVX-512 VNNI one)
        self.kit(set(VNNI) | {"zen6"}, variants=WIN_VARIANTS + ["zen6"])
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(self.run_check(), 1)
        out = buf.getvalue()
        # its own summary (critic f4210065 N1): the only failure is the unknown variant, so no "lack patch 0118" line
        self.assertIn("CPU variant(s) this check does not know: ggml-cpu-zen6.dll", out)
        self.assertNotIn("lack patch 0118", out)
        self.tearDown(); self.setUp()
        self.kit(set(VNNI), variants=WIN_VARIANTS + ["zen6"])
        self.assertEqual(self.run_check(), 1)
        self.assertEqual(self.run_check("--expect", "none"), 1)

    def test_no_library_and_bad_input(self):
        self.assertEqual(self.run_check(), 2)
        self.assertEqual(kc.main([os.path.join(self.d, "nope")]), 2)
        with open(os.path.join(self.d, "ggml-cpu-zen4.dll"), "wb") as f:
            f.write(b"MZ" + b"\0" * 10)
        self.assertEqual(self.run_check(), 2)

    @unittest.skipUnless(shutil.which("x86_64-w64-mingw32-gcc"), "no mingw on this machine")
    def test_real_mingw_dll(self):
        src = os.path.join(self.d, "s.c")
        with open(src, "w") as f:
            f.write("__declspec(dllexport) int %s(int t) { return t; }\n__declspec(dllexport) int other(void) { return 1; }\n" % kc.SYMBOL)
        out = os.path.join(self.d, "ggml-cpu-zen4.dll")
        subprocess.run(["x86_64-w64-mingw32-gcc", "-shared", "-o", out, src], check=True)
        self.assertIn(kc.SYMBOL, kc.exports(out))
        self.assertIn("other", kc.exports(out))

    @unittest.skipUnless(shutil.which("cc"), "no C compiler on this machine")
    def test_real_elf_so(self):
        src = os.path.join(self.d, "s.c")
        with open(src, "w") as f:
            f.write("int %s(int t) { return t; }\nstatic int hidden(void) { return 2; }\nint use(void) { return hidden(); }\n" % kc.SYMBOL)
        for v, flags in (("zen4", []), ("haswell", ["-DNONE"])):
            out = os.path.join(self.d, "libggml-cpu-%s.so" % v)
            code = src if v == "zen4" else os.path.join(self.d, "h.c")
            if v == "haswell":
                with open(code, "w") as f:
                    f.write("int use(void) { return 1; }\n")
            subprocess.run(["cc", "-shared", "-fPIC", "-o", out, code] + flags, check=True)
        self.assertIn(kc.SYMBOL, kc.exports(os.path.join(self.d, "libggml-cpu-zen4.so")))
        self.assertNotIn("hidden", kc.exports(os.path.join(self.d, "libggml-cpu-zen4.so")))
        self.assertEqual(self.run_check(), 0)
        os.symlink("libggml-cpu-zen4.so", os.path.join(self.d, "libggml-cpu-zen4.so.0"))   # not a match of the name pattern: ignored
        self.assertEqual(self.run_check(), 0)


if __name__ == "__main__":
    unittest.main()
# ==== end: k512_kit_check_test ====
# ==== case: never_list_test ====
#!/usr/bin/env python3
"""LAUNCHER-1225 step 2: the never-list (planner/never_list.json + never_list.py). Every row is well formed and names its evidence; a listed setting is vetoed only
inside its scope (backend, dense/MoE, context); the auto-tune's candidate filter drops a listed candidate and keeps C0; a setting the user gave gets a note, never a refusal."""
import json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import never_list as nl              # noqa: E402
import moe_cache as mc               # noqa: E402
import moe_cache_autotune as at      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += not ok


with open(nl.PATH, encoding="utf-8") as f:
    raw = json.load(f)
check(raw.get("schema") == 1 and len(raw["rows"]) == len(nl.rows()) >= 5, f"never_list.json loads, every row kept ({len(nl.rows())} rows)")
ids = [r["id"] for r in nl.rows()]
check(len(ids) == len(set(ids)), "row ids are unique")
check(all(r.get("loss") and r.get("source") and ("value" in r or "min" in r) for r in nl.rows()), "every row says the measured loss, its source row and the value it lists")
_code = re.compile(r"\b[A-Z][A-Z0-9]{1,15}-[0-9]{3,4}\b")
check(all(nl.title(r) == r.get("title", "").strip() and r["title"] and not _code.search(r["title"] + " " + r["loss"]) for r in nl.rows()),
      "every row has a plain title, and neither the title nor the loss (the printed parts) carries a row code (TOOLS-1783)")
check(nl.title({"source": "PREFILL-185"}) == "a setting measured as a loss", "a row without a title prints plain words, never its source code")
check({"dflash-draft", "vk-no-host-visible-vidmem", "ub-8192", "mtp-dense-128k"} <= set(ids), "seeded from the ledger losses: DFlash draft, Vulkan host-visible vidmem off, -ub 8192, MTP dense 128k")

vk = {"backend": "vulkan", "model": "moe", "ctx": 65536}
cu = {"backend": "cuda", "model": "moe", "ctx": 65536}
check(nl.backend_of("Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n") == "vulkan", "backend from the device listing: Vulkan")
check(nl.backend_of("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 (8188 MiB, 7600 MiB free)\n") == "cuda", "backend from the device listing: CUDA")
check(nl.backend_of("") is None, "no listing: backend unknown")
env_edit = [{"dim": "vk", "env": "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "value": "1"}]
check(nl.veto(env_edit, vk) and not nl.veto(env_edit, cu) and not nl.veto(env_edit, {"ctx": 65536}), "Vulkan env row: vetoed on Vulkan only (CUDA and an unknown backend: not)")
ub8k = [{"dim": "ub", "flag": "-ub", "value": "8192", "also": ["--ubatch-size"]}]
check(nl.veto(ub8k, vk) and not nl.veto([dict(ub8k[0], value="4096")], vk) and not nl.veto(ub8k, cu), "-ub 8192 (and up) vetoed on Vulkan MoE 64k (where it was measured), -ub 4096 not, CUDA not")
check(nl.veto([{"dim": "ub", "flag": "--ubatch-size", "value": "16384"}], vk), "-ub row also matches the long spelling")
mtp = [{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}]
check(nl.veto(mtp, {"backend": "vulkan", "model": "dense", "ctx": 131072}) and not nl.veto(mtp, {"backend": "vulkan", "model": "dense", "ctx": 65536})
      and not nl.veto(mtp, {"backend": "vulkan", "model": "moe", "ctx": 131072}), "MTP row: dense at 128k+ only (64k dense and 128k MoE stay tunable)")
check(nl.veto([{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}], cu) is None, "placement deltas are never listed")

# the auto-tune filter in the launcher
cands = [at.Candidate("C0", "plan", []), at.Candidate("ub8192", "-ub 8192", ub8k), at.Candidate("np1", "-np 1", [{"dim": "np", "flag": "-np", "value": "1"}])]
kept, out = mc.never_filter(cands, vk)
check([c.id for c in kept] == ["C0", "np1"] and out == ["ub8192 (a micro-batch of 8192 or more for a MoE model at 64k and up on Vulkan)"], f"never_filter drops the listed candidate, keeps C0 and the rest ({[c.id for c in kept]}, {out})")
kept, out = mc.never_filter(cands[:1], cu)
check([c.id for c in kept] == ["C0"] and out == [], "C0 alone: kept")

# notes for the user's own settings
vkd = {"backend": "vulkan", "model": "dense", "ctx": 65536}
notes = nl.user_notes(["llama-server", "-ub", "8192", "--spec-type", "draft-dflash"], [], vkd, environ={}) + nl.user_notes(["llama-server", "-ub", "8192"], [], vk, environ={})
check(len(notes) == 2 and all("yours is kept" in n for n in notes) and any("(a micro-batch of 8192 or more for a MoE model at 64k and up on Vulkan)" in n for n in notes)
      and any("(DFlash drafting on a dense model at 64k and up on Vulkan)" in n for n in notes) and not any(_code.search(n) for n in notes),
      "user's -ub 8192 (Vulkan MoE 64k) and DFlash (Vulkan dense 64k): a note each with the row's plain title and its measured loss, no row code, nothing refused")
n16 = nl.user_notes(["llama-server", "-ub", "16384"], [], vk, environ={})
n64 = nl.user_notes(["llama-server"], [], vk, environ={"GGML_VK_SUBALLOCATION_BLOCK_SIZE": "64M"})
check(len(n16) == 1 and "-ub 16384 (a micro-batch of 8192 or more" in n16[0] and len(n64) == 1 and "(a changed Vulkan memory block size (measured at 256 MiB))" in n64[0],
      f"a title stays true for every value its row vetoes: -ub 16384 and a 64M block size (critic compact-1 F1, F2 on b93147d9) ({n16}, {n64})")
check(nl.user_notes(["llama-server", "-ub", "8192", "--spec-type", "draft-dflash"], [], cu, environ={}) == [],
      "...on CUDA (not measured there) neither is noted: the rows stay inside their measured scope (backend, model, context)")
check(nl.user_notes(["llama-server", "-ub", "8192"], [], dict(vk, ctx=32768), environ={}) == [], "...-ub 8192 at 32k: out of the measured scope")
check(nl.user_notes(["llama-server", "-ub", "4096"], [], cu, environ={}) == [], "an unlisted value: no note")
check(len(nl.user_notes(["llama-server"], [], vk, environ={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"})) == 1, "the user's environment variable on Vulkan: one note")
check(nl.user_notes(["llama-server"], [], cu, environ={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"}) == [], "...on CUDA: out of scope, no note")
check(nl.user_notes(["llama-server", "-ub=8192"], [], vk, environ={}) != [], "-ub=8192 spelling is seen too")
check(nl.rows(os.path.join(HERE, "no-such-file.json")) == [], "a missing list vetoes nothing")

# answer classes (LAUNCHER-1225 step 2): exact / placement picked freely, quality only with a passed gate, unknown = quality without a gate
check(nl.answer_class("ncmoe") == ("placement", None) and nl.answer_class("ub")[0] == "placement" and nl.answer_class("np")[0] == "placement"
      and nl.answer_class("threads")[0] == "placement" and nl.answer_class("ramlock")[0] == "exact",
      "classes: --n-cpu-moe, -ub, -np, threads placement (not shown token-identical: critic of 59abd70); RAM lock exact")
check(nl.answer_class("kv") == ("quality", "kv8") and nl.answer_class("fast")[0] == "quality" and nl.answer_class("approx")[0] == "quality" and nl.answer_class("mtp") == ("quality", "mtp"),
      "classes: KV type, --fast, --approx, MTP are quality, each with its gate row")
check(nl.answer_class("no-such-dim") == ("quality", None) and nl.answer_class("gpu_kv_mib")[0] == "input", "an unknown setting counts as quality without a gate; gpu_* sizes are inputs")
check(nl.tuner_may_pick([{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}])[0] and nl.tuner_may_pick([{"dim": "ub", "flag": "-ub", "value": "1024"}])[0], "the tuner may pick placement and exact settings")
ok_q4, why_q4 = nl.tuner_may_pick([{"dim": "fast", "flag": "--fast", "value": "1"}])
check(not ok_q4 and "fast1" in why_q4, f"--fast (gate fast1 lost) is never picked on its own ({why_q4})")
check(not nl.tuner_may_pick([{"dim": "mystery", "flag": "--x", "value": "1"}])[0], "an unknown dimension is never picked on its own (fail closed)")
check(nl.tuner_may_pick([{"dim": "kv", "flag": "-ctk", "value": "q8_0"}])[0] == nl.gate_passed("kv8") and nl.gate_passed("kv8") is False, "q8_0 KV: never picked by the tuner on its own, its gate row kv8 is 'lost' since 2026-12-03 (the KV cache stays f16)")
import moe_cache_approx as _ax_mtp
# DECODE-1860 (2026-12-28): the row mtp is "lost" (wrong-output guard), so the tuner may not pick MTP on its own; with the row "kept" (in this process only) it may again
check(nl.tuner_may_pick([{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}])[0] is False and not nl.gate_passed("mtp"), "DECODE-1860 guard: the tuner never picks MTP on its own while its row mtp is 'lost'")
_ax_mtp.token_mode("mtp")["status"] = "kept"
try:
    check(nl.tuner_may_pick([{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}])[0] is True and nl.gate_passed("mtp"), "DEFAULTS-1613: MTP may be picked by the tuner: its row mtp is 'kept' (owner 2026-12-21, drafting ON for users; dense models stay vetoed in never_filter)")
finally:
    _ax_mtp.token_mode("mtp")["status"] = "lost"
cq = [at.Candidate("C0", "plan", []), at.Candidate("fast", "--fast", [{"dim": "fast", "flag": "--fast", "value": "1"}]), at.Candidate("np1", "-np 1", [{"dim": "np", "flag": "-np", "value": "1"}])]
kept, out = mc.never_filter(cq, cu)
check([c.id for c in kept] == ["C0", "np1"] and out and "changes answers" in out[0], f"the launcher's filter drops a quality candidate whose gate did not pass ({out})")
missing = os.path.join(HERE, "no-such-never-list.json")
check(nl.answer_class("ub", missing) == ("placement", None) and nl.answer_class("kv", missing) == ("quality", "kv8") and nl.answer_class("mystery", missing) == ("quality", None),
      "missing never_list.json: the built-in classes keep the known dimensions (an unknown one still counts as changing answers)")
with open(nl.PATH, encoding="utf-8") as f:
    table = {k: v for k, v in json.load(f)["answer_classes"].items() if k != "about"}
check({k: (v["class"], v.get("gate")) for k, v in table.items()} == nl.BUILTIN_CLASSES, "the built-in table is the same as the file's")
import moe_cache_planfile as pf
check(pf._row("n_cpu_moe", "20", "probe", "x")["class"] == "placement" and pf._row("kv_type", "q8_0", "probe", "x")["class"] == "quality" and pf._row("free_gpu_gib", 7.5, "probe", "x")["class"] == "input",
      "plan file rows carry their answer class")

print("PASS (0 failed)" if not fails else f"FAIL ({fails} failed)")
sys.exit(1 if fails else 0)
# ==== end: never_list_test ====
# ==== case: public_codes_test ====
#!/usr/bin/env python3
"""Our own tracking labels must not leak into what users read (TOOLS-1759): fails when a row code (LAUNCHER-1641), an ask or event id (A-330, E-404),
a critic id ("critic d76e9601"), an old rule code (R19), a work-session name (chain32, compact-1) or our PC test runner's bare name (chainkit, "chain's") appears in
  - the public docs: README.md, CHANGELOG.md, docs/**, patches/**/*.md (the patch and arch-kit READMEs), rust/**/*.md and the rust contract files (rust/**/*.json: the schema and the launch-plan samples
    that launch_plan_contract_test --emit writes from the launcher's own output);
  - the launcher's printed text: every string literal in bin/*.py and planner/*.py except docstrings, plus the module docstrings that are printed
    (a file that uses __doc__ for --help or argparse);
  - the plugin's printed text: every string literal in src/ (comments are not printed and are not checked).
  - the tools a user runs (shipped_tools): the ones the Windows kit copies (parsed from tools/make_windows_kit.sh) and every tools/ script README or
    docs/ names; .py as above, .sh and .ps1 every line without its comment. The rest of tools/ is for us and keeps its codes (the Linux tarball
    ships all of tools/ and tests/: widening to that is an idea row).
Not checked because nothing prints it today: planner/never_list.json and gpu_bandwidth.json (the launcher prints never-list row names only),
ui/index.html, install.sh, install.ps1, build.sh and the rust .rs files (codes in comments only). Add them here if one is ever shown to a user.
Comments, docstrings that are not printed, tests and tools/ keep their codes: they are for us. Standard names (AVX-512, SHA-256, UTF-8, ...) are not codes.
"run R11" (a published result's run id, linked from the docs) is not a rule code. Needs git (or run from a checkout); standard library only."""
import io, os, re, subprocess, sys, tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STANDARD = r"AVX|SHA|UTF|ISO|RFC|CVE|PEP|IEEE|CRC|ECMA|POSIX|RTX|RX|GTX|ARC|DDR|LPDDR|GDDR|PCIE|USB"     # names of standards and products, not ours
PATTERNS = [
    ("row code", re.compile(r"\b(?!(?:" + STANDARD + r")-)[A-Z][A-Z0-9]{1,15}-[0-9]{3,4}\b")),
    ("ask or event id", re.compile(r"\b[AE]-[0-9]{3}\b")),
    ("critic id", re.compile(r"(?i)\bcritic [0-9a-f]{7,40}\b")),
    ("rule code", re.compile(r"(?<!run )(?<![\w$%-])R(?:[1-9]|1[0-9]|2[0-3])[ab]?\b(?![-.]\d)")),
    ("session name", re.compile(r"\b(?:chain[0-9]+|compact-[0-9]+|(?:docs|codebase)-cleanup-[0-9]+|rust-launcher-[0-9]+|bench-bugs-[0-9]+)\b")),
    ("test-runner name", re.compile(r"(?i)\bchainkit\b|\b(?:night|day)-chain\b|\bchain's\b|\bthe chain (?:harness|does|log)\b|\bchain (?:log|harness|gtm_sampler)\b")),     # our PC test runner: say that in plain words
]
# docs only: the bare word "chain" is our PC test runner's name there; the words that mean a real chain are allowed (an add chain, a sampler chain)
CHAIN_OK = r"(?<!add )(?<!sampler )(?<!markov )(?<!call )(?<!build )(?<!supply )"
DOC_PATTERNS = PATTERNS + [("test-runner name", re.compile(r"(?i)" + CHAIN_OK + r"\bchain(?:s|ed)?\b(?!-?of[- ]thought)(?![-/]\w)")),
                           ("review word", re.compile(r"(?i)\bcritic(?:s|'s)?\b"))]     # our review step's name: say "review" in public text (DOCS-1877)
DOC_GLOBS = ["README.md", "CHANGELOG.md", "docs/**", "rust/**/*.md", "rust/**/*.json", "patches/**/*.md"]     # patches/**: the patch and arch-kit READMEs (DOCS-1877)
PY_GLOBS = ["bin/*.py", "planner/*.py"]
C_GLOBS = ["src/*"]
PRINTED_JSON = {"planner/never_list.json": ("title", "loss")}     # data files whose fields the launcher prints (the never-list notes and the auto-tune's "not tried" line); "source" (our row code) is not printed
KIT_SCRIPT = "tools/make_windows_kit.sh"     # its `cp ... "$K/tools/"` line is the list of tools the Windows kit ships (no manifest file)
TOOL_REF = re.compile(r"\btools/[A-Za-z0-9_./-]+\.(?:py|sh|ps1)\b")


def kit_globs(kit):
    """The tools/ globs of every `cp ... "$K/tools/"` line of KIT_SCRIPT's text; stops the test (never a silent wider or narrower list) when there is no
    such line, a line has no "$X"/tools/ source left (a renamed variable would otherwise scan every tracked file), (a line continued with a backslash is joined first)."""
    lines = [l for l in re.sub(r"\\\n", " ", kit).splitlines() if l.lstrip().startswith("cp ") and '"$K/tools/"' in l]      # a continued line is read whole
    if not lines:
        raise ValueError("no `cp ... \"$K/tools/\"` line (the kit's tool list moved: update shipped_tools)")
    out = []
    for l in lines:
        g = re.findall(r'"\$X"/(tools/[^\s"]+)', l)
        if not g:
            raise ValueError("a `cp ... \"$K/tools/\"` line names no \"$X\"/tools/ source (renamed variable?): update kit_globs: " + l.strip()[:120])
        out += g
    return out


def shipped_tools(root=ROOT):
    """The tools a user gets and runs: the ones the Windows kit copies (parsed from KIT_SCRIPT, globs expanded against git) and every tools/ script
    that README or docs/ names (the Linux tarball ships all of tools/, and the docs are where a user is told to run one). The rest of tools/ is for us."""
    try:
        globs = kit_globs(open(os.path.join(root, KIT_SCRIPT), encoding="utf-8").read())
    except ValueError as e:
        sys.exit("public codes test: " + KIT_SCRIPT + ": " + str(e))
    names = set()
    for g in globs:
        got = tracked([":(glob)" + g], root)      # the shell glob: tools/*.ps1 is the top folder only
        if not got:
            sys.exit("public codes test: " + KIT_SCRIPT + " copies " + g + ", which matches no tracked file: update shipped_tools")
        names.update(got)
    for f in tracked(["README.md", "docs/**"], root):
        if not f.lower().endswith(BINARY):
            names.update(TOOL_REF.findall(open(os.path.join(root, f), encoding="utf-8", errors="replace").read()))
    have = set(tracked(["tools/"], root))
    return sorted(n for n in names if n in have and n.endswith((".py", ".sh", ".ps1")))


BINARY = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".svg", ".webp", ".woff", ".woff2")


def tracked(globs, root=ROOT):
    out = subprocess.run(["git", "-C", root, "ls-files", "--"] + globs, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("public codes test: needs git (" + out.stderr.strip() + ")")
    return [f for f in out.stdout.splitlines() if f and not f.lower().endswith(BINARY)]


def hits(text):
    return [(kind, m.group()) for kind, rx in PATTERNS for m in rx.finditer(text)]


def _inner(lit):
    """The text between the quotes of one literal (prefix letters dropped), so two adjacent literals can be joined."""
    m = re.match(r'(?s)^[A-Za-z0-9]*("""|\'\'\'|"|\')(.*)\1$', lit)
    return m.group(2) if m else lit


def joined_extra(runs):
    """Adjacent literals ("LAUNCHER-" "1641") join into one string at run time: (line, text) of each run of two or more, holding only the codes
    that no single literal of the run shows (a code inside one literal is reported once, for that literal)."""
    out = []
    for run in runs:
        if len(run) < 2:
            continue
        whole = "".join(_inner(t) for _, t in run)
        single = [c for _, t in run for _, c in hits(t)]
        extra = [c for _, c in hits(whole)]
        for c in single:
            if c in extra:
                extra.remove(c)
        if extra:
            out.append((run[0][0], " ".join(extra)))
    return out


def py_strings(src):
    """(line, text) of each string literal that can be printed: not a docstring, unless it is the module docstring and the file prints __doc__;
    plus each run of adjacent plain literals joined (joined_extra)."""
    printed_doc = "__doc__" in src
    out, prev, first, runs, run = [], None, True, [], []
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    for t in toks:
        if t.type == tokenize.STRING or t.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            doc = t.type == tokenize.STRING and prev in (None, tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE)
            if not doc or (first and printed_doc):
                out.append((t.start[0], t.string))
                if t.type == tokenize.STRING:
                    run.append((t.start[0], t.string))
        if t.type not in (tokenize.NL, tokenize.COMMENT, tokenize.ENCODING):
            if t.type != tokenize.STRING:
                if run:
                    runs.append(run)
                run = []
            if t.type != tokenize.STRING and t.type != tokenize.NEWLINE:
                first = False
            prev = t.type
    if run:
        runs.append(run)
    return out + joined_extra(runs)


C_TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|R"([^(\s]*)\((?:.|\n)*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)


def c_strings(src):
    """(line, text) of each string literal in C/C++ source; comments are skipped; plus each run of literals with only blanks or comments between
    them joined (the compiler joins them: joined_extra)."""
    out, runs, run, end = [], [], [], None
    for m in C_TOKEN.finditer(src):
        s = m.group()
        if s.startswith("//") or s.startswith("/*"):
            continue
        if s.startswith("'"):
            end = None
            continue
        line = src.count("\n", 0, m.start()) + 1
        gap = src[end:m.start()] if end is not None else "x"
        if run and C_TOKEN.sub("", gap).strip() == "" and not re.search(r"['\"]", C_TOKEN.sub("", gap)):
            run.append((line, s))
        else:
            if run:
                runs.append(run)
            run = [(line, s)]
        end = m.end()
        out.append((line, s))
    if run:
        runs.append(run)
    return out + joined_extra(runs)


def _cut_comment(line):
    """A shell or PowerShell line without its comment: a # at the start of a word, outside quotes."""
    q = None
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t;"):
            return line[:i]
    return line


def script_text(src, ps1=False):
    """(line, text) of what a shell or PowerShell script can print: every line without its comment (an echo needs no quotes, so the whole
    code part is read; codes do not occur in our variable names); PowerShell <# ... #> blocks are comments."""
    out, block = [], False
    for i, line in enumerate(src.split("\n"), 1):
        if ps1:
            if block:
                if "#>" in line:
                    block, line = False, line.split("#>", 1)[1]
                else:
                    continue
            if "<#" in line:
                head, tail = line.split("<#", 1)
                if "#>" in tail:
                    line = head + tail.split("#>", 1)[1]
                else:
                    block, line = True, head
        if line.lstrip().startswith("#!"):
            continue
        out.append((i, _cut_comment(line)))
    return out


def find_bad(root=ROOT):
    bad = []
    def scan(f, pieces, patterns=PATTERNS):
        for line, text in pieces:
            for kind, rx in patterns:
                for m in rx.finditer(text):
                    bad.append(f"{f}:{line + text.count(chr(10), 0, m.start())}: {kind} {m.group()}")
    for f in tracked(DOC_GLOBS, root):
        with open(os.path.join(root, f), "rb") as fh:
            data = fh.read()
        if b"\0" in data:
            continue
        scan(f, [(i + 1, l) for i, l in enumerate(data.decode("utf-8", "replace").split("\n"))], DOC_PATTERNS)
    for f in tracked(PY_GLOBS, root):
        scan(f, py_strings(open(os.path.join(root, f), encoding="utf-8").read()))
    for f in shipped_tools(root):
        src = open(os.path.join(root, f), encoding="utf-8", errors="replace").read()
        scan(f, py_strings(src) if f.endswith(".py") else script_text(src, ps1=f.endswith(".ps1")))
    for f in tracked(C_GLOBS, root):
        scan(f, c_strings(open(os.path.join(root, f), encoding="utf-8", errors="replace").read()))
    for f, keys in PRINTED_JSON.items():
        p = os.path.join(root, f)
        if not os.path.exists(p):
            bad.append(f"{f}: missing (the printed never-list fields cannot be checked: update PRINTED_JSON)")
            continue
        scan(f, json_printed(open(p, encoding="utf-8").read(), keys))
    return bad


def json_printed(text, keys):
    """(line, value) of each string field named in keys, from a JSON file written one key per line (as never_list.json is); the JSON must parse, so a broken file is not
    a silent pass."""
    import json
    json.loads(text)
    out = []
    for i, l in enumerate(text.split("\n")):
        m = re.match(r'\s*"(' + "|".join(map(re.escape, keys)) + r')"\s*:\s*"((?:[^"\\]|\\.)*)"', l)
        if m:
            out.append((i + 1, json.loads('"' + m.group(2) + '"')))
    return out


def self_test():
    """The patterns and the two scanners on small samples, so a regex change that stops catching is seen."""
    fails = []
    def want(cond, what):
        if not cond:
            fails.append(what)
    want(hits("see LAUNCHER-1641") == [("row code", "LAUNCHER-1641")], "a row code is caught")
    want(hits("AVX-512, SHA-256 and UTF-8") == [], "standard names are not codes")
    want([k for k, _ in hits("owner E-404 and A-330")] == ["ask or event id"] * 2, "ask and event ids are caught")
    want([k for k, _ in hits("(critic d76e9601 N1)")] == ["critic id"], "a critic id is caught")
    want([k for k, _ in hits("rule R19 and R22b")] == ["rule code", "rule code"], "rule codes are caught")
    want(hits("result 61, run R11") == [], "a published run id is not a rule code")
    want(hits("R2-1 and $R1 and %R2") == [], "R2-1, $R1 and %R2 are not rule codes")
    want([k for k, _ in hits("from chain32 and compact-1")] == ["session name"] * 2, "session names are caught")
    want([k for k, _ in hits("chainkit arms, chain's probe, the night-chain runs")] == ["test-runner name"] * 3, "the bare test-runner name is caught")
    doc = lambda s: [m.group() for kind, rx in DOC_PATTERNS if kind == "test-runner name" for m in rx.finditer(s)]
    want(doc("lost the night chain of 2026-11-07") == ["chain"] and doc("a restart before a chain removed a drift") == ["chain"], "a bare 'chain' in docs is caught")
    want(doc("the add chain after its last expert, the sampler chain, a toolchain, chain-of-thought") == [], "an add chain, a sampler chain and toolchain are not the runner")
    js = '{\n "rows": [\n  {\n   "title": "a plain name",\n   "loss": "decode -28 %",\n   "source": "PREFILL-185"\n  }\n ]\n}'
    want(json_printed(js, ("title", "loss")) == [(4, "a plain name"), (5, "decode -28 %")], "the printed fields of a data file are read, its source code is not")
    want([k for _, v in json_printed(js.replace("a plain name", "see LAUNCHER-1133"), ("title",)) for k, _ in hits(v)] == ["row code"], "a code in a printed field is caught")
    kit = 'cp "$X"/tools/*.ps1 "$X"/tools/a.py "$K/tools/"\n  cp "$X"/tools/b.py \\\n     "$X"/tools/c.py "$K/tools/"'
    want(kit_globs(kit) == ["tools/*.ps1", "tools/a.py", "tools/b.py", "tools/c.py"], "every cp line into the kit's tools folder is read, a continued one whole")
    for bad_kit, what in (('cp "$SRC"/tools/a.py "$K/tools/"', "a renamed source variable"), ('cp x "$K/bin/"', "no cp line into the kit's tools folder")):
        try:
            kit_globs(bad_kit)
            want(False, what + " stops the test")
        except ValueError:
            pass
    want(hits("the add chain after its last expert, a toolchain, the sampler chain") == [], "ordinary uses of the word chain are not")
    rev = lambda s: [m.group() for kind, rx in DOC_PATTERNS if kind == "review word" for m in rx.finditer(s)]
    want(rev("fixes from the critic, the critics' notes, a Critic file") == ["critic", "critics", "Critic"], "the word critic in docs is caught")
    want(rev("a critical fix, criticism, review passed") == [], "critical and criticism are not the review word")
    want(tracked(["patches/**/*.md"]) and all(f in tracked(DOC_GLOBS) for f in tracked(["patches/**/*.md"])), "the patch READMEs are public docs")
    py = 'def f():\n    """doc LAUNCHER-1"""\n    x = 1  # LAUNCHER-1641\n    say("line (ENGINE-1652)")\n    return f"a {x} TOOLS-1759 b"\n'
    got = [c for _, s in py_strings(py) for _, c in hits(s)]
    want(got == ["ENGINE-1652", "TOOLS-1759"], f"Python: printed strings are checked, comments and docstrings are not ({got})")
    mod = '"""Usage LAUNCHER-1000"""\nprint(__doc__)\n'
    want([c for _, s in py_strings(mod) for _, c in hits(s)] == ["LAUNCHER-1000"], "Python: a module docstring that is printed is checked")
    c = '// ENGINE-1652 comment\n/* TOOLS-1 LAUNCHER-1641 */ fprintf(stderr, "x (ENGINE-1652)\\n"); char q = \'"\';\n'
    got = [(l, cd) for l, s in c_strings(c) for _, cd in hits(s)]
    want(got == [(2, "ENGINE-1652")], f"C: string literals are checked, comments are not ({got})")
    got = [c for _, s in py_strings('say("see LAUNCHER-"\n    "1641 and ENGINE-1652")\n') for _, c in hits(s)]
    want(got == ["ENGINE-1652", "LAUNCHER-1641"], f"Python: a code split over two adjacent literals is caught once, one inside a literal once ({got})")
    got = [c for _, s in c_strings('fprintf(stderr, "x (CACHE-" /* c */\n "988)\\n");\n') for _, c in hits(s)]
    want(got == ["CACHE-988"], f"C: a code split over two adjacent literals is caught ({got})")
    want([c for _, s in c_strings('f("a LAUNCHER-", x, "1641");') for _, c in hits(s)] == [], "C: literals with code between them are not joined")
    got = [c for _, t in script_text('#!/bin/bash\n# TOOLS-1 comment\necho "FAIL (LAUNCHER-1641)" # ENGINE-1652\necho no-quotes TOOLS-1759\n') for _, c in hits(t)]
    want(got == ["LAUNCHER-1641", "TOOLS-1759"], f"shell: the code part of a line is checked, comments are not ({got})")
    got = [c for _, t in script_text('<# LAUNCHER-1 \n DOCS-1735 #>\nWrite-Host "x (ENGINE-1652)"  # TOOLS-1\n', ps1=True) for _, c in hits(t)]
    want(got == ["ENGINE-1652"], f"PowerShell: block and line comments are skipped ({got})")
    return fails


def main():
    fails = self_test()
    for f in fails:
        print("  FAIL self-test: " + f)
    bad = find_bad()
    for b in bad:
        print("  FAIL " + b)
    if fails or bad:
        print(f"public codes test: FAIL ({len(bad)} internal label(s) in public text, {len(fails)} self-test failure(s)); "
              "write the plain meaning instead, keep the code in a comment")
        return 1
    print("public codes test: PASS (no row codes, ask ids, critic ids, rule codes, session names or the review word in public docs or printed strings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# ==== end: public_codes_test ====
# ==== case: public_fixes_test ====
#!/usr/bin/env python3
"""Public-use audit fixes (audit of d18c1375, findings 1-8, 10 and the control page's dense awareness). Model-free: sparse GGUF headers, fake machine, dry-runs only.
   python3 tests/public_fixes_test.py
1 the Qwen3.6-35B-A3B file pattern; 2 the page's verdict for a dense model; 3 other .gguf files listed; 4 `check` on a dense model; 5 dense_ffn_override says why it skips;
6 dense Qwen sampling cards; 7 --exact names the launcher's own flags; 8 the -fitt text follows the command; 10 --ctx in the commit refusal."""
import contextlib, io, json, os, re, struct, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP0 = tempfile.mkdtemp(prefix="moe-pubfix-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP0, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP0, "config")
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(TMP0, "home")
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import sparsefile                      # noqa: E402
import launch_plan_test as lp          # noqa: E402
import moe_cache as mc                 # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import launcher_src as _LS             # noqa: E402  (CLEANUP-1709: a split module's text with its include files)
import moe_cache_pick as pk            # noqa: E402
import moe_cache_ui as ui              # noqa: E402
import commit_guard as cg              # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GIB = 2**30

def string(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b

def make_gguf(path, arch="llama", n_layers=24, d=2048, extra_kv=(), moe=False, size_pad=0):
    """a sparse GGUF header: attention + FFN per layer (dense), or with one expert tensor per layer (moe=True)"""
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        if moe:
            add(f"blk.{l}.ffn_up_exps.weight", [d, 4 * d, 8], 12, d // 256 * 144 * 4 * d * 8)
        else:
            add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string(arch)), (f"{arch}.block_count", 4, struct.pack("<I", n_layers)), (f"{arch}.context_length", 4, struct.pack("<I", 8192)),
          (f"{arch}.embedding_length", 4, struct.pack("<I", d)), (f"{arch}.attention.head_count", 4, struct.pack("<I", 16)), (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 4))]
    if moe:
        kv.append((f"{arch}.expert_count", 4, struct.pack("<I", 8)))
    kv += list(extra_kv)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off + size_pad)

# ---- 1: the Qwen3.6-35B-A3B local pattern ----
pat = pk.MODELS["qwen3.6-35b"]["pattern"]
for name, want in (("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", True), ("Qwen3.6-35B-A3B-Q4_K_M.gguf", True), ("qwen3.6-35b-a3b-q4_k_m.gguf", True),
                   ("Qwen3.6-27B-Q4_K_M.gguf", False), ("mmproj-Qwen3.6-35B-A3B-F16.gguf", False), ("Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", False),
                   ("Qwen3.6-35B-A3B-Q8_0.gguf", False), ("Qwen3.6.gguf", False)):
    check(bool(re.search(pat, name)) == want, f"1: qwen3.6-35b pattern {'matches' if want else 'skips'} {name}")

with tempfile.TemporaryDirectory() as tmp:
    fol = os.path.join(tmp, "models"); os.makedirs(fol)
    cat = os.path.join(fol, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(cat, arch="qwen35moe", moe=True); sparsefile.truncate_path(cat, int(pk.MODELS["qwen3.6-35b"]["size"]))
    d27 = os.path.join(fol, "Qwen3.6-27B-Q4_K_M.gguf"); make_gguf(d27, arch="qwen35")
    mm = os.path.join(fol, "mmproj-Qwen3.6-35B-A3B-F16.gguf"); open(mm, "wb").write(b"GGUF")
    fl = pk.find_local([fol], ollama_stores=[])
    check(fl.get("qwen3.6-35b") == os.path.abspath(cat), "1: find_local: only the 35B-A3B Q4_K_M file is taken for the catalogue entry (not the dense 27B, not the projector)")

    # ---- 3 (a): other .gguf files listed with type, size and a fit verdict ----
    other = pk.other_local([fol], fl.values(), ram_cap=64 * GIB)
    names = [e["name"] for e in other]
    check(names == ["Qwen3.6-27B-Q4_K_M.gguf"], f"3a: other_local lists the dense 27B, not the catalogue file or the projector ({names})")
    e = other[0]
    check(e["kind"] == "dense" and e["arch"] == "qwen35" and e["size"] == os.path.getsize(d27) and "dense" in e["verdict"] and "fits in RAM" in e["verdict"], f"3a: dense, arch, size, fit verdict ({e['verdict'][:60]})")
    small_cap = pk.other_local([fol], fl.values(), ram_cap=1 * GIB)[0]
    check("bigger than the RAM" in small_cap["verdict"] or "fits in RAM" not in small_cap["verdict"], "3a: a model over the RAM cap says so")
    # M1: imatrix, draft head and a file with no architecture are not models to run
    imx = os.path.join(fol, "imatrix_unsloth.gguf"); make_gguf(imx, arch="llama", extra_kv=[("general.type", 8, string("imatrix"))])
    dfl = os.path.join(fol, "Qwen3.8-27B-DFlash2-Q4_K_M.gguf"); make_gguf(dfl, arch="dflash")
    noarch = os.path.join(fol, "weird.gguf"); open(noarch, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    nm = [e["name"] for e in pk.other_local([fol], fl.values())]
    check("imatrix_unsloth.gguf" not in nm and "Qwen3.8-27B-DFlash2-Q4_K_M.gguf" not in nm and "weird.gguf" not in nm, f"M1: imatrix, DFlash draft and a no-arch file are not listed ({nm})")
    for q in (imx, dfl, noarch):
        os.remove(q)
    # M2 (picker): RAM vs GPU memory
    check(pk.dense_fit_words(10e9, 8e9, 24e9)[0] == "gpu" and pk.dense_fit_words(10e9, 20e9, None)[0] == "ram" and pk.dense_fit_words(10e9, 8e9, 4e9)[0] == "split"
          and pk.dense_fit_words(30e9, 8e9, 4e9)[0] == "drive" and pk.dense_fit_words(1e9, None, None)[0] == "unknown", "M2: dense_fit_words: gpu / ram / split / drive / unknown")
    # M8: a symlink to a catalogue file is the same file
    lnk = os.path.join(fol, "link-to-cat.gguf")
    try:
        os.symlink(cat, lnk)
        check("link-to-cat.gguf" not in [e["name"] for e in pk.other_local([fol], fl.values())], "m8: a symlinked copy of a catalogue file is not listed again")
        os.remove(lnk)
    except OSError:
        pass
    mo = os.path.join(fol, "Some-MoE-Q4.gguf"); make_gguf(mo, arch="llama", moe=True)
    mv = [e for e in pk.other_local([fol], fl.values(), ram_cap=64 * GIB) if e["kind"] == "moe"][0]["verdict"]
    check("launcher runs stock llama-server" in mv, f"m10: a MoE file that fits RAM: says stock, not 'plugin applies' ({mv[:70]})")
    os.remove(mo)
    moe_other = os.path.join(fol, "Some-MoE-Q4.gguf"); make_gguf(moe_other, arch="llama", moe=True)
    junk = os.path.join(fol, "broken.gguf"); open(junk, "wb").write(b"notgguf")
    kinds = {e["name"]: e["kind"] for e in pk.other_local([fol], fl.values())}
    check(kinds.get("Some-MoE-Q4.gguf") == "moe" and kinds.get("broken.gguf") == "unreadable", f"3a: a MoE file outside the catalogue and an unreadable file are listed too ({kinds})")
    check(any("Qwen3.6-27B" in l for l in pk.other_local_lines(other)) and pk.other_local_lines([]) == [], "3a: the picker text names the file; nothing to say when there is none")
    os.remove(moe_other); os.remove(junk)

    # ---- 2: the page's verdict for a dense model bigger than the memory ----
    ui.default_folders = lambda: [fol]
    ui.ollama_roots = lambda: []
    big = os.path.join(fol, "Dense-70B-Q4_K_M.gguf"); make_gguf(big, arch="llama", size_pad=6 * GIB)
    r = ui.plan_model(big, ram="4", vram="0.5", ctx=8192)
    check(r["kind"] == "dense" and "cannot plan" not in r["verdict"] and "dense" in r["verdict"], f"2: dense model bigger than RAM: verdict says dense, not 'cannot plan this model' ({r['verdict']})")
    check("drive" in r["verdict"], "M2: bigger than RAM and the GPU together: layers run from the drive")
    rs = ui.plan_model(big, ram="4", vram="4.5", ctx=8192)
    check("part of the layers run on the CPU" in rs["verdict"] and "drive" not in rs["verdict"], f"M2: bigger than RAM but RAM + GPU hold it: not 'from the drive' ({rs['verdict']})")
    rg = ui.plan_model(big, ram="4", vram="16", ctx=8192)
    check("fits in GPU memory" in rg["verdict"], f"M2: fits the GPU: says so ({rg['verdict']})")
    check("not a MoE" not in " ".join(r["reasons"]) and r["summary"].startswith("Dense model"), "2: its summary is the dense one")
    _si = ui.system_info                    # the page reads the machine's free GPU memory: with a card that has room the 27B file fits it ("fits in GPU memory"), so the test pins the free-VRAM reading to None (no free-memory figure; the check wants the plain "fits in RAM" verdict)
    ui.system_info = lambda *a_, **k_: dict(_si(*a_, **k_), vram_free=None)
    try:
        r2 = ui.plan_model(d27, ram="40", ctx=8192)
    finally:
        ui.system_info = _si
    check(r2["kind"] == "dense" and "fits in RAM" in r2["verdict"], f"2: dense model that fits: plain llama-server verdict ({r2['verdict']})")
    html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
    check('dense-model' in html and html.count("moe-only") >= 8 and 'id="approx" class="moe-only"' in html and 'p.kind == "dense"' in html,
          "GUI: dense model hides the --approx dropdown, the expert Monitor cards and tiles (moe-only), and shows a dense hint")

    # ---- 4: check on a dense model ----
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        rc = mc.check([d27, "--llama-server", os.path.join(tmp, "no-such-llama-server")])
    txt = out.getvalue()
    check("[WARN] MoE model" not in txt and "njae will not help" not in txt and "[INFO] dense model" in txt, "4: check MODEL on a dense file: an INFO line, no 'njae will not help' warning")
    check("[WARN] plugin" not in txt and "[FAIL] plugin" not in txt, "4: check on a dense file: no plugin warning or failure")
    mcheck = io.StringIO()
    with contextlib.redirect_stdout(mcheck), contextlib.redirect_stderr(mcheck):
        mc.check([cat, "--llama-server", os.path.join(tmp, "no-such-llama-server")])
    check("[INFO] dense model" not in mcheck.getvalue(), "4: a MoE file is not called dense")
    f_d = mc.fit_line(10.0, 8.0, dense=True)
    check(f_d and f_d[0] is False and "dense" in f_d[1] and "njae does not change this" in f_d[1], "4: fit line for a dense model over memory does not say 'njae helps most'")
    check("helps most" in mc.fit_line(10.0, 8.0)[1], "4: fit line for a MoE model is unchanged")

    # ---- 5: dense_ffn_override says why it returns None ----
    class M:
        def __init__(self, free): self.free = free
        def free_vram_bytes(self): return self.free
    A = lambda **k: types.SimpleNamespace(**dict(dict(vram=None, gpu_margin=None, no_ffn_ram=False), **k))
    def run_override(a, model, machine, extra=()):
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            r = mc.dense_ffn_override(a, model, 8192, False, None, machine, list(extra))
        return r, o.getvalue()
    r, o = run_override(A(no_ffn_ram=True), d27, M(1 * GIB))
    check(r is None and "--no-ffn-ram" in o, "5: --no-ffn-ram: says so")
    r, o = run_override(A(), d27, M(1 * GIB), ["-ot", "x"])
    check(r is None and "your own -ot" in o, "5: your own -ot: says so")
    r, o = run_override(A(), d27, M(None))
    check(r is None and "free GPU memory is unknown" in o, f"5: no GPU memory: says why ({o.strip()[:80]})")
    hyb = os.path.join(fol, "hybrid-Q4.gguf")
    make_gguf(hyb, arch="qwen35", extra_kv=[("qwen35.full_attention_interval", 4, struct.pack("<I", 4))])
    r, o = run_override(A(), hyb, M(1 * GIB))
    check(r is None and "hybrid" in o and "no FFN-in-RAM placement" in o, "5: a hybrid-recurrent model: says why")
    r, o = run_override(A(), os.path.join(tmp, "missing.gguf"), M(1 * GIB))
    check(r is None and "no FFN-in-RAM placement" in o and ("Error" in o or "not be read" in o), f"5: an unreadable file: says why, with the error type ({o.strip()[-70:]})")
    r, o = run_override(A(), d27, M(0.6 * GIB))
    check(r is None or isinstance(r, str), "5: a model that needs it still returns an -ot text or a printed reason")

    # ---- 6: sampling cards for dense Qwen, and a line for an unknown architecture ----
    args, why = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.6-27B"}, "Qwen3.6-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check("--temp" in args and "--top-k" in args and why and "Qwen-family dense (Qwen3.6-27B) model card" in why, f"6: dense Qwen3.5/3.6 (arch qwen35) gets the card values, and says so ({why[:50] if why else why})")
    args, why = mc.sampling_decide({"arch": "qwen3", "name": "Qwen3-14B"}, "Qwen3-14B-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(args[:2] == ["--temp", "0.6"] and "Qwen-family dense (Qwen3-8B/32B) model card" in why and "--presence-penalty" not in " ".join(args), "6/M5: dense Qwen3 (arch qwen3): thinking card 0.6, neutral label, no presence value (the card gives none)")
    args, why = mc.sampling_decide({"arch": "glm4moe", "name": "GLM-4.5-Air"}, "GLM-4.5-Air-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(why and "card of another model" in why, f"741 a: a glm* architecture that is not GLM-5.3 gets the GLM card with the another-model note ({why[:60] if why else why})")
    args, why = mc.sampling_decide({"arch": "glm4moe", "name": "GLM-5.3-Flash"}, "GLM-5.3-Flash-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(why and "card of another model" not in why, "741 a: the GLM-5.3 file keeps the plain card line")
    args, why = mc.sampling_decide({"arch": "llama", "name": "L"}, "L.gguf", [], False)
    check(args == [] and why and "no model card on file for architecture 'llama'" in why and "llama.cpp's own defaults" in why, "6: an architecture with no card: a printed line, no flags")
    args, why = mc.sampling_decide({"arch": "llama"}, "L.gguf", ["--temp", "0.2"], False)
    check(args == [] and why is None, "6: your own sampling flag: no note needed")
    args, why = mc.sampling_decide({}, "L.gguf", [], False)
    check(args == [] and why is None, "6: no architecture read: nothing to say")

    # ---- 7, 8, 10: the launcher on a dense model (dry-runs) ----
    def run(opts, extra=(), help_extra=""):
        old = lp.HELP_TEXT
        lp.HELP_TEXT = old + help_extra
        try:
            r = lp.run_case("linux", ["--ram", "12"] + opts, list(extra), d27, tmp)
        finally:
            lp.HELP_TEXT = old
        cmd = next((ln for ln in r["stdout"].splitlines() if "llama-server -m" in ln or "llama-server " in ln and " -m " in ln), "")
        return r["stdout"] + r["stderr"], cmd
    out, cmd = run(["--exact"])
    check("--exact: no token-changing mode is on" in out and "-fa on" in out.split("--exact: no token-changing mode is on")[1].split("\n")[0], "7: --exact names the launcher's own flags (-fa on ...)")
    # critics 9bbbccb3 / 858ac81a: the list is read from the real command, not a fixed set; a value you passed in any spelling is yours
    _cmd = ["llama-server", "-m", "M.gguf", "-ngl", "99", "--n-cpu-moe", "24", "-c", "131072", "-fa", "on", "--load-mode", "mmap", "--no-warmup", "--port", "8080",
            "-C", "0x1", "--cpu-strict", "1", "-Cb", "0x3", "--cpu-strict-batch", "1", "-tb", "4", "--device", "Vulkan0", "-ub", "512", "-b", "2048", "--cache-ram", "0",
            "-ot", "blk\\.(0|1|2|3|4|5|6|7|8|9|10|11|12)\\.ffn_.*=CPU", "-ot", "x=CPU", "--ctx-checkpoints", "0", "--moe-cache-mib", "900",
            "-lm", "none", "-cram", "4096"]
    _got = mc.exact_launcher_flags(_cmd, ["--", "-lm", "none", "-cram", "4096"])
    _want = ["-ngl 99", "--n-cpu-moe 24", "-fa on", "--no-warmup", "-C 0x1", "--cpu-strict 1", "-Cb 0x3", "--cpu-strict-batch 1", "-tb 4", "--device Vulkan0",
             "-ot x2", "--ctx-checkpoints 0", "--moe-cache-mib 900"]
    check(_got == _want, f"7: --exact lists every launcher flag from the command; -lm / -cram you passed are yours; -ub 512 / -b 2048 are llama-server's own ({_got})")
    _got = mc.exact_launcher_flags(["llama-server", "-ot", "a" * 60 + "=CPU", "--cache-ram=0"], ["--cache-ram=4096"])
    check(_got == ["-ot " + "a" * 37 + "..."], f"7: a long value is cut; --cache-ram=N you passed is yours ({_got})")
    import tempfile as _tf
    _d = _tf.mkdtemp(); _p1 = os.path.join(_d, "x" * 50 + ".gguf"); _p2 = os.path.join(_d, "y" * 50 + ".jinja"); open(_p1, "w").close(); open(_p2, "w").close()
    _got = mc.exact_launcher_flags(["llama-server", "--mmproj", _p1, "--chat-template-file", _p2], ["M.gguf"])
    check(_got == ["--mmproj " + _p1, "--chat-template-file " + _p2], f"7: a long path of a file that exists is shown whole, not cut ({_got})")
    _got = mc.exact_launcher_flags(["llama-server", "--mmproj-url", "https://example.org/some/long/folder/" + "x" * 50 + ".gguf"], ["M.gguf"])
    check(len(_got) == 1 and _got[0].endswith("...") and len(_got[0]) < 60, f"L5: a URL (a slash, but no file) is cut ({_got})")
    _got = mc.exact_launcher_flags(["llama-server", "-m", "M.gguf", "-ub", "1024", "-ngl", "99", "--n-cpu-moe", "40", "--ctx-checkpoints", "0", "-t", "8", "-c", "8192"],
                                   ["M.gguf", "--ub", "1024", "--agent", "--gpu-cache", "900", "--leave-room"])
    check(_got == ["-ub 1024", "-ngl 99", "--n-cpu-moe 40", "--ctx-checkpoints 0", "-t 8"],
          f"7: flags the launcher added from its plan or from a launcher option are all listed ('settings the launcher added'); only llama flags you typed are left out (critic cbbe8687; {_got})")
    _got = mc.exact_launcher_flags(["llama-server", "-m", "M.gguf", "--no-warmup", "--jinja", "-fa", "on", "--warmup", "--no-jinja"], ["M.gguf", "--", "--warmup", "--no-jinja"])
    check(_got == ["-fa on"], f"7: an opposite flag you typed (--warmup, --no-jinja) replaces ours (critic 3a5c59bb; {_got})")
    out, cmd = run([])
    check("--exact: no token-changing mode" not in out, "7: without --exact that line is not printed")
    check("Nothing else to tune for a dense model" in out, "10: a dense start says there is nothing else to tune, and what --ctx does")
    out, cmd = run([], help_extra="  --fit-target MiB\n")
    check(("-fitt 256" in cmd) == ("keeps 256 MiB" in out) and "-fitt 256" in cmd, f"8: help knows --fit-target: -fitt 256 on the command and the line says 256 MiB ({'-fitt 256' in cmd})")
    out, cmd = run([], extra=["--fit-target", "512"], help_extra="  --fit-target MiB\n")
    check("-fitt" not in cmd.replace("--fit-target", "") and "keeps 256 MiB" not in out and "your own --fit" in out, "8: your own --fit-target: no -fitt of ours and no 256 MiB text")
    out, cmd = run([])
    check("-fitt" not in cmd and "keeps 256" not in out and "no --fit-target" in out, "8: a llama-server without --fit-target: no flag, no 256 MiB text, the line says why")
    # critic fda6e34e L7: a help that failed to run says so, not "has no --fit-target" (the build may well have it)
    _lh = mc.ls_help
    mc.ls_help = lambda ls, run=None: mc.FailedHelp("")
    try:
        out, cmd = run([], help_extra="  --fit-target MiB\n")
    finally:
        mc.ls_help = _lh
    check("-fitt" not in cmd and "has no --fit-target" not in out and "help could not be read" in out, "L7: a failed --help: no -fitt, and the line says the help could not be read")
    out, cmd = run([], extra=["-fit", "off"], help_extra="  --fit-target MiB\n")
    check("keeps 256" not in out and "-fitt 256" not in cmd, "8: your own -fit off: no -fitt added, no text")

    full = cg.refusal_text(dict(need=20e9, floor=3e9, est=dict(total=17e9, gpu_total=5e9, copied_weights=9e9, host_kv=1e9, prompt_cache=0.0, plugin_cache=0.0, process=1e9, side_files=1e9)), 5e9, 40e9)
    check("--ctx N" in full, "10: the commit refusal names --ctx")
    check("--ctx" in mc.SERVER_HELP and "NOT \"plain llama-server\"" in mc.SERVER_HELP, "7: the --exact help says it is not plain llama-server")

for name, want in (("Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", True), ("bartowski-Qwen3.6-35B-A3B-Q4_K_M.gguf", True), ("mmproj-Qwen3.6-35B-A3B-Q4_K_M.gguf", False), ("xQwen3.6-35B-A3B-Q4_K_M.gguf", False)):
    check(bool(re.search(pat, name)) == want, f"m7: pattern {'matches' if want else 'skips'} {name}")
a_, w_ = mc.sampling_decide({"arch": "llama", "sampling": {"temp": 0.3}}, "L.gguf", [], False)
check(a_ == [] and w_ and "general.sampling.temp" in w_ and "no model card" in w_, "m6: the no-card line names the GGUF's own general.sampling.* values")
check(mc.sampling_decide({"arch": "qwen35", "sampling": {}}, "Q.gguf", [], False)[1] is not None, "M5: dense card still prints its line")
# M3: the monitor's expert views follow the RUNNING server's model; the planner block follows the selection, scoped
fdense = os.path.join(TMP0, "d.gguf"); make_gguf(fdense); fmoe = os.path.join(TMP0, "m.gguf"); make_gguf(fmoe, arch="llama", moe=True)
check(ui.running_model_kind(["llama-server", "-m", fdense], {}) == "dense" and ui.running_model_kind(["llama-server", "-m", fmoe], {"model": fdense}) == "moe"
      and ui.running_model_kind([], {"model": fdense}) == "dense" and ui.running_model_kind([], {}) == "", "M3: running_model_kind reads the running -m, else the page's model, else ''")
html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check('$("mondlg").classList.toggle("dense-model", p.model_kind == "dense")' in html and 'document.body.classList.toggle("dense-model"' not in html
      and '$("approx").parentElement' in html, "M3: Monitor toggled from the running plan, planner toggle scoped to the approx block, nothing page-wide")
import shutil, subprocess
node = shutil.which("node")
if node:
    fn = re.search(r"function tierSent\(\).*?\n", html).group(0) + re.search(r"function settings\(\) \{.*?\n\}\n", html, re.S).group(0)
    js = ("const els = {}; const $ = id => els[id] || (els[id] = { value: '', checked: false, parentElement: { classList: { contains: c => globalThis.denseOn } } });\n"
          "const S = { sel: 'm', engine: 'auto', mode: 'default', mtp: null, ctx: 8192, kinds: {} };\n" + fn + "\n"
          "els.approx = { value: 'careful' };\n"
          "S.kinds.m = 'cache'; const a = settings().approx; S.kinds.m = 'dense'; const b = settings().approx; const c = els.approx.value; delete S.kinds.m; const d = settings().approx; S.kinds.m = 'error'; const e = settings().approx; const f = settings().approx_raw; console.log(JSON.stringify([a, b, c, d, e, f]));\n")
    jf = os.path.join(TMP0, "settings.js"); open(jf, "w").write(js)
    o = subprocess.run([node, jf], capture_output=True, text=True, timeout=30)
    try:
        got = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        got = [o.stdout[-200:], o.stderr[-300:]]
    check(got == ["careful"] * 6, f"m2/m-f: settings() always sends the chosen tier (dense, unknown kind, error: the launcher refuses a dense one with its printed line); the plan key uses the raw value ({got})")
else:
    print("  skip M4 node check: no node")
with tempfile.TemporaryDirectory() as tmp2:
    dm = os.path.join(tmp2, "dense.gguf"); make_gguf(dm)
    def run2(opts, extra=()):
        r = lp.run_case("linux", ["--ram", "12"] + opts, list(extra), dm, tmp2)
        o_ = r["stdout"] + r["stderr"]
        ln = [l for l in o_.splitlines() if "--exact: no token-changing" in l]
        return ln[0] if ln else ""
    l_ = run2(["--exact"])
    check("-ub 512" not in l_ and "-fa on" in l_, f"m9: --exact line leaves out -ub 512 (llama-server's own default)")
    l_ = run2(["--exact"], ["-fa", "on", "--cache-ram", "100"])
    check("-fa on" not in l_ and "--cache-ram" not in l_, f"m9: values you passed after -- are not listed as the launcher's own ({l_[100:200]})")

# ---- critic e4568c12 m1-m6 ----
w = pk.dense_fit_words
check(w(10e9, 8e9, 11e9, kv=3e9)[0] != "gpu" and w(10e9, 8e9, 14e9, kv=3e9)[0] == "gpu" and "KV cache fit" in w(10e9, 8e9, 14e9, kv=3e9)[1]
      and "not counted" in w(10e9, 8e9, 14e9, kv=None)[1], "m1: GPU fit counts the KV cache of the context; without it the words say 'weights fit' and what is not counted")
check(w(10e9, 8e9, 1.7e9)[0] == "drive" and w(10e9, 8e9, 3.6e9)[0] == "split" and "and GPU memory together" not in w(10e9, 8e9, None)[1] and "no GPU memory found" in w(10e9, 8e9, None)[1],
      "m2: the split step has the same headroom as the RAM step; no GPU: no 'and GPU memory' wording")
with tempfile.TemporaryDirectory() as t3:
    fi = os.path.join(t3, "models"); os.makedirs(fi)
    real = os.path.join(fi, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(real, arch="qwen35moe", moe=True); sparsefile.truncate_path(real, int(pk.MODELS["qwen3.6-35b"]["size"]))
    ft = os.path.join(fi, "Huihui-Qwen3.6-35B-A3B-abliterated-Q4_K_M.gguf"); make_gguf(ft, arch="qwen35moe", moe=True); sparsefile.truncate_path(ft, int(pk.MODELS["qwen3.6-35b"]["size"] * 0.8))
    f3 = pk.find_local([fi], ollama_stores=[])
    check(f3.get("qwen3.6-35b") == os.path.abspath(real), "m3: the file with the catalogue's size is the catalogue row")
    os.remove(real)
    check("qwen3.6-35b" not in pk.find_local([fi], ollama_stores=[]), "m3: a finetune with the name's prefix but 20 % off the size is not taken for the catalogue row")
    row = pk.other_local([fi], [])[0]
    check(pk.size_matches(ft, pk.MODELS["qwen3.6-35b"]) is False, "m3: size_matches refuses a file 20 % off")
    check("no measured plan" in row["note"] and "no measured plan" in "\n".join(pk.other_local_lines([row])), "m3: it is listed with a note (finetune by its name here; a plain size mismatch says 'a different build')")
a_, w_ = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.8-27B"}, "Qwen3.8-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
a2_, w2_ = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.6-27B"}, "Qwen3.6-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
check("card of another model in this family" in w_ and "card of another model" not in w2_, "m5: the family note appears for a file that is not the card's model, not for the card's own model")
with tempfile.TemporaryDirectory() as t4:
    unk = os.path.join(t4, "dense.gguf"); make_gguf(unk)
    ru = ui.dense_verdict({"reasons": []}, unk, os.path.getsize(unk), None, False, None, 8192, None)
    check("not known here" in ru["summary"] and "not judged" in ru["summary"], f"m6: unknown memory: the summary says it is not judged ({ru['summary'][-70:]})")
    ru2 = ui.dense_verdict({"reasons": []}, unk, os.path.getsize(unk), None, True, None, 8192, None)
    check("Fits in RAM" in ru2["summary"], "m6: unknown memory but the stock rule fits: says fits in RAM")
html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("Your --approx choice" in html and '$("approx").value = ""' not in html and "S.kinds" in html, "m4: the --approx choice is kept in the dropdown (never wiped), the hint says so, settings() uses the remembered kind")

# ---- critic 672084a3: M1, m-a .. m-h ----
import moe_cache_approx as ax
check(ax.mode_status("kv8", "Qwen3.8-27B-mixed-G.gguf") == "verified" and ax.mode_status("kv8", "Qwen3.8-27B-mixed-G.gguf", dense=True) == "unverified"
      and ax.mode_status("kv8", "Qwen3.6-35B-A3B.gguf", dense=True) == "unverified", "M1: the gate's name match never marks a dense file verified")
with tempfile.TemporaryDirectory() as t5:
    d38 = os.path.join(t5, "Qwen3.8-27B-mixed-G.gguf"); make_gguf(d38, arch="qwen35")
    r = lp.run_case("linux", ["--ram", "12", "--approx", "safe"], [], d38, t5)
    o = r["stdout"] + r["stderr"]
    cmdl = next((l for l in o.splitlines() if "llama-server" in l and " -m " in l), "")
    check("--approx safe is NOT applied: this model is dense" in o and "-ctk" not in cmdl and "[verified]" not in o and "--approx safe" in o, "M1: launcher: --approx on a dense file prints it is not applied, no q8_0 KV, no [verified]")
    r = lp.run_case("linux", ["--ram", "12", "--approx", "careful"], [], d38, t5)
    o = r["stdout"] + r["stderr"]
    check("NOT applied" in o and "--fast" not in next((l for l in o.splitlines() if "llama-server" in l and " -m " in l), ""), "M1: careful on dense: not applied, no --fast")
# m-a: the whole printed line
a_, w_ = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.8-27B"}, "Qwen3.8-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
check(w_.startswith("njae: sampling from the Qwen-family dense (Qwen3.6-27B) model card (thinking): ") and "; this is the card of another model in this family, so this file's own card may differ" in w_
      and "model card, a card" not in w_ and "card, a card of another" not in w_, f"m-a: the family note is its own clause after the card text ({w_[:110]})")
# m-b / m-g / m-h
check("total GPU memory" in w(10e9, 64e9, 24e9, kv=1e9)[1] and "free GPU memory" in w(10e9, 64e9, 24e9, kv=1e9, vram_free=True)[1] and w(10e9, 64e9, 24e9, kv=1e9)[1].startswith("estimate"),
      "m-b/m-h: the GPU fit is labelled an estimate and says total or free GPU memory honestly")
check(w(10e9, 8e9, 10.5e9, kv=0.4e9)[0] != "gpu" and w(10e9, 8e9, 11.4e9, kv=0.4e9)[0] == "gpu", "m-h: the margin includes the compute-buffer allowance (0.8 GiB)")
check("no free GPU memory right now" in w(10e9, 8e9, 0, vram_free=True)[1] and "no GPU memory found" in w(10e9, 8e9, None, vram_free=True)[1] and "no free GPU memory right now" not in w(10e9, 8e9, 0)[1],
      "m-g: 0 free is 'no free GPU memory right now', None is 'no GPU memory found'")
# m-c / m-d / m-e
with tempfile.TemporaryDirectory() as t6:
    f6 = os.path.join(t6, "models"); os.makedirs(f6)
    sz = int(pk.MODELS["qwen3.6-35b"]["size"])
    one = os.path.join(f6, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(one, arch="qwen35moe", moe=True); sparsefile.truncate_path(one, sz)
    two = os.path.join(f6, "copy"); os.makedirs(two); two = os.path.join(two, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(two, arch="qwen35moe", moe=True); sparsefile.truncate_path(two, sz)
    hui = os.path.join(f6, "Huihui-Qwen3.6-35B-A3B-abliterated-Q4_K_M.gguf"); make_gguf(hui, arch="qwen35moe", moe=True, extra_kv=[("general.finetune", 8, string("abliterated"))]); sparsefile.truncate_path(hui, sz)
    f6l = pk.find_local([f6], ollama_stores=[])
    check(f6l.get("qwen3.6-35b") == os.path.abspath(one) or f6l.get("qwen3.6-35b") == os.path.abspath(two), "m-d: the same-size file that SAYS finetune is not the catalogue row")
    rows = {e["name"] + "@" + os.path.basename(os.path.dirname(e["path"])): e for e in pk.other_local([f6], f6l.values())}
    hn = [e for e in rows.values() if "Huihui" in e["name"]][0]["note"]
    cn = [e for e in rows.values() if e["name"].startswith("Qwen3.6")][0]["note"]
    check("finetune" in hn and "abliterat" in hn and "second copy" in cn and "different build" not in cn, f"m-c/m-d: finetune by name/header labelled; a same-size duplicate is a second copy ({cn[:50]})")
    sk = pk.catalogue_skips([f6])
    check(any("finetune" in x[4] for x in sk) and not any("copy" in x[0] for x in sk), "m-e: catalogue_skips names the skipped finetune and why")
    # MJ1: an exact-size file wins over a word in its NAME; only its header can still reject it; merged shards are the same model; whole words only
    with tempfile.TemporaryDirectory() as t7:
        mg = os.path.join(t7, "Qwen3.6-35B-A3B-UD-Q4_K_M-merged.gguf"); make_gguf(mg, arch="qwen35moe", moe=True); sparsefile.truncate_path(mg, sz)
        check(pk.find_local([t7], ollama_stores=[]).get("qwen3.6-35b") == os.path.abspath(mg), "MJ1: an exact-size llama-gguf-split --merge output (-merged.gguf) is taken as the catalogue file")
        nm = os.path.join(t7, "Qwen3.6-35B-A3B-UD-Q4_K_M-abliterated.gguf"); os.rename(mg, nm)
        check(pk.find_local([t7], ollama_stores=[]).get("qwen3.6-35b") == os.path.abspath(nm), "MJ1: exact catalogue size wins over a finetune word in the file name (documented: only the header can reject it then)")
        sparsefile.truncate_path(nm, int(sz * 0.93))
        check("qwen3.6-35b" not in pk.find_local([t7], ollama_stores=[]) and pk.catalogue_skips([t7]) and "finetune" in pk.catalogue_skips([t7])[0][4], "MJ1: a name word at a size that is within 10 % but not exact still rejects it")
    for nm_, want in (("Flora-Q4_K_M.gguf", None), ("endpoint-model.gguf", None), ("Emergent-7B.gguf", None), ("Model-DPO-Q4.gguf", "dpo"), ("x_abliterated_y.gguf", "abliterated"), ("m-lora-q4.gguf", "lora"), ("Qwen3.6-merged.gguf", None)):
        check(pk.FINETUNE_WORDS.search(nm_) is None if want is None else (pk.FINETUNE_WORDS.search(nm_) and pk.FINETUNE_WORDS.search(nm_).group(0).lower() == want), f"MJ1: finetune word match on {nm_}: {want}")
    # m4: draft heads and non-model files are not reported as skipped catalogue files
    with tempfile.TemporaryDirectory() as t8:
        dr = os.path.join(t8, "mtp-Qwen3.6-35B-A3B-Q4_K_M.gguf"); open(dr, "wb").write(b"GGUF"); sparsefile.truncate_path(dr, 1000)
        im = os.path.join(t8, "Qwen3.6-35B-A3B-imatrix-Q4_K_M.gguf"); make_gguf(im, arch="llama", extra_kv=[("general.type", 8, string("imatrix"))])
        check(pk.catalogue_skips([t8]) == [], "m4: a draft head and an imatrix file named like a catalogue row are not 'skipped catalogue files'")
    sm = os.path.join(f6, "x"); os.makedirs(sm); small = os.path.join(sm, "Qwen3.6-35B-A3B-Q4_K_M.gguf"); make_gguf(small, arch="qwen35moe", moe=True); sparsefile.truncate_path(small, int(sz * 0.7))
    check(any("not within 10 %" in x[4] for x in pk.catalogue_skips([sm])), "m-e: a size mismatch is reported with the sizes")
    import moe_cache_launch as ml
    check("download_precheck" in open(os.path.join(HERE, "bin", "moe_cache_launch.py")).read() and "already exists" in _LS.read_bin("moe_cache_pick.py"),
          "m-e: launch prints why a same-named file was skipped and never downloads over an existing file (source check)")

# ---- critic 69bb214d: m3, m6, m7, m8 ----
with tempfile.TemporaryDirectory() as t9:
    moe9 = os.path.join(t9, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"); lp.make_synthetic_model(moe9)
    r = lp.run_case("linux", ["--ram", "12", "--approx", "safe", "--vram", "15"], [], moe9, t9)
    o = r["stdout"] + r["stderr"]
    check("NOT applied" not in o and "-ctk q8_0" in o and "[verified]" in o, "m7: a MoE model's --approx safe is still applied (q8_0 KV, kv8 [verified]) after the dense refusal")
    d9 = os.path.join(t9, "Qwen3.6-27B-Q4_K_M.gguf"); make_gguf(d9, arch="qwen35")
    o = (lambda r_: r_["stdout"] + r_["stderr"])(lp.run_case("linux", ["--ram", "12", "--approx", "safe"], [], d9, t9))
    check("-- -ctk q8_0 -ctv q8_0 to choose a KV type yourself" in o and "--kv-4bit" not in o.split("NOT applied")[1].split("\n")[0], "m3: the dense refusal points only at -- -ctk q8_0 -ctv q8_0")
import moe_cache_launch as ML
class FakeDeps(ML.Deps):
    def __init__(self): super().__init__(); self.lines = []; self.say = self.lines.append; self.ask_fn = lambda q, d="": d
    def llama(self): return {"path": "/x/llama-server", "source": "test"}
    def machine(self, dirs, lp_): return {"os": "test", "ram_total": 32 * GIB, "ram_cap": 28 * GIB, "gpu": None, "vram": None, "disk_path": "/m", "disk_free": 1e12, "disk_kind": "SSD", "avx2": True, "avx512": False, "llama_build": 12064, "local": {}}
    def find_local(self, dirs): return {}
    def which(self, n): return None
    def recommend(self, spec, use, model=None):
        return {"id": "bolt", "name": "Bolt", "use": use, "size": 40e9, "ctx": 32768, "args": [], "engine": "x", "measured": "m", "untested": True, "key": [], "why": ["w"], "warnings": [], "alternatives": [],
                "memory": {}, "local": None, "fits_disk": FakeDeps.fits, "disk_missing": 0 if FakeDeps.fits else 30e9, "download": {"size": 40e9, "source": "s", "folder": FakeDeps.folder, "steps": ["x"], "command": "x"} if FakeDeps.fits else None}
    fits, folder = True, ""
with tempfile.TemporaryDirectory() as t10:
    FakeDeps.folder = os.path.join(t10, "dl"); md = os.path.join(t10, "models"); os.makedirs(md)
    bf = os.path.join(md, "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"); open(bf, "wb").write(b"GGUF"); sparsefile.truncate_path(bf, int(pk.MODELS["bolt"]["size"] * 0.5))
    for fits_ in (True, False):
        FakeDeps.fits = fits_
        fd = FakeDeps()
        rc = ML.launch(["--model", "bolt", "--models-dir", md, "--yes", "--dry-run"], fd)
        t_ = "\n".join(fd.lines)
        check("Skipped your file" in t_ and "not within 10 %" in t_ and "--model PATH" in t_, f"m-e/m1: launch prints why the file was skipped ({'download offered' if fits_ else 'disk too small, before the return'})")
    FakeDeps.fits = True
    check(ML.needs_hf({"id": "bolt"}) is False, "m8: a row with sha256 + bytes needs no hf")
    os.makedirs(FakeDeps.folder); clashf = os.path.join(FakeDeps.folder, pk.CAT["bolt"]["files"][0]["path"]); os.makedirs(os.path.dirname(clashf), exist_ok=True); open(clashf, "wb").write(b"x")
    fd0 = FakeDeps(); ML.launch(["--model", "bolt", "--models-dir", md, "--yes", "--dry-run"], fd0)
    t_ = "\n".join(fd0.lines)
    check("Not downloading" in t_ and "never replaces or deletes a file of yours" in t_ and "--model PATH" in t_ and "replaces it" not in t_ and open(clashf, "rb").read() == b"x",
          "MA2/hard rule: a wrong-size file at the catalogue path is refused with the way forward and left untouched (no 'replaces it' path)")
    sparsefile.truncate_path(clashf, int(pk.CAT["bolt"]["files"][0]["bytes"]) + 5)
    fd = FakeDeps(); ML.launch(["--model", "bolt", "--models-dir", md, "--yes"], fd)
    check("Not downloading" in "\n".join(fd.lines) and "more: another build" in "\n".join(fd.lines), "m6/MA2: a file that is larger than the catalogue's is refused too, with the byte count")
    # HARD RULE: neither launch nor pick may fetch over / replace a final-name file that is not byte-exact
    import moe_cache_fetch as fx2
    bolt_f = pk.catalogue_files("bolt")[0]
    for size_ in (1, int(bolt_f["bytes"]) + 5, int(bolt_f["bytes"]) - 7):
        sparsefile.truncate_path(clashf, size_)
        calls_ = []
        _fetch = fx2.fetch; fx2.fetch = lambda *a_, **k_: calls_.append(a_) or None
        _rep = os.replace; os.replace = lambda *a_, **k_: calls_.append(("os.replace",) + a_)
        try:
            e1 = pk.fetch_catalogue_files("bolt", FakeDeps.folder, lambda *_: None)
            fdx = FakeDeps(); ML.launch(["--model", "bolt", "--models-dir", md, "--yes", "--download"], fdx)
        finally:
            fx2.fetch = _fetch; os.replace = _rep
        check(e1 and "Not downloading" in e1 and not calls_ and os.path.getsize(clashf) == size_, f"hard rule: fetch_catalogue_files and launch refuse a final-name file of {size_:,} bytes; fetch/os.replace never called, file untouched")
    r2 = fx2.fetch("http://127.0.0.1:1/x", clashf, int(bolt_f["bytes"]), bolt_f["sha256"], lambda *_: None)
    check(r2 and os.path.getsize(clashf) == int(bolt_f["bytes"]) - 7, "hard rule: fx.fetch itself returns an error for a final-name file of the wrong size and leaves it alone")
# node: planKey ignores the kind record (no second plan)
if node:
    pk_fn = re.search(r"function planKey\(m\) \{.*?\n", html).group(0)
    js2 = ("const els = {}; const $ = id => els[id] || (els[id] = { value: '', checked: false });\nconst S = { sel: 'm', engine: 'auto', mode: 'default', mtp: null, ctx: 8192, kinds: {} };\n"
           + re.search(r"function tierSent\(\).*?\n", html).group(0) + re.search(r"function settings\(\) \{.*?\n\}\n", html, re.S).group(0) + pk_fn +
           "els.approx = { value: 'safe' }; const k1 = planKey('m'); S.kinds.m = 'dense'; const k2 = planKey('m'); console.log(JSON.stringify([k1 == k2, settings().approx]));\n")
    jf2 = os.path.join(TMP0, "pk.js"); open(jf2, "w").write(js2)
    o2 = subprocess.run([node, jf2], capture_output=True, text=True, timeout=30)
    try:
        g2 = json.loads(o2.stdout.strip().splitlines()[-1])
    except Exception:
        g2 = [o2.stdout[-200:], o2.stderr[-300:]]
    check(g2 == [True, "safe"], f"m7/m-f: recording the plan kind does not change planKey (no second plan) and the tier is still sent ({g2})")

# ---- critic 33aa0bff: MA1, mi1-mi8, pe1, pe2 (the critic's m8.py scenarios A / B / C as tests) ----
qf = pk.CAT["qwen4-35b"]["files"]
def mkf(root, fe, frac=1.0, part=False):
    pth = os.path.join(root, *fe["path"].split("/")) + (".part" if part else ""); os.makedirs(os.path.dirname(pth), exist_ok=True)
    with open(pth, "wb") as f_:
        f_.truncate(int(fe["bytes"] * frac))
    return pth
with tempfile.TemporaryDirectory() as tA:
    mkf(tA, qf[0])                                                  # A: shard 1 present, shard 2 missing
    spec = {"ram_cap": 64e9, "vram": 16 * GIB, "disk_free": 25e9, "local": pk.find_local([tA], []), "disk_kind": "SSD", "partial": pk.find_partial([tA])}
    check(spec["partial"] == {"qwen4-35b": tA} and pk.remaining_bytes("qwen4-35b", tA) == qf[1]["bytes"], "MA1: find_partial and remaining_bytes: only shard 2 is still to fetch")
    r = pk.recommend(spec, "chat", "qwen4-35b")
    check(r["fits_disk"] and r["download"] and r["download"]["folder"] == tA and abs(r["download"]["remaining"] - qf[1]["bytes"]) < 1, f"MA1: Qwen4 1 of 2 shards present, 25 GB free: fits, the download continues in the partial folder ({r['fits_disk']})")
    r0 = pk.recommend(dict(spec, partial={}), "chat", "qwen4-35b")
    check(not r0["fits_disk"], "MA1: without the partial set the whole 35 GB is needed (25 GB free is too little)")
    fdp = FakeDeps if "FakeDeps" in globals() else None
    class PDeps(ML.Deps):
        def __init__(self): super().__init__(); self.lines = []; self.say = self.lines.append; self.ask_fn = lambda q, d="": d
        def llama(self): return {"path": "/x/llama-server", "source": "test"}
        def machine(self, dirs, lp_): return dict(spec, os="test", ram_total=64 * GIB, gpu="g", disk_path=tA, avx2=True, avx512=False, llama_build=12064)
        def find_local(self, dirs): return {}
        def which(self, n): return None
        def recommend(self, sp, use, model=None): return pk.recommend(sp, use, model)
    pd = PDeps(); rc = ML.launch(["--model", "qwen4-35b", "--models-dir", tA, "--yes", "--dry-run"], pd); tt = "\n".join(pd.lines)
    check("Skipped your file" in tt and "incomplete: 1 of 2 shards present" in tt and "Not downloading" not in tt and "too little room" not in tt and "fetches these files itself" in tt and "no `hf` tool needed" in tt and "still to fetch" in tt,
          "MA1/mi3: launch on a partial set: skip line, no disk refusal, no clash refusal, says it fetches the files itself (no hf)")
    check(pk.file_state(os.path.join(tA, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])[0] == "incomplete", "mi8: file_state is incomplete for 1 of 2 shards")
with tempfile.TemporaryDirectory() as tB:
    mkf(tB, qf[1])                                                  # B: shard 2 present, shard 1 missing (mi1)
    sk = pk.catalogue_skips([tB])
    check(len(sk) == 1 and sk[0][4].startswith("incomplete: 1 of 2") and pk.find_partial([tB]) == {"qwen4-35b": tB} and pk.find_local([tB], []) == {}, f"mi1: shard 2 only is reported as incomplete and found as a partial set ({sk and sk[0][4]})")
with tempfile.TemporaryDirectory() as tC:
    mkf(tC, qf[0]); mkf(tC, qf[1], 0.95)                            # C: both shards present, shard 2 cut short (mi5)
    st = pk.file_state(os.path.join(tC, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])
    check(st[0] == "ok" and pk.find_local([tC], []) != {}, f"MA1: all shards present, total within tolerance: 'ok, not exact' and found ({st[:2]})")
    mkf(tC, qf[1], 0.5)
    st5 = pk.file_state(os.path.join(tC, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])
    check(st5[0] == "incomplete" and pk.find_local([tC], []) == {}, f"mi5/MA1: a shard set whose total is far off (a shard half there) is incomplete ({st5[1][:70]})")
    mkf(tC, qf[1])
    check(pk.file_state(os.path.join(tC, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])[0] == "exact" and "qwen4-35b" in pk.find_local([tC], []), "mi6: every shard at its catalogue bytes is exact")
with tempfile.TemporaryDirectory() as tD:
    q36 = pk.CAT["qwen3.6-35b"]["files"][0]
    one = os.path.join(tD, "x.gguf"); make_gguf(one, arch="qwen35moe", moe=True); sparsefile.truncate_path(one, q36["bytes"] + 20_000_000)      # within 10 % but not the catalogue's bytes
    ren = os.path.join(tD, "Qwen3.6-35B-A3B-UD-Q4_K_M-abliterated.gguf"); os.rename(one, ren)
    check(pk.file_state(ren, pk.MODELS["qwen3.6-35b"])[0] == "ok" and "qwen3.6-35b" not in pk.find_local([tD], []), "mi6: 20 MB off the catalogue bytes is only 'ok', so the finetune name in the file name rejects it")
    sparsefile.truncate_path(ren, q36["bytes"])
    check(pk.file_state(ren, pk.MODELS["qwen3.6-35b"])[0] == "exact" and "qwen3.6-35b" in pk.find_local([tD], []), "mi6: byte-equal to the catalogue file: exact, wins over the name word")
    ro = [e for e in pk.other_local([tD], []) ] 
    sparsefile.truncate_path(ren, q36["bytes"] + 20_000_000)
    note = [e for e in pk.other_local([tD], [])][0]["note"]
    check("its name says 'abliterated'" in note, f"mi7: the note says what was read: the name ({note[:70]})")
    h = os.path.join(tD, "plain.gguf"); make_gguf(h, arch="qwen35moe", moe=True, extra_kv=[("general.finetune", 8, string("abliterated"))]); os.rename(h, os.path.join(tD, "Qwen3.6-35B-A3B-Q4_K_M.gguf"))
    os.remove(ren); sparsefile.truncate_path(os.path.join(tD, "Qwen3.6-35B-A3B-Q4_K_M.gguf"), q36["bytes"])
    note = pk.other_local([tD], [])[0]["note"]
    check("its header says 'abliterated'" in note, f"mi7: the note says header when the header was read ({note[:70]})")
# mi2: a partial set elsewhere is named, the download goes to the model folder from zero, nothing is replaced silently
with tempfile.TemporaryDirectory() as tE:
    far = os.path.join(tE, "elsewhere"); os.makedirs(far)
    flat = os.path.join(far, os.path.basename(qf[0]["path"])); open(flat, "wb").close(); sparsefile.truncate_path(flat, qf[0]["bytes"])        # not at the catalogue path
    dl = os.path.join(tE, "dl")
    class EDeps(PDeps if "PDeps" in globals() else ML.Deps):
        def machine(self, dirs, lp_): return dict(spec, os="test", ram_total=64 * GIB, gpu="g", disk_path=tE, disk_free=200e9, partial={}, avx2=True, avx512=False, llama_build=12064)
        def recommend(self, sp, use, model=None):
            r_ = pk.recommend(sp, use, model); r_["download"] = dict(r_["download"], folder=dl) if r_["download"] else r_["download"]; return r_
    ed = EDeps(); ML.launch(["--model", "qwen4-35b", "--models-dir", far, "--yes", "--dry-run"], ed); te = "\n".join(ed.lines)
    check("Your partial download" in te and "from zero" in te and "leaves those files where they are" in te and os.path.exists(flat), "mi2: a partial set outside the catalogue layout is named; the download goes to the model folder from zero; the user's file stays")
# mi4: the monitor shows a dense run's tier as not applied
src = open(os.path.join(HERE, "bin", "moe_cache_ui.py"), encoding="utf-8").read()
check("not applied: dense model" in src and "approx=applied" in src, "mi4: the monitor plan and the token-mode row show a tier as not applied for a dense model (source check; a live monitor needs a running server)")
# pe1 / pe2
check(all("*" not in st_ for st_ in [pk.download_cmd(k_)["steps"][0] for k_ in pk.MODELS if pk.catalogue_files(k_)]) and pk.download_cmd("qwen4-35b")["steps"][0].count("--include") == 2 and pk.download_cmd("qwen4-35b")["own_fetch"],
      "pe2: every download step lists exactly the catalogue files (no glob) and the row is fetched by njae itself")
check("fetch_catalogue_files(r[\"id\"], d[\"folder\"]" in _LS.read_bin("moe_cache_pick.py") and callable(pk.fetch_catalogue_files), "pe1: pick's download path uses the same resumable fetch (the wrong-sha256 case is in picker_test)")

# MA3: catalogue_skips judges a shard set exactly once, whatever order the folder is listed in
import glob as _glob
with tempfile.TemporaryDirectory() as tM:
    mkf(tM, qf[0]); mkf(tM, qf[1], 0.5)                             # both shards, shard 2 half there: one incomplete set
    res_ = {}
    _g = _glob.glob
    for name_, rev_ in (("forward", False), ("reversed", True)):
        _glob.glob = lambda pat, _r=rev_: sorted(_g(pat), reverse=_r)
        try:
            res_[name_] = [(os.path.basename(x[0]), x[1], x[4][:12]) for x in pk.catalogue_skips([tM])]
        finally:
            _glob.glob = _g
    check(res_["forward"] == res_["reversed"] and len(res_["forward"]) == 1, f"MA3: one entry for the set in either listing order ({res_})")
# minors: DeepSeek min_free = remaining + (min_free - total); the disk need counts only what is left
with tempfile.TemporaryDirectory() as tN:
    for k_, m_ in pk.MODELS.items():
        if m_.get("min_free"):
            full = pk.need_free(k_, tN)
            check(abs(full - max(pk.remaining_bytes(k_, tN) + 2e9, m_["min_free"])) < 1, f"minor: need_free of {k_} with nothing on disk = max(remaining + 2 GB, min_free)")
            break
    f0 = pk.catalogue_files("qwen4-35b")[0]; mkf(tN, f0)
    check(pk.need_free("qwen4-35b", tN) < pk.need_free("qwen4-35b", tN + "/none"), "minor: need_free drops by the bytes already present")

# ---- critic 8abf73b5: B1 (GUI download obeys the hard rule), M1, m1-m7 ----
import moe_cache_download as dl
with tempfile.TemporaryDirectory() as tG:
    kg = "qwen3.6-35b"; feg = pk.CAT[kg]["files"][0]; pg = os.path.join(tG, *feg["path"].split("/")); os.makedirs(os.path.dirname(pg), exist_ok=True)
    with open(pg, "wb") as f_:
        f_.write(b"USERS OWN FILE"); f_.truncate(int(feg["bytes"] * 0.85))
    dl.free_disk = lambda f_: 10 ** 13
    D = dl.Downloads(); D.get = lambda *args: (_ for _ in ()).throw(AssertionError("unexpected transfer"))
    try:
        D.start(kg, tG, [feg["path"]]); err_g = ""
        D.job.thread.join(30)
        err_g = err_g or D.status()["message"]
    except ValueError as e_:
        err_g = str(e_)
    with open(pg, "rb") as f_:
        head_g = f_.read(14)
    check("Not downloading" in err_g and "never replaces or deletes" in err_g and head_g == b"USERS OWN FILE" and not os.path.exists(pg + ".part"),
          f"B1: the GUI download refuses a non-exact final-name file with the reason, and the file is untouched ({err_g[:60]})")
    # a file that appears after start is never replaced by the job's rename (fetch re-checks before publication)
    os.remove(pg)
    D2 = dl.Downloads()
    def get2(j, url, writer, have, want):
        writer.write(b"NEW")
        with open(pg, "wb") as f_:
            f_.write(b"APPEARED")
    D2.get = get2
    entry2 = dict(pk.CAT[kg], files=[dict(feg, bytes=3, sha256="")])
    D2.job = dl.Job(kg, entry2, tG, [feg["path"]])
    D2.run(D2.job)
    with open(pg, "rb") as f_:
        h2 = f_.read(8)
    check(D2.status()["status"] == "failed" and h2 == b"APPEARED" and os.path.exists(pg + ".part"), "B1: a file that appears while downloading is not replaced; the .part is kept")
    src_dl = open(os.path.join(HERE, "bin", "moe_cache_download.py"), encoding="utf-8").read()
    check("download_conflicts" in src_dl and src_dl.count("os.path.lexists(dest)") >= 2, "B1: Downloads.start and Downloads.fetch check the hard rule (source check)")
# m4: fx.fetch re-checks before the rename
import moe_cache_fetch as fx3
with tempfile.TemporaryDirectory() as tF:
    dest_f = os.path.join(tF, "m.gguf"); part_f = dest_f + ".part"
    with open(part_f, "wb") as f_:
        f_.write(b"x" * 10)
    class _R:
        status = 206; headers = {"Content-Range": "bytes 10-19/20"}
        def __enter__(s): return s
        def __exit__(s, *a): return False
        def read(s, n=-1):
            with open(dest_f, "wb") as f_:
                f_.write(b"APPEARED")
            return b"y" * 10 if not getattr(s, "done", False) and not setattr(s, "done", True) else b""
    _uo = fx3.urllib.request.urlopen; fx3.urllib.request.urlopen = lambda *a, **k: _R()
    try:
        e_f = fx3.fetch("http://x/m", dest_f, 20, None, lambda *_: None)
    finally:
        fx3.urllib.request.urlopen = _uo
    check(e_f and "appeared while downloading" in e_f and open(dest_f, "rb").read() == b"APPEARED" and os.path.exists(part_f), f"m4: fx.fetch never renames over a file that appeared meanwhile ({(e_f or '')[:50]})")
# M1: the not-byte-equal note reaches the recommendation, launch's candidate lines and the models rows
with tempfile.TemporaryDirectory() as tH:
    mkf(tH, qf[0]); mkf(tH, qf[1], 0.97)
    sp_ = dict(spec, local=pk.find_local([tH], []), partial={}, partial_free={}, download_free=1e13, download_path=tH)
    rc_ = pk.recommend(sp_, "agents", "qwen4-35b")
    check(rc_["local_note"] and "not byte-equal" in rc_["local_note"] and any("not byte-equal" in w for w in rc_["warnings"]), f"M1: pick/page get the not-byte-equal note as a warning ({rc_['local_note'][:50]})")
    check("not byte-equal" in "\n".join(ML.candidate_lines(1, rc_, True)), "M1: launch prints the note in the candidate lines")
    import moe_cache_models as mm
    check(any(r_["note"] and "not byte-equal" in r_["note"] for r_ in mm.rows(sp_, "agents", 65536, True)), "M1: the models rows carry the note")
# m3: the disk warning names the folder it measured and counts the 2 GB margin, once
sp3 = dict(spec, local={}, partial={}, partial_free={}, download_free=5e9, download_path="/some/dl/folder")
r3 = pk.recommend(sp3, "agents", "qwen3.6-35b")
w3 = [w for w in r3["warnings"] if "free at" in w or "disk missing" in w]
check(w3 and all("/some/dl/folder" in w for w in w3) and len(set(w3)) == len(w3) and any("2 GB margin" in w for w in w3 + r3["why"]) or "/some/dl/folder" in r3["why"][0], f"m3: the disk warning names the folder measured and the margin, printed once ({w3[:2]})")
# m5 wording; m7 hf guard; pre-existing: no --model PATH advice for a partial set that is continued
src_l = open(os.path.join(HERE, "bin", "moe_cache_launch.py"), encoding="utf-8").read(); src_p = _LS.read_bin("moe_cache_pick.py")
check("Delete the file" not in src_l + src_p and "Move the file(s) away" in src_p, "m5: no 'Delete the file(s)' advice; a pre-existing file is not called 'the downloaded file'")
check(src_l.count("download_conflicts") >= 1 and "conf_ = download_conflicts" in src_p, "m7: the hf branches use the same conflict guard (source check)")
with tempfile.TemporaryDirectory() as tI:
    mkf(tI, qf[0]); mkf(tI, qf[1], part=True)
    nl, rf = pk.download_precheck("qwen4-35b", tI, [tI])
    check(not any("--model PATH" in x for x in nl), f"pre-existing: no '--model PATH' advice for a partial set that is being continued ({nl})")
# m6: a set find_local already takes is not reported as partial
with tempfile.TemporaryDirectory() as tJ:
    mkf(tJ, qf[0]); mkf(tJ, qf[1], 0.97)
    check(pk.find_local([tJ], []) != {} and pk.find_partial([tJ]) == {}, "m6: find_partial leaves out a set that find_local already takes")

# batch: M1 gaps (server start / launch --model PATH / the page's plan) and m1 / m2 tests
with tempfile.TemporaryDirectory() as tK:
    mkf(tK, qf[0]); mkf(tK, qf[1], 0.97)
    mp = os.path.join(tK, *qf[0]["path"].split("/"))
    ns = types.SimpleNamespace(exact=False, fast=0, mtp=False, long_prompt=False, approx="", approx_off=None, approx_unverified=None, stock=False)
    buf_ = []; _say = mc.say; mc.say = lambda m_, *a_, **k_: buf_.append(m_)
    try:
        try:
            mc.approx_stage(ns, mp)
        except BaseException:
            pass
    finally:
        mc.say = _say
    check(any("not byte-equal" in x for x in buf_), f"M1: the server start (also launch --model PATH and the page's --plan-json) says the not-byte-equal note ({buf_[:1]})")
    buf_.clear(); mkf(tK, qf[1]); mc.say = lambda m_, *a_, **k_: buf_.append(m_)
    try:
        try:
            mc.approx_stage(ns, mp)
        except BaseException:
            pass
    finally:
        mc.say = _say
    check(not any("not byte-equal" in x for x in buf_), "M1: a byte-exact file prints no note")
# m1: Deps.verify skips the files our own fetch checked, whatever the folder form
with tempfile.TemporaryDirectory() as tL:
    rec_ = {"id": "qwen4-35b", "download": {"folder": tL}}
    for fe in qf:
        mkf(tL, fe)
    dv = ML.Deps(); dv.fetched = [fe["path"] for fe in qf]
    hashed = []
    _sf = ML.sha256_file; ML.sha256_file = lambda *a_, **k_: hashed.append(a_) or "x"
    try:
        res_v = dv.verify(rec_, lambda *_: None)
    finally:
        ML.sha256_file = _sf
    check(res_v is None and not hashed, "m1: launch verify hashes nothing for files our own fetch already sha256-checked")
    dv2 = ML.Deps(); dv2.fetched = []
    ML.sha256_file = lambda *a_, **k_: hashed.append(a_) or "x"
    try:
        dv2.verify(rec_, lambda *_: None)
    finally:
        ML.sha256_file = _sf
    check(len(hashed) == len(qf), "m1: files that were already there are hashed")
# m2: the launch question shows what is still to fetch
with tempfile.TemporaryDirectory() as tQ:
    mkf(tQ, qf[0])
    asked = []
    class QDeps(ML.Deps):
        def __init__(self): super().__init__(); self.lines = []; self.say = self.lines.append; self.prompts = []
        def ask(self, q, d=""): self.prompts.append(q); return "n"
        def llama(self): return {"path": "/x/llama-server", "source": "test"}
        def machine(self, dirs, lp_): return dict(spec, os="test", ram_total=64 * GIB, gpu="g", disk_path=tQ, disk_free=200e9, partial={"qwen4-35b": tQ}, partial_free={"qwen4-35b": 200e9}, download_free=200e9, avx2=True, avx512=False, llama_build=12064)
        def find_local(self, dirs): return {}
        def which(self, n): return None
        def recommend(self, sp, use, model=None): return pk.recommend(sp, use, model)
    qd = QDeps()
    try:
        ML.launch(["--model", "qwen4-35b", "--models-dir", tQ], qd)
    except BaseException:
        pass
    check(any("still to fetch" in x and "now? [y/N]" in x for x in qd.prompts), f"m2: the download question shows the GB still to fetch ({qd.prompts[-1:]})")

# ---- batch critic 7e05131e: MA1-MA3, m1-m8 ----
q36 = pk.CAT["qwen3.6-35b"]["files"][0]
def single(root, delta=0, name=None):
    pth = os.path.join(root, name or os.path.basename(q36["path"])); open(pth, "wb").write(b"GGUF"); sparsefile.truncate_path(pth, int(q36["bytes"]) + delta); return pth
for lab_, dl_ in (("-1 byte", -1), ("+5 %", int(q36["bytes"] * 0.05)), ("-5 %", -int(q36["bytes"] * 0.05))):
    with tempfile.TemporaryDirectory() as tS:
        p_ = single(tS, dl_); st_ = pk.file_state(p_, pk.MODELS["qwen3.6-35b"], "qwen3.6-35b")
        check(st_[0] == "ok" and "not byte-equal" in st_[1] and pk.local_note("qwen3.6-35b", p_) == st_[1], f"MA1: a single file {lab_} from the catalogue is 'ok' with the not-byte-equal note ({st_[1][:60]})")
with tempfile.TemporaryDirectory() as tS:
    check(pk.file_state(single(tS), pk.MODELS["qwen3.6-35b"], "qwen3.6-35b") == ("exact", ""), "MA1: the byte-exact single file has no note")
with tempfile.TemporaryDirectory() as tS:        # a renamed shard set, one shard a little short
    for i_, fe in enumerate(qf, 1):
        pth = os.path.join(tS, f"Qwen4-35B-A3B-renamed-0000{i_}-of-0000{len(qf)}.gguf"); open(pth, "wb").write(b"GGUF"); sparsefile.truncate_path(pth, int(fe["bytes"] * (0.97 if i_ == 2 else 1)))
    st_ = pk.file_state(os.path.join(tS, f"Qwen4-35B-A3B-renamed-00001-of-0000{len(qf)}.gguf"), pk.MODELS["qwen4-35b"], "qwen4-35b")
    check(st_[0] == "ok" and "not byte-equal" in st_[1], f"MA1: a renamed shard set within tolerance but not byte-equal gets the note ({st_})")
with tempfile.TemporaryDirectory() as tS:        # reaches pick, launch and the models list through one function
    p_ = single(tS, -1)
    sp_ = dict(spec, local=pk.find_local([tS], []), partial={}, partial_free={}, download_free=1e13, download_path=tS)
    r_ = pk.recommend(sp_, "agents", "qwen3.6-35b")
    check("not byte-equal" in r_["local_note"] and "not byte-equal" in "\n".join(ML.candidate_lines(1, r_, True)) and any(x["note"] for x in mm.rows(sp_, "agents", 65536, True) if x["id"] == "qwen3.6-35b"), "MA1: pick, launch and the models list all carry the note for a -1 byte single file")
# MA2: the README's release-notes line links the notes files that are in the tree (v0.4.0: v0.3.10.3, .4, .6); links say what they point at
rd = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
# DOCS-1735: whats-new-history.md and the older release notes left the tree (git history keeps them); older notes are linked at their own tag
GHB = "https://github.com/IbrahimSiddiqui007/moe-cache/blob/"
check("[release notes v0.3.10.6](docs/releases/RELEASE_NOTES_v0.3.10.6.md), [v0.3.10.4](docs/releases/RELEASE_NOTES_v0.3.10.4.md), [v0.3.10.3](docs/releases/RELEASE_NOTES_v0.3.10.3.md)" in rd and all(os.path.exists(os.path.join(HERE, "docs", "releases", f"RELEASE_NOTES_v0.3.10.{n}.md")) for n in (3, 4, 6)) and len(rd.split("\n")) < 130, "MA2: the release-notes links say the file they point at (the files exist in the tree); README under 130 lines")
# MA3: PLUGIN-1383 b has an off switch, a start line, documented, and honest text
src_b = open(os.path.join(HERE, "src", "mc_backend.inl"), encoding="utf-8").read(); src_x = open(os.path.join(HERE, "src", "mc_exec.inl"), encoding="utf-8").read()
cfg = open(os.path.join(HERE, "docs", "reference", "configuration.md"), encoding="utf-8").read(); cl = open(os.path.join(HERE, "CHANGELOG.md"), encoding="utf-8").read()
check("s.gpu_giveback && mcgiveback::drop_held(" in src_b and "MOE_CACHE_GPU_GIVEBACK" in open(os.path.join(HERE, "src", "mc_state.inl"), encoding="utf-8").read() and "gpu_block_giveback=on" in src_x and "`NJAE_GPU_GIVEBACK=0`" in cfg, "MA3: give-back has its off switch, a start line and a configuration row")
check("new default, not measured on a PC" in cl and "MOE_CACHE_GPU_GIVEBACK=0" in cl, "MA3: CHANGELOG says it is a new default, not measured, with the off switch (the v0.3.10.1 notes are in git history)")
# m1, m2, m3, m4, m5, m7
i_h = src_p.index("Nothing was started. Run the same command again"); check("hf download" not in src_p[i_h:i_h + 330], "m1: the own-fetch failure hint does not talk about hf")
check("names which sampling keys" in cl and "general.sampling.temp" in cl and "not print their values" in cl, "m2: CHANGELOG says the line names the keys, as the code prints")
check("Known bug in 0.3.10" not in cfg and "Do not use it on Vulkan" not in cfg and "fixed in 0.3.10.1" in cfg, "m3: configuration.md says the GPU_COMPACT split bug is fixed in 0.3.10.1")
check("fix's first build" in cl and "fix's first build" in cfg, "m4: the 1383a laptop check is labelled as the first build")
check('*([fe["path"] for fe in catalogue_files(r["id"])]' in src_p and '*([fe["path"] for fe in pk.catalogue_files(rec["id"])]' in src_l and "*includes(m_)" not in src_p, "m5: the hf branches pass the exact catalogue file list")
html_ = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("a dense model sends no --approx tier" not in html_ and "settings() sends no tier" not in html_, "m7: the stale GUI comments are gone")
# m6: the GUI .bad rename never overwrites
with tempfile.TemporaryDirectory() as tB6:
    kb = "qwen3.6-35b"; fb = pk.CAT[kb]["files"][0]; pb = os.path.join(tB6, *fb["path"].split("/")); os.makedirs(os.path.dirname(pb), exist_ok=True)
    open(pb + ".bad", "wb").write(b"EARLIER BAD")
    Dm = dl.Downloads()
    Dm.get = lambda j, url, writer, have, want: writer.write(b"NEW")
    entry6 = dict(pk.CAT[kb], files=[dict(fb, bytes=3, sha256="0" * 64)])
    jj = dl.Job(kb, entry6, tB6, [fb["path"]])
    Dm.run(jj)
    check(jj.status == "failed" and not os.path.exists(pb) and open(pb + ".bad2", "rb").read() == b"NEW",
          "m6: a bad new shard is quarantined before publication")
    check(open(pb + ".bad", "rb").read() == b"EARLIER BAD" and os.path.exists(pb + ".bad2"), "m6: an existing .bad is never overwritten (the new one is .bad2)")
# m8: GUI and launch agree on an exact-name, within-tolerance, non-exact single file
with tempfile.TemporaryDirectory() as tG8:
    k8 = "qwen3.6-35b"; f8 = pk.CAT[k8]["files"][0]; p8 = os.path.join(tG8, *f8["path"].split("/")); os.makedirs(os.path.dirname(p8), exist_ok=True)
    open(p8, "wb").write(b"GGUF"); sparsefile.truncate_path(p8, f8["bytes"] - 1)
    dl.free_disk = lambda f_: 10 ** 13
    D8 = dl.Downloads()
    try:
        D8.start(k8, tG8, [f8["path"]]); e8 = ""
    except ValueError as e_:
        e8 = str(e_)
    check("uses it as it is" in e8 and "not byte-equal" in e8 and os.path.getsize(p8) == f8["bytes"] - 1 and pk.find_local([tG8], []).get(k8), f"m8: the page's download says the launcher uses a within-tolerance file as it is, with the note ({e8[:70]})")

# n5: --mmproj auto is the launcher's pick (listed); --mmproj FILE, -nkvo and -cmoe are yours (hidden, in any spelling)
_b = ["llama-server", "-m", "M.gguf", "--n-cpu-moe", "40", "--mmproj", "/x/mmproj.gguf", "--no-kv-offload", "-fa", "on"]
check("--mmproj /x/mmproj.gguf" in mc.exact_launcher_flags(_b, ["M.gguf", "--mmproj", "auto"]), "n5: --mmproj auto: the launcher's file is listed")
check(not any(x.startswith("--mmproj") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--mmproj", "/x/mmproj.gguf"])), "n5: --mmproj FILE is yours: not listed")
check(not any(x.startswith("--no-kv-offload") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--", "-nkvo"])), "n5: -nkvo hides --no-kv-offload")
check(any(x.startswith("--n-cpu-moe") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--", "-cmoe"])), "n5: -cmoe does not hide the launcher's --n-cpu-moe (llama.cpp adds both overrides; the flag is still on the command)")
check(not any(x.startswith("--n-cpu-moe") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--", "-ncmoe", "20"])), "n5: -ncmoe is a spelling of --n-cpu-moe")
class _A: exact = True; agent = False
_l = "\n".join(mc.server_default_lines(_A(), _b, False, ["M.gguf", "--", "-fa", "off"]))
check("flash attention" not in _l.split("--exact:")[-1], "n5: the flash-attention clause is not printed when you set -fa yourself")
_l = "\n".join(mc.server_default_lines(_A(), _b, False, ["M.gguf"]))
check("flash attention (-fa on)" in _l.split("--exact:")[-1] and "last digits" not in _l and "environment settings are not in this list" in _l, "n5: the --exact note names its scope and the flash-attention clause only when -fa on is listed")
# n3: the page's file list shows a within-tolerance file as here (not 'to fetch'), and a click on Download does not refuse for it
with tempfile.TemporaryDirectory() as tG9:
    f9 = pk.CAT[k8]["files"][0]; p9 = os.path.join(tG9, *f9["path"].split("/")); os.makedirs(os.path.dirname(p9), exist_ok=True)
    open(p9, "wb").write(b"GGUF"); sparsefile.truncate_path(p9, f9["bytes"] - 1)
    d9 = dl.describe(k8, dl.catalogue()[k8], tG9)
    check(d9["complete"] and d9["files"][0]["complete"] and d9["files"][0]["as_is"] and d9["missing"] == 0, "n3: the page lists a within-tolerance file as here, not as to fetch")
# n3 / critic F2: shard sets. All shards here, one 5 % short: as is, named in the note, nothing fetched. A shard missing: not as is, Download refuses (hard rule)
with tempfile.TemporaryDirectory() as tG11:
    k11 = "qwen4-35b"; fs11 = pk.CAT[k11]["files"]
    if len(fs11) >= 2:
        paths11 = [os.path.join(tG11, *f["path"].split("/")) for f in fs11]; os.makedirs(os.path.dirname(paths11[0]), exist_ok=True)
        for i_, (pp_, f_) in enumerate(zip(paths11, fs11)):
            open(pp_, "wb").write(b"GGUF"); sparsefile.truncate_path(pp_, int(f_["bytes"] * (0.95 if i_ == 0 else 1)))
        dl.free_disk = lambda f_: 10 ** 13
        st11 = dl.state_of(dl.catalogue()[k11], tG11, k11)
        check(st11["files"][0]["as_is"] and not st11["files"][1].get("as_is") and st11["complete"], "n3/F2: a shard 5 % short in a complete set is as is, the exact shard is not marked")
        note11 = pk.local_note(k11, paths11[0])
        check(os.path.basename(paths11[0]) in note11, f"n3/F2: the note names the short shard ({note11[:90]})")
        try:
            dl.Downloads().start(k11, tG11, []); e11 = ""
        except ValueError as e_:
            e11 = str(e_)
        check("every file" in e11 and os.path.basename(paths11[0]) in e11, f"n3/F2: Download names the kept short shard ({e11[:100]})")
        os.unlink(paths11[1])
        st11 = dl.state_of(dl.catalogue()[k11], tG11, k11)
        check(not any(f.get("as_is") for f in st11["files"]), "n3/F2: with a shard missing nothing is marked as is")
        D11 = dl.Downloads(); D11.run = lambda j: None
        try:
            D11.start(k11, tG11, [f["path"] for f in st11["files"] if not f["complete"]]); e11 = ""
        except ValueError as e_:
            e11 = str(e_)
        check(e11 != "" and os.path.getsize(paths11[0]) == int(fs11[0]["bytes"] * 0.95), f"n3/F2: a short shard beside a missing one: Download refuses and keeps the file ({e11[:80]})")
# critic aac85b4d: a set whose total is right but whose shards are 0.85x and 1.31x of their own sizes: neither shard is as is (the per-shard check, not the total)
with tempfile.TemporaryDirectory() as tG12:
    k12 = "qwen4-35b"; fs12 = pk.CAT[k12]["files"]
    if len(fs12) == 2:
        tot12 = int(fs12[0]["bytes"]) + int(fs12[1]["bytes"]); a12 = int(fs12[0]["bytes"] * 0.85); b12 = tot12 - a12
        for pp_, sz_ in zip((os.path.join(tG12, *f["path"].split("/")) for f in fs12), (a12, b12)):
            os.makedirs(os.path.dirname(pp_), exist_ok=True); open(pp_, "wb").write(b"GGUF"); sparsefile.truncate_path(pp_, sz_)
        st12 = dl.state_of(dl.catalogue()[k12], tG12, k12)
        check([f.get("as_is") for f in st12["files"]] == [False, False], f"F2: shards at 0.85x and {b12 / fs12[1]['bytes']:.2f}x with the right total are not as is ({[f.get('as_is') for f in st12['files']]})")
# critic 7abfde22 items 1, 3, 4: the page's per-file note, the conflict filter with a two-file entry, the positive shard path
import copy
_e2 = copy.deepcopy(pk.CAT["qwen3.6-35b"]); _e2["id"] = "fake2"; _e2["files"] = [dict(_e2["files"][0], path="A.gguf", name="A.gguf", bytes=4_000_000_000), dict(_e2["files"][0], path="B.gguf", name="B.gguf", bytes=3_000_000_000)]
_e2["bytes"] = 4_000_000_000      # the set size file_state compares a file with: only the first file is judged as the model file (a fixture for the conflict filter, which is otherwise defensive)
pk.CAT["fake2"] = _e2; pk.MODELS["fake2"] = pk.cat.legacy(_e2)
try:
    with tempfile.TemporaryDirectory() as tG13:
        pa_ = os.path.join(tG13, "A.gguf"); open(pa_, "wb").write(b"GGUF"); sparsefile.truncate_path(pa_, 4_000_000_000 - 1)
        dl.free_disk = lambda f_: 10 ** 13
        d13 = dl.describe("fake2", _e2, tG13)
        fa_ = [f for f in d13["files"] if f["path"] == "A.gguf"][0]
        check(fa_["as_is"] and "not byte-equal" in fa_["note"] and not [f for f in d13["files"] if f["path"] == "B.gguf"][0].get("note"), f"item 1: describe() carries the not-byte-equal note on the as-is file only ({fa_.get('note', '')[:60]})")
        check("f.note" in open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read(), "item 1: the page shows the per-file note")
        D13 = dl.Downloads(); D13.run = lambda j: None
        try:
            D13.start("fake2", tG13, ["B.gguf"]); e13 = ""
        except ValueError as e_:
            e13 = str(e_)
        check(e13 == "" and os.path.getsize(pa_) == 4_000_000_000 - 1 and D13.job.files == ["B.gguf"], f"item 3: an as-is file beside a missing file is no conflict: only B is fetched, A is kept ({e13[:80]})")
finally:
    pk.CAT.pop("fake2", None); pk.MODELS.pop("fake2", None)
with tempfile.TemporaryDirectory() as tG14:
    fs14 = pk.CAT["qwen4-35b"]["files"]
    assert len(fs14) == 2, f"qwen4-35b is a 2-shard set in the catalogue ({len(fs14)} files)"
    p0_ = os.path.join(tG14, *fs14[0]["path"].split("/")); os.makedirs(os.path.dirname(p0_), exist_ok=True)
    open(p0_, "wb").write(b"GGUF"); sparsefile.truncate_path(p0_, int(fs14[0]["bytes"]))
    D14 = dl.Downloads(); D14.run = lambda j: None
    try:
        D14.start("qwen4-35b", tG14, [fs14[1]["path"]]); e14 = ""
    except ValueError as e_:
        e14 = str(e_)
    check(e14 == "" and D14.job.files == [fs14[1]["path"]] and D14.job.total == int(fs14[1]["bytes"]), f"item 4: every present shard exact + one missing: only the missing shard is fetched ({e14[:80]})")
# critic ccfb6ac6 item 1: when local_note has nothing to say, the page's note says what happened (unreadable / 0 bytes), not "not byte-equal"
for what_, act_, want_ in (("unreadable", os.unlink, "could not be read"), ("zero bytes", lambda q: sparsefile.truncate_path(q, 0), "0 bytes")):
    with tempfile.TemporaryDirectory() as tG16:
        f16 = pk.CAT["qwen3.6-35b"]["files"][0]; p16 = os.path.join(tG16, *f16["path"].split("/")); os.makedirs(os.path.dirname(p16), exist_ok=True)
        open(p16, "wb").write(b"GGUF"); sparsefile.truncate_path(p16, f16["bytes"] - 1)
        _ln = pk.local_note
        pk.local_note = lambda k_, q_, _a=act_: (_a(q_), "")[1]
        try:
            n16 = [f for f in dl.describe("qwen3.6-35b", pk.CAT["qwen3.6-35b"], tG16)["files"] if f.get("as_is")]
        finally:
            pk.local_note = _ln
        check(n16 and want_ in n16[0]["note"] and "not byte-equal" not in n16[0]["note"], f"ccfb6ac6 1: {what_}: the note says what happened ({n16 and n16[0]['note']})")
# critic 7abfde22 item 5: the no-GPU warning takes the nvidia-smi reason from the spec of the same machine_specs call, not from a module global
class _R6:
    returncode = 18; stdout = ""; stderr = "Failed to initialize NVML: Driver/library version mismatch\n"
_run6 = pk.subprocess.run; pk.subprocess.run = lambda *a, **k: _R6()
try:
    with tempfile.TemporaryDirectory() as tG15:
        sp15 = pk.machine_specs([tG15])
finally:
    pk.subprocess.run = _run6
pk.GPU_PROBLEM[0] = "STALE GLOBAL"; pk.GPU_EXIT[0] = 99
_w15 = " | ".join(pk.recommend(dict(sp15, vram=None), "chat").get("warnings", []))
pk.GPU_PROBLEM[0] = ""; pk.GPU_EXIT[0] = 0
check("version mismatch" in sp15.get("gpu_problem", "") and "Driver/library version mismatch" in _w15 and "STALE" not in _w15, f"item 5: the warning's nvidia-smi reason comes from the spec ({sp15.get('gpu_problem')!r})")
# critic 7abfde22 item 6: --mmproj=auto is the launcher's own option like --mmproj auto
_bm = ["llama-server", "-m", "M.gguf", "--mmproj", "/x/mmproj.gguf"]
check("--mmproj /x/mmproj.gguf" in mc.exact_launcher_flags(_bm, ["M.gguf", "--mmproj=auto"]) and not any(x.startswith("--mmproj") for x in mc.exact_launcher_flags(_bm, ["M.gguf", "--mmproj=/x/mmproj.gguf"])), "item 6: --mmproj=auto is listed, --mmproj=FILE is yours")
# n2: '1 byte', and the joined sentence of the download refusal
check(pk.nbytes(1) == "1 byte" and pk.nbytes(2) == "2 bytes" and pk.nbytes(1500) == "1,500 bytes", "n2: nbytes is singular for 1")
check(not re.search(r"(?<![\d,])1 bytes", e8) and "not byte-equal" in e8 and ". Nothing is downloaded" in e8 and ".. " not in e8, f"n2: the refusal sentences are joined cleanly ({e8[-120:]})")
with tempfile.TemporaryDirectory() as tS:
    check("1 byte less" in pk.file_state(single(tS, -1), pk.MODELS["qwen3.6-35b"], "qwen3.6-35b")[1] and not re.search(r"(?<![\d,])1 bytes", pk.file_state(single(tS, -1), pk.MODELS["qwen3.6-35b"], "qwen3.6-35b")[1]), "n2: one byte off says '1 byte less'")
# n1: renamed shards with the same total but other per-file sizes are not silent
with tempfile.TemporaryDirectory() as tS:
    sizes_ = [int(fe["bytes"]) for fe in qf]
    if len(sizes_) >= 2 and sizes_[0] > 4096:
        sizes_[0] -= 1000; sizes_[1] += 1000
        for i_, sz_ in enumerate(sizes_, 1):
            pth = os.path.join(tS, f"Qwen4-35B-A3B-renamed-0000{i_}-of-0000{len(qf)}.gguf"); open(pth, "wb").write(b"GGUF"); sparsefile.truncate_path(pth, sz_)
        st_ = pk.file_state(os.path.join(tS, f"Qwen4-35B-A3B-renamed-00001-of-0000{len(qf)}.gguf"), pk.MODELS["qwen4-35b"], "qwen4-35b")
        check(st_[0] == "ok" and "not byte-equal" in st_[1], f"n1: renamed shards, equal total, other per-file sizes get a note ({st_})")

if fails:
    print(f"\n{len(fails)} FAILED")
    sys.exit(1)
print("\nall public-fix checks passed")

# CACHE-1199: --hybrid on a CUDA llama-server of build b12207 is refused with a clear message; nothing else is claimed
import importlib.util as _iu
_sp = _iu.spec_from_file_location("mc_hyb", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "moe_cache.py"))
_mc = _iu.module_from_spec(_sp); _sp.loader.exec_module(_mc)
_cuda = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7000 MiB free)\n"
_vk = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
_ref = _mc.hybrid_cuda_refusal(True, _cuda, 12207)
assert _ref and "b12207" in _ref and "illegal memory access" in _ref, _ref
assert _mc.hybrid_cuda_refusal(False, _cuda, 12207) is None, "no --hybrid: no refusal"
assert _mc.hybrid_cuda_refusal(True, _cuda, 12969) is None, "another build: not refused (not claimed to fail)"
assert _mc.hybrid_cuda_refusal(True, _vk, 12207) is None, "not CUDA: not refused"
assert _mc.hybrid_cuda_refusal(True, None, 12207) is None and _mc.hybrid_cuda_refusal(True, _cuda, None) is None, "unknown listing or build: not refused"
print("  ok   CACHE-1199: --hybrid on a CUDA b12207 llama-server is refused with the reason; other builds, backends and unknown values are not")

# TEST-1439: pick_free_port (learn / run_check defaults) and AuditJob.free_port give way to a free port; a busy range is not an error any more
import socket as _sock
_hold = _sock.socket(); _hold.bind(("127.0.0.1", 0)); _hold.listen(1); _busy = _hold.getsockname()[1]
_got = _mc.pick_free_port(_busy)
assert _got != _busy and not _mc.port_busy(_got), ("a busy preferred port gives a free one", _busy, _got)
_k = _sock.socket(); _k.bind(("127.0.0.1", 0)); _free = _k.getsockname()[1]; _k.close()
assert _mc.pick_free_port(_free) == _free, "a free preferred port is kept"
_hold.close()
import inspect as _insp
assert "default=None" in _insp.getsource(_mc._subcmds_mod().learn).split('"--port"')[1].split(")")[0] + ")", "learn --port no longer pins 8097"
_sys_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _sys_path not in sys.path: sys.path.insert(0, _sys_path)
import moe_cache_ui as _ui
_orig_busy = _ui.mc.port_busy
try:
    _ui.mc.port_busy = lambda p: 8190 <= p <= 8199 or p == 8090          # the whole range and near + 10 busy
    _fp = _ui.AuditJob().free_port(8080)
    assert not (8190 <= _fp <= 8199) and _fp != 8090, ("a fully busy 8190-8199 gives another port, not an error", _fp)
    _ui.mc.port_busy = lambda p: p in (8190, 8191)
    assert _ui.AuditJob().free_port(8080) == 8192, "the first free port of the range"
finally:
    _ui.mc.port_busy = _orig_busy
print("  ok   TEST-1439: pick_free_port, learn's default port, AuditJob.free_port with a busy range")

# LAUNCHER-1429 #16: put_env_line never replaces an .env it cannot read (it used to count it as empty and drop the user's other lines)
import tempfile as _tf
_d = _tf.mkdtemp(); _f = os.path.join(_d, ".env")
open(_f, "wb").write(b"OTHER_KEY=keep\xff\xfe\n")                    # not UTF-8
try:
    _mc.put_env_line(_f, "MOE_CACHE_API_KEY", "abc"); raise AssertionError("a non-UTF-8 .env must be refused")
except SystemExit as _e:
    assert "nothing was changed" in str(_e)
assert open(_f, "rb").read() == b"OTHER_KEY=keep\xff\xfe\n", "the unreadable .env is untouched"
_g = os.path.join(_d, "new.env"); _mc.put_env_line(_g, "MOE_CACHE_API_KEY", "abc"); assert open(_g).read() == "MOE_CACHE_API_KEY=abc\n", "a missing .env is created"
open(_g, "w").write("A=1\nMOE_CACHE_API_KEY=old\nB=2\n"); _mc.put_env_line(_g, "MOE_CACHE_API_KEY", "new")
assert open(_g).read() == "A=1\nMOE_CACHE_API_KEY=new\nB=2\n", "other lines kept, ours replaced in place"
if os.name != "nt" and os.geteuid() != 0:
    _h = os.path.join(_d, "locked.env"); open(_h, "w").write("K=1\n"); os.chmod(_h, 0)
    try:
        _mc.put_env_line(_h, "MOE_CACHE_API_KEY", "abc"); raise AssertionError("an unreadable .env must be refused")
    except SystemExit:
        pass
    os.chmod(_h, 0o600); assert open(_h).read() == "K=1\n"
print("  ok   LAUNCHER-1429 #16: an unreadable .env is refused and left alone; a missing one is created; other lines are kept")

# LAUNCHER-1429 #15: the printed command line quotes an argument with a space on Linux too; arguments without one are printed as before
_pl = type("P", (), {})()
_pl.machine = type("M", (), {"windows": False})(); _pl.env = [("A", "x y"), ("B", "z")]; _pl.key_env = []
_pl.cmd = ["llama-server", "-m", "/tmp/a b/m.gguf", "-ot", "blk\\.(1|2)\\.=CPU", "--port", "8080"]
_line = _mc.Plan.command_line(_pl) if hasattr(_mc, "Plan") else None
if _line is None:
    _cls = next(c for c in vars(_mc).values() if isinstance(c, type) and "command_line" in vars(c) and "job_limit_note" in vars(c))
    _line = _cls.command_line(_pl)
assert _line == "env A='x y' B=z llama-server -m '/tmp/a b/m.gguf' -ot blk\\.(1|2)\\.=CPU --port 8080", _line
print("  ok   LAUNCHER-1429 #15: a space in a path or value is quoted in the printed line; -ot patterns stay as they were")

# LAUNCHER-1429 #11: MOE_CACHE_MAX_RAM_GB=0 (no cap) is all RAM for the picker, not 0 GB
import moe_cache_pick as _pk
_old = os.environ.get("MOE_CACHE_MAX_RAM_GB")
try:
    os.environ["MOE_CACHE_MAX_RAM_GB"] = "0"
    _sp0 = _pk.machine_specs()
    assert _sp0["ram_cap"] and _sp0["ram_cap"] == _sp0["ram_total"], ("no cap = all RAM", _sp0["ram_cap"], _sp0["ram_total"])
    os.environ["MOE_CACHE_MAX_RAM_GB"] = "8"
    assert abs(_pk.machine_specs()["ram_cap"] - 8e9) < 1, "a number of GB is the cap"
finally:
    if _old is None: os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
    else: os.environ["MOE_CACHE_MAX_RAM_GB"] = _old
print("  ok   LAUNCHER-1429 #11: NJAE_MAX_RAM_GB=0 gives the picker all RAM; a number of GB is its cap")
# ==== end: public_fixes_test ====
# ==== case: rn_blanks_test ====
#!/usr/bin/env python3
"""tools/rn_blanks_check.py: fails on any `{{RN: ...}}` blank in CHANGELOG.md, README.md or docs/releases/RELEASE_NOTES_v*.md (a made-up tree), passes without; and release.yml runs it.
   python3 tests/rn_blanks_test.py"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def chk(name, cond):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name)
    fails += 0 if cond else 1


def tree(files):
    d = tempfile.mkdtemp()
    for rel, text in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(text)
    return d


def run(d):
    return subprocess.run([sys.executable, os.path.join(HERE, "tools", "rn_blanks_check.py"), "--root", d], capture_output=True, text=True)


clean = {"CHANGELOG.md": "# Changelog\nspeed 1.2x\n", "README.md": "hello\n", "docs/releases/RELEASE_NOTES_v9.9.9.md": "notes\n"}
r = run(tree(clean)); chk("no blanks: exit 0", r.returncode == 0)
for rel in clean:
    f = dict(clean); f[rel] += "decode {{RN: IQ3_XXS 65k decode}} tok/s\n"
    r = run(tree(f)); chk(f"a blank in {rel}: exit 1, file named", r.returncode == 1 and rel.split("/")[-1] in r.stdout)
f = dict(clean); f["README.md"] = "a {{RN: x}} and {{RN: y}}\n"
r = run(tree(f)); chk("two blanks on one line are counted", r.returncode == 1 and "2 blank(s)" in r.stdout)
f = dict(clean); f["docs/releases/RELEASE_NOTES_v9.9.9.md"] = "a blank written as `{{RN: ...}}` in an explanation is not a blank\n"
r = run(tree(f)); chk("the documentation form {{RN: ...}} does not trip the gate", r.returncode == 0)
f = dict(clean); f["docs/results/results-current.md"] = "x {{RN: card number}}\n"
r = run(tree(f)); chk("a blank in docs/results/results-current.md is found", r.returncode == 1)
f = dict(clean); f["README.md"] = "see `{{RN: ...}}` and a real {{RN: IQ3_XXS 65k prompt}}\n"
r = run(tree(f)); chk("an explanation and a real blank on one line: only the real one counts", r.returncode == 1 and "1 blank(s)" in r.stdout)
wf = open(os.path.join(HERE, ".github", "workflows", "release.yml"), encoding="utf-8").read()
chk("release.yml runs tools/rn_blanks_check.py", "tools/rn_blanks_check.py" in wf)
print("rn_blanks_test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
# ==== end: rn_blanks_test ====
# ==== case: ui_contrast_test ====
#!/usr/bin/env python3
"""DOCS-031 (bugrows, 2026-12-13): the control page's colour pairs keep WCAG AA contrast (4.5:1) in the light theme and in both dark blocks (the media query and
data-theme=dark). Reads the CSS variables of ui/index.html, so a colour change that breaks a pair fails here, and checks that the text uses of the accent colour take
--accent-text (the accent itself is only 3-4.7:1 on the panel and the code background), the primary button text pair --on-accent / --accent, and that the two dark blocks agree."""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()

def lum(h):
    h = h.lstrip("#"); r, g, b = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda c: c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4
    return .2126 * f(r) + .7152 * f(g) + .0722 * f(b)
def ratio(a, b):
    x, y = sorted([lum(a), lum(b)], reverse=True); return (x + .05) / (y + .05)
def vars_of(block):
    return dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-fA-F]{6})", block))

light = vars_of(re.search(r"^:root \{(.*?)\}", html, re.M).group(1))
media = vars_of(re.search(r"prefers-color-scheme: dark\) \{ :root:not\(\[data-theme=light\]\) \{(.*?)\} \}", html, re.S).group(1))
dark = vars_of(re.search(r"^:root\[data-theme=dark\] \{(.*?)\}", html, re.M).group(1))
PAIRS = [("text", "bg"), ("text", "panel"), ("muted", "bg"), ("muted", "panel"), ("on-accent", "accent"), ("on-bad", "bad"), ("on-ink", "ink"),
         ("accent-text", "bg"), ("accent-text", "panel"), ("accent-text", "code"), ("ok", "panel"), ("warn", "panel"), ("bad", "panel"), ("gpu", "panel"), ("text", "code")]
fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1; print("FAIL:", what)
check(media == dark, "the media-query dark block and data-theme=dark carry the same colours")
for name, th in (("light", light), ("dark", dark)):
    for fg, bg in PAIRS:
        check(fg in th and bg in th, f"{name}: --{fg} / --{bg} exist")
        if fg in th and bg in th:
            check(ratio(th[fg], th[bg]) >= 4.5, f"{name}: {fg} on {bg} is {ratio(th[fg], th[bg]):.2f}:1 (AA needs 4.5)")
# every text use of the accent colour (a `color:var(--accent` that is not a background / border) must be --accent-text (DOCS-031, critic F7)
bad = [m.group(0) for m in re.finditer(r"(?<![-a-z])color:\s*var\(--accent[,)]", html)]
check(not bad, f"no text colour uses the bare --accent (below AA): {bad}")
for sel in ("a", ".chip.tps", "#log .u", "#monlogbox .src.plugin"):
    m = re.search(re.escape(sel) + r" \{ color:var\(--([a-z-]+)\)", html)
    check(m and m.group(1) == "accent-text", f"{sel} uses --accent-text for its text colour")
check(re.search(r"button\.primary \{ background:var\(--accent\); border-color:var\(--accent\); color:var\(--on-accent\); \}", html) is not None, "the primary button text is --on-accent on --accent")
print("ui_contrast_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
# ==== end: ui_contrast_test ====
# ==== case: win_kit_python_test ====
#!/usr/bin/env python3
"""PACKAGING-1753 P1: the Windows kit's own Python (tools/win_kit_python.py, tools/win_python_pin.txt, tools/make_windows_kit.sh). Linux, no download:
a fake embeddable zip stands in for python.org's. The real zip and its ._pth isolation are proven in Windows CI (P3)."""
import os
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src as _LS  # noqa: E402  (CLEANUP-1709)
import win_kit_python as wk  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


def fake_zip(path, t="315", extra=(), drop=()):
    names = ["python.exe", "pythonw.exe", f"python{t}.dll", f"python{t}.zip", "LICENSE.txt", f"python{t}._pth", *extra]
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            if n not in drop:
                z.writestr(n, "import site\n" if n.endswith("._pth") else "x")


def raises(fn, text):
    try:
        fn()
    except wk.KitError as e:
        return text in str(e)
    return False


# the committed pin
ver, url, sha = wk.read_pin()
check(url == f"https://www.python.org/ftp/python/{ver}/python-{ver}-embed-amd64.zip" and len(sha) == 64, f"the pin file is VERSION URL SHA256 of python.org's embeddable zip ({ver})")
with tempfile.TemporaryDirectory() as d:
    def pin(text):
        p = os.path.join(d, "pin.txt"); open(p, "w").write(text); return p
    check(raises(lambda: wk.read_pin(pin("# c\n")), "exactly one pin line"), "a pin file with no line is refused")
    check(raises(lambda: wk.read_pin(pin("3.15.3 https://example.com/x.zip " + "a" * 64 + "\n")), "the URL must be"), "a pin URL that is not python.org's zip of that version is refused")
    check(raises(lambda: wk.read_pin(pin("3.15.0rc1 https://www.python.org/ftp/python/3.15.0rc1/python-3.15.0rc1-embed-amd64.zip " + "a" * 64 + "\n")), "final CPython"), "a pre-release is refused")
    check(raises(lambda: wk.read_pin(pin(f"{ver} {url} abc\n")), "not a sha256"), "a short sha256 is refused")

    # unpack: layout, ._pth replaced (no 'import site'), isolation lines
    z = os.path.join(d, "py.zip"); fake_zip(z)
    kit = os.path.join(d, "kit"); os.makedirs(kit)
    pydir = wk.unpack(z, kit, "3.15.3")
    pth = open(os.path.join(pydir, "python315._pth"), encoding="utf-8", newline="").read()
    lines = [l for l in pth.split("\r\n") if l and not l.startswith("#")]
    check(lines == ["python315.zip", ".", "..\\bin", "..\\planner"], f"._pth: stdlib zip, python\\, ..\\bin, ..\\planner ({lines})")
    check("import site" not in pth and "\r\n" in pth, "._pth: no 'import site' (no site-packages, no user site), Windows line ends")
    check(wk.layout_problems(pydir, "3.15.3") == [], "a complete python\\ has no layout problem")
    check(open(os.path.join(pydir, "VERSION"), encoding="utf-8").read().strip() == "3.15.3", "python\\VERSION names the pinned version (the finders read it)")
    check(raises(lambda: wk.unpack(z, kit, "3.15.3"), "already exists"), "unpacking twice into one kit is refused")

    k2 = os.path.join(d, "k2"); os.makedirs(k2); z2 = os.path.join(d, "nolic.zip"); fake_zip(z2, drop=("LICENSE.txt",))
    check(raises(lambda: wk.unpack(z2, k2, "3.15.3"), "LICENSE.txt missing"), "a zip without the PSF LICENSE.txt is refused")
    k3 = os.path.join(d, "k3"); os.makedirs(k3); z3 = os.path.join(d, "old.zip"); fake_zip(z3, t="314")
    check(raises(lambda: wk.unpack(z3, k3, "3.15.3"), "python315.dll missing"), "a zip of another version than the pin is refused")
    k4 = os.path.join(d, "k4"); os.makedirs(k4); z4 = os.path.join(d, "evil.zip")
    with zipfile.ZipFile(z4, "w") as zz:
        zz.writestr("../escape.txt", "x")
    check(raises(lambda: wk.unpack(z4, k4, "3.15.3"), "unsafe member"), "a zip member outside python\\ is refused")
    check(not os.path.exists(os.path.join(d, "escape.txt")), "nothing was written outside the kit")

# make_windows_kit.sh calls it, checks the sha256, and has the opt-out; the pin is not repeated anywhere else
sh = open(os.path.join(HERE, "tools", "make_windows_kit.sh"), encoding="utf-8").read()
check('tools/win_kit_python.py" pin' in sh and 'tools/win_kit_python.py" unpack "$PZ" "$K"' in sh, "make_windows_kit.sh reads the pin and unpacks through tools/win_kit_python.py")
check('fetch.sh" "$PY_URL" "$PZ" "$PY_SHA"' in sh and 'sha256sum -c' in sh.split("PACKAGING-1753")[1], "make_windows_kit.sh fetches the zip with its sha256 and checks it again")
check("MOE_CACHE_KIT_NO_PYTHON" in sh, "NJAE_KIT_NO_PYTHON=1 builds a kit without python\\ (the old path)")
check(sh.index("tools/win_kit_python.py\" unpack") < sh.index("find \"$K\" -name __pycache__"), "python\\ is in place before the kit is zipped")
check(sha not in sh, "the sha256 lives only in tools/win_python_pin.txt")

# P2: every Windows finder takes MOE_CACHE_PYTHON, then the installed copy (<root>\python\<VERSION>, complete), then the kit's python\, then the system Python
bat = open(os.path.join(HERE, "bin", "moe-cache-ui.bat"), encoding="utf-8").read()
order = [bat.index(s) for s in ('set "PY=%MOE_CACHE_PYTHON%"', '..\\..\\python\\%PYV%\\.moe-cache-complete', '"%HERE%..\\python\\python.exe"', "$PATH:py.exe", "$PATH:python.exe")]
check(order == sorted(order), "njae-ui.bat: NJAE_PYTHON, installed kit Python, kit python\\, py, python.exe (in that order)")
check(bat.index('cd /d "%USERPROFILE%"') < bat.index('%PY% "%HERE%moe_cache.py" ui'), "njae-ui.bat: the working folder leaves the kit before Python starts")
ps = open(os.path.join(HERE, "install.ps1"), encoding="utf-8").read()
s0 = ps.index("$cmd = @("); shim = ps[s0:ps.index(") -join", s0)]
order = [shim.index(s) for s in ('%MOE_CACHE_PYTHON%', '..\\python\\%PYV%\\.moe-cache-complete', '"%KIT%\\python\\python.exe"', "$PATH:py.exe", "$PATH:python.exe")]
check(order == sorted(order), "install.ps1 shim: the same finder order")
f = ps[ps.index("function Install-KitPython"):ps.index("function Get-File")]
check(f.index("Copy-Item") < f.index("python$tag._pth") < f.index("python.exe') -c") < f.index("Move-DirRetry $part $dst") < f.index(".moe-cache-complete'), \"$v"),
      "install.ps1: copy, absolute ._pth, run check, rename, complete marker last")
check("'..\\..\\kit\\bin', '..\\..\\kit\\planner'" in f and "Join-Path $root 'kit\\bin'" not in f,
      "install.ps1: the installed ._pth names the kit's bin\\ and planner\\ relative to itself (critic 9435bc08 F1: no absolute, non-ASCII path in an ASCII file)")
check("-or -not (Test-Path -LiteralPath (Join-Path $dst 'python.exe'))" in f, "install.ps1: a complete copy whose python.exe is gone is copied again, not reused")
check(all(b < 128 for b in open(os.path.join(HERE, "install.ps1"), "rb").read()), "install.ps1 is pure ASCII (no BOM: Windows PowerShell 5.1 reads it as ANSI)")
check("import sys, gguf_plan, moe_cache_preset;" in f, "install.ps1: the installed copy's proof run imports from kit\\bin and kit\\planner, not only the version")
check("Say-NoPython; throw 'REFUSED: this release brings no Python" in ps and "python\\VERSION'))) { Remove-Tree $stage" in ps, "install.ps1: an older kit without python\\ and no system Python is refused after the unpack, nothing installed")
check("$pyU = Join-Path $Root 'python'" in ps, "install.ps1 -Uninstall removes the kit's own Python")
od = _LS.read_bin("moe_cache_on_demand.py")      # CLEANUP-1709: the module and its include files as one text
check("k = installed_kit_python()" in od and "cwd=outside_kit()" in od and "$s.WorkingDirectory = $env:MC_CWD" in od, "on-demand autostart: the installed kit Python, started outside the kit")
sys.path.insert(0, os.path.join(HERE, "bin"))
with tempfile.TemporaryDirectory() as d:
    import moe_cache_on_demand as od_  # noqa: E402
    kit = os.path.join(d, "kit"); os.makedirs(os.path.join(kit, "python"))
    open(os.path.join(kit, "python", "VERSION"), "w").write("3.15.3\r\n")
    check(od_.installed_kit_python(kit) is None, "installed_kit_python: no copy yet -> None (the running Python is used)")
    inst = os.path.join(d, "python", "3.15.3"); os.makedirs(inst); open(os.path.join(inst, "pythonw.exe"), "w").write("x")
    check(od_.installed_kit_python(kit) is None, "installed_kit_python: a copy without its complete marker is not used")
    open(os.path.join(inst, ".moe-cache-complete"), "w").write("3.15.3")
    check(od_.installed_kit_python(kit) == inst, "installed_kit_python: the complete copy of the kit's version")
    open(os.path.join(kit, "python", "VERSION"), "w").write("..\\..\\x\r\n")
    check(od_.installed_kit_python(kit) is None, "installed_kit_python: a VERSION that is not a Python version is not used (no path from it)")

bat = open(os.path.join(HERE, "bin", "moe-cache-ui.bat"), encoding="utf-8").read()
for name, txt in (("the shim", ps), ("moe-cache-ui.bat", bat)):
    i = txt.index('set "PY=%MOE_CACHE_PYTHON%"')
    check('if defined PY set "PY=%PY:"=%"' in txt[i:i + 400] and 'if defined PY set "PY="%PY%""' in txt[i:i + 400],
          f"{name}: NJAE_PYTHON is unquoted then quoted (a path with a space runs; critic a72f8541 F1)")
check(".Trim().Trim('\"')" in ps[ps.index("function Find-Python"):ps.index("function Find-Python") + 1500], "install.ps1 Find-Python: quotes typed into NJAE_PYTHON are taken off")
import moe_cache_update as up_  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    lay = {"kind": "windows", "root": d}
    check(up_.new_python(lay) == sys.executable, "update: a kit without python\\ is checked with the running Python")
    os.makedirs(os.path.join(d, "kit", "python")); open(os.path.join(d, "kit", "python", "VERSION"), "w").write("3.15.3\r\n")
    inst = os.path.join(d, "python", "3.15.3"); os.makedirs(inst); open(os.path.join(inst, "python.exe"), "w").write("x")
    check(up_.new_python(lay) == sys.executable, "update: an installed copy without its complete marker is not used")
    open(os.path.join(inst, ".moe-cache-complete"), "w").write("3.15.3")
    check(up_.new_python(lay) == os.path.join(inst, "python.exe"), "update: the new kit's modules are imported with the new kit's own Python")
    check(up_.new_python({"kind": "linux"}) == sys.executable, "update: Linux keeps the running Python")
    os.environ["MOE_CACHE_PYTHON"] = '"C:\\Program Files\\Py\\python.exe"'
    check(up_.new_python(lay) == "C:\\Program Files\\Py\\python.exe", "update: with NJAE_PYTHON set the check runs on that Python (typed quotes off), as the command does")
    del os.environ["MOE_CACHE_PYTHON"]

print("win_kit_python tests: all passed" if not fails else f"win_kit_python tests: {fails} FAILED")
sys.exit(1 if fails else 0)
# ==== end: win_kit_python_test ====
# ==== case: model_links_test ====
#!/usr/bin/env python3
"""tools/check_model_links.py (AUD-098): a deleted model repo (HTTP 404/410) fails, a Hugging Face outage (503, 429, network error) only warns.
Runs the tool in-process with urllib's urlopen replaced; no network."""
import contextlib, io, os, runpy, sys, urllib.error, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(HERE, "tools", "check_model_links.py")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def run(opener):
    real = urllib.request.urlopen
    urllib.request.urlopen = opener
    out = io.StringIO()
    code = 0
    try:
        with contextlib.redirect_stdout(out):
            try:
                runpy.run_path(TOOL, run_name="__main__")
            except SystemExit as e:
                code = e.code or 0
    finally:
        urllib.request.urlopen = real
    return code, out.getvalue()

def http_error(code):
    def op(url, timeout=None):
        raise urllib.error.HTTPError(url, code, "x", {}, None)
    return op

rc, out = run(http_error(404))
check(rc == 1 and "FAIL" in out and "404" in out, f"HTTP 404 (repo deleted) fails the check (rc {rc})")
rc, out = run(http_error(503))
check(rc == 0 and "warn" in out and "FAIL" not in out, f"HTTP 503 (outage) only warns (rc {rc})")
rc, out = run(http_error(429))
check(rc == 0 and "FAIL" not in out, f"HTTP 429 only warns (rc {rc})")
def neterr(url, timeout=None):
    raise OSError("no network")
rc, out = run(neterr)
check(rc == 0 and "FAIL" not in out, f"a network error only warns (rc {rc})")
print("model_links_test: " + ("PASS" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
# ==== end: model_links_test ====
# ==== case: patch0098_balance_test ====
#!/usr/bin/env python3
"""N6 of critic a16623240e40 (checked against llama.cpp b12969, work/llama-b12969, 2026-12-12): between patch 0098's build push and its pop in
llama_context::process_ubatch there are TWO early `return nullptr` paths (graph init failed, graph alloc failed). Each must pop the build scope, or the
decode-stats stack stays unbalanced for that ubatch. Model-free: reads the patch text and also applies it to a pristine b12969 llama-context.cpp when
LLAMA_B12969_SRC points at a checkout (skipped otherwise)."""
import os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "patches", "llama.cpp", "0098-decode-time-stats.patch")
t = open(P).read()
bad = 0
def check(c, m):
    global bad
    print(("  ok   " if c else "  FAIL ") + m); bad += (not c)
# anchored on the status lines of the two early returns (PATCH-1336: on b13565 the "failed to allocate graph" message is outside the hunk context)
for what in ("ret = GGML_STATUS_FAILED;", "ret = GGML_STATUS_ALLOC_FAILED;"):
    i = t.find(" " + what)
    seg = t[i:i + 400] if i >= 0 else ""
    ret = seg.find("return nullptr;")
    check(ret > 0 and "+            if (mc_ds_build) { ggml_dstats_pop(); }" in seg[:ret], f"the '{what}' early return pops the build scope")
check(t.count("const int mc_ds_build = ggml_dstats_push(1 /* build */, 0);") == 1, "one build push")
src = os.environ.get("LLAMA_PIN_SRC") or os.environ.get("LLAMA_B12969_SRC")      # a pristine checkout or source tree of the pinned llama.cpp (b13565 since PATCH-1336)
if src and os.path.isfile(os.path.join(src, "src", "llama-context.cpp")):
    # the full series is not applied here: only the hunks of this patch for llama-context.cpp, with offsets (patch -F3 tolerates the missing earlier patches)
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "src"))
    orig = subprocess.run(["git", "-C", src, "show", "HEAD:src/llama-context.cpp"], capture_output=True, text=True).stdout
    if not orig:      # critic 94a80126 F4: a source tree without git (an archive of the pin)
        orig = open(os.path.join(src, "src", "llama-context.cpp")).read()
    open(os.path.join(d, "src", "llama-context.cpp"), "w").write(orig)
    L = t.index("diff --git a/src/llama-context.cpp")
    open(os.path.join(d, "ctx.patch"), "w").write(t[L:])
    r = subprocess.run(["patch", "-p1", "-s", "-i", "ctx.patch"], cwd=d, capture_output=True, text=True)
    check(r.returncode == 0, "the llama-context.cpp hunks apply to the pristine pin: " + (r.stdout + r.stderr).strip()[:200])
    s = open(os.path.join(d, "src", "llama-context.cpp")).read()
    a = s.find("const int mc_ds_build")
    b = s.find("graph_compute(res->get_gf()", a) if a >= 0 else -1
    check(a >= 0 and b > a, "the patched source has the build push and the graph_compute call after it")
    body = s[a:b] if a >= 0 and b > a else ""
    rets = len(re.findall(r"^\s*return\b[^;]*;", body, re.M)); pops = len(re.findall(r"ggml_dstats_pop\(\)", body))
    check(rets == 2 and pops >= rets + 1, f"between the build push and graph_compute: {rets} early returns, {pops} pops (needs one per return plus the normal one)")
else:
    print("  skip the source check (set LLAMA_PIN_SRC to a pristine checkout or source tree of the pinned llama.cpp)")
print(f"patch 0098 balance: {bad} problem(s)")
sys.exit(1 if bad else 0)
# ==== end: patch0098_balance_test ====
# ==== case: chainkit_merge_runs_test ====
#!/usr/bin/env python3
"""TOOLS-1547: tools/chainkit_merge_runs.py merges single-run records into one record that validates, keeps every number, names the arms,
lists each run's own -ub, and refuses a mix that is not one comparison (machine, model, settings, prompt, temperature, sampling unless declared,
an order that is not what ran), and names no user folder. The booked claim v0310-inkling-mini-64k reads back the figures the
README shows. Model-free.
   python3 tests/chainkit_merge_runs_test.py"""
import copy, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import chainkit_merge_runs as cm  # noqa: E402
import moe_cache_claims as cl  # noqa: E402
import moe_cache_record as rr  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


# a single-run record taken from the booked run, so the fixture has every required field
runs = cl.load_runs()
src = runs["2026-12-11_pc_31e48e"]
one = copy.deepcopy(src)
one["runs"] = [copy.deepcopy(src["runs"][0])]
one["runs"][0]["arm"] = "moe-cache"


def single(prompt, decode, ub, commit, created):
    r = copy.deepcopy(one)
    r["runs"][0].update(prompt_tps=prompt, decode_tps=decode)
    r["settings"]["ubatch"], r["software"]["moe_cache_commit"], r["created_utc"] = ub, commit, created
    if isinstance(r["runs"][0].get("settings"), dict):
        r["runs"][0]["settings"] = copy.deepcopy(r["settings"])          # a run's own settings are its record's
    return r


items = [(single(300.0, 30.0, 128, "aaa", "2026-12-11 15:30"), "old", "a1"), (single(700.0, 31.0, 512, "bbb", "2026-12-11 15:34"), "new", "b1"),
         (single(702.0, 31.2, 512, "bbb", "2026-12-11 15:38"), "new", "b2"), (single(301.0, 30.2, 256, "aaa", "2026-12-11 15:44"), "old", "a2")]
check(all(isinstance(it[0]["runs"][0].get("settings"), dict) for it in items), "the fixture runs carry their own settings block (as chainkit writes them)")
m = cm.merge(items, "ABBA", ["a note"])
check(not rr.validate(m, rr.load_schema()), "the merged record validates against the schema")
check([(r["arm"], r["index"], r["prompt_tps"], r["decode_tps"]) for r in m["runs"]] == [("old", 1, 300.0, 30.0), ("new", 2, 700.0, 31.0), ("new", 3, 702.0, 31.2), ("old", 4, 301.0, 30.2)],
      "every run kept in order with its numbers unchanged; arm and index set")
check(m["protocol"]["arms"] == ["old", "new"] and m["protocol"]["runs_per_arm"] == 2 and m["protocol"]["order"] == "ABBA", "arms, runs per arm and order")
check(m["outputs"]["baseline_arm"] == "old" and set(m["outputs"]["text_sha256_by_arm"]) == {"old", "new"}, "outputs name the baseline and both arms")
check("summary" not in m, "no stale single-run summary")
check(any("run 4 (old)" in n and "-ub 256" in n for n in m["notes"]) and "a note" in m["notes"], "each run's own -ub is in the notes, with the given note")
check(cl.arm_stats(m, "new", "prompt_tps")[0] == 701.0 and cl.arm_stats(m, "old", "decode_tps")[0] == 30.1, "arm means come from the runs")

for field, bad, what in ((("model", "file"), "other.gguf", "another model"), (("settings", "ctx"), 131072, "another context"),
                         (("hardware", "gpu_model"), "other GPU", "another GPU"), (("protocol", "prompt_sha256"), "ffff", "another prompt")):
    x = copy.deepcopy(items)
    x[2][0][field[0]][field[1]] = bad
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
for field, bad, what in ((("model", "sha256_head16MiB"), "0000", "another file under the same name"), (("settings", "kv_type_k"), "q8_0", "another KV type"),
                         (("protocol", "seed"), 7, "another seed"), (("protocol", "n_predict"), 10, "another answer cap"), (("hardware", "ram_gib"), 64, "another RAM size"),
                         (("settings", "flash_attn"), "off", "flash attention off")):
    x = copy.deepcopy(items)
    x[1][0][field[0]][field[1]] = bad
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
x = copy.deepcopy(items)
del x[3][0]["protocol"]
try:
    cm.merge(x, "ABBA")
    check(False, "a record without a protocol section is refused, not a crash")
except ValueError:
    check(True, "a record without a protocol section is refused, not a crash")
# H1: no user folder name reaches the output, whatever field it was in
x = copy.deepcopy(items)
x[1][0]["settings"]["command_line"] = x[1][0]["runs"][0]["settings"]["command_line"] = "llama-server --chat-template-file C:/Users/Bob/.cache/t.jinja -m D:\\m.gguf"
x[1][0]["runs"][0]["error"] = "C:\\Users\\Bob\\x failed"
x[2][0]["settings"]["environment"] = x[2][0]["runs"][0]["settings"]["environment"] = {"HOME": "/home/bob/.cache"}
mu = json.dumps(cm.merge(x, "ABBA"))
check("Bob" not in mu and "/home/bob" not in mu and "C:/Users/<user>/.cache" in mu and "D:\\\\m.gguf" in mu, "user folder names become <user> in notes, run fields and settings; other paths stay")
x = copy.deepcopy(items)
x[2][0]["settings"]["command_line"] = x[2][0]["runs"][0]["settings"]["command_line"] = "llama-server --chat-template-file C:/Users/Jane Smith/t.jinja --alias C:\\Users\\Ann Lee\\x -m /Users/bob/m.gguf"
mu = json.dumps(cm.merge(x, "ABBA"))
check(not any(w in mu for w in ("Jane", "Smith", "Ann", "Lee", "bob")) and "C:/Users/<user>/t.jinja" in mu and "/Users/<user>/m.gguf" in mu,
      "names with spaces and macOS /Users/NAME become <user> as a whole")
import re as _re
_g = {"re": _re}
exec(next(l for l in open(os.path.join(HERE, "tests", "public_names_test.py"), encoding="utf-8") if l.startswith("USER_PATH = ")), _g)     # the public-names guard, as it is
for raw, want in (("/home/O'Neil/a", "/home/<user>/a"), ("x /home/Jane Smith", "x /home/<user>"), ("/home//bob/test", "/home//<user>/test"),
                  ("'/home/bob' -m x", "'/home/<user>' -m x"), ("C:\\Users\\bob\\a.dll -m D:\\x", "C:\\Users\\<user>\\a.dll -m D:\\x"),
                  ("'/home/Jane Smith'", "'/home/<user>'"), ("C:/Users/Jane  Smith/cache", "C:/Users/<user>/cache"), ("/home/Jane -Smith/test", "/home/<user>/test"),
                  ('"/Users/Ann Lee"', '"/Users/<user>"'), ("/home/<user>/x", "/home/<user>/x")):
    got = cm.scrub(raw)
    check(got == want and not _g["USER_PATH"].search(got) and (raw == want or _g["USER_PATH"].search(raw)),
          f"scrub {raw!r} -> {got!r} (want {want!r}); the public-names guard flags the raw text and passes the result")
# Codex 2d40ec48 H2/H3: every recorded full hash against the first recorded one; model size and every hardware field
for what, edit in (("full hashes absent, A, B, absent", lambda x: (x[1][0]["model"].__setitem__("sha256_full", "a" * 64), x[2][0]["model"].__setitem__("sha256_full", "b" * 64))),
                   ("another model size", lambda x: x[2][0]["model"].__setitem__("size_gb", 99)),
                   ("another RAM speed", lambda x: x[2][0]["hardware"].__setitem__("ram_speed_mts", 3000)),
                   ("another GPU driver", lambda x: x[3][0]["hardware"].__setitem__("gpu_driver", "1.0")),
                   ("a hardware field only one record has", lambda x: x[1][0]["hardware"].__setitem__("extra", 1))):
    x = copy.deepcopy(items)
    edit(x)
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
x = copy.deepcopy(items)
x[1][0]["model"]["sha256_full"] = x[3][0]["model"]["sha256_full"] = "c" * 64
check(cm.merge(x, "ABBA")["runs"][1]["arm"] == "new", "the same full hash on two runs, absent on the others: accepted")
# Codex 7144d059 H2: temperature, full hash, sampler and order
for what, edit in (("another temperature", lambda x: x[2][0]["protocol"].__setitem__("temperature", 0.7)),
                   ("another prompt set", lambda x: x[2][0]["protocol"].__setitem__("prompt_set", "other")),
                   ("conflicting full model hashes", lambda x: (x[0][0]["model"].__setitem__("sha256_full", "a" * 64), x[2][0]["model"].__setitem__("sha256_full", "b" * 64))),
                   ("a sampler that differs between arms, not declared", lambda x: [r["protocol"].__setitem__("sampler", "greedy, X") for r, arm, _ in x if arm == "new"]),
                   ("a sampler that differs within an arm", lambda x: x[2][0]["protocol"].__setitem__("sampler", "greedy, Y"))):
    x = copy.deepcopy(items)
    edit(x)
    try:
        cm.merge(x, "ABBA", allow_diff=("protocol.sampler",) if "within" in what else ())
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
x = copy.deepcopy(items)
x[0][0]["model"]["sha256_full"] = "a" * 64            # recorded on one side only: not a conflict
check(cm.merge(x, "ABBA")["runs"][0]["arm"] == "old", "a full hash recorded on one run only is not a conflict")
x = copy.deepcopy(items)
for r, arm, _ in x:
    if arm == "new":
        r["protocol"]["sampler"] = "greedy, reasoning_effort none sent"
        r["protocol"]["prompt_tokens"] = r["runs"][0]["prompt_tokens"] = 58476
mx = cm.merge(x, "ABBA", allow_diff=("protocol.sampler", "protocol.prompt_tokens"))
check(mx["protocol"]["sampler"].startswith("by arm: old: ") and "new: greedy, reasoning_effort none sent" in mx["protocol"]["sampler"]
      and mx["protocol"]["prompt_tokens"] == "not recorded" and any(n.startswith("protocol differs by arm (declared): prompt_tokens") for n in mx["notes"])
      and not rr.validate(mx, rr.load_schema()), "a declared difference is said per arm in the protocol and the notes, and validates")
# a replay (conversation script): the model's own answers feed the next turn, so the prompt count may differ a little inside one arm, only when a tolerance is declared
def _replay(x, a, b, kind="conversation script, seed 42"):
    for r, arm, _ in x:
        r["protocol"]["prompt_set"] = kind
        n = b if r is x[2][0] else a          # one run of arm "new" differs, every other run has a
        r["protocol"]["prompt_tokens"] = r["runs"][0]["prompt_tokens"] = n
    return x
# an int count and "not recorded" inside one arm is a ValueError (not a TypeError), at tolerance 0 and at 1 %
for tol in (0.0, 1.0):
    y = _replay(copy.deepcopy(items), 61314, 61314)
    y[2][0]["protocol"]["prompt_tokens"] = "not recorded"
    y[2][0]["runs"][0].pop("prompt_tokens", None)
    try:
        cm.merge(y, "ABBA", replay_tol_pct=tol)
        check(False, f"an int count and 'not recorded' in one arm is refused at {tol} %")
    except ValueError:
        check(True, f"an int count and 'not recorded' in one arm is refused with a ValueError at {tol} %")
for tol in (-1.0, 2.5):
    try:
        cm.merge(_replay(copy.deepcopy(items), 61314, 61226), "ABBA", replay_tol_pct=tol)
        check(False, f"a replay tolerance of {tol} % is refused (allowed: 0 to 2)")
    except ValueError:
        check(True, f"a replay tolerance of {tol} % is refused (allowed: 0 to 2)")
# three runs of one arm: each is judged against the running spread, not against the first run only (+1 % and -1 % of the first make a 2 % spread)
y = copy.deepcopy(items)
y.insert(3, (copy.deepcopy(y[2][0]), "new", "b3"))
y[3][0]["created_utc"] = "2026-12-11 15:41"
for r, _, _ in y:
    r["protocol"]["prompt_set"] = "conversation script, seed 42"
for tol, ok in ((1.0, False), (2.0, True)):
    z = copy.deepcopy(y)
    for r, arm, src in z:
        n = {"b1": 100000, "b2": 101000, "b3": 99000}.get(src, 100000)
        r["protocol"]["prompt_tokens"] = r["runs"][0]["prompt_tokens"] = n
    try:
        mz = cm.merge(z, "not recorded", replay_tol_pct=tol)
        check(ok and any("99000 to 101000" in n for n in mz["notes"]), f"3 runs of an arm at {tol} % tolerance: accepted, spread 99000 to 101000 in the notes")
    except ValueError:
        check(not ok, f"3 runs of an arm at {tol} % tolerance: the 2 % spread is refused at 1 %")
for tol, kind, ok in ((0.0, "conversation script, seed 42", False), (0.1, "conversation script, seed 42", False), (1.0, "conversation script, seed 42", True),
                      (1.0, "fixed prompt file", False)):
    y = _replay(copy.deepcopy(items), 61314, 61226, kind)
    try:
        my = cm.merge(y, "ABBA", replay_tol_pct=tol)
        good = ok and my["protocol"]["prompt_tokens"] == "not recorded" and [r["prompt_tokens"] for r in my["runs"] if r["arm"] == "new"] == [61314, 61226] \
            and any("61226 to 61314 (0.14 %" in n and "replay tolerance of 1 %" in n for n in my["notes"]) and not rr.validate(my, rr.load_schema())
        check(good if ok else False, f"replay tolerance {tol} % on {kind!r}: 0.14 % inside an arm {'accepted, said in the notes, each run keeps its count' if ok else 'accepted'}")
    except ValueError as e:
        check(not ok, f"replay tolerance {tol} % on {kind!r}: 0.14 % inside an arm refused ({str(e)[:60]})")
y = _replay(copy.deepcopy(items), 61314, 60000)           # 2.1 % is over a 1 % tolerance
try:
    cm.merge(y, "ABBA", replay_tol_pct=1.0)
    check(False, "a 2.1 % difference inside an arm is refused at 1 % tolerance")
except ValueError:
    check(True, "a 2.1 % difference inside an arm is refused at 1 % tolerance")
for order, seq, ok in (("ABBA", (0, 3, 1, 2), False), ("single", (0, 1, 2, 3), False), ("not recorded", (0, 3, 1, 2), True), ("ABBA", (0, 1, 2, 3), True)):
    x = [copy.deepcopy(items[i]) for i in seq]
    try:
        cm.merge(x, order)
        check(ok, f"order {order} with arms {' '.join(a for _, a, _ in x)}: {'accepted' if ok else 'refused'}")
    except ValueError:
        check(not ok, f"order {order} with arms {' '.join(a for _, a, _ in x)}: {'accepted' if ok else 'refused'}")
# Codex 11c56798 H2: a run's own settings and prompt count against its record, and every non-plan setting across arms
def _set_both(x, i, k, v):
    x[i][0]["settings"][k] = v
    x[i][0]["runs"][0]["settings"][k] = v
for what, edit in (("MTP on in one run (record and run)", lambda x: _set_both(x, 2, "mtp", "yes")),
                   ("a run's own context 8192 inside a 64k record", lambda x: x[2][0]["runs"][0]["settings"].__setitem__("ctx", 8192)),
                   ("a run's own prompt count 77", lambda x: (x[1][0]["protocol"].__setitem__("prompt_tokens", 58476), x[1][0]["runs"][0].__setitem__("prompt_tokens", 77))),
                   ("another batch size", lambda x: _set_both(x, 1, "batch", 512)),
                   ("another thread count", lambda x: _set_both(x, 3, "threads", 8)),
                   ("the same B record given twice", lambda x: x.__setitem__(2, (copy.deepcopy(x[1][0]), "new", "b1-again"))),
                   ("the runs given in reverse (ABBA labels, wrong time order)", lambda x: x.reverse()),
                   ("two runs with the same start minute", lambda x: x[2][0].__setitem__("created_utc", x[1][0]["created_utc"])),
                   ("a record without created_utc under ABBA", lambda x: x[0][0].pop("created_utc"))):
    x = copy.deepcopy(items)
    edit(x)
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError as e:
        check(True, f"refuses {what} ({str(e)[:70]})")
x = copy.deepcopy(items)
_set_both(x, 1, "ubatch", 1024); _set_both(x, 2, "n_cpu_moe", 3)
check(cm.merge(x, "ABBA")["runs"][2]["arm"] == "new", "plan fields (-ub, CPU expert layers) may differ between runs")
x = copy.deepcopy(items)
x.reverse()
check(cm.merge(x, "not recorded")["protocol"]["order"] == "not recorded", "--order 'not recorded' does not check time order")
# M2: a text hash that is the prompt's hash is not an answer hash
check(all(r["text_sha256"] == "not recorded" for r in m["runs"]) and m["outputs"]["text_sha256_by_arm"]["old"] == ["not recorded", "not recorded"], "the prompt's hash in text_sha256 becomes 'not recorded'")
y = copy.deepcopy(items)
y[0][0]["runs"][0]["text_sha256"] = "abcdef0123456789"
check(cm.merge(y, "ABBA")["runs"][0]["text_sha256"] == "abcdef0123456789", "a real answer hash is kept")
two = copy.deepcopy(items)
two[1][0]["runs"].append(copy.deepcopy(two[1][0]["runs"][0]))
try:
    cm.merge(two, "ABBA")
    check(False, "refuses a record with two runs")
except ValueError:
    check(True, "refuses a record with two runs")

with tempfile.TemporaryDirectory() as t:     # the command line end to end
    paths = []
    for i, (rec, arm, _) in enumerate(items):
        p = os.path.join(t, f"r{i}.json")
        json.dump(rec, open(p, "w"))
        paths += ["--run", f"{p}:{arm}"]
    out = os.path.join(t, "m.json")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "ABBA", "--out", out] + paths, capture_output=True, text=True)
    mo = json.load(open(out))
    check(r.returncode == 0 and mo["protocol"]["arms"] == ["old", "new"], "the command writes the merged record")
    check(not any(t in n for n in mo["notes"]) and any(os.path.basename(t) + "/r0.json" in n for n in mo["notes"]), "notes name a run by its last path parts, not the full folder")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "sideways", "--out", out] + paths, capture_output=True, text=True)
    check(r.returncode == 2 and "invalid choice" in r.stderr, "an order the schema does not know is refused")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "not paired", "--out", out] + paths, capture_output=True, text=True)
    check(r.returncode == 2, "'not paired' is refused (not a schema value)")
    hd = os.path.join(t, "home", "jane doe")       # a record right under a user folder: the label names no one
    os.makedirs(hd)
    p0 = os.path.join(hd, "r0.json")
    json.dump(items[0][0], open(p0, "w"))
    lp = [a.replace(os.path.join(t, "r0.json"), p0) for a in paths]
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "ABBA", "--out", out] + lp, capture_output=True, text=True)
    mo = json.dumps(json.load(open(out)))
    check(r.returncode == 0 and "jane" not in mo and "home/<user>/r0.json" in mo, f"a source under /home/NAME is labelled home/<user>/... ({r.stderr.strip()[:120]})")

# the booked claim gives the README's figures
claims = cl.load_claims()
st, _ = cl.compute_status(claims, runs)
c = claims["v0310-inkling-mini-64k"]
check(st["v0310-inkling-mini-64k"][0] in ("current", "stale"), "claim v0310-inkling-mini-64k loads (current now; stale after a version bump, as it should)")
vals = {(x["arm"], x["metric"]): cl.fmt(x["metric"], cl.arm_stats(runs[x["run"]], x["arm"], x["metric"])[0]) for x in c["cells"]}
check(vals == {("v0.3.9.2", "prompt_tps"): "305.1", ("v0.3.9.2", "decode_tps"): "35.53", ("v0.3.10-rc-2ba11ca9", "prompt_tps"): "775.1", ("v0.3.10-rc-2ba11ca9", "decode_tps"): "36.01"},
      f"the claim's means are the figures shown (305 -> 775, 35.5 -> 36.0): {vals}")
rd = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
import re as _re
_rids = _re.findall(r"claim:([A-Za-z0-9_.-]+)", rd)
check(len(_rids) >= 2 and all(i in st and st[i][0] == "current" for i in _rids), f"every claim id on README is a booked claim that is current for this version, so none is stale: {[(i, st.get(i, ('missing',))[0]) for i in _rids]}")
print("chainkit_merge_runs_test: " + ("all passed" if not fails else f"{fails} failed"))
sys.exit(1 if fails else 0)
# ==== end: chainkit_merge_runs_test ====

# ==== case: shard_list_one_place_test ====
#!/usr/bin/env python3
"""LAUNCHER-1984 F1 (main's decision, critic d74a75ab c): the list of parts of a split model is built in ONE place (planner/gguf_plan.py shards / shards_found /
missing_parts; Rust mc-gguf the same). The check is by pattern, over every code file (Python, Rust, C++, shell, PowerShell, batch): a line that GLOBS or FORMATS a part
name ("-{i:05d}-of-{n}", "-%05d-of-%05d", "-?????-of-", "-*-of-", "-[0-9]..-of-", "-$i-of-") must be on this list by file and by a text of the line, with its reason. A new
builder, or a new line in an old file, fails here: use gguf_plan.shards / shards_found (Rust: mc_gguf::shards / shards_found) or add the line with its reason."""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# (file, text the hit line contains): why it is allowed. An empty text would pass the whole file: it is refused below.
ALLOW = {
    ("planner/gguf_plan.py", "-{i:0{len(m.group(2))}d}-of-{m.group(3)}"): "the one place: _split_parts builds the names of the parts (shards, shards_found and missing_parts take them; plan.py too, LAUNCHER-2023)",
    ("rust/moe-cache-cli/crates/mc-gguf/src/lib.rs", "-{i:0w$}-of-{total}.gguf"): "the one place in Rust: split_parts builds the names of the parts (mc-plan's plan twin takes them, LAUNCHER-2023)",
    ("rust/moe-cache-cli/crates/mc-gguf/src/lib.rs", "-of-{total}.gguf"): "the same split_parts line (its tail)",
    ("bin/mcmod_pick_find.py", "-{i:05d}-of-{n:05d}"): "picker listing: counts the parts present of the total and shows 'incomplete'",
    ("bin/mcmod_pick_find.py", "-00001-of-{mm.group(2)}"): "picker listing: the first part's path, to judge a set once",
    ("bin/moe_cache_probe.py", "-?????-of-"): "probe cache key: the signatures of the parts that exist",
    ("src/mc_state.inl", "-%05d-of-%05d.gguf"): "the plugin opens every part and stops with 'cannot read <part>' on a missing one",
    ("src/mc_state.inl", "\"-%d-of-%d.gguf\""): "reads the index and count out of the name (the lines below build the parts: see the entry above)",
    ("tools/expert_mix.py", "-{i:05d}-of-{n:05d}"): "checks every part itself and refuses with its own message",
    ("tools/expert_mix.py", "NAME-00001-of-{n:05d}"): "the text of its refusal message, not a list",
    ("tools/quality_gate.py", "-%05d-of-%s.gguf"): "the gate hashes and opens every part: a missing part fails on open (no silent fallback)",
    ("bin/mcmod_pick_find.py", "...-0000k-of-0000n.gguf"): "a docstring that names the shape (not code)",
    ("bin/moe_cache_probe.py", "(name-0000N-of-0000M.gguf)"): "a docstring that names the shape (not code)",
    ("rust/moe-cache-cli/crates/mc-gguf/src/lib.rs", 'format!("m-{i}-of-10.gguf")'): "unit test shards_unpadded_widths: the fixture's file names (LAUNCHER-2023)",
    ("rust/moe-cache-cli/crates/mc-gguf/src/lib.rs", 'format!("h-{i:02}-of-100.gguf")'): "unit test shards_unpadded_widths: the fixture's file names (LAUNCHER-2023)",
    ("rust/moe-cache-cli/crates/mc-gguf/src/lib.rs", 'format!("z-{i}-of-30.gguf")'): "unit test shards_unpadded_widths: the missing names of the 20-name line (LAUNCHER-2023)",
    ("tools/expert_mix.py", "(NAME-00001-of-0000N.gguf)"): "a docstring that names the shape (not code)",
    ("tools/quality_gate.py", "(-00001-of-0000N)"): "a docstring that names the shape (not code)",
    ("tools/agent_bench_pair.sh", "-*-of-"): "bench helper: lists the parts to copy; the launcher run it starts refuses a gap",
    ("tools/conversation_bench_pair.sh", "-*-of-"): "bench helper: lists the parts to copy; the launcher run it starts refuses a gap",
}
EXT = (".py", ".rs", ".cpp", ".cc", ".c", ".h", ".hpp", ".inl", ".sh", ".ps1", ".bat", ".cmd")
SKIP = ("tests/", "third_party/", "archive/", "benchmarks/", "patches/", "docs/")
BRACE = r"\{(?:[^{}]|\{[^{}]*\})*\}"           # a {...} with one level of {...} inside: "{i:0{len(m[1])}d}"
BUILD = re.compile(r"(" + BRACE + r"|%0?\d*[ds]|\?{2,}|\*|\[0-9\]|0000[Nk?]|\$\{?\w+\}?)-of-|-of-(\{|%|\*|\[0-9\]|\$|\?|0000[Nk?])|-of-[\"'`]?\s*(\+|$)")
def builds(line):
    """True when a line of code globs or formats a part name (a regex that only PARSES a name, "-(\\d{5})-of-(\\d{5})", is not one)."""
    t = line.strip()
    return "-of-" in line and not t.startswith(("#", "//", "*", "///", "//!")) and "mixture-of-experts" not in line and bool(BUILD.search(line)) \
        and not re.search(r"\\d\{\d+\}-of-|\[0-9\]\{\d+\}-of-", line.replace("{%d}", "{5}")) or bool(re.search(r"\[0-9\]\{%d\}\)-of-%s", line))
# probes: the pattern itself is tested, so a loosened one fails here and not silently in the repo
for line, want in (('p = f"{base}-{i:05d}-of-{n:05d}.gguf"', True), ('s = "%s-%05d-of-%05d.gguf" % (a, i, n)', True), ('glob.glob(x + "-?????-of-" + n + ".gguf")', True),
                   ('glob.glob(x + "-????-of-" + n)', True), ('name = "m-0000N-of-0000M.gguf"', True), ('ls m-0000?-of-0000?.gguf', True),
                   ('f"{a}-{i:0{len(w)}d}-of-"', True), ('x = f"{a}-{i:0{len(w)}d}-of-" + t', True), ('names = [stem + "-of-"', True), ('x = p + "-*-of-" + n', True),
                   ('m = re.search(r"-(\\d{5})-of-(\\d{5})\\.gguf$", p)', False), ('# f"{a}-{i:05d}-of-{n}"', False), ('"a mixture-of-experts model"', False),
                   ('m = re.match(r"(.*)-([0-9]+)-of-([0-9]+)\\.gguf$", path)', False)):
    check(builds(line) == want, f"pattern probe: {line!r} {'is' if want else 'is not'} a builder")
check(all(at for (_f, at) in ALLOW), "no list entry has an empty text (that would pass a whole file)")
files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).split("\n")
hits = []
for f in files:
    if not f.endswith(EXT) or f.startswith(SKIP):
        continue
    try:
        lines = open(os.path.join(ROOT, f), encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        continue
    for n, l in enumerate(lines, 1):
        if builds(l):
            hits.append((f, n, l))
unlisted = [(f, n) for f, n, l in hits if not any(f == af and at in l for (af, at) in ALLOW)]
check(not unlisted, f"every line that globs or formats a part name is on the list ({unlisted}): use gguf_plan.shards / shards_found, or add the line with its reason")
used = {(af, at) for (af, at) in ALLOW if any(f == af and at in l for f, n, l in hits)}
check(used == set(ALLOW), f"every list entry still matches a line (remove the stale ones: {sorted(set(ALLOW) - used)})")
sys.exit(1 if fails else 0)

# ==== end: shard_list_one_place_test ====
# ==== case: drafting_claims_label_test ====
#!/usr/bin/env python3
"""Rule 2 (owner 12-21, 12-22): every public speed number says "drafting off"; the only exception is GLM-5.3-Flash, published with MTP on and
labelled "MTP on". `bench-record lint` (bin/moe_cache_claims.py) checks the label on the line, its table header or its heading; the claim behind
the line records its setting (`drafting:` front matter) and its runs must not say MTP was on; README says drafting adds more on top.
Standard library only.   python3 tests/drafting_claims_label_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache_claims as m

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

CLAIMS = {"q": {"id": "q", "title": "Qwen3.6-35B-A3B at 64k", "runs": ["r1"], "drafting": "off"},
          "g": {"id": "g", "title": "GLM-5.3-Flash at 64k", "runs": ["r2"], "drafting": "mtp on"},
          "n": {"id": "n", "title": "Qwen3.6-35B-A3B, no field", "runs": ["r1"]},
          "w": {"id": "w", "title": "Qwen3.6-35B-A3B, wrong runs", "runs": ["r3"], "drafting": "off"},
          "gq": {"id": "gq", "title": "Qwen3.6-35B-A3B", "runs": ["r1"], "drafting": "mtp on"}}
STATUS = {k: ("current", "") for k in CLAIMS}
RUNS = {"r1": {"settings": {"mtp": "no"}}, "r2": {"settings": {"mtp": "yes"}}, "r3": {"settings": {"mtp": "yes"}}}


def lint(text, name="results.md", claims=CLAIMS):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name)
        open(p, "w", encoding="utf-8").write(text)
        return m.lint_file(p, claims, {k: ("current", "") for k in claims}, runs=RUNS)[0]


def kinds(probs):
    return [(n, k) for n, k, _ in probs]


# the line itself
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:q -->\n")) == [], "a labelled line with a labelled claim passes")
check(kinds(lint("decode 36.0 tok/s <!-- claim:q -->\n")) == [(1, "no drafting label")], "a speed line without the label fails")
check(kinds(lint("prompts 2.5× faster <!-- claim:q -->\n")) == [(1, "no drafting label")], "a ratio (2.5×) is a speed number too")
check(kinds(lint("prompts +12 % <!-- claim:q -->\n")) == [(1, "no drafting label")], "a percent is a speed number too")
# the table header and the heading carry it for their lines
check(kinds(lint("| | A | B (drafting off) |\n|---|---|---|\n| decode | 35.5 tok/s | 36.0 tok/s <!-- claim:q --> |\n")) == [], "the table's header row carries the label")
check(kinds(lint("## Speeds on our test PC, drafting off\n\nSome words.\n\ndecode 36.0 tok/s <!-- claim:q -->\n")) == [], "the nearest heading carries the label")
check(kinds(lint("## Speeds, drafting off\n\n## Other\n\ndecode 36.0 tok/s <!-- claim:q -->\n")) == [(5, "no drafting label")], "a heading further up does not carry it past a newer heading")
check(kinds(lint("| decode (drafting off) |\n|---|\n| 1 |\n\nAfter the table: 36.0 tok/s <!-- claim:q -->\n")) == [(5, "no drafting label")], "a table header does not carry past its table")
check(kinds(lint("<table>\n<tr><th>arm</th><th>decode, drafting off</th></tr>\n<tr><td>B</td><td>36.0 tok/s</td></tr><!-- claim:q -->\n</table>\n", "card.html")) == [],
      "HTML: the first <tr> of the table carries the label")
# GLM-5.3-Flash: MTP on, and only there
check(kinds(lint("GLM-5.3-Flash decode 52 tok/s, MTP on <!-- claim:g -->\n")) == [], "GLM-5.3-Flash with \"MTP on\" passes")
check(kinds(lint("GLM-5.3-Flash decode 52 tok/s, drafting off <!-- claim:g -->\n")) == [(1, "no drafting label")], "GLM-5.3-Flash needs \"MTP on\", not \"drafting off\"")
check(kinds(lint("decode 52 tok/s, MTP on <!-- claim:g -->\n")) == [], "the claim's title names GLM-5.3-Flash: the line may leave the model out")
check(kinds(lint("Qwen decode 36 tok/s, MTP on <!-- claim:q -->\n")) == [(1, "no drafting label")], "\"MTP on\" on a number that is not GLM-5.3-Flash fails")
# the claim behind the line
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:n -->\n")) == [(1, "claim drafting")], "a cited claim with no drafting field fails")
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:w -->\n")) == [(1, "claim drafting")], "a claim that says drafting off while its run records mtp yes fails")
check(kinds(lint("decode 36.0 tok/s, MTP on <!-- claim:gq -->\n")) == [(1, "no drafting label"), (1, "claim drafting")], "a non-GLM claim with drafting mtp on fails")
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:n -->\nprefill 775 tok/s, drafting off <!-- claim:n -->\n")) == [(1, "claim drafting")],
      "a claim's own problem is reported once per file")
check(m.claim_drafting_problem(CLAIMS["q"], RUNS) is None and m.claim_drafting_problem(CLAIMS["g"], RUNS) is None, "claim check: the two good claims pass")
# README's line that drafting adds more on top
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [(0, "no drafting line")], "README with speeds and no 'drafting adds more' line fails")
check(kinds(lint("Drafting is on for users and adds more on top.\n\ndecode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [], "README with that line passes")
check(kinds(lint("No speed here.\n", "README.md")) == [], "README without speed numbers needs no such line")
# critic 0d3ff60e round 1
check(kinds(lint("<table>\n<tr><th>arm</th><th>decode, drafting off</th></tr>\n<tr>\n<td>B</td><td>36.0 tok/s</td><!-- claim:q -->\n</tr>\n<tr>\n<td>C</td><td>37.0 tok/s</td><!-- claim:q -->\n</tr>\n</table>\n", "card.html")) == [],
      "F7: a multi-line HTML table keeps its header label for every row")
check(kinds(lint("Note: drafting stays off in tests; turn it on for more.\n\ndecode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [(0, "no drafting line")],
      "F8a: a sentence that only mentions drafting and 'more' is not the drafting line")
check(kinds(lint("Drafting is on by default and adds about a third on top of these numbers.\n\ndecode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [],
      "F8a: 'on by default ... on top' is the drafting line")
check(kinds(lint("+20 % less memory <!-- claim:q -->\n")) == [], "F8b: a percent with no speed word is not a speed number")
check(kinds(lint("| model | memory |\n|---|---|\n| Qwen | -12 % <!-- claim:q --> |\n")) == [], "F8b: ...also in a table with no speed word")
check(kinds(lint("| model | decode |\n|---|---|\n| Qwen | +12 % <!-- claim:q --> |\n")) == [(3, "no drafting label")], "F8b: a percent under a speed header is a speed number")
check(kinds(lint("## Qwen3.6-35B-A3B and GLM-5.3-Flash\n\nQwen3.6-35B-A3B decode 36 tok/s, drafting off <!-- claim:q -->\nGLM-5.3-Flash decode 52 tok/s, MTP on <!-- claim:g -->\n")) == [],
      "F8c: under a heading naming both, each line is judged by the model it names")
check(kinds(lint("## GLM-5.3-Flash\n\ndecode 52 tok/s, MTP on <!-- claim:g -->\n")) == [], "F8c: a line naming no model still takes GLM-5.3-Flash from its heading")
RUNS.update({"r4": {"settings": {"mtp": "on in the mtp arm only (--mtp)"}}, "r5": {"settings": {"mtp": "not recorded"}}, "r6": {"settings": {"mtp": "no"}}})
for cid, rid, want, what in (("a4", "r4", False, "F9: a run with an MTP arm cannot back a drafting-off claim"),
                             ("a5", "r5", False, "F9: a run that did not record MTP cannot back a drafting claim"),
                             ("a6", "r6", True, "F9: a run with mtp no backs a drafting-off claim")):
    _c = {"id": cid, "title": "Qwen3.6-35B-A3B", "runs": [rid], "drafting": "off"}
    check((m.claim_drafting_problem(_c, RUNS) is None) == want, what + f" ({m.claim_drafting_problem(_c, RUNS)})")
check(m.claim_drafting_problem({"id": "g6", "title": "GLM-5.3-Flash", "runs": ["r6"], "drafting": "mtp on"}, RUNS) is not None, "F9: a GLM claim saying MTP on whose run says mtp no fails")
RUNS["r7"] = {"settings": {"mtp": "no", "command_line": "llama-server -m m.gguf --spec-type ngram-simple -c 65536"}}
check(m.claim_drafting_problem({"id": "a7", "title": "Qwen3.6-35B-A3B", "runs": ["r7"], "drafting": "off"}, RUNS) is not None, "a drafting-off claim whose run's command line has --spec-type ngram-simple fails")
RUNS["r8"] = {"settings": {"mtp": "no", "command_line": "llama-server -m m.gguf -c 65536 -fa on"}}
check(m.claim_drafting_problem({"id": "a8", "title": "Qwen3.6-35B-A3B", "runs": ["r8"], "drafting": "off"}, RUNS) is None, "mtp no and no --spec-type on the command line: drafting off is proven")
with tempfile.TemporaryDirectory() as _d:     # F10: set the field on an existing claim with the tool
    os.makedirs(os.path.join(_d, "claims")); os.makedirs(os.path.join(_d, "runs"))
    _src = "---\nid: \"x1\"\nruns: []\ncells: []\nvalid_moe_cache: [\"0.3.10\", \"0.3.10\"]\nvalid_llama_builds: [1, 1]\nwithdrawn: \"\"\nextra_key: 5\n---\n# Qwen3.6-35B-A3B decode\n\nbody\n"
    open(os.path.join(_d, "claims", "x1.md"), "w").write(_src)
    _rc = m.main(["--dir", _d, "claim", "set-drafting", "x1", "--drafting", "off"])
    _new = open(os.path.join(_d, "claims", "x1.md")).read()
    check(_rc == 0 and m.parse_claim(_new).get("drafting") == "off" and "extra_key: 5" in _new and _new.endswith("# Qwen3.6-35B-A3B decode\n\nbody\n"),
          "F10: claim set-drafting writes the field and keeps every other line")
    m.main(["--dir", _d, "claim", "set-drafting", "x1", "--drafting", "mtp on"])
    _new = open(os.path.join(_d, "claims", "x1.md")).read()
    check(_new.count("drafting: ") == 1 and m.parse_claim(_new).get("drafting") == "mtp on", "F10: a second set-drafting replaces the field, not a second line")
# lines that are not speeds and code are left alone
check(kinds(lint("```\ndecode 36 tok/s\n```\n")) == [], "fenced code is not public speed text")
# the claim file round trip keeps the field
c = {"id": "z", "title": "t", "statement": "s", "runs": [], "cells": [], "valid_moe_cache": ["0.3.10", "0.3.10"], "valid_llama_builds": [1, 1], "withdrawn": "", "drafting": "off"}
check(m.parse_claim(m.render_claim(c)).get("drafting") == "off", "render_claim / parse_claim keep `drafting:`")
c.pop("drafting")
check("drafting" not in m.parse_claim(m.render_claim(c)), "an old claim without the field is written as before")

print("drafting claims label test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: drafting_claims_label_test ====
