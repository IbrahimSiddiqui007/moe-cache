#!/usr/bin/env python3
"""repo_checks_test suite (14 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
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
        f.write("12.5 GB/s faster\n```\n12.5 GB/s faster\n```\n<!-- claim:x --> 30% faster\n")
    probs, shown, ok = m.lint_file(p, {"x": {"id": "x"}}, {"x": ("current", "")}, wide=True)
    check(probs == [(1, "unclaimed", "12.5 GB/s")], "lint_file wide: fenced code skipped, marker clears, unclaimed line reported")
    check(shown == 2 and ok == 1, "lint_file wide: 2 lines show numbers, 1 with a current claim")

# -- --wide file set: sorted, public only, current release notes only
import tempfile
with tempfile.TemporaryDirectory() as d:
    cl = os.path.join(d, "CHANGELOG.md")
    open(cl, "w").write("# Changelog\n## 0.3.9\n- 12 tok/s\n## 0.3.8\n- 99 tok/s\n")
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
