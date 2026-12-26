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
