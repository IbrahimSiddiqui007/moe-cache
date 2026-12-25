#!/usr/bin/env python3
"""CLEANUP-1697: bin/moe_cache.py runs include files bin/mcinc_<area>.py into its own globals (one namespace). This checks the rules that keep that safe:
every include starts with its header comment and has no docstring (it would replace moe_cache's __doc__, the usage text); no include imports moe_cache, has a
__main__ block, or is imported by anything; every include is used exactly once; each file stays under its line ceiling; the spliced text compiles; with
--splice-equal OLD, the spliced text equals OLD byte for byte (a move commit is a pure move).   python3 tests/include_split_test.py [--splice-equal OLD]"""
import ast, glob, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launcher_src as L  # noqa: E402

# bin/moe_cache.py gets its 1,000-line ceiling at the last part (P7). Until then other branches keep adding lines to it, so its size is printed,
# not capped; each move commit is checked with --splice-equal instead (a pure move).
CEILING = {}
INC_MAX = 1000
# install.sh and install.ps1 search the TEXT of bin/moe_cache.py for own_cache_base (LAUNCHER-1754): it and CACHE_DIR stay in that file (K1, K2)
STAY = ("def own_cache_base(", "\nCACHE_DIR = ")
bad = []
main_text = open(os.path.join(L.BIN, "moe_cache.py"), encoding="utf-8").read()
used = [stem for _, stem in L.includes(main_text)]
files = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(L.BIN, "mcinc_*.py")))
for stem in sorted(set(used) | set(files)):
    if stem not in files:
        bad.append(f"{stem}: included but bin/{stem}.py is missing")
        continue
    if used.count(stem) != 1:
        bad.append(f"{stem}: included {used.count(stem)} times (must be once)")
    src = open(os.path.join(L.BIN, stem + ".py"), encoding="utf-8").read()
    n = src.count("\n")
    if n > INC_MAX:
        bad.append(f"{stem}: {n} lines (ceiling {INC_MAX})")
    if not L.HEADER_RE.match(src.split("\n", 1)[0]):
        bad.append(f"{stem}: first line is not the '# {stem}: part of bin/moe_cache.py' header")
    tree = ast.parse(src, stem)
    if ast.get_docstring(tree, clean=False) is not None:
        bad.append(f"{stem}: starts with a docstring (it would replace moe_cache.__doc__, the usage text); use # comments")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(x == "moe_cache" or x.startswith("mcinc_") for x in names):
                bad.append(f"{stem}:{node.lineno}: imports {names} (an include runs inside moe_cache; it never imports it)")
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "__name__":
            bad.append(f"{stem}:{node.lineno}: tests __name__ (an include has no __main__ block)")
imp = re.compile(r"^\s*(?:import|from)\s+(mcinc_\w+)|import_module\(\s*['\"](mcinc_\w+)", re.M)
for p in glob.glob(os.path.join(L.HERE, "bin", "*.py")) + glob.glob(os.path.join(L.HERE, "tests", "*.py")) + glob.glob(os.path.join(L.HERE, "tools", "*.py")):
    for m in imp.finditer(open(p, encoding="utf-8").read()):
        bad.append(f"{os.path.relpath(p, L.HERE)}: imports {m.group(1) or m.group(2)} (include files are never imported)")
# a test that reads bin/moe_cache.py as text misses every line moved into an include: it reads launcher_src.read_launcher_src() instead
# (the spliced text). Writing a fake moe_cache.py, or running it, is fine; only a read of the file's text is caught.
rd = re.compile(r"""open\([^\n]*["']moe_cache\.py["']\)[^\n]*\)?\s*\.read\(|["']moe_cache\.py["']\)\s*\.read_text\(|open\(\s*(?:MC|MC_PY|LAUNCHER)\s*[,)][^\n]*\.read\(""")
for p in glob.glob(os.path.join(L.HERE, "tests", "*.py")) + glob.glob(os.path.join(L.HERE, "tools", "*.py")):
    if os.path.basename(p) in ("launcher_src.py", "include_split_test.py"):
        continue
    for n, line in enumerate(open(p, encoding="utf-8"), 1):
        if rd.search(line) and not re.search(r"""["']w["']""", line):
            bad.append(f"{os.path.relpath(p, L.HERE)}:{n}: reads bin/moe_cache.py as text; use launcher_src.read_launcher_src() (CLEANUP-1697)")
for rel, cap in CEILING.items():
    n = open(os.path.join(L.HERE, rel), encoding="utf-8").read().count("\n")
    if n > cap:
        bad.append(f"{rel}: {n} lines, over its ceiling {cap} (the ceiling only goes down)")
for m in STAY:
    if m not in main_text:
        bad.append(f"bin/moe_cache.py: {m.strip()!r} is not in the file itself (it must not move to an include: LAUNCHER-1754, plan K1/K2)")
whole = L.splice(main_text)
compile(whole, "bin/moe_cache.py (spliced)", "exec")
if "--splice-equal" in sys.argv:
    old = open(sys.argv[sys.argv.index("--splice-equal") + 1], encoding="utf-8").read()
    if whole != old:
        a, b = old.split("\n"), whole.split("\n")
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        bad.append(f"splice differs from {sys.argv[sys.argv.index('--splice-equal') + 1]} at line {i + 1}: {a[i:i + 1]} vs {b[i:i + 1]}")
for b in bad:
    print("FAIL", b)
print(f"include_split_test: {len(files)} include files, {len(used)} include lines, bin/moe_cache.py {main_text.count(chr(10))} lines, {len(bad)} problem(s)")
sys.exit(1 if bad else 0)
