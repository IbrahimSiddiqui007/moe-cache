#!/usr/bin/env python3
"""CLEANUP-1697: bin/moe_cache.py runs include files bin/mcinc_<area>.py into its own globals (one namespace). This checks the rules that keep that safe:
every include starts with its header comment and has no docstring (it would replace moe_cache's __doc__, the usage text); no include imports moe_cache, has a
__main__ block, or is imported by anything; every include is used exactly once; each file stays under its line ceiling; the spliced text compiles; with
--splice-equal OLD, the spliced text equals OLD byte for byte (a move commit is a pure move).   python3 tests/include_split_test.py [--splice-equal OLD]"""
import ast, glob, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launcher_src as L  # noqa: E402

# bin/moe_cache.py keeps under 1,000 lines (CLEANUP-1697 P7): new launcher code goes into an include file (bin/mcinc_<area>.py) or a split
# module, never back into moe_cache.py; each move commit is checked with --splice-equal (a pure move).
CEILING = {"bin/moe_cache.py": 1000}
INC_MAX = 1000
# install.sh and install.ps1 search the TEXT of bin/moe_cache.py for own_cache_base (LAUNCHER-1754): it and CACHE_DIR stay in that file (K1, K2).
# VERSION's line is read as text by bin/moe_cache_claims.py, release.yml, tools/set_version.sh and its test (critic F2 on 015ca60f)
STAY = ("def own_cache_base(", "\nCACHE_DIR = ", "\nVERSION = ")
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
# (the spliced text). Writing a fake moe_cache.py, or running it, is fine; only opening the file for reading (open(...) in a read mode, or
# .read_text()/.read_bytes()/.open() on a path) is caught, on one line or spread over several (critic F2 on 015ca60f: mc.__file__, a with-block).
# Known limit (critic compact-1 N1 on 7114acd8): a path kept in a variable with another name than MC/MC_PY/LAUNCHER/MOE_CACHE_PY is not
# followed; no test does that today. A new test reads the launcher through tests/launcher_src.py.
LREF = re.compile(r"""moe_cache\.py["']|\b(?:mc|_mc|moe_cache|MC_MOD)\.__file__\b|^(?:MC|MC_PY|LAUNCHER|MOE_CACHE_PY)$""")
# CLEANUP-1709: a split module (bin/moe_cache_<mod>.py with mcmod_ includes) read as text misses its moved lines too: launcher_src.read_module_src(mod)
SPLIT_MODS = L.split_modules()
if SPLIT_MODS:
    LREF = re.compile(LREF.pattern + "|" + "|".join(re.escape(m) + r"""\.py["']""" for m in SPLIT_MODS))


def _unwrap(e):
    """Path(X), pathlib.Path(X), str(X), os.fspath(X) -> X (the path expression the read is on)."""
    while isinstance(e, ast.Call) and e.args and (isinstance(e.func, ast.Name) and e.func.id in ("Path", "PurePath", "str")
                                                  or isinstance(e.func, ast.Attribute) and e.func.attr in ("Path", "PurePath", "fspath")):
        e = e.args[0]
    return e


def _loop_names(tree, src):
    """For each call node: the names bound by an enclosing for loop or comprehension whose iterable names the launcher, e.g.
    `for n in ("moe_cache.py", "x.py"): open(join(HERE, "bin", n))` (CLEANUP-1697 P5: lau1765_stop_test and ngram_default_test read moe_cache.py
    through such a loop and missed the moved lines). Only enclosing loops count, so a later loop that reuses the name is not flagged."""
    out = {}
    def visit(node, bound):
        gens = node.generators if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)) else [node] if isinstance(node, (ast.For, ast.AsyncFor)) else []
        add = set()
        for g in gens:
            if LREF.search(ast.get_source_segment(src, g.iter) or ""):
                add.update(t.id for t in ast.walk(g.target) if isinstance(t, ast.Name))
        bound = bound | add
        if isinstance(node, ast.Call):
            out[id(node)] = bound
        for c in ast.iter_child_nodes(node):
            visit(c, bound)
    visit(tree, frozenset())
    return out


def _is_read(node):
    f = node.func
    return (isinstance(f, ast.Name) and f.id in ("open", "io_open") or isinstance(f, ast.Attribute) and f.attr == "open" and isinstance(f.value, ast.Name)
            and f.value.id in ("io", "codecs") or isinstance(f, ast.Attribute) and f.attr in ("read_text", "read_bytes"))


def _reader_funcs(tree):
    """Names of the file's own functions that read a file, e.g. slow_path_test's joined(*patterns) (CLEANUP-1697 P6: it read moe_cache.py
    through such a helper and missed the moved lines); a call of one with the launcher's path is a read of the launcher."""
    return {d.name for d in ast.walk(tree) if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(isinstance(c, ast.Call) and _is_read(c) for c in ast.walk(d))}


def _reads_launcher(tree, src):
    loops = _loop_names(tree, src)
    readers = _reader_funcs(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in readers:
            if any(LREF.search(ast.get_source_segment(src, a) or "") for a in node.args):
                yield node.lineno
            continue
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id in ("open", "io_open") or isinstance(f, ast.Attribute) and f.attr == "open" and isinstance(f.value, ast.Name) and f.value.id in ("io", "codecs"):
            if not node.args:
                continue
            mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"), None)
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and any(c in mode.value for c in "wax"):
                continue
            arg = ast.get_source_segment(src, _unwrap(node.args[0])) or ""
        elif isinstance(f, ast.Attribute) and f.attr in ("read_text", "read_bytes", "open"):      # pathlib: Path(...).read_text() / .open()
            if f.attr == "open" and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and any(c in a.value for c in "wax") for a in node.args):
                continue
            arg = ast.get_source_segment(src, _unwrap(f.value)) or ""
        else:
            continue
        loopn = loops.get(id(node), ())
        try:
            names = {t.id for t in ast.walk(ast.parse(arg.strip() or "0", mode="eval")) if isinstance(t, ast.Name)}
        except SyntaxError:
            names = set()
        if LREF.search(arg.strip()) or names & set(loopn):
            yield node.lineno


for p in glob.glob(os.path.join(L.HERE, "tests", "*.py")) + glob.glob(os.path.join(L.HERE, "tools", "*.py")):
    if os.path.basename(p) in ("launcher_src.py", "include_split_test.py"):
        continue
    src = open(p, encoding="utf-8").read()
    try:
        tree = ast.parse(src, p)
    except SyntaxError:
        continue
    for n in sorted(set(_reads_launcher(tree, src))):
        bad.append(f"{os.path.relpath(p, L.HERE)}:{n}: reads bin/moe_cache.py (or a split module) as text; use launcher_src.read_launcher_src() or read_module_src(mod) (CLEANUP-1697, CLEANUP-1709)")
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
# a launcher started through a FILE symlink (critic F1 on 015ca60f): its includes are found next to the real file. A copy of bin/ gets one demo
# include; the copy runs --version through a symlink in another folder.
if os.name != "nt" and "--no-symlink" not in sys.argv:
    import shutil, subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        b2 = os.path.join(td, "bin")
        os.makedirs(b2)
        for q in glob.glob(os.path.join(L.BIN, "*.py")):
            shutil.copy(q, b2)
        mcp = os.path.join(b2, "moe_cache.py")
        t = open(mcp, encoding="utf-8").read()
        k = t.index("\n_INC_DIR = ") + 1
        k = t.index("\n", k) + 1
        t = t[:k] + 'exec(_code_of(os.path.join(_INC_DIR, "mcinc_demo.py"), "mcinc_demo"), globals())\n' + t[k:]
        open(mcp, "w", encoding="utf-8").write(t)
        open(os.path.join(b2, "mcinc_demo.py"), "w", encoding="utf-8").write("# mcinc_demo: part of bin/moe_cache.py (test)\n_DEMO_INC = 1\n")
        os.makedirs(os.path.join(td, "x"))
        link = os.path.join(td, "x", "ml.py")
        os.symlink(mcp, link)
        r = subprocess.run([sys.executable, link, "--version"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not r.stdout.strip():
            bad.append(f"a launcher started through a file symlink with one include: rc {r.returncode}, {(r.stderr or '').strip()[-200:]!r}")
# CLEANUP-1709: a module keeps its docstring, imports, the two loader lines and its __main__ block; moe_cache_on_demand.py also keeps its last function
# on_demand() (the file ends without the two blank lines a cut needs). inspect.getsource of a CLASS defined in an include fails (OSError); functions work
# (co_filename is the include's real path), and nothing calls getsource on a class of these modules (critic N1, N4 on 495f88be).
# The split modules follow the same rules: every mcmod_ include belongs to one module (its header), is used once, stays under
# INC_MAX, has no docstring, imports neither its module nor another include, has no __main__ test; the module stays under MOD_CEILING; its spliced
# text compiles; --module-splice-equal MOD OLD checks a pure move of one module.
MOD_CEILING = 1000
mod_files = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(L.BIN, "mcmod_*.py")))
mod_used = {}
for mod in SPLIT_MODS:
    mtext = open(os.path.join(L.BIN, mod + ".py"), encoding="utf-8").read()
    stems = [st for _, st in L.module_includes(mtext)]
    for st in stems:
        mod_used.setdefault(st, []).append(mod)
    if mtext.count("\n") > MOD_CEILING:
        bad.append(f"bin/{mod}.py: {mtext.count(chr(10))} lines, over the split-module ceiling {MOD_CEILING}")
    for st in sorted(set(stems)):
        if st not in mod_files:
            bad.append(f"{st}: included by {mod} but bin/{st}.py is missing")
            continue
        src = open(os.path.join(L.BIN, st + ".py"), encoding="utf-8").read()
        if src.count("\n") > INC_MAX:
            bad.append(f"{st}: {src.count(chr(10))} lines (ceiling {INC_MAX})")
        if not re.match(r"# " + re.escape(st) + r": part of bin/" + re.escape(mod) + r"\.py", src.split("\n", 1)[0]):
            bad.append(f"{st}: first line is not the '# {st}: part of bin/{mod}.py' header")
        tree = ast.parse(src, st)
        if ast.get_docstring(tree, clean=False) is not None:
            bad.append(f"{st}: starts with a docstring (it would replace {mod}.__doc__); use # comments")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any(x == mod or x.startswith(("mcmod_", "mcinc_")) for x in names):
                    bad.append(f"{st}:{node.lineno}: imports {names} (an include runs inside {mod}; it never imports it)")
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "__name__":
                bad.append(f"{st}:{node.lineno}: tests __name__ (an include has no __main__ block)")
    compile(L.module_splice(mod, mtext), f"bin/{mod}.py (spliced)", "exec")
for st in mod_files:
    if len(mod_used.get(st, [])) != 1:
        bad.append(f"{st}: included {len(mod_used.get(st, []))} times by the split modules (must be once)")
for p in glob.glob(os.path.join(L.HERE, "bin", "*.py")) + glob.glob(os.path.join(L.HERE, "tests", "*.py")) + glob.glob(os.path.join(L.HERE, "tools", "*.py")):
    for m in re.finditer(r"^\s*(?:import|from)\s+(mcmod_\w+)|import_module\(\s*['\"](mcmod_\w+)", open(p, encoding="utf-8").read(), re.M):
        bad.append(f"{os.path.relpath(p, L.HERE)}: imports {m.group(1) or m.group(2)} (include files are never imported)")
# CLEANUP-1709: every launcher module in bin/ stays under MOD_CEILING lines. EXEMPT is for data, not code (main 12-27); PENDING lists the modules whose
# split is still to land, each with its row: the list only shrinks, and a module over the ceiling that is in neither list fails.
EXEMPT = {"moe_cache_ingest_calib": "a data file: one string constant (the imatrix calibration text), no statement to split at (main 12-27)"}
PENDING = {"moe_cache_ui": "CLEANUP-1736 (codebase-cleanup-1)", "moe_cache_bench": "CLEANUP-1736 (codebase-cleanup-1)"}
for p in sorted(glob.glob(os.path.join(L.BIN, "*.py"))):
    stem = os.path.basename(p)[:-3]
    if stem == "moe_cache" or stem.startswith(("mcinc_", "mcmod_")):
        continue      # the launcher itself and the include files have their own ceilings above
    n = open(p, encoding="utf-8").read().count("\n")
    if n > MOD_CEILING and stem not in EXEMPT and stem not in PENDING:
        bad.append(f"bin/{stem}.py: {n} lines, over the module ceiling {MOD_CEILING}: split it into include files (bin/mcmod_<mod>_<area>.py, CLEANUP-1709)")
    if stem in PENDING and n <= MOD_CEILING:
        bad.append(f"bin/{stem}.py: {n} lines, under the ceiling: take it off PENDING (the list only shrinks)")
for stem in list(EXEMPT) + list(PENDING):
    if not os.path.exists(os.path.join(L.BIN, stem + ".py")):
        bad.append(f"bin/{stem}.py is gone: take it off EXEMPT / PENDING")
# CLEANUP-1709 (critic N1 on a57ac98b): a split module that a host imports with its cwd AHEAD of bin/ (sys.path = ['', bin, ...]) still takes the
# include loader from its own folder, never a moe_cache_codecache.py planted in the cwd (an untrusted model folder can be the cwd).
import subprocess, tempfile  # noqa: E402
with tempfile.TemporaryDirectory() as _evil:
    with open(os.path.join(_evil, "moe_cache_codecache.py"), "w", encoding="utf-8") as f:
        f.write("raise SystemExit('PLANTED codecache imported')\n")
    for mod in ("moe_cache_ingest", "moe_cache_record"):
        r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = ['', %r]; import %s" % (L.BIN, mod)], cwd=_evil, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or "PLANTED" in (r.stdout + r.stderr):
            bad.append(f"bin/{mod}.py imported with the cwd ahead of bin/ took the cwd's moe_cache_codecache.py (rc {r.returncode}: {(r.stdout + r.stderr).strip()[-200:]})")
if "--module-splice-equal" in sys.argv:
    k = sys.argv.index("--module-splice-equal")
    mod, oldp = sys.argv[k + 1], sys.argv[k + 2]
    if L.module_splice(mod) != open(oldp, encoding="utf-8").read():
        bad.append(f"bin/{mod}.py spliced differs from {oldp} (not a pure move)")
for b in bad:
    print("FAIL", b)
print(f"include_split_test: {len(files)} include files, {len(used)} include lines, bin/moe_cache.py {main_text.count(chr(10))} lines; {len(SPLIT_MODS)} split modules, {len(mod_files)} module includes; {len(bad)} problem(s)")
sys.exit(1 if bad else 0)
