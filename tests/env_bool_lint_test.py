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
check(not problems, "no boolean MOE_CACHE_* switch in src/ bypasses src/mc_env.h")
# every ALLOW entry is still used (a stale entry would hide a new boolean read of that name)
alltext = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
for name in ALLOW:
    check(re.search(r'getenv\(\s*"' + name + r'"\s*\)', alltext) is not None, f"ALLOW entry {name} is still read in src/")

if fails:
    print(f"env_bool_lint_test: {len(fails)} failure(s)")
    sys.exit(1)
print("env_bool_lint_test: all checks passed")
