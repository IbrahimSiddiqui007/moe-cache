#!/usr/bin/env python3
"""NJAE Tier-1 rename (ledger RELEASE-1853, owner E-545): the project's USER-FACING name moe-cache -> njae, text only.

  python3 tools/njae_rename.py plan  [--report FILE]    what would change (files, hits); nothing is written
  python3 tools/njae_rename.py apply                    rewrite the tree in place; refuses on main / master / experimental (--allow-protected for the final PR) and on a dirty tree
  python3 tools/njae_rename.py verify                   after apply: a second run changes nothing; every Python file still compiles
  python3 tools/njae_rename.py env-plan|env-apply|env-verify   Tier 2 (RELEASE-2063): the setting names inside Python code (syntax tree; see the section before main())

Design (plan review 2026-12-29): INTERNAL names stay (MOE_CACHE_* is the in-process name, mirrored both ways by bin/njae_env.py
and src/njae_getenv.h; file, module, folder, arm, provider and marker names are data). Only PRINTED text changes:
  * docs (*.md): every standalone `moe-cache` -> `njae`, `MOE_CACHE_X` -> `NJAE_X`, `moe-cache-server` etc -> `njae-server`, `moe_cache.py <sub>` -> `njae <sub>`
  * code: STRING LITERALS that are messages (they contain a space, or a `moe-cache:` line prefix); never a bare single-word string (a key, folder, arm or provider name)
  * Python raw strings (regexes that parse printed lines) only learn the new prefix: `moe-cache:` -> `(?:moe-cache|njae):`
KNOWN LIMIT (critic-3 / main 12-29): names inside raw regexes and other pattern strings are not followed (a positive pattern breaks CI and is fixed by hand; a NEGATIVE
check on printed text that names MOE_CACHE_X would pass without testing anything, so such checks name both spellings: tests/ grep `not in` + `MOE_CACHE_`).
Not touched: paths, URLs, identifiers, comments, json, patches/, third_party/, CHANGELOG, benchmarks/, archive/, installers (hand edits), the one MOE_CACHE_ name the patched llama-server reads (DECODE_STATS).
Tier 2 (env-*) skips the files in EXCLUDE_FILES, each for a reason that stays true: bin/njae_env.py is the library that defines both spellings (its own MOE_CACHE_/NJAE_ text is the mapping, a rewrite
would remove the fallback); bin/moe_cache_ingest_calib.py carries calibration and released-notes TEXT that is data (a changed word changes what the imatrix corpus and the notes say; decided in the
Tier-1 critic round); the tool and its test hold the names as fixtures. Whatever they read by name is the library's or their own business, not the tool's.
A refusal of env-apply has four causes, all listed by env-plan first: a producer still holding the old prefix alone, an unparseable or non-UTF-8 tracked .py, a piece of the prefix, a rewrite that would not compile.
Pieces are any string equal to a part of MOE_CACHE_ of four or more characters, or MOE: a plain "CACHE" (or "MOE_") string in a scanned file refuses the apply even when it has nothing to do with the setting names;
read the listed line, then either spell it differently or change the tool's fragment list on purpose (critic 4fba6daa).
Standard library only (python 3.12+: f-string tokens)."""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import tokenize

PROTECTED = ("main", "master", "experimental", "HEAD")
EXCLUDE_DIRS = (".git/", "third_party/", "patches/", "archive/", "benchmarks/", "dist/", "build/", "work/", "node_modules/", "rust/", "tests/agent_sessions/", "packaging/winget_manifests_old/", ".github/", "docs/releases/")
EXCLUDE_FILES = ("bin/moe_cache_ingest_calib.py", "docs/reference/models.md", "CHANGELOG.md", "LICENSE", "tools/njae_rename.py", "tests/njae_rename_test.py", "bin/njae_env.py", "src/njae_getenv.h", "tests/kl_batch_text.txt",
                 "tools/make_starter_profile.py", "docs/reference/archive-index.md")
DOC_EXT = (".md",)
PY_EXT = (".py",)
LIT_EXT = (".h", ".inl", ".cpp", ".cc", ".c", ".hpp", ".sh", ".ps1", ".js", ".html")      # quoted literals only
# the MOE_CACHE_ names the patched llama-server reads itself (patches/ are out of scope): their MOE_CACHE_ spelling stays in printed text (the patches' other switches are LLAMA_MOE_CACHE_*)
PATCH_READ = ("DECODE_STATS",)

ENV_RE = re.compile(r"(?<![A-Za-z0-9_])MOE_CACHE_(?!(?:%s)(?![A-Z0-9_]))" % "|".join(PATCH_READ))
WORD_RE = re.compile(r"(?<![\w/\\.~@:$-])moe-cache(?![\w/\\-]|\.(?:py|sh|bat|exe|cmd|ps1|zip|json|md|yml|yaml|toml|txt|log|cfg|lock|tar|gz|ico|html|js|csv)\b)")
CMD_RE = re.compile(r"(?<![\w/\\.~@:$-])moe-cache-(server|check|learn|project|diffusion|bench-report|bench|ui)(?![\w-])")
PYCMD_RE = re.compile(r"(?<![\w/\\.~@-])moe_cache\.py (?=(?:launch|server|pick|models|doctor|check|update|bench-report|bench-record|learn|project|connect|on-demand|diffusion|ingest|pack|key|room|ui|--version|--help)\b)")
PREFIX_RE = re.compile(r"(?<![\w/\\.~@-])moe-cache:")
# whole strings that are data written to a user's disk or read from old files: never rewritten
KEEP_STR = re.compile(r"# (?:>>>|<<<) moe-cache|#moe-cache-off#|command written by|INKLING-THINK|agent session \d|\.aider\.moe-cache|\.moe-cache-complete|^moe-cache (?:\{|%s|%\()|^moe-cache v?\d[\d.]*$|installed: moe-cache|picked moe-cache|moe-cache patches|model_provider = \"moe-cache|name = \"moe-cache|\"provider\": \{\"moe-cache|model_providers\.moe-cache|\\nexport MOE_CACHE_|export MOE_CACHE_\$_v=|or the old MOE_CACHE_PYTHON|set \"MOE_CACHE_PYTHON=%NJAE_PYTHON%\"|\$\{NJAE_PYTHON:-\$\{MOE_CACHE_PYTHON|\| moe-cache \||moe-cache (?:decode tok/s|hit rate %)|env MOE_CACHE_STATS_SIGNAL=1|ENVV\+=\(MOE_CACHE_SIZE_GIB|moe-cache patch 0093|read from MOE_CACHE_API_KEY|run \d/4: moe-cache|^moe-cache --fast$|MOE_CACHE_TEST_[A-Z_]+=\d|^njae: WARNING: your MOE_CACHE_$|Set\(\['moe-cache'\]\)|^moe-cache on-demand\.lnk$|^moe-cache: hand-over: cap")


def git(root, *args, check=True):
    r = subprocess.run(["git", "-C", root] + list(args), capture_output=True, text=True, errors="replace")
    if check and r.returncode != 0:
        raise SystemExit("git %s failed: %s" % (" ".join(args), (r.stderr or r.stdout).strip()[:300]))
    return r.stdout


def excluded(path):
    return path in EXCLUDE_FILES or any(path.startswith(d) for d in EXCLUDE_DIRS)


# in code a `$MOE_CACHE_X`, `${MOE_CACHE_X}` or `$env:MOE_CACHE_X` inside a string is a variable the script reads: never rewritten there
ENV_CODE_RE = re.compile(r"(?<![A-Za-z0-9_$:{%])" + ENV_RE.pattern.replace("(?<![A-Za-z0-9_])", "", 1))


def rewrite_text(s, code=False, env=True):
    """the full rule set on prose (docs, message literals)."""
    if env:
        s = (ENV_CODE_RE if code else ENV_RE).sub("NJAE_", s)
    s = CMD_RE.sub(r"njae-\1", s)
    s = PYCMD_RE.sub("njae ", s)
    s = re.sub(r"(?<=\\[nrt])moe-cache(?=:)", "njae", s)      # "\nmoe-cache: ..." in a C / Python string
    return WORD_RE.sub("njae", s)


def rewrite_literal(body, raw=False, shell=False):
    """one string literal body -> new body. Bare words stay; messages change."""
    if KEEP_STR.search(body):
        return body
    if raw:
        return PREFIX_RE.sub("(?:moe-cache|njae):", body) if "(?:moe-cache|njae):" not in body else body
    if not (re.search(r"\s", body) or "moe-cache:" in body):
        return body
    # a command line a launcher prints or a test feeds a parser (export K=V, set -x K, env K=V, $env:K) names the real variables: they stay
    if re.match(r"\s*(?:export |set -x |env [A-Z_]+=|\$env:)", body):
        return body
    # a code sample (a test fixture that imitates src/: getenv("MOE_CACHE_X"), environ[...]) names the real, internal variables: they stay
    if re.search(r"getenv\s*[(]|\benv_(?:on|flag)\s*[(]|environ\b|sys[.]argv|(?:^|\\n)import \w+|\bprint\(", body):
        return body      # a program or source text written into a string (a fake kit, a lint sample): what it prints is what the real one prints
    # a shell string that RUNS something (env -u X, a command substitution, export) names real variables: they stay
    return rewrite_text(body, code=True, env=not (shell and re.search(r"[$][(]|\benv\b|\bexport\b|\bunset\b|[`]", body)))


GETENV_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:std::)?getenv\(")


def follow_names(body, nb, corpus):
    """a test literal that quotes a message of src/ or bin/ (a pattern, raw or not): the message now names NJAE_X, so the quote follows when only the new spelling is in the source."""
    if corpus is None or len(body) < 12 or "MOE_CACHE_" not in body:
        return nb
    alt = ENV_RE.sub("NJAE_", body)
    return alt if alt != body and alt in corpus and body not in corpus else nb


def follow_getenv(body, nb, corpus):
    """a test that quotes a line of src/ with getenv( : src/ now says njae_getenv( (RELEASE-1853 compat header), so the quote follows."""
    if corpus is None or "getenv(" not in body:
        return nb
    alt = GETENV_RE.sub("njae_getenv(", body)
    return alt if alt != body and alt.replace('\\"', '"') in corpus and body.replace('\\"', '"') not in corpus else nb


def keep_for_source(body, nb, corpus):
    """a TEST literal that quotes source text (a comment, a docstring, a line of code) which the tool leaves must keep the old words: old text is in the source, the new one is not."""
    return corpus is not None and nb != body and len(body) >= 10 and body in corpus and nb not in corpus


MSGVARS = ("why", "note", "notes", "said", "msg", "err")      # names a test gives to a printed message: a name looked up in one is the NJAE_ spelling


def doc_checks(src):
    """tests: the (row, col) of every string constant that is looked up IN the text of a doc file (a name in backticks `in cfg`): the doc now says NJAE_X, so the name there is renamed even when it is a bare word."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    docvars = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            seg = ast.get_source_segment(src, n.value) or ""
            if re.search(r"docs|README\.md|\.md", seg) and "CHANGELOG" not in seg:
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        docvars.add(t.id)
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str) and any(isinstance(o, (ast.In, ast.NotIn)) for o in n.ops):
            seg = ast.get_source_segment(src, n.comparators[0]) or ""
            if (isinstance(n.comparators[0], ast.Name) and (n.comparators[0].id in docvars or n.comparators[0].id in MSGVARS)) or (re.search(r"docs|README\.md|configuration", seg) and "CHANGELOG" not in seg):
                out.add((n.left.lineno, n.left.col_offset))
    return out


def py_transform(src, corpus=None):
    """splice the rewritten literals into the original text (positions from tokenize); -> new text."""
    lines = src.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def off(rc):
        return starts[rc[0] - 1] + rc[1]
    edits = []
    docs_at = doc_checks(src) if corpus is not None else set()
    fstack = []      # (raw?) of open f-strings
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src
    for t in toks:
        if t.type == tokenize.STRING:
            m = re.match(r"([A-Za-z]*)('''|\"\"\"|'|\")", t.string)
            if not m:
                continue
            pre = m.group(1).lower()
            if "b" in pre:
                continue
            q = m.group(2)
            body = t.string[len(m.group(0)):len(t.string) - len(q)]
            nb = rewrite_literal(body, raw="r" in pre)
            nbg = follow_names(body, nb, corpus)
            if nbg == nb:
                nbg = follow_getenv(body, nb, corpus)
            if nbg != nb:
                nb = nbg
            elif t.start in docs_at and "r" not in pre:
                nb = ENV_RE.sub("NJAE_", body)
            elif keep_for_source(body, nb, corpus):
                nb = body
            if nb != body:
                a = off(t.start) + len(m.group(0))
                edits.append((a, a + len(body), nb))
        elif t.type == tokenize.FSTRING_START:
            fstack.append("r" in t.string.lower())
        elif t.type == tokenize.FSTRING_END:
            fstack.pop()
        elif t.type == tokenize.FSTRING_MIDDLE:
            a, b = off(t.start), off(t.end)
            body = src[a:b]
            nb = rewrite_literal(body, raw=bool(fstack and fstack[-1]))
            nb = follow_names(body, nb, corpus)
            nb = follow_getenv(body, nb, corpus)
            if keep_for_source(body, nb, corpus):
                nb = body
            if nb != body:
                edits.append((a, b, nb))
    out, last = [], 0
    for a, b, nb in sorted(edits):
        out.append(src[last:a]); out.append(nb); last = b
    out.append(src[last:])
    return "".join(out)


LIT_RE = re.compile(r"\"((?:[^\"\\\n]|\\.)*)\"|'((?:[^'\\\n]|\\.)*)'")


def lit_transform(src, path, corpus=None):
    shell = path.endswith((".sh", ".ps1", ".bat"))
    sq = path.endswith((".sh", ".ps1", ".js", ".html"))      # single quotes are strings there (not in C/C++: character constants)

    def f(m):
        if m.group(1) is not None:
            nb = rewrite_literal(m.group(1), shell=shell)
            if keep_for_source(m.group(1), nb, corpus):
                nb = m.group(1)
            return '"' + nb + '"' if nb != m.group(1) else m.group(0)
        if not sq:
            return m.group(0)
        nb = rewrite_literal(m.group(2), shell=shell)
        if keep_for_source(m.group(2), nb, corpus):
            nb = m.group(2)
        return "'" + nb + "'" if nb != m.group(2) else m.group(0)
    out = []
    for ln in src.splitlines(keepends=True):
        s = ln.lstrip()
        if s.startswith(("//", "#!", "/*", "*")) or (s.startswith("#") and not path.endswith((".h", ".inl", ".cpp", ".cc", ".c", ".hpp"))):
            out.append(ln)      # a comment line
        else:
            out.append(LIT_RE.sub(f, ln))
    return "".join(out)


ROOT_FOR_GOLDEN = [None]
GOLDEN_FILES = ("tests/launch_plan_golden.json", "tests/launch_plan_golden_synth.json")
GOLDEN_STR = re.compile(r'"(stdout|stderr)": "((?:[^"\\]|\\.)*)"')


USAGE_OLD = re.compile(r"usage: moe_cache\.py server .*?(?=moe_cache\.py server: error)", re.S)


def server_usage(root):
    """the usage block of `njae server` as argparse wraps it now (80 columns): the shorter command name changes the wrapping, so the goldens cannot be edited by text."""
    env = dict(os.environ, COLUMNS="80")
    r = subprocess.run([sys.executable, os.path.join(root, "bin", "moe_cache_entry.py"), "server", "--help"], capture_output=True, text=True, env=env, cwd=root)
    out = r.stdout.split("\n\n", 1)[0]
    return out + "\n" if out.startswith("usage: ") else None


def golden_transform(text, root=None):
    """the recorded `--dry-run` output of the launcher: a line that starts with the old prefix is a launcher message and changes as the code's message literals do; env / argv lines stay."""
    def fix(m):
        lines = m.group(2).split("\\n")
        lines = [rewrite_text(l, code=True) if l.startswith(("moe-cache:", "njae:")) else l for l in lines]
        return '"%s": "%s"' % (m.group(1), "\\n".join(lines))
    text = GOLDEN_STR.sub(fix, text)
    if root and USAGE_OLD.search(text):
        new = server_usage(root)
        if new:
            esc = json.dumps(new)[1:-1]
            text = USAGE_OLD.sub(lambda m: esc, text)
            text = text.replace("moe_cache.py server: error", "njae server: error")
    return text


def transform(path, text, corpus=None):
    if path in GOLDEN_FILES:
        return golden_transform(text, ROOT_FOR_GOLDEN[0])
    if path.endswith(DOC_EXT):
        # the one line that says what njae was called before keeps the old name (RELEASE-1853); a line ending in <!-- njae-keep --> is never rewritten (a row naming an old-name-only setting)
        return "\n".join(l if ("njae was called moe-cache" in l or "<!-- njae-keep -->" in l) else rewrite_text(l) for l in text.split("\n"))
    if path.endswith(PY_EXT):
        return py_transform(text, corpus)
    if path.endswith(LIT_EXT):
        return lit_transform(text, path, corpus)
    return text


def tracked(root):
    return [p for p in git(root, "ls-files").split("\n") if p and not excluded(p)]


def read_text(root, p):
    try:
        with open(os.path.join(root, p), encoding="utf-8", newline="") as f:
            return f.read()
    except (UnicodeDecodeError, OSError):
        return None


def run(root, write):
    """phase 1: every file that is not a test; its new text joins the corpus of source text. phase 2: the tests, which keep a literal that quotes source text the tool left alone."""
    changed, newtext = {}, {}
    ROOT_FOR_GOLDEN[0] = root
    files = tracked(root)
    eligible = lambda p: p.endswith(DOC_EXT + PY_EXT + LIT_EXT) or p in GOLDEN_FILES
    corpus = None
    for phase in (1, 2):
        if phase == 2:
            parts = []
            for p in git(root, "ls-files").split("\n"):
                if p and not p.startswith(("tests/", "third_party/", "archive/", "benchmarks/", "patches/")) and p.endswith((".md", ".py", ".h", ".inl", ".cpp", ".c", ".sh", ".ps1", ".js", ".html", ".yml", ".bat", ".txt")):
                    t = newtext.get(p) if p in newtext else read_text(root, p)
                    if t is not None:
                        parts.append(t)
            corpus = "\0".join(parts)
        for p in files:
            if (phase == 2) != p.startswith("tests/") or not eligible(p):
                continue
            text = read_text(root, p)
            if text is None:
                continue
            new = transform(p, text, corpus)
            newtext[p] = new
            if new != text:
                changed[p] = sum(1 for a, b in zip(text.splitlines(), new.splitlines()) if a != b)
                if write:
                    with open(os.path.join(root, p), "w", encoding="utf-8", newline="") as f:
                        f.write(new)
    return changed


# ---------------------------------------------------------------- Tier 2 (RELEASE-2063 R0a): the setting names INSIDE Python code
# `env-plan` / `env-apply` / `env-verify` work on the syntax tree, never on raw text: a string constant that is exactly a setting name (environ.get("MOE_CACHE_X"), an env dict key, a table of
# names) becomes "NJAE_X"; a message that mentions names changes its words; everything else that holds a name (an f-string, a raw regex, a prefix matcher, a name glued to other characters,
# a `$MOE_CACHE_X` shell variable) is LISTED for a hand check and never rewritten. Names that are not settings stay (build flags, test macros, the one setting the patched llama-server reads
# under this prefix, llama.cpp's own LLAMA_*MOE_CACHE_* names, which the left boundary never matches). Reading both spellings is the LIBRARY's job (bin/njae_env.py), run before this tool.
T2_NAME = re.compile(r"(?<![A-Za-z0-9_])MOE_CACHE_[A-Z0-9_]*[A-Z0-9]")
T2_KEEP_PREFIX = ("MOE_CACHE_TEST_", "MOE_CACHE_TESTED_")
T2_KEEP_NAMES = frozenset(("MOE_CACHE_CXXFLAGS", "MOE_CACHE_O3", "MOE_CACHE_VERSION", "MOE_CACHE_EXPORT", "MOE_CACHE_NODE_PAD", "MOE_CACHE_REF")) | frozenset("MOE_CACHE_" + n for n in PATCH_READ)


def t2_keep(name):
    return name in T2_KEEP_NAMES or name.startswith(T2_KEEP_PREFIX)


def _line_starts(b):
    out, pos = [], 0
    for ln in io.BytesIO(b).readlines():
        out.append(pos)
        pos += len(ln)
    return out


_PFX = "MOE_CACHE_"
PREFIX_FRAGMENTS = frozenset({_PFX[i:j] for i in range(len(_PFX)) for j in range(i + 1, len(_PFX) + 1) if len(_PFX[i:j]) >= 4} - {"MOE_CACHE", _PFX}) | {"MOE"}      # "MOE_", "_CACHE", "CACHE_", "MOE_CA" ... "MOE": a prefix cut into pieces
PREFIX_HIT = re.compile(r"(?<![A-Za-z0-9_])MOE_CACHE(?:_(?![A-Za-z0-9])|\|)")      # the prefix itself ("MOE_CACHE_", "(?:MOE_CACHE|GGML)_"): a matcher or a name built from it


def env_scan(src):
    """-> (edits, hand, prod): edits are (start, end, new_bytes) over src's UTF-8 bytes; hand are (lineno, text) of names left for a hand check; prod are (lineno, text) of the PRODUCERS still to
    update: a statement that holds the prefix itself (a regex, a startswith, a tuple of prefixes, a name built with +) and does not also name NJAE. What a producer hands out carries the old
    spelling, so any consumer that asks it for a name by its new spelling would silently miss; every producer takes both spellings and hands out the NJAE_ one first (critic 687103ee), and
    env-apply refuses while one is left, so no consumer form has to be recognised. Raises SyntaxError for a file that does not parse."""
    import ast
    b = src.encode("utf-8")
    tree = ast.parse(src)
    ls = _line_starts(b)
    off = lambda line, col: ls[line - 1] + col
    par = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            par[c] = n
    edits, hand, prod, skip = [], [], [], set()

    def producer(n):
        """the prefix itself sits in a statement that does not also name NJAE"""
        while n is not None and not isinstance(n, ast.stmt):
            n = par.get(n)
        if n is None:
            return
        seg = b[off(n.lineno, n.col_offset):off(n.end_lineno, n.end_col_offset)].decode("utf-8", "replace")
        if "NJAE" not in seg:
            prod.append((n.lineno, seg.split("\n")[0][:90]))

    for n in ast.walk(tree):
        if id(n) in skip:
            continue
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) and isinstance(n.left, ast.Constant) and isinstance(n.right, ast.Constant) \
                and isinstance(n.left.value, str) and isinstance(n.right.value, str) and n.left.value.endswith("MOE_CACHE") and n.right.value.startswith("_"):
            hand.append((n.lineno, "split at the underscore: %s + %s" % (n.left.value[-20:], n.right.value[:20])))      # "MOE_CACHE" + "_X"
            producer(n)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in PREFIX_FRAGMENTS:
            hand.append((n.lineno, "a piece of the prefix: %r" % n.value))      # backstop (critic bb268916): a name built from pieces is not followed; apply stops
            prod.append((n.lineno, "a piece of the prefix: %r" % n.value))
        if isinstance(n, ast.JoinedStr):
            for c in ast.walk(n):
                skip.add(id(c))
            seg = b[off(n.lineno, n.col_offset):off(n.end_lineno, n.end_col_offset)].decode("utf-8", "replace")
            if any(not t2_keep(m.group(0)) for m in T2_NAME.finditer(seg)) or PREFIX_HIT.search(seg):
                hand.append((n.lineno, seg[:90]))
                if PREFIX_HIT.search(seg):
                    producer(n)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            has_name = T2_NAME.search(n.value)
            if not has_name:
                bare = n.value == "MOE_CACHE" and isinstance(par.get(n), ast.Call) and getattr(par[n].func, "attr", "") == "startswith"      # k.startswith("MOE_CACHE"): the prefix; "MOE_CACHE" alone is the device name
                if PREFIX_HIT.search(n.value) or bare:
                    hand.append((n.lineno, n.value[:90].replace("\n", " ")))
                    producer(n)
                continue
            s, e = off(n.lineno, n.col_offset), off(n.end_lineno, n.end_col_offset)
            seg = b[s:e].decode("utf-8", "replace")
            names = [m.group(0) for m in T2_NAME.finditer(n.value) if not t2_keep(m.group(0))]
            if not names:
                continue
            whole = T2_NAME.fullmatch(n.value) is not None
            raw = re.match(r"[A-Za-z]*", seg).group(0).lower()
            if len(T2_NAME.findall(seg)) != len(T2_NAME.findall(n.value)):
                hand.append((n.lineno, "split literal: " + seg[:80].replace("\n", " ")))          # "MOE_CACHE_" "X": the name is not in one piece in the source
            elif whole or (re.search(r"\s", n.value) and "r" not in raw and not re.search(r"[$%{]MOE_CACHE_|\$env:MOE_CACHE_", n.value)):
                new = T2_NAME.sub(lambda m: m.group(0) if t2_keep(m.group(0)) else "NJAE_" + m.group(0)[len("MOE_CACHE_"):], seg)
                edits.append((s, e, new.encode("utf-8")))
            else:
                hand.append((n.lineno, n.value[:90].replace("\n", " ")))
    return edits, hand, prod


def env_transform(src):
    edits, hand, _prod = env_scan(src)
    b = src.encode("utf-8")
    for s, e, new in sorted(edits, reverse=True):
        b = b[:s] + new + b[e:]
    return b.decode("utf-8"), len(edits), hand


def env_run(root, write):
    """-> (changed {path: constants rewritten}, hand {path: [(line, text)]}, names rewritten (set), failed [path: reason], prods {path: [(line, text)]}, unparsed [path]). Two phases: every new text is built and compiled first;
    a file that would not compile stops the whole run before anything is written."""
    texts, hands, unparsed = {}, {}, []
    for p in tracked(root):
        if p.endswith(PY_EXT):
            t = read_text(root, p)
            if t is None:
                hands[p] = [(0, "not readable as UTF-8")]
                unparsed.append(p)
                continue
            if "MOE_CACHE" in t:
                texts[p] = t
            else:
                try:
                    compile(t, p, "exec")
                except (SyntaxError, ValueError) as e_:
                    texts[p] = t      # a file we cannot read must stop the apply even when it names nothing: the scan below lists it as unparsed
    changed, names, failed, news, prods = {}, set(), [], {}, {}
    for p, text in texts.items():
        try:
            edits_, hand, prod = env_scan(text)
            new, n, _h = env_transform(text)
        except SyntaxError as e:
            hands[p] = [(e.lineno or 0, "does not parse: %s" % e.msg)]
            unparsed.append(p)
            continue
        if hand:
            hands[p] = hand
        if prod:
            prods[p] = prod
        if new != text:
            changed[p] = n
            news[p] = new
            names |= {m for m in T2_NAME.findall(text) if not t2_keep(m)}
            try:
                compile(new, p, "exec")
            except (SyntaxError, ValueError) as e:
                failed.append("%s: %s" % (p, e))
    if write and news and not failed and not prods and not unparsed:
        for p, new in news.items():
            with open(os.path.join(root, p), "w", encoding="utf-8", newline="") as f:
                f.write(new)
    return changed, hands, names, failed, prods, unparsed


def env_main(a):
    root = a.root
    if a.cmd == "env-apply":
        br = git(root, "rev-parse", "--abbrev-ref", "HEAD").strip()
        if br in PROTECTED and not a.allow_protected:
            raise SystemExit("refused: branch %s is protected" % br)
        if git(root, "status", "--porcelain").strip():
            raise SystemExit("refused: the working tree is not clean")
    changed, hands, names, failed, prods, unparsed = env_run(root, write=(a.cmd == "env-apply"))
    if unparsed and a.cmd == "env-apply":
        print("refused: %d tracked python files do not parse (a tool that cannot read a file cannot promise it left it alone); nothing was written:" % len(unparsed))
        for p_ in unparsed[:50]:
            print("  " + p_)
        return 1
    if prods and a.cmd == "env-apply":
        print("refused: %d producers still hand out the old spelling only (update them to take both and hand out NJAE_ first, then run again); nothing was written:" % sum(len(v) for v in prods.values()))
        for p_ in sorted(prods):
            for ln, t in prods[p_][:5]:
                print("  %s:%d: %s" % (p_, ln, t))
        return 1
    if failed:
        print("refused: %d rewritten files would not compile, nothing was written:" % len(failed))
        for f_ in failed[:50]:
            print("  " + f_)
        return 1
    if a.cmd == "env-verify":
        bad = [p for p in tracked(root) if p.endswith(PY_EXT) and _no_compile(root, p)]
        print("env-verify: a second run changes %d files; %d python files fail to compile" % (len(changed), len(bad)))
        for b_ in bad[:50]:
            print("  " + b_)
        return 1 if (changed or bad) else 0
    print("%s: %d files, %d constants, %d distinct names; %d places left for a hand check in %d files" % (
        "changed" if a.cmd == "env-apply" else "would change", len(changed), sum(changed.values()), len(names), sum(len(v) for v in hands.values()), len(hands)))
    if a.cmd == "env-plan" and prods:
        print("producers to update before env-apply (%d in %d files): %s" % (sum(len(v) for v in prods.values()), len(prods), " ".join(sorted(prods))))
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            for p in sorted(prods):
                for ln, t in prods[p]:
                    f.write("PRODUCER %s:%d: %s\n" % (p, ln, t))
            for p in sorted(changed):
                f.write("%s %d constants\n" % (p, changed[p]))
            for p in sorted(hands):
                for ln, t in hands[p]:
                    f.write("HAND %s:%d: %s\n" % (p, ln, t))
    return 0


def _no_compile(root, p):
    text = read_text(root, p)          # the tool's own reader (a BOM stays in the text, as in the rest of the tool)
    try:
        compile("" if text is None else text, p, "exec")
    except (SyntaxError, ValueError):
        return True
    return text is None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "apply", "verify", "env-plan", "env-apply", "env-verify"))
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--report")
    ap.add_argument("--allow-protected", action="store_true")
    a = ap.parse_args(argv)
    root = a.root
    if a.cmd.startswith("env-"):
        return env_main(a)
    if a.cmd == "apply":
        br = git(root, "rev-parse", "--abbrev-ref", "HEAD").strip()
        if br in PROTECTED and not a.allow_protected:
            raise SystemExit("refused: branch %s is protected" % br)
        if git(root, "status", "--porcelain").strip():
            raise SystemExit("refused: the working tree is not clean")
    changed = run(root, write=(a.cmd == "apply"))
    if a.cmd == "verify":
        if changed:
            print("NOT idempotent: a second run would still change %d files" % len(changed)); return 1
        bad = []
        for p in tracked(root):
            if p.endswith(".py"):
                try:
                    compile(open(os.path.join(root, p), encoding="utf-8").read(), p, "exec")
                except (SyntaxError, UnicodeDecodeError, ValueError) as e:
                    bad.append("%s: %s" % (p, e))
        print("verify: second run changes nothing; %d python files fail to compile" % len(bad))
        for b in bad[:50]:
            print("  " + b)
        return 1 if bad else 0
    lines = ["%s %d lines" % (p, n) for p, n in sorted(changed.items())]
    print("%s: %d files, %d lines" % ("changed" if a.cmd == "apply" else "would change", len(changed), sum(changed.values())))
    if a.report:
        open(a.report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
