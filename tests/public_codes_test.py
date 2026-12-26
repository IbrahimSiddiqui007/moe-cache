#!/usr/bin/env python3
"""Our own tracking labels must not leak into what users read (TOOLS-1759): fails when a row code (LAUNCHER-1641), an ask or event id (A-330, E-404),
a critic id ("critic d76e9601"), an old rule code (R19), a work-session name (chain32, compact-1) or our PC test runner's bare name (chainkit, "chain's") appears in
  - the public docs: README.md, CHANGELOG.md, docs/**, rust/**/*.md and the rust contract files (rust/**/*.json: the schema and the launch-plan samples
    that launch_plan_contract_test --emit writes from the launcher's own output);
  - the launcher's printed text: every string literal in bin/*.py and planner/*.py except docstrings, plus the module docstrings that are printed
    (a file that uses __doc__ for --help or argparse);
  - the plugin's printed text: every string literal in src/ (comments are not printed and are not checked).
Comments, docstrings that are not printed, tests and tools/ keep their codes: they are for us. Standard names (AVX-512, SHA-256, UTF-8, ...) are not codes.
"run R11" (a published result's run id, linked from the docs) is not a rule code. Needs git (or run from a checkout); standard library only."""
import io, os, re, subprocess, sys, tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STANDARD = r"AVX|SHA|UTF|ISO|RFC|CVE|PEP|IEEE|CRC|ECMA|POSIX|RTX|RX|GTX|ARC"     # names of standards and products, not ours
PATTERNS = [
    ("row code", re.compile(r"\b(?!(?:" + STANDARD + r")-)[A-Z][A-Z0-9]{1,15}-[0-9]{3,4}\b")),
    ("ask or event id", re.compile(r"\b[AE]-[0-9]{3}\b")),
    ("critic id", re.compile(r"(?i)\bcritic [0-9a-f]{7,40}\b")),
    ("rule code", re.compile(r"(?<!run )(?<![\w$%-])R(?:[1-9]|1[0-9]|2[0-3])[ab]?\b(?![-.]\d)")),
    ("session name", re.compile(r"\b(?:chain[0-9]+|compact-[0-9]+|(?:docs|codebase)-cleanup-[0-9]+|rust-launcher-[0-9]+|bench-bugs-[0-9]+)\b")),
    ("test-runner name", re.compile(r"(?i)\bchainkit\b|\b(?:night|day)-chain\b|\bchain's\b|\bthe chain (?:harness|does|log)\b|\bchain (?:log|harness|gtm_sampler)\b")),     # our PC test runner: say that in plain words
]
DOC_GLOBS = ["README.md", "CHANGELOG.md", "docs/**", "rust/**/*.md", "rust/**/*.json"]
PY_GLOBS = ["bin/*.py", "planner/*.py"]
C_GLOBS = ["src/*"]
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


def find_bad(root=ROOT):
    bad = []
    def scan(f, pieces):
        for line, text in pieces:
            for kind, rx in PATTERNS:
                for m in rx.finditer(text):
                    bad.append(f"{f}:{line + text.count(chr(10), 0, m.start())}: {kind} {m.group()}")
    for f in tracked(DOC_GLOBS, root):
        with open(os.path.join(root, f), "rb") as fh:
            data = fh.read()
        if b"\0" in data:
            continue
        scan(f, [(i + 1, l) for i, l in enumerate(data.decode("utf-8", "replace").split("\n"))])
    for f in tracked(PY_GLOBS, root):
        scan(f, py_strings(open(os.path.join(root, f), encoding="utf-8").read()))
    for f in tracked(C_GLOBS, root):
        scan(f, c_strings(open(os.path.join(root, f), encoding="utf-8", errors="replace").read()))
    return bad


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
    want(hits("the add chain after its last expert, a toolchain, the sampler chain") == [], "ordinary uses of the word chain are not")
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
    print("public codes test: PASS (no row codes, ask ids, critic ids, rule codes or session names in public docs or printed strings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
