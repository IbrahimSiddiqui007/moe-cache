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
