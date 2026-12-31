#!/usr/bin/env python3
"""Public files must not talk about other projects (owner rule, DOCS-676): fails if one of the names below appears in a tracked file (text, and PDFs
through pdftotext, else `strings`), except an exact-line allow-list (empty since the owner dropped the README credit line, 2026-12-18) and the fixed KL-test input text; also fails on a user folder name (C:\\Users\\NAME, /home/NAME, /Users/NAME, also a name with spaces) in benchmarks/.
Needs git (or run from a checkout); standard library only. "Big MoE" is not on the list: it is ordinary English in our own texts (the name check
looks for the private project's one-word spelling)."""
import os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = re.compile(r"strata|big[m]oe|ktransformers|project[ -]maya|niko1221|mw00|hypura|moe-infinity|ik_llama|neurall", re.I)
ALLOWED_LINES = set()      # exact, whole-line matches only: (file, line). Empty since 2026-12-18: owner box "Leave it out" for the README credit line
USER_PATH = re.compile(r"(?i)(?:[A-Z]:[\\/]+Users[\\/]+|/+home/+|/+Users/+)(?:(?!<user>)[^\\/\"'<>\r\n]|<user>(?![\\/\"]|'(?!\w)|$))", re.M)   # PRIVACY-1549: no person's folder name in benchmarks/ (C:\\Users, /home, macOS /Users, doubled slashes); <user> must be followed by a separator, a quote or the end: anything else is the rest of a name
# TEST-1630: no internal session folder in a public file ("handover" + "/sessions/<name>/files": the private project's notes are not in this repo, so such a path leads nowhere for a reader)
SESSION_PATH = re.compile(r"handover[ /]" + "sessions|(?<![\\w.])" + "sessions/[\\w.-]+[ /]files")
# a mechanical path swap once left broken sentences (critic c1448b25 M1); and other private handover/ paths lead nowhere for a reader either (L1)
OTHER_PRIVATE = re.compile(r"handover/(?:parts|tools|[\w.-]+\.md\b|moe-cache-t7)")
BROKEN_SWAP = re.compile(r"\b(?:of|in) kept outside|repository,[0-9]|kept \(kept|\bwith [a-z ]{3,30} is kept outside")
# The Rust crates and their contract are public text (rule: no row codes or critic ids there): a ledger code (PREFIX-1234), a critic id, a slice
# name of the private plan (A.2d, Track A) in any file under rust/moe-cache-cli/ fails. Standard names with a number (IEEE-754, UTF-8) are not codes.
RUST_PUBLIC = "rust/moe-cache-cli/"
RUST_PRIVATE = re.compile(r"\b(?!(?:IEEE-754|UTF-(?:8|16|32)|ISO-(?:8601|8859)|SHA-(?:224|256|384|512)|AVX-512)\b)[A-Z]{3,}-\d{3,6}\b"      # a ledger code (LAUNCHER-1747, six digits too)
                          r"|\bE-\d{3,}\b"                                                        # an owner-answer code (E-582)
                          r"|(?i:\bcritic[ -](?:(?=[0-9a-f]*\d)[0-9a-f]{6,}|[a-z]+-\d+|\d+)\b)"    # a critic id or session (critic 176c9259, Critic ab12cd, critic-commit-1, critic-2)
                          r"|(?i:\btrack plan\b)|\bTrack A\b|\bA\.[1-9][a-z0-9]*(?:\.[0-9a-z]+)?\b")      # the private plan and its slices (A.2d)
EXEMPT_FILES = {
    "tests/public_names_test.py",      # this file names them
    "tests/kl_batch_text.txt",         # fixed prose input of the KL test (changing it changes the measurement); owner decides
}


def text_of(path, data):
    if path.lower().endswith(".pdf"):
        for cmd in (["pdftotext", "-q", path, "-"], ["strings", "-n", "6", path]):
            if shutil.which(cmd[0]):
                return subprocess.run(cmd, capture_output=True, text=True, errors="replace").stdout
        return data.decode("latin-1")          # no tool: raw bytes still show uncompressed names
    if b"\0" in data:
        return ""                              # other binaries (images)
    return data.decode("utf-8", "replace")


def find_bad(files, root=ROOT, exempt=EXEMPT_FILES, allowed=ALLOWED_LINES):
    bad = []
    for f in files:
        if not f or f in exempt:
            continue
        p = os.path.join(root, f)
        try:
            data = open(p, "rb").read()
        except OSError:
            continue
        for n, line in enumerate(text_of(p, data).split("\n"), 1):
            if NAMES.search(line) and (f, line.rstrip("\r")) not in allowed:
                bad.append(f"{f}:{n}: {line.strip()[:120]}")
    return bad


if __name__ == "__main__":
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    # self-test of the checker: a planted name must be found, the exact credit line must pass, a changed credit line must not
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        line = "- a credit line: [X](https://example.org/x)"
        open(os.path.join(t, "a.md"), "w").write("see Hypura and the rest\n")
        open(os.path.join(t, "README.md"), "w").write(line + "\n")
        open(os.path.join(t, "b.md"), "w").write("the Strata way\n")
        got = find_bad(["a.md", "README.md", "b.md"], root=t)
        assert len(got) == 2 and got[0].startswith("a.md") and got[1].startswith("b.md"), got
        got = find_bad(["b.md"], root=t, allowed={("b.md", "the Strata way")})
        assert got == [], got
    for planted, hit in (("C:/Users/Bob/x", True), ("C:\\Users\\bob\\y", True), ("/home/bob/z", True), ("C:/Users/<user>/x", False), ("/home/<user>/z", False), ("D:\\models", False),
                         ("C:/Users/Jane Smith/cache", True), ("C:/Users/<user> Smith/cache", True), ("/Users/bob/x", True), ("/Users/<user>/x", False),
                         ("/home/O'Neil/a", True), ("/home/<user>'Neil/a", True), ("x /home/Jane Smith", True), ("x /home/<user> Smith", True), ("x /home/<user>", False),
                         ("/home//bob/test", True), ("/home//<user>/test", False), ("'/home/<user>'", False), ('"/Users/<user>"', False),
                         ("'/home/<user> Smith'", True), ("C:/Users/<user>  Smith/cache", True), ("/home/<user> -Smith/test", True), ("/home/<user>-x/a", True)):
        assert bool(USER_PATH.search(planted)) == hit, planted
    # the Rust crates' check: planted private names are found, ordinary names with a number are not
    for planted, hit in (("(LAUNCHER-1747)", True), ("PREFIX-1234", True), ("TOOLS-123456", True), ("Track A scaffold", True), ("critic 176c9259 F10", True),
                         ("Critic ab12cd", True), ("critic-commit-1", True), ("the Track Plan says", True), ("see the track plan", True), ("owner E-582", True),
                         ("(A.2d)", True), ("A.2e5 checks", True), ("IEEE-754 bits", False), ("UTF-8 text", False), ("AVX-512 cores", False), ("C1a machine facts", False),
                         ("contract/facts/linux.v1.json", False), ("critic-2 said", True), ("Critic 3", True), ("SHA-1234", True), ("SHA-256 sums", False),
                         ("UTF-16 names", False), ("ISO-8601 dates", False), ("UTF-1234", True), ("version 0.4.1", False), ("a critic deface", False), ("the critics' view", False)):
        assert bool(RUST_PRIVATE.search(planted)) == hit, planted
    bad = find_bad(files)
    for f in files:
        if f.startswith("benchmarks/"):
            for n, l in enumerate(open(os.path.join(ROOT, f), encoding="utf-8", errors="replace").read().split("\n"), 1):
                if USER_PATH.search(l):
                    bad.append(f"{f}:{n}: a user folder name (write <user>): {USER_PATH.search(l).group(0)}")
    with tempfile.TemporaryDirectory() as t:
        for planted, hit in (("record handover/sessions/chain31/files/x", True), ("handover sessions/chain31/files/x", True), ("see sessions/chain32/files/records/y", True),
                             ("(sessions/launcher-1 files/issue4/z.json)", True), ("the session notes are kept outside this repository", False), ("a handover between sessions", False)):
            assert bool(SESSION_PATH.search(planted)) == hit, planted
        for planted, hit in (("figures of kept outside this repository", True), ("Raw records: kept outside this repository,2_B,3_B}", True), ("was run with raw result kept (kept outside this", True),
                             ("the PC gate list in kept outside this repository", True), ("see handover/tools/cool_run.sh", True), ("from handover/claw_results.md", True),
                             ("the raw record is kept outside this repository", False), ("a hand-over of handover graphs", False), ("run once on granite with the raw result is kept outside this repository", True), ("on granite; the raw result is kept outside this repository", False)):
            assert bool(OTHER_PRIVATE.search(planted) or BROKEN_SWAP.search(planted)) == hit, planted
    for f in files:
        if not f or f in EXEMPT_FILES or f.startswith("benchmarks/runs/"):      # run records are named by their content hash and are never edited (bench_record_test); 2 still hold such a path: owner decides
            continue
        p = os.path.join(ROOT, f)
        try:
            data = open(p, "rb").read()
        except OSError:
            continue
        for n, line in enumerate(text_of(p, data).split("\n"), 1):
            for rx, what in ((OTHER_PRIVATE, "a private handover/ path (say 'kept outside this repository')"), (BROKEN_SWAP, "a broken sentence from a path swap")):
                if rx.search(line):
                    bad.append(f"{f}:{n}: {what}: {rx.search(line).group(0)}")
            if SESSION_PATH.search(line):
                bad.append(f"{f}:{n}: an internal session folder path (say 'kept outside this repository'): {SESSION_PATH.search(line).group(0)}")
            if f.startswith(RUST_PUBLIC) and "/target/" not in f and RUST_PRIVATE.search(line):
                bad.append(f"{f}:{n}: a row code, critic id or plan slice name in the public Rust crates (say what it means): {RUST_PRIVATE.search(line).group(0)}")
    if bad:
        print("public files name another project (owner rule: no claims or comparisons; one credit line in the README only):")
        print("\n".join(bad))
        sys.exit(1)
    print("public names test: PASS (no other project named; no user folder names in benchmarks/; PDFs scanned)")
