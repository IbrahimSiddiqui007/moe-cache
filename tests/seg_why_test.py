#!/usr/bin/env python3
"""DeepSeek 099eedcc note 4 (R22): every way gpu_segment() (src/mc_backend.inl) keeps a long-prompt block on the CPU names its reason, so the running fallback line
("long-prompt blocks run on the CPU instead of the GPU ... latest reason: ...") never says "not recorded" where the plugin knows why. Source check, no build:
every `return false;` of gpu_segment outside its lambdas must set c->seg_why just before it (or follow gpu_result_bad, which sets it), and every other exit
goes through seg_fail(c, "<reason>").
   python3 tests/seg_why_test.py"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


def code_only(line):
    """The line without string / char literals and // comments (braces inside them do not count)."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])'", "''", line)
    return line.split("//", 1)[0]


def bare_returns(src, func_head, near=6):
    """-> (body found, [(line number, text)] of `return false;` lines in the function outside lambdas that do not set a reason).
    A reason counts only when it is set in the same block as the return (not inside a nested or an earlier sibling block), within the block's last `near` lines
    of its own depth (the block's opening line included, so an `if (gpu_result_bad(...)) {` condition counts). DeepSeek 3a8fce84 note 4: the whole function
    was the look-back before, so a bare return at the function's top level passed whenever any reason was set anywhere above it."""
    lines = src.split("\n")
    start = next((i for i, l in enumerate(lines) if l.startswith(func_head)), None)
    if start is None:
        return False, []
    frames, bad = [], []          # one per open brace: {"lam": a lambda body, "own": lines at this block's own depth}
    for i in range(start, len(lines)):
        c = code_only(lines[i])
        is_lambda_line = re.search(r"\[[&=][^\]]*\]\s*(\([^)]*\))?", c) is not None
        if c.strip() == "return false;" and frames and not any(f["lam"] for f in frames[1:]):
            back = "\n".join(lines[j] for j in frames[-1]["own"][-near:])
            if "seg_why =" not in back and "gpu_result_bad(" not in back:
                bad.append((i + 1, lines[i].strip()))
        if frames:
            frames[-1]["own"].append(i)
        for ch in c:
            if ch == "{":
                frames.append({"lam": is_lambda_line, "own": [i]})
                is_lambda_line = False       # only the first brace a lambda header opens is its body
            elif ch == "}":
                frames.pop()
                if not frames:
                    return True, bad
    return False, bad

src = open(os.path.join(ROOT, "src", "mc_backend.inl"), encoding="utf-8").read()
found, bad = bare_returns(src, "bool gpu_segment(")
check(found, "gpu_segment() found in src/mc_backend.inl and its body walked to the end")
check(not bad, f"every CPU fallback of gpu_segment names its reason (seg_fail / seg_why); without one: {bad}")
# the walker itself: a bare return outside a lambda is caught, one inside a lambda or after a reason is not
toy = """bool gpu_segment(int c) {
    auto f = [&](int x) {
        return false;
    };
    if (c) {
        c->seg_why = "x";
        return false;
    }
    if (c > 1) {
        return false;
    }
    return seg_fail(c, "y");
}"""
okf, badt = bare_returns(toy, "bool gpu_segment(")
check(okf and [n for n, _ in badt] == [10], f"the walker flags a bare return (line 10) and skips the lambda's and the one after a reason ({badt})")
# a bare return at the function's top level, with a reason set only far above it or inside a nested block, is flagged (note 4)
toy2 = """bool gpu_segment(int c) {
    c->seg_why = "set early, at the top";
    int a = 1;
    int b = 2;
    int d = 3;
    int e = 4;
    int f = 5;
    int g = 6;
    if (a) {
        c->seg_why = "inside a nested block";
    }
    return false;
}"""
okf2, badt2 = bare_returns(toy2, "bool gpu_segment(")
check(okf2 and [n for n, _ in badt2] == [12], f"a top-level bare return is flagged even with reasons set far above or in a nested block ({badt2})")
toy3 = """bool gpu_segment(int c) {
    if (c) {
        ctx_free(c);
        c->seg_why = "x";
        if (c->n++ == 0) {
            fprintf(stderr, "said once");
        }
        return false;
    }
    return seg_fail(c, "y");
}"""
okf3, badt3 = bare_returns(toy3, "bool gpu_segment(")
check(okf3 and not badt3, f"a reason set in the same block before a nested print block still counts ({badt3})")
# note 2: every call of gpu_segment_guarded (the first try and the retry after hybrid_drop) starts with no reason and no out-of-memory flag, so a failure prints its own
comp = open(os.path.join(ROOT, "src", "mc_compute.inl"), encoding="utf-8").read().split("\n")
calls = [i for i, l in enumerate(comp) if "gpu_segment_guarded(c, s," in code_only(l)]
unreset = [i + 1 for i in calls if not ("seg_why = nullptr" in "\n".join(comp[i - 4:i]) and "seg_nomem = false" in "\n".join(comp[i - 4:i]))]
check(len(calls) >= 2 and not unreset, f"seg_why and seg_nomem are reset before each of the {len(calls)} gpu_segment_guarded calls (not reset before: {unreset})")
n_fail = len(re.findall(r'return seg_fail\(c, "[^"]+"\);', src))
check(n_fail >= 15, f"gpu_segment's exits use seg_fail with a reason ({n_fail} of them)")
sys.exit(1 if fails else 0)
