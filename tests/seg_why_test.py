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


def bare_returns(src, func_head):
    """-> (body found, [(line number, text)] of `return false;` lines in the function outside lambdas that do not set a reason)."""
    lines = src.split("\n")
    start = next((i for i, l in enumerate(lines) if l.startswith(func_head)), None)
    if start is None:
        return False, []
    stack, opened, bad = [], [], []     # stack of frames: True = lambda body; opened: the line each frame starts on
    for i in range(start, len(lines)):
        c = code_only(lines[i])
        is_lambda_line = re.search(r"\[[&=][^\]]*\]\s*(\([^)]*\))?", c) is not None
        if c.strip() == "return false;" and not any(stack[1:]):
            back = "\n".join(lines[opened[-1]:i])        # the enclosing block, from its opening line (its if condition included)
            if "seg_why =" not in back and "gpu_result_bad(" not in back:
                bad.append((i + 1, lines[i].strip()))
        for ch in c:
            if ch == "{":
                stack.append(is_lambda_line)
                opened.append(i)
                is_lambda_line = False       # only the first brace a lambda header opens is its body
            elif ch == "}":
                stack.pop()
                opened.pop()
                if not stack:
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
n_fail = len(re.findall(r'return seg_fail\(c, "[^"]+"\);', src))
check(n_fail >= 15, f"gpu_segment's exits use seg_fail with a reason ({n_fail} of them)")
sys.exit(1 if fails else 0)
