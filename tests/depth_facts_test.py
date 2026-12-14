#!/usr/bin/env python3
"""DENSE-DEPTHQ: tools/depth_facts.py without a server: the document is deterministic per seed, sized to the target, every answer is in it exactly where the
question says, look-alike names differ, corrections come after the entry they replace, and parse / score / compare follow the written bar.
   python3 tests/depth_facts_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import depth_facts as D            # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

t1, q1 = D.make(1, 20000); t1b, q1b = D.make(1, 20000); t2, q2 = D.make(2, 20000)
check(t1 == t1b and q1 == q1b and t1 != t2, "the document is the same for a seed and differs between seeds")
check(abs(len(t1) // 4 - 20000) <= 400, f"sized to the target within 2 % ({len(t1) // 4} of 20000 estimated tokens)")
check(len(q1) == 24 and [q["kind"] for q in q1].count("direct") == 12 and [q["kind"] for q in q1].count("corrected") == 6, "24 questions: 12 direct, 6 corrected, 6 reverse")
for q in q1:
    if q["kind"] == "direct":
        who = q["q"].split("assigned to ")[1].rstrip("?")
        ok = f"vault code assigned to {who} is {q['answer']}." in t1
    elif q["kind"] == "corrected":
        who = q["q"].split("vault code of ")[1].rstrip("?")
        ok = t1.index(f"vault code of {who} was changed to {q['answer']}") > t1.index(f"vault code assigned to {who} is")
    else:
        code = q["q"].split("vault code ")[1].split("?")[0]
        ok = f"vault code assigned to {q['answer']} is {code}." in t1
    if not ok:
        check(False, f"answer present and ordered: {q}")
check(not fails, "every answer is in the document (corrections after the entry they replace)")
names = [l.split("assigned to ")[1].split(" is ")[0] for l in t1.splitlines() if "vault code assigned to" in l]
check(len(names) == len(set(names)), f"no two registry entries share a name ({len(names)} entries, look-alikes included)")
txt = "Q1: 123456\nQ2: wrong\n**Q3**: Kalomi Neru\nQ1: " + q1[0]["answer"]
ans = D.parse(txt, 24)
check(ans.get(1) == q1[0]["answer"] and ans.get(3) == "Kalomi Neru" and 4 not in ans, "parse: Q<n> lines, bold numbers, the last line for a number wins")
sc = D.score(q1, {1: q1[0]["answer"], 2: "000000"})
check(sc[0] is True and sc[1] is False and sc[2] is None, "score: right / wrong / missing")
rev = next(i for i, q in enumerate(q1) if q["kind"] == "reverse")
check(D.score(q1, {rev + 1: q1[rev]["answer"].upper()})[rev] is True, "score: a reverse answer matches the name case-blind")
def run(label, correct, missing=0, loop=False, qs=q1):
    sc_ = [True] * correct + [False] * (24 - correct - missing) + [None] * missing
    return {"label": label, "seeds": [{"seed": 1, "questions": qs, "score": sc_, "correct": correct, "missing": missing, "loop": loop, "answers": {}}]}
ref = run("q8_0", 22)
_, v = D.compare(ref, [run("a", 21), run("b", 20), run("c", 22, loop=True), run("d", 22, missing=1), run("e", 23, qs=q2)])
check(v == {"a": "PASS", "b": "FAIL", "c": "FAIL", "d": "FAIL", "e": "FAIL"}, f"compare: the bar (>= ref - 1, no loop, no extra missing, same questions) ({v})")
print("depth facts checks", "FAILED: %d" % len(fails) if fails else "passed")
sys.exit(1 if fails else 0)
