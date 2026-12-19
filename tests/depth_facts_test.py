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
    return {"label": label, "gen": D.GEN, "tokens": 65536, "questions": 24, "model": "m.gguf", "build": "b1", "n_ctx": 70000,
            "seeds": [{"seed": 1, "questions": qs, "score": sc_, "correct": correct, "missing": missing, "loop": loop, "answers": {}, "prompt_sha256": "p1"}]}
ref = run("q8_0", 22)
_, v = D.compare(ref, [run("a", 21), run("b", 20), run("c", 22, loop=True), run("d", 22, missing=1), run("e", 23, qs=q2)])
check(v == {"a": "PASS", "b": "FAIL", "c": "FAIL", "d": "FAIL", "e": "FAIL"}, f"compare: the bar (>= ref - 1, no loop, no extra missing, same questions) ({v})")
# critic 7d636f2a high 3: mismatched runs are refused, empty answers never pass, a weak reference never gives PASS
def run2(label, correct, missing=0, **kw):
    r = run(label, correct, missing); r.update(dict({"gen": D.GEN, "tokens": 65536, "questions": 24, "model": "m.gguf", "build": "b1", "n_ctx": 70000}, **kw)); return r
ref2 = run2("q8_0", 22)
_, v = D.compare(ref2, [run2("same", 22), run2("depth", 22, tokens=8192), run2("model", 22, model="other.gguf"), run2("build", 22, build="b2"), run2("gen", 22, gen=1)])
check(v == {"same": "PASS", "depth": "MISMATCH", "model": "MISMATCH", "build": "MISMATCH", "gen": "MISMATCH"}, f"compare: another depth, model, build or generator is refused ({v})")
empty_ref, empty_arm = run2("q8_0", 0, missing=24), run2("empty", 0, missing=24)
lines, v = D.compare(empty_ref, [empty_arm])
check(v == {"empty": "FAIL"} and any("WEAK REFERENCE" in x for x in lines) and "same answer as ref 0/24" in lines[-1], f"compare: two empty answer sets FAIL, never agree ({v})")
_, v = D.compare(run2("q8_0", 10), [run2("a", 10)])
check(v == {"a": "WEAK"}, f"compare: a reference under half right gives WEAK, not PASS ({v})")
r1, r2 = run2("q8_0", 22), run2("a", 22)
r1["seeds"][0]["prompt_tokens"], r2["seeds"][0]["prompt_tokens"] = 65000, 33000
_, v = D.compare(r1, [r2])
check(v == {"a": "MISMATCH"}, f"compare: a seed with another prompt size is MISMATCH, as documented ({v})")
# critic b16e4ae9: identity fields that are missing or empty never compare equal; the rendered prompt is compared; the parser stays on its line
_, v = D.compare(run2("q8_0", 22, build=""), [run2("a", 22, build="")])
check(v == {"a": "MISMATCH"}, f"compare: an empty build in both runs is MISMATCH (not recorded), not equal ({v})")
_, v = D.compare(run2("q8_0", 22, model=None), [run2("a", 22, model=None)])
check(v == {"a": "MISMATCH"}, f"compare: a model recorded in neither run is MISMATCH ({v})")
r1, r2 = run2("q8_0", 22), run2("a", 22); r2["seeds"][0]["prompt_sha256"] = "p2"
_, v = D.compare(r1, [r2])
check(v == {"a": "MISMATCH"}, f"compare: another rendered prompt is MISMATCH ({v})")
pa = D.parse("Q1:\nQ2: 123\nQ3: ...\nQ4: 456", 24)
check(pa == {2: "123", 4: "456"}, f"parse: an empty Q1 does not swallow the Q2 line, and a punctuation-only Q3 is no answer ({pa})")
e1, e2 = run2("q8_0", 22), run2("a", 22)
e1["seeds"][0]["answers"], e2["seeds"][0]["answers"] = {"1": ""}, {"1": ""}
lines, _ = D.compare(e1, [e2])
check("same answer as ref 0/24" in lines[-1], f"compare: two empty answers never agree ({lines[-1][:80]})")
import json as _j, tempfile as _tf, contextlib as _cl, io as _io
with _tf.TemporaryDirectory() as _d:
    fr, fa, fb = (os.path.join(_d, x) for x in ("r.json", "a.json", "b.json"))
    _j.dump(run2("q8_0", 22), open(fr, "w")); _j.dump(run2("a", 22), open(fa, "w")); _j.dump(run2("b", 15), open(fb, "w"))
    codes = []
    for arms in ([fa], [fa, fb]):
        sys.argv = ["depth_facts.py", "compare", fr] + arms
        with _cl.redirect_stdout(_io.StringIO()):
            codes.append(D.main())
    check(codes == [0, 1], f"compare CLI: exit 0 only when every arm passes ({codes})")
    # critic c355c01f high 2: two arms with one label: refused (a later PASS hid the earlier FAIL)
    fa2 = os.path.join(_d, "a2.json"); _j.dump(run2("a", 15), open(fa2, "w"))
    sys.argv = ["depth_facts.py", "compare", fr, fa2, fa]
    out = _io.StringIO()
    with _cl.redirect_stdout(out):
        dcode = D.main()
    check(dcode == 2 and "same label" in out.getvalue(), f"compare CLI: two arms named 'a' (15/24 then 22/24) are refused, exit {dcode}")
pz = D.parse("Q1: ___\nQ2: 123\nQ2: ...", 24)
check(pz == {}, f"parse: underscores only is no answer, and a later empty Q2 line wins over the earlier 123 (critic c355c01f low) ({pz})")
# critic 7d636f2a med 4: questions across the whole document
for seed in (1, 2, 3):
    _, qs = D.make(seed, 20000)
    deep = max(q["depth"] for q in qs); shallow = min(q["depth"] for q in qs)
    kinds_deep = {q["kind"] for q in qs if q["depth"] > 0.66}
    check(deep > 0.9 and shallow < 0.1 and kinds_deep == {"direct", "corrected", "reverse"},
          f"seed {seed}: questions from {shallow:.2f} to {deep:.2f} of the document, every kind in the last third ({sorted(kinds_deep)})")
print("depth facts checks", "FAILED: %d" % len(fails) if fails else "passed")
sys.exit(1 if fails else 0)
