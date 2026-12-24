#!/usr/bin/env python3
"""Rule 2 (owner 12-21, 12-22): every public speed number says "drafting off"; the only exception is GLM-5.3-Flash, published with MTP on and
labelled "MTP on". `bench-record lint` (bin/moe_cache_claims.py) checks the label on the line, its table header or its heading; the claim behind
the line records its setting (`drafting:` front matter) and its runs must not say MTP was on; README says drafting adds more on top.
Standard library only.   python3 tests/drafting_claims_label_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache_claims as m

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

CLAIMS = {"q": {"id": "q", "title": "Qwen3.6-35B-A3B at 64k", "runs": ["r1"], "drafting": "off"},
          "g": {"id": "g", "title": "GLM-5.3-Flash at 64k", "runs": ["r2"], "drafting": "mtp on"},
          "n": {"id": "n", "title": "Qwen3.6-35B-A3B, no field", "runs": ["r1"]},
          "w": {"id": "w", "title": "Qwen3.6-35B-A3B, wrong runs", "runs": ["r3"], "drafting": "off"},
          "gq": {"id": "gq", "title": "Qwen3.6-35B-A3B", "runs": ["r1"], "drafting": "mtp on"}}
STATUS = {k: ("current", "") for k in CLAIMS}
RUNS = {"r1": {"settings": {"mtp": "no"}}, "r2": {"settings": {"mtp": "yes"}}, "r3": {"settings": {"mtp": "yes"}}}


def lint(text, name="results.md", claims=CLAIMS):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name)
        open(p, "w", encoding="utf-8").write(text)
        return m.lint_file(p, claims, {k: ("current", "") for k in claims}, runs=RUNS)[0]


def kinds(probs):
    return [(n, k) for n, k, _ in probs]


# the line itself
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:q -->\n")) == [], "a labelled line with a labelled claim passes")
check(kinds(lint("decode 36.0 tok/s <!-- claim:q -->\n")) == [(1, "no drafting label")], "a speed line without the label fails")
check(kinds(lint("prompts 2.5× faster <!-- claim:q -->\n")) == [(1, "no drafting label")], "a ratio (2.5×) is a speed number too")
check(kinds(lint("prompts +12 % <!-- claim:q -->\n")) == [(1, "no drafting label")], "a percent is a speed number too")
# the table header and the heading carry it for their lines
check(kinds(lint("| | A | B (drafting off) |\n|---|---|---|\n| decode | 35.5 tok/s | 36.0 tok/s <!-- claim:q --> |\n")) == [], "the table's header row carries the label")
check(kinds(lint("## Speeds on our test PC, drafting off\n\nSome words.\n\ndecode 36.0 tok/s <!-- claim:q -->\n")) == [], "the nearest heading carries the label")
check(kinds(lint("## Speeds, drafting off\n\n## Other\n\ndecode 36.0 tok/s <!-- claim:q -->\n")) == [(5, "no drafting label")], "a heading further up does not carry it past a newer heading")
check(kinds(lint("| decode (drafting off) |\n|---|\n| 1 |\n\nAfter the table: 36.0 tok/s <!-- claim:q -->\n")) == [(5, "no drafting label")], "a table header does not carry past its table")
check(kinds(lint("<table>\n<tr><th>arm</th><th>decode, drafting off</th></tr>\n<tr><td>B</td><td>36.0 tok/s</td></tr><!-- claim:q -->\n</table>\n", "card.html")) == [],
      "HTML: the first <tr> of the table carries the label")
# GLM-5.3-Flash: MTP on, and only there
check(kinds(lint("GLM-5.3-Flash decode 52 tok/s, MTP on <!-- claim:g -->\n")) == [], "GLM-5.3-Flash with \"MTP on\" passes")
check(kinds(lint("GLM-5.3-Flash decode 52 tok/s, drafting off <!-- claim:g -->\n")) == [(1, "no drafting label")], "GLM-5.3-Flash needs \"MTP on\", not \"drafting off\"")
check(kinds(lint("decode 52 tok/s, MTP on <!-- claim:g -->\n")) == [], "the claim's title names GLM-5.3-Flash: the line may leave the model out")
check(kinds(lint("Qwen decode 36 tok/s, MTP on <!-- claim:q -->\n")) == [(1, "no drafting label")], "\"MTP on\" on a number that is not GLM-5.3-Flash fails")
# the claim behind the line
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:n -->\n")) == [(1, "claim drafting")], "a cited claim with no drafting field fails")
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:w -->\n")) == [(1, "claim drafting")], "a claim that says drafting off while its run records mtp yes fails")
check(kinds(lint("decode 36.0 tok/s, MTP on <!-- claim:gq -->\n")) == [(1, "no drafting label"), (1, "claim drafting")], "a non-GLM claim with drafting mtp on fails")
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:n -->\nprefill 775 tok/s, drafting off <!-- claim:n -->\n")) == [(1, "claim drafting")],
      "a claim's own problem is reported once per file")
check(m.claim_drafting_problem(CLAIMS["q"], RUNS) is None and m.claim_drafting_problem(CLAIMS["g"], RUNS) is None, "claim check: the two good claims pass")
# README's line that drafting adds more on top
check(kinds(lint("decode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [(0, "no drafting line")], "README with speeds and no 'drafting adds more' line fails")
check(kinds(lint("Drafting is on for users and adds more on top.\n\ndecode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [], "README with that line passes")
check(kinds(lint("No speed here.\n", "README.md")) == [], "README without speed numbers needs no such line")
# critic 0d3ff60e round 1
check(kinds(lint("<table>\n<tr><th>arm</th><th>decode, drafting off</th></tr>\n<tr>\n<td>B</td><td>36.0 tok/s</td><!-- claim:q -->\n</tr>\n<tr>\n<td>C</td><td>37.0 tok/s</td><!-- claim:q -->\n</tr>\n</table>\n", "card.html")) == [],
      "F7: a multi-line HTML table keeps its header label for every row")
check(kinds(lint("Note: drafting stays off in tests; turn it on for more.\n\ndecode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [(0, "no drafting line")],
      "F8a: a sentence that only mentions drafting and 'more' is not the drafting line")
check(kinds(lint("Drafting is on by default and adds about a third on top of these numbers.\n\ndecode 36.0 tok/s, drafting off <!-- claim:q -->\n", "README.md")) == [],
      "F8a: 'on by default ... on top' is the drafting line")
check(kinds(lint("+20 % less memory <!-- claim:q -->\n")) == [], "F8b: a percent with no speed word is not a speed number")
check(kinds(lint("| model | memory |\n|---|---|\n| Qwen | -12 % <!-- claim:q --> |\n")) == [], "F8b: ...also in a table with no speed word")
check(kinds(lint("| model | decode |\n|---|---|\n| Qwen | +12 % <!-- claim:q --> |\n")) == [(3, "no drafting label")], "F8b: a percent under a speed header is a speed number")
check(kinds(lint("## Qwen3.6-35B-A3B and GLM-5.3-Flash\n\nQwen3.6-35B-A3B decode 36 tok/s, drafting off <!-- claim:q -->\nGLM-5.3-Flash decode 52 tok/s, MTP on <!-- claim:g -->\n")) == [],
      "F8c: under a heading naming both, each line is judged by the model it names")
check(kinds(lint("## GLM-5.3-Flash\n\ndecode 52 tok/s, MTP on <!-- claim:g -->\n")) == [], "F8c: a line naming no model still takes GLM-5.3-Flash from its heading")
RUNS.update({"r4": {"settings": {"mtp": "on in the mtp arm only (--mtp)"}}, "r5": {"settings": {"mtp": "not recorded"}}, "r6": {"settings": {"mtp": "no"}}})
for cid, rid, want, what in (("a4", "r4", False, "F9: a run with an MTP arm cannot back a drafting-off claim"),
                             ("a5", "r5", False, "F9: a run that did not record MTP cannot back a drafting claim"),
                             ("a6", "r6", True, "F9: a run with mtp no backs a drafting-off claim")):
    _c = {"id": cid, "title": "Qwen3.6-35B-A3B", "runs": [rid], "drafting": "off"}
    check((m.claim_drafting_problem(_c, RUNS) is None) == want, what + f" ({m.claim_drafting_problem(_c, RUNS)})")
check(m.claim_drafting_problem({"id": "g6", "title": "GLM-5.3-Flash", "runs": ["r6"], "drafting": "mtp on"}, RUNS) is not None, "F9: a GLM claim saying MTP on whose run says mtp no fails")
RUNS["r7"] = {"settings": {"mtp": "no", "command_line": "llama-server -m m.gguf --spec-type ngram-simple -c 65536"}}
check(m.claim_drafting_problem({"id": "a7", "title": "Qwen3.6-35B-A3B", "runs": ["r7"], "drafting": "off"}, RUNS) is not None, "a drafting-off claim whose run's command line has --spec-type ngram-simple fails")
RUNS["r8"] = {"settings": {"mtp": "no", "command_line": "llama-server -m m.gguf -c 65536 -fa on"}}
check(m.claim_drafting_problem({"id": "a8", "title": "Qwen3.6-35B-A3B", "runs": ["r8"], "drafting": "off"}, RUNS) is None, "mtp no and no --spec-type on the command line: drafting off is proven")
with tempfile.TemporaryDirectory() as _d:     # F10: set the field on an existing claim with the tool
    os.makedirs(os.path.join(_d, "claims")); os.makedirs(os.path.join(_d, "runs"))
    _src = "---\nid: \"x1\"\nruns: []\ncells: []\nvalid_moe_cache: [\"0.3.10\", \"0.3.10\"]\nvalid_llama_builds: [1, 1]\nwithdrawn: \"\"\nextra_key: 5\n---\n# Qwen3.6-35B-A3B decode\n\nbody\n"
    open(os.path.join(_d, "claims", "x1.md"), "w").write(_src)
    _rc = m.main(["--dir", _d, "claim", "set-drafting", "x1", "--drafting", "off"])
    _new = open(os.path.join(_d, "claims", "x1.md")).read()
    check(_rc == 0 and m.parse_claim(_new).get("drafting") == "off" and "extra_key: 5" in _new and _new.endswith("# Qwen3.6-35B-A3B decode\n\nbody\n"),
          "F10: claim set-drafting writes the field and keeps every other line")
    m.main(["--dir", _d, "claim", "set-drafting", "x1", "--drafting", "mtp on"])
    _new = open(os.path.join(_d, "claims", "x1.md")).read()
    check(_new.count("drafting: ") == 1 and m.parse_claim(_new).get("drafting") == "mtp on", "F10: a second set-drafting replaces the field, not a second line")
# lines that are not speeds and code are left alone
check(kinds(lint("```\ndecode 36 tok/s\n```\n")) == [], "fenced code is not public speed text")
# the claim file round trip keeps the field
c = {"id": "z", "title": "t", "statement": "s", "runs": [], "cells": [], "valid_moe_cache": ["0.3.10", "0.3.10"], "valid_llama_builds": [1, 1], "withdrawn": "", "drafting": "off"}
check(m.parse_claim(m.render_claim(c)).get("drafting") == "off", "render_claim / parse_claim keep `drafting:`")
c.pop("drafting")
check("drafting" not in m.parse_claim(m.render_claim(c)), "an old claim without the field is written as before")

print("drafting claims label test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
