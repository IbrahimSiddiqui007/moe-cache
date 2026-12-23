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
# lines that are not speeds and code are left alone
check(kinds(lint("```\ndecode 36 tok/s\n```\n")) == [], "fenced code is not public speed text")
# the claim file round trip keeps the field
c = {"id": "z", "title": "t", "statement": "s", "runs": [], "cells": [], "valid_moe_cache": ["0.3.10", "0.3.10"], "valid_llama_builds": [1, 1], "withdrawn": "", "drafting": "off"}
check(m.parse_claim(m.render_claim(c)).get("drafting") == "off", "render_claim / parse_claim keep `drafting:`")
c.pop("drafting")
check("drafting" not in m.parse_claim(m.render_claim(c)), "an old claim without the field is written as before")

print("drafting claims label test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
