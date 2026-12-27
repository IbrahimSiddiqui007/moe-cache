#!/usr/bin/env python3
"""Checks tools/spec_policy_ref.py (DECODE-1741 reference model) and that tests/data/spec_policy_golden.json is current.
Writes nothing. Run: python3 tests/spec_policy_ref_test.py"""
import json
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import spec_policy_ref as sp  # noqa: E402


class CostModelTest(unittest.TestCase):
    def test_starts_only_from_plain_step(self):
        c = sp.CostModel()
        self.assertFalse(c.observe(4, 1, 80.0))
        self.assertFalse(c.ready())
        self.assertTrue(c.observe(0, 0, 40.0))
        self.assertEqual(c.theta, [40.0, 5.0, 10.0])

    def test_converges_on_noisy_steps(self):
        rng = random.Random(7)
        c = sp.CostModel()
        c.observe(0, 0, 50.0)
        for _ in range(400):
            n = rng.randint(0, 16)
            x = 1 if n > 1 else 0
            c.observe(n, x, 50.0 + 6.0 * n + 20.0 * x + rng.uniform(-1.0, 1.0))
        a, b, cc = c.theta
        self.assertAlmostEqual(a, 50.0, delta=1.5)
        self.assertAlmostEqual(b, 6.0, delta=0.3)
        self.assertAlmostEqual(cc, 20.0, delta=2.0)

    def test_outlier_skipped(self):
        c = sp.CostModel()
        c.observe(0, 0, 50.0)
        before = list(c.theta)
        self.assertFalse(c.observe(0, 0, 50.0 * 5))     # a prompt chunk or first-use shape
        self.assertEqual(c.theta, before)

    def test_never_negative(self):
        c = sp.CostModel()
        c.observe(0, 0, 50.0)
        for _ in range(50):
            c.observe(8, 1, 51.0)      # drafting looks free: b and c must not go below 0
        self.assertGreaterEqual(c.theta[1], 0.0)
        self.assertGreaterEqual(c.theta[2], 0.0)


class RegimeTest(unittest.TestCase):
    def run_text(self, chunks):
        r = sp.Regime()
        return [r.feed(t) for t in chunks]

    def test_think(self):
        self.assertEqual(self.run_text(["a", "<think>", "x", "</think>", "b"]), ["prose", "think", "think", "prose", "prose"])

    def test_think_tag_split_across_tokens(self):
        self.assertEqual(self.run_text(["<thi", "nk>", "y", "</th", "ink>"]), ["prose", "think", "think", "think", "prose"])

    def test_fence(self):
        self.assertEqual(self.run_text(["see\n", "```py\n", "x = {1}\n", "```", "\nok"]), ["prose", "code", "code", "prose", "prose"])

    def test_json_at_line_start(self):
        self.assertEqual(self.run_text(["\n", '{"a": [1, ', "2]", "}", " done"]), ["prose", "code", "code", "prose", "prose"])

    def test_brace_mid_line_is_prose(self):
        self.assertEqual(self.run_text(["set {x}"]), ["prose"])

    def test_tool_call(self):
        self.assertEqual(self.run_text(["<tool_call>", '{"name": "f", "arguments": {"a": 1}}']), ["tool", "prose"])
        self.assertEqual(self.run_text(["<tool_call>", "\nf(x)\n", "</tool_call>"]), ["tool", "tool", "prose"])


class PolicyTest(unittest.TestCase):
    def warm(self, **kw):
        p = sp.Policy(**kw)
        p.observe(sp.NONE, 0, 0, 50.0)
        return p

    def test_nothing_before_first_plain_step(self):
        self.assertEqual(sp.Policy().decide(8, 6), (sp.NONE, 0))

    def test_gate_on_unsure_target(self):
        p = self.warm()
        self.assertEqual(p.decide(8, 6, q1=0.9, g=sp.G_MIN / 2), (sp.NONE, 0))
        self.assertNotEqual(p.decide(8, 6, q1=0.9, g=0.99)[0], sp.NONE)

    def test_long_match_prefers_ngram(self):
        p = self.warm(n_rs_seq=0)
        dr, n = p.decide(12, 9, q1=0.6)
        self.assertEqual(dr, sp.NGRAM)
        self.assertGreater(n, 1)

    def test_bounds(self):
        p = self.warm(n_max=4, n_max_mtp=2)
        for ng_len in range(0, 20):
            dr, n = p.decide(ng_len, 9)
            self.assertLessEqual(n, 4)
            if dr == sp.NGRAM:
                self.assertLessEqual(n, ng_len)
            if dr == sp.MTP:
                self.assertLessEqual(n, 2)

    def test_no_mtp_falls_back_to_none(self):
        p = self.warm(have_mtp=False)
        self.assertEqual(p.decide(0, 0), (sp.NONE, 0))

    def test_shrink_on_reject_then_recover(self):
        p = self.warm(n_rs_seq=0)
        dr, n = p.decide(12, 9)
        self.assertEqual(dr, sp.NGRAM)
        p.observe(dr, n, 2, 50.0 + 6 * n, ngram_match=9)
        self.assertLessEqual(p.decide(12, 9)[1], 2)
        for _ in range(sp.SHRINK_STEPS):
            p.observe(sp.NONE, 0, 0, 50.0)
        self.assertGreater(p.decide(12, 9)[1], 2)

    def test_bad_ngram_learns_to_stop(self):
        p = self.warm(n_rs_seq=0, have_mtp=False)
        for _ in range(200):
            dr, n = p.decide(8, 1)
            if dr == sp.NONE:
                p.observe(sp.NONE, 0, 0, 50.0)
            else:
                p.observe(dr, n, 0, 50.0 + 6 * n + 25.0, ngram_match=1)
        self.assertEqual(p.decide(8, 1), (sp.NONE, 0))


class GoldenTest(unittest.TestCase):
    def test_golden_current(self):
        with open(os.path.join(ROOT, "tests", "data", "spec_policy_golden.json"), encoding="utf-8") as f:
            stored = json.load(f)["vectors"]
        self.assertEqual(json.loads(json.dumps(sp.golden_vectors())), stored,
                         "regenerate: python3 tools/spec_policy_ref.py --write-golden tests/data/spec_policy_golden.json")

    def test_golden_uses_every_drafter_and_regime(self):
        v = sp.golden_vectors()
        self.assertEqual({x["drafter"] for x in v}, {sp.NONE, sp.NGRAM, sp.MTP})
        self.assertEqual({x["regime"] for x in v}, set(sp.REGIMES))


if __name__ == "__main__":
    unittest.main()
