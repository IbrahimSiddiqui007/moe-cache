# Adaptive draft policy (DECODE-1741): design

Status: design and reference model only. Not built into the engine yet. The engine part is built only if the P0b kill screen passes its bar (its spec is kept outside this repository); if P0b fails, this branch stays unmerged.

## What it does

At each decode step the policy picks **which drafter runs** (n-gram, MTP, none) and **how many tokens it drafts** (0..n_max). It never changes how the target model verifies a draft. So the output is the same as drafting gives today (greedy: same tokens; sampling: the same distribution through the existing rejection sampler), and `--exact` still turns every drafter off.

## Inputs (all already computed by the engine; nothing new is run on the GPU)

| Input | Where it comes from | Cost |
|---|---|---|
| Step time t (ms) of the last decode, drafted count n, whether a full checkpoint was saved, whether it was restored | the server's decode loop (the P0a trace measures the same points) | a clock read |
| Accepted count k of the last draft, and the drafter that made it | `common_speculative_accept` | none |
| n-gram match length m of the current candidate draft | ngram-simple's lookup (runs first today) | already done |
| Drafter confidence q_i per drafted position (MTP head softmax prob of its own pick) | MTP draft, as the existing p_min check reads it | already done |
| Target confidence g of the last sampled token (top-1 prob) | the sampler's candidate array, when the chain already ran softmax; else "unknown" | one read |
| Regime r (think / prose / code-JSON / tool-call) | a small state machine over the emitted token text | O(token text length) |

Full-vocab entropy is NOT used: computing it costs one exp per vocab entry (about 150k), far over the 5 us budget. The "zero-lag entropy gate" uses the target's top-1 prob g of the last sampled token (a one-read proxy for low entropy) and, for MTP, its own q_1.

## Verify-cost model (3 parameters, fitted online)

    t_step(n) = a + b * n + c * x

- a: plain step time (n = 0), b: added time per drafted token in the verify batch, c: cost of the checkpoint path, x = 1 when the step took a full checkpoint (n > n_rs_seq, or n-gram without an MTP drafter, since n_rs_seq is 0 then; see common.h need_n_rs_seq).
- **The third feature x is provisional:** the P0a trace says which term dominates (save, restore + replay, wide verify, first-use of a batch shape). If restore + replay dominates, x becomes "1 if a checkpoint was restored", and the expected cost uses P(reject) = 1 - prod(p_i).
- Fitted by recursive least squares on the features [1, n, x] with forgetting factor 0.98 (about the last 50 steps), started from a = the first plain step, b = a / 8, c = a / 4 (priors; they only matter for the first few steps). Steps over 4x the current prediction are skipped as outliers (a prompt chunk, a first-use shape, a swap).
- Drafting time d (ms per drafted token) is measured directly per drafter, not fitted.

## Acceptance model

- p[drafter][regime][i]: the chance that drafted position i is accepted given positions before it were, an exponential moving average (weight 1/32) of accept/reject events, per drafter, per regime, positions 1..16. Prior 0.5 for n-gram, 0.7 for MTP position 1 and 0.5 after.
- n-gram also scales p by match length: p_ngram(i) is read from the bucket of m (1-2, 3-5, 6+).
- MTP position 1 uses min(p, q_1) when q_1 is known: a low head confidence pulls the estimate down (the stock p_min stop, made continuous).

## Decision (the waterfall, about 40 multiply-adds, well under 5 us)

    E(n) = 1 + sum_{j=1..n} prod_{i<=j} p_i           expected tokens this step
    C(n) = a + b*n + c*x(n) + d*n                     expected time this step
    rate(n) = E(n) / C(n)

1. Gate: if g is known and g < g_min (the target is unsure, so drafts rarely match), draft nothing this step (n = 0). g_min starts at 0.3 and is a named constant, not tuned per model.
2. n-gram first (it is a lookup, already done): best n_ng = argmax rate over 1..min(len(candidate), n_max).
3. MTP: best n_mtp = argmax rate over 1..n_max_mtp (its p and d).
4. Pick the drafter with the highest rate; if rate(0) = 1/a beats both, draft nothing.
5. Shrink on reject (the plan's fixed rule, kept as a safety floor): after a rejection at position i, the cap for that drafter in that regime is i for the next 4 steps.

## Regimes (4)

| Regime | Enters on | Leaves on |
|---|---|---|
| think | `<think>` in the emitted text | `</think>` |
| tool-call | `<tool_call>`, or `{"name"` at the start of a line | the matching close tag, or brace depth back to 0 |
| code-JSON | a code fence line, or `{` / `[` at line start | the closing fence, or brace depth back to 0 |
| prose | everything else | |

Regimes only select which acceptance table is read and updated. Per plan v2 (P2), the regime split is kept only if the logs show acceptance differing by more than 15 points between regimes; otherwise one table is used.

## Off switches and print line

- `--no-spec-policy` (launcher) turns the policy off: the drafters run as today.
- `--exact` turns all drafting off, the policy included.
- One start line: `adaptive draft policy on (n-gram then MTP, cost model fitted at run time); --no-spec-policy turns it off`.

## Tests

- `tools/spec_policy_ref.py` is the reference model (pure Python, no engine).
- `tests/spec_policy_ref_test.py` checks it and writes nothing; `tests/data/spec_policy_golden.json` holds input/decision vectors that the C++ port must reproduce exactly (same n and drafter for every vector), so the engine code is checked against the reference without a model.
