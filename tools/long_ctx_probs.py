#!/usr/bin/env python3
"""long_ctx_probs: does a mode change the answers at a LONG context (LAUNCHER-1354: f16 vs q8_0 KV at 64k), without llama-perplexity's KL mode (which holds the logits of
half the window and was OOM-killed at 64k on the laptop, 12-06).

One request per run to a running llama-server (stock or moe-cache, any OS): the same long prompt, greedy (temperature 0, top_k 1, fixed seed, no prompt cache), n_predict tokens
with n_probs top log-probabilities per generated token. `compare` then gives, per test run against the reference run:
  agree      share of positions where the greedy token is the same (until the first flip; after it the texts differ, so positions are compared up to there and, separately, as
             teacher-forced is NOT possible on a server: said plainly in the report)
  first_flip index of the first differing token (None = identical text)
  kl_top     mean KL(ref || test) over the positions before the first flip, from the top-k lists (probabilities renormalised over the tokens both runs list; a proxy, not the
             full-vocabulary KL of llama-perplexity: read it as 'how much did the next-token distribution move')
  d_logprob  mean |logprob(ref) - logprob(test)| of the chosen token before the first flip
Standard library only.

  long_ctx_probs.py run     --url http://127.0.0.1:8080 --out ref.json [--label f16] [--prompt-file F | --words N] [--n-predict 64] [--n-probs 10] [--seed 1]
  long_ctx_probs.py compare REF.json TEST.json [TEST2.json ...]
Without --prompt-file the prompt is `--words` words of a fixed pseudo-text (deterministic, no private data) followed by a question; choose --words so that the prompt is about
the context to test (about 0.75 words per token: 48000 words is about 64k tokens). Compare runs made with the same prompt, n-predict and seed: `compare` refuses otherwise.
"""
import argparse, hashlib, json, math, os, sys, urllib.request

API_KEY = os.environ.get("LLAMA_API_KEY", "")
_WORDS = ("river stone lantern copper window harvest winter signal market garden paper engine forest ladder anchor thunder velvet harbor quartz meadow compass orchard falcon "
          "marble ribbon lantern bridge canyon cinder valley whistle amber thistle summit").split()


def make_prompt(words):
    """A deterministic long text: numbered sentences from a fixed word list, then a question about the first sentence (so the answer needs the start of the context)."""
    sents = []
    n = 0
    while sum(len(s.split()) for s in sents) < words:
        w = [_WORDS[(n * 7 + k * 3) % len(_WORDS)] for k in range(8)]
        sents.append(f"Note {n + 1}: the {w[0]} and the {w[1]} met near the {w[2]} while the {w[3]} watched the {w[4]} {w[5]} {w[6]} {w[7]}.")
        n += 1
    return "\n".join(sents) + "\nQuestion: in Note 1, which two things met, and near what? Answer in one sentence.\nAnswer:"


def _local(url):
    from urllib.parse import urlparse
    return (urlparse(url).hostname or "") in ("127.0.0.1", "localhost", "::1")


def post(url, body, send_key=False):
    h = {"Content-Type": "application/json"}
    if API_KEY and (_local(url) or send_key):        # Opus critic of 8d355ee9: the key goes only to this machine unless --send-key says otherwise
        h["Authorization"] = "Bearer " + API_KEY
    req = urllib.request.Request(url.rstrip("/") + "/completion", json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read().decode())


def probs_of(resp):
    """[(token, logprob, {token: logprob} of the top list)] from a /completion answer (newer builds: completion_probabilities[].top_logprobs; older: .probs with prob)."""
    out = []
    for c in resp.get("completion_probabilities") or []:
        tok = c.get("token", c.get("content", ""))
        if "top_logprobs" in c:
            top = {t.get("token", t.get("content", "")): t["logprob"] for t in c["top_logprobs"]}
            lp = c.get("logprob", top.get(tok, float("-inf")))
        else:
            tp = {t.get("tok_str", t.get("content", "")): t["prob"] for t in c.get("probs", [])}
            top = {k: math.log(v) if v > 0 else float("-inf") for k, v in tp.items()}
            lp = top.get(tok, float("-inf"))
        out.append((tok, lp, top))
    return out


def cmd_run(a):
    prompt = open(a.prompt_file, encoding="utf-8-sig").read() if a.prompt_file else make_prompt(a.words)
    body = {"prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "top_k": 1, "seed": a.seed, "cache_prompt": False, "n_probs": a.n_probs, "stream": False}
    resp = post(a.url, body, a.send_key)
    p = probs_of(resp)
    rec = {"label": a.label, "n_predict": a.n_predict, "n_probs": a.n_probs, "seed": a.seed, "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
           "prompt_tokens": (resp.get("timings") or {}).get("prompt_n") or resp.get("tokens_evaluated"), "text": resp.get("content", ""),
           "tokens": [{"tok": t, "lp": lp, "top": top} for t, lp, top in p]}
    json.dump(rec, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"{a.label}: {len(p)} tokens, prompt tokens {rec['prompt_tokens']}, saved {a.out}")
    return 0


def kl_top(ref_top, test_top):
    """KL(ref || test) over the tokens both lists hold, each renormalised over that common set (a proxy; None when fewer than 2 common tokens)."""
    common = [t for t in ref_top if t in test_top]
    if len(common) < 2:
        return None
    pr = [math.exp(ref_top[t]) for t in common]
    pt = [math.exp(test_top[t]) for t in common]
    sr, st = sum(pr), sum(pt)
    if sr <= 0 or st <= 0:
        return None
    return sum((r / sr) * math.log((r / sr) / max(t / st, 1e-12)) for r, t in zip(pr, pt) if r > 0)


def compare(ref, test):
    if (ref["prompt_sha"], ref["n_predict"], ref["seed"]) != (test["prompt_sha"], test["n_predict"], test["seed"]):
        raise SystemExit("compare refuses: the runs used another prompt, n_predict or seed")
    rt, tt = ref["tokens"], test["tokens"]
    n = min(len(rt), len(tt))
    flip = next((i for i in range(n) if rt[i]["tok"] != tt[i]["tok"]), None)
    upto = n if flip is None else flip
    kls = [k for k in (kl_top(rt[i]["top"], tt[i]["top"]) for i in range(upto)) if k is not None]
    dl = [abs(rt[i]["lp"] - tt[i]["lp"]) for i in range(upto) if math.isfinite(rt[i]["lp"]) and math.isfinite(tt[i]["lp"])]
    return {"label": test["label"], "compared_tokens": upto, "first_flip": flip, "identical_text": flip is None and len(rt) == len(tt),
            "kl_top_mean": (sum(kls) / len(kls)) if kls else None, "d_logprob_mean": (sum(dl) / len(dl)) if dl else None,
            "prompt_tokens": (ref.get("prompt_tokens"), test.get("prompt_tokens"))}


def cmd_compare(a):
    ref = json.load(open(a.ref, encoding="utf-8-sig"))
    for f in a.tests:
        r = compare(ref, json.load(open(f, encoding="utf-8-sig")))
        print(f"{ref['label']} -> {r['label']}: " + ", ".join(f"{k} {v}" for k, v in r.items() if k != "label"))
    print("note: greedy runs diverge after the first flip, so the distribution numbers cover only the positions before it; a proxy from top-k lists, not llama-perplexity's KL.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8080"); r.add_argument("--out", required=True); r.add_argument("--label", default="run")
    r.add_argument("--prompt-file"); r.add_argument("--words", type=int, default=48000); r.add_argument("--n-predict", type=int, default=64)
    r.add_argument("--n-probs", type=int, default=10); r.add_argument("--seed", type=int, default=1)
    r.add_argument("--send-key", action="store_true", help="send LLAMA_API_KEY to a server that is not on this machine (default: only to localhost)")
    c = sp.add_parser("compare"); c.add_argument("ref"); c.add_argument("tests", nargs="+")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
