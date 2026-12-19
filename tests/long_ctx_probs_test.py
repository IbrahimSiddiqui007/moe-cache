#!/usr/bin/env python3
"""long_ctx_probs_test (LAUNCHER-1354 tool): a fake llama-server answers /completion with canned top-k log-probabilities; run + compare are checked. No model."""
import json, math, os, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import long_ctx_probs as L  # noqa: E402
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


def comp(tokens, shift=0.0):
    out = []
    for i, t in enumerate(tokens):
        out.append({"token": t, "logprob": math.log(0.6) + shift, "top_logprobs": [{"token": t, "logprob": math.log(0.6) + shift}, {"token": "x%d" % i, "logprob": math.log(0.3)}, {"token": "y", "logprob": math.log(0.1)}]})
    return out


ANS = {"toks": ["The", " river", " met", " stone"]}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        H.last = body
        resp = {"content": "".join(ANS["toks"]), "timings": {"prompt_n": 123}, "completion_probabilities": comp(ANS["toks"], ANS.get("shift", 0.0))}
        data = json.dumps(resp).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}"
with tempfile.TemporaryDirectory() as t:
    ref, same, shifted, flipped = (os.path.join(t, n + ".json") for n in ("ref", "same", "shifted", "flipped"))
    L.main(["run", "--url", url, "--out", ref, "--label", "f16", "--words", "50", "--n-predict", "4"])
    check(H.last["temperature"] == 0 and H.last["top_k"] == 1 and H.last["cache_prompt"] is False and H.last["n_probs"] == 10 and H.last["seed"] == 1, "request is greedy, seeded, no prompt cache, n_probs set")
    L.main(["run", "--url", url, "--out", same, "--label", "q8", "--words", "50", "--n-predict", "4"])
    ANS["shift"] = -0.2
    L.main(["run", "--url", url, "--out", shifted, "--label", "q8s", "--words", "50", "--n-predict", "4"])
    ANS["shift"] = 0.0; ANS["toks"] = ["The", " river", " met", " harbor"]
    L.main(["run", "--url", url, "--out", flipped, "--label", "q8f", "--words", "50", "--n-predict", "4"])
    R = json.load(open(ref))
    r = L.compare(R, json.load(open(same)))
    check(r["identical_text"] and r["first_flip"] is None and abs(r["kl_top_mean"]) < 1e-9 and r["d_logprob_mean"] < 1e-9, f"identical runs: no flip, KL 0 ({r})")
    r = L.compare(R, json.load(open(shifted)))
    check(r["identical_text"] and r["d_logprob_mean"] > 0.19 and r["kl_top_mean"] > 0, f"same text, moved distribution: logprob difference {r['d_logprob_mean']:.2f}, KL {r['kl_top_mean']:.4f}")
    r = L.compare(R, json.load(open(flipped)))
    check(r["first_flip"] == 3 and r["compared_tokens"] == 3 and not r["identical_text"], f"a changed 4th token: first flip at 3, 3 positions compared ({r})")
    other = json.load(open(same)); other["seed"] = 2
    try:
        L.compare(R, other); check(False, "other seed refused")
    except SystemExit:
        check(True, "compare refuses another seed / prompt / n_predict")
    check(L._local("http://127.0.0.1:8080") and L._local("http://localhost:1/x") and not L._local("http://192.168.1.5:8080") and not L._local("https://example.org"), "1354 tool: LLAMA_API_KEY goes only to localhost unless --send-key (Opus critic of 8d355ee9)")
    p1, p2 = L.make_prompt(100), L.make_prompt(100)
    check(p1 == p2 and len(p1.split()) >= 100 and "Question:" in p1, "the default prompt is deterministic and long enough")
    old = {"completion_probabilities": [{"content": "a", "probs": [{"tok_str": "a", "prob": 0.7}, {"tok_str": "b", "prob": 0.3}]}]}
    pr = L.probs_of(old)
    check(pr[0][0] == "a" and abs(pr[0][1] - math.log(0.7)) < 1e-9, "older server format (probs with prob) is read too")
print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
