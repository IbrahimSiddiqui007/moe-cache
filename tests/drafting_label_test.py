#!/usr/bin/env python3
"""TOOLS-1614 (plan review F10): tools/conversation_bench.py and tools/agent_bench.py record what drafting the server really ran: /props `speculative.types` read once and the responses'
timings `draft_n` / `draft_n_accepted` summed, with a label (mtp / ngram / both / draft / none / not recorded). Against a fake llama-server, no model.
   python3 tests/drafting_label_test.py"""
import http.server, json, os, socketserver, sys, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import conversation_bench as cb  # noqa: E402
import agent_bench as ab  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        pr = {"default_generation_settings": {"n_ctx": 4096}}
        if self.server.spec is not None:
            pr["speculative"] = self.server.spec
        b = json.dumps(pr).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            b = json.dumps({"tokens": list(range(len(body.get("content", "")) // 4))}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "Answer " + "word " * 20}}]}).encode() + b"\n\n")
        tm = {"prompt_n": 10, "cache_n": 0, "prompt_ms": 100.0, "prompt_per_second": 100.0, "predicted_n": 16, "predicted_ms": 1600.0, "predicted_per_second": 10.0}
        if self.server.draft is not None:
            tm.update(draft_n=self.server.draft, draft_n_accepted=self.server.draft // 2)
        msgs = body.get("messages") or []
        self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": sum(len(m["content"]) // 4 + 8 for m in msgs), "completion_tokens": 16}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start(spec, draft):
    s = Srv(("127.0.0.1", 0), Fake)
    s.spec, s.draft = spec, draft
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_address[1]}"


quiet = lambda *a, **k: None

# ---- label from the server's types and the summed draft_n
check(cb.drafting_label([], 0) == "none" and cb.drafting_label([], None) == "none", "no types and no drafting: none")
check(cb.drafting_label(None, None) == "not recorded", "no /props types and no draft_n anywhere: not recorded")
check(cb.drafting_label(["draft-mtp"], 0) == "mtp" and cb.drafting_label(["ngram-mod"], 0) == "ngram", "types name the kind: mtp / ngram")
check(cb.drafting_label(["draft-mtp", "ngram-simple"], 5) == "both" and cb.drafting_label(["draft-simple"], 5) == "draft", "both / another speculative type (a draft model)")
check(cb.drafting_label(None, 7) == "draft" and cb.drafting_label([], 3) == "draft", "draft_n > 0 says drafting ran even when /props shows no types")
check(ab.drafting_label(["ngram-mod"], 1) == "ngram" and ab.drafting_label(None, None) == "not recorded", "agent_bench has the same label")

# ---- /props reading
u = start({"types": ["draft-mtp"]}, None)
check(cb.server_spec_types(u) == ["draft-mtp"] and ab.server_spec_types(u) == ["draft-mtp"], "speculative.types is read from /props")
u = start({"types": "none"}, None)
check(cb.server_spec_types(u) == [], '"none" is an empty list')
u = start(None, None)
check(cb.server_spec_types(u) is None, "a /props without the field is not recorded (None), never guessed")
check(cb.server_spec_types("http://127.0.0.1:1") is None, "a server that does not answer is not recorded")

# ---- one conversation against a drafting server and a plain one
u = start({"types": ["ngram-mod"]}, 8)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
d = run["drafting"]
check(d["label"] == "ngram" and d["types"] == ["ngram-mod"] and d["draft_n"] == 8 * len(run["turns"]) and d["turns_with_draft"] == len(run["turns"]),
      f"a drafting run carries label ngram and the summed draft_n ({d})")
check(all(t["draft_n"] == 8 and t["draft_n_accepted"] == 4 for t in run["turns"]), "every turn row carries draft_n and draft_n_accepted")
u = start({"types": []}, 0)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(run["drafting"]["label"] == "none" and run["drafting"]["draft_n"] == 0 and run["drafting"]["turns_with_draft"] == 0, "a plain run: none, draft_n 0")
u = start(None, None)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(run["drafting"]["label"] == "not recorded" and run["drafting"]["draft_n"] is None and run["drafting"]["types_source"] == "not recorded", "an old server (no types, no draft_n): not recorded")

print("FAIL: %d" % len(fails) if fails else "drafting label tests passed")
sys.exit(1 if fails else 0)
