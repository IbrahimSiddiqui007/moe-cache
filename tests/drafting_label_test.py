#!/usr/bin/env python3
"""TOOLS-1614 (plan review F10, critic-opus-25 H1/M2/L3): tools/drafting_probe.py (shared by conversation_bench.py and agent_bench.py) reads what drafting a llama-server really ran, from REAL captures
(tests/fixtures/drafting_b13565/, the pin, and drafting_b12969/ with DRAFTING_FIXTURES=drafting_b12969: /props, /slots mid-run and after the run, the final responses and the INFO log of a server with and without --spec-type ngram-simple), no model.
A fake server then serves those real bodies to a whole run_conversation.
   python3 tests/drafting_label_test.py"""
import http.server, json, os, socketserver, sys, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import drafting_probe as dp  # noqa: E402
import conversation_bench as cb  # noqa: E402
import agent_bench as ab  # noqa: E402

FX = os.path.join(HERE, "tests", "fixtures", os.environ.get("DRAFTING_FIXTURES", "drafting_b13565"))   # PATCH-1336: the pin; DRAFTING_FIXTURES=drafting_b12969 checks the old capture
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def fx(tag, name):
    with open(os.path.join(FX, tag, name), encoding="utf-8") as f:
        return f.read()


# ---- the real shape (H1): /props never shows the running drafting, /slots does
for tag, want in (("plain", []), ("ngram_simple", ["ngram-simple"])):
    props = json.loads(fx(tag, "props.json"))
    check(props["default_generation_settings"]["params"].get("speculative.types") == "none" and "speculative" not in props,
          f"{tag}: the real /props gives the DEFAULT 'none' (flat key, no top-level 'speculative') whatever the server runs")
    check(dp.slots_spec_types(json.loads(fx(tag, "slots_after.json"))) == want and dp.slots_spec_types(json.loads(fx(tag, "slots_mid.json"))) == want,
          f"{tag}: /slots (mid-run and after the run) gives {want}")
check(dp.slots_spec_types([{"id": 0, "params": {}}]) is None and dp.slots_spec_types([]) is None and dp.slots_spec_types({"error": "x"}) is None,
      "an idle slot (params {}), no slots or an error answer: not recorded (None)")
check(dp.parse_types("none,ngram-simple") == ["ngram-simple"] and dp.parse_types("none") == [] and dp.parse_types(None) is None and dp.parse_types("draft-mtp") == ["draft-mtp"],
      "the comma string is parsed; 'none' is an empty list")

# ---- the real responses: draft_n only when drafts were made
plain = json.loads(fx("plain", "chat_response.json"))["timings"]
ng = json.loads(fx("ngram_simple", "chat_response.json"))["timings"]
DN = {"drafting_b12969": (83, 47), "drafting_b13565": (84, 32)}[os.path.basename(FX)]     # the counts of each capture (the greedy text of the 0.6B model differs between the builds)
check("draft_n" not in plain and (ng["draft_n"], ng["draft_n_accepted"]) == DN, f"the real timings carry draft_n / draft_n_accepted only in the drafting run {DN}")
check("draft acceptance =" in fx("ngram_simple", "server.log") and "draft acceptance" not in fx("plain", "server.log"), "the INFO log line 'draft acceptance =' exists only in the drafting run")
comp = json.loads(fx("ngram_simple", "completion_response.json"))
check(comp["generation_settings"]["speculative.types"] == "none,ngram-simple", "the final non-OAI response carries generation_settings['speculative.types'] too")

# ---- labels (M2: a clean run is 'none' when the source can prove it)
check(dp.drafting_label([], None, 6) == "none" and dp.drafting_label([], 0, 6) == "none", "types read as none: none")
check(dp.drafting_label(None, None, 6) == "not recorded", "types not readable and 6 responses with no draft_n: not recorded (N3: not proof of none)")
check(dp.drafting_label(None, None, 0) == "not recorded" and dp.drafting_label(None, None, None) == "not recorded", "types not readable and no response read: not recorded")
check(dp.drafting_label(["ngram-simple"], 0, 6) == "ngram" and dp.drafting_label(["draft-mtp"], 5, 6) == "mtp" and dp.drafting_label(["draft-mtp", "ngram-mod"], 5, 6) == "both"
      and dp.drafting_label(["draft-simple"], 5, 6) == "draft" and dp.drafting_label(None, 7, 6) == "draft", "types name the kind; draft_n > 0 with no types says drafting ran")
check(ab.drafting_block is dp.drafting_block and cb.drafting_block is dp.drafting_block and ab.server_spec_types is dp.server_spec_types, "both bench tools use the one shared helper (L3)")
rows = [{"draft_n": 90, "draft_n_accepted": 51}, {}, {"draft_n": None}]
b = dp.drafting_block(["ngram-simple"], rows)
check(b["label"] == "ngram" and b["draft_n"] == 90 and b["draft_n_accepted"] == 51 and b["responses_with_draft"] == 1 and b["responses_read"] == 3 and "/slots" in b["label_source"], f"the block sums the rows ({b})")
b = dp.drafting_block(None, [{}, {}])
check(b["label"] == "not recorded" and b["draft_n"] is None and "no draft_n in 2 responses" in b["label_source"], f"unreadable types and no draft_n: not recorded, says why ({b})")
check(dp.drafting_block(None, [])["label"] == "not recorded", "no rows: not recorded")


# ---- a fake server that serves the REAL bodies; one whole run_conversation
class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", status=200):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(status); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        t = self.server.tag
        if self.path == "/props":
            self._send(fx(t, "props.json"))
        elif self.path == "/slots":
            if self.server.no_slots:
                self._send('{"error": {"message": "slots disabled"}}', status=501)
            else:
                self._send(fx(t, "slots_after.json") if self.server.ran else '[{"id": 0, "params": {}}]')
        else:
            self._send("{}", status=404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send(json.dumps({"tokens": list(range(len(body.get("content", "")) // 4))}))
            return
        self.server.ran = True
        real = json.loads(fx(self.server.tag, "chat_response.json"))["timings"]
        tm = {"prompt_n": 10, "cache_n": 0, "prompt_ms": 100.0, "prompt_per_second": 100.0, "predicted_n": 16, "predicted_ms": 1600.0, "predicted_per_second": 10.0}
        for k in ("draft_n", "draft_n_accepted"):
            if k in real:
                tm[k] = real[k] // 3 if k == "draft_n" else real[k] // 3
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "Answer " + "word " * 20}}]}).encode() + b"\n\n")
        msgs = body.get("messages") or []
        self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": sum(len(m["content"]) // 4 + 8 for m in msgs), "completion_tokens": 16}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start(tag, no_slots=False):
    s = Srv(("127.0.0.1", 0), Fake)
    s.tag, s.ran, s.no_slots = tag, False, no_slots
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_address[1]}"


quiet = lambda *a, **k: None
for tag, label, types in (("ngram_simple", "ngram", ["ngram-simple"]), ("plain", "none", [])):
    u = start(tag)
    run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
    d = run["drafting"]
    check(d["label"] == label and d["types"] == types, f"{tag}: a whole run reads /slots after the run and labels it {label} ({d['label']}, {d['types']}, {d['label_source']})")
    if tag == "ngram_simple":
        check(d["draft_n"] == (ng["draft_n"] // 3) * len(run["turns"]) and all(t["draft_n"] == ng["draft_n"] // 3 for t in run["turns"]), "the drafting run sums the per-turn draft_n")
    else:
        check(d["draft_n"] is None and all(t["draft_n"] is None for t in run["turns"]), "the plain run has no draft_n in any turn")
u = start("plain", no_slots=True)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(run["drafting"]["types"] is None and run["drafting"]["label"] == "not recorded" and "no draft_n" in run["drafting"]["label_source"],
      "a server with /slots disabled and no draft_n: not recorded (N3), and it says why")
u = start("ngram_simple", no_slots=True)
run = cb.run_conversation(u, "A", 4096, 32, 42, "", "m", 30, None, 2, None, False, False, quiet)
check(run["drafting"]["types"] is None and run["drafting"]["label"] == "draft", "/slots disabled but draft_n > 0: label draft (drafting ran)")
check(dp.server_spec_types("http://127.0.0.1:1") is None, "a server that does not answer is not recorded")

print("FAIL: %d" % len(fails) if fails else "drafting label tests passed")
sys.exit(1 if fails else 0)
