#!/usr/bin/env python3
"""KV27B-2: conversation_bench.py --save-answers / --force-answers (teacher forcing) against a fake llama-server (no model).
A saves every answer; B (a server whose picks differ from turn 3 on) is run once free (its history drifts away from A's) and once forced on A's answers
(every request equals A's request, and each turn records where B's answer first differs from A's).
   python3 tests/conversation_bench_answers_test.py"""
import http.server, json, os, socketserver, sys, tempfile, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import conversation_bench as cb  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def tid(w):
    return sum(ord(c) for c in w)


class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *a): pass

    def do_GET(self):
        props = {"default_generation_settings": {"n_ctx": 1 << 20}}
        if getattr(self.server, "template", None):
            props.update(chat_template=self.server.template, chat_template_caps={"reasoning_effort_levels": ["none", "low", "high"]})
        b = json.dumps(props).encode() if self.path == "/props" else b"{}"
        self.send_response(200 if self.path == "/props" else 404); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.server
        if self.path == "/tokenize":
            b = json.dumps({"tokens": [tid(w) for w in body.get("content", "").split()]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        msgs = body["messages"]
        s.requests.append(msgs)
        if s.fail_at is not None and len(s.requests) > s.fail_at:
            b = b'{"error": {"message": "failed"}}'
            self.send_response(500); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        prev = next((m["content"].split()[1] for m in reversed(msgs) if m["role"] == "assistant"), "none")
        gamma = "GAMMA" if (s.flip and len(msgs) >= 6) else "gamma"
        answer = f"R{len(msgs)} {prev} alpha beta {gamma} delta"
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": answer}}]}).encode() + b"\n\n")
        tm = {"prompt_n": 10, "cache_n": 0, "prompt_ms": 10, "prompt_per_second": 100.0, "predicted_n": 6, "predicted_ms": 600, "predicted_per_second": 10.0}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "timings": tm, "usage": {"prompt_tokens": 10 * len(msgs), "completion_tokens": 6}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start(flip, fail_at=None, template=None):
    s = Srv(("127.0.0.1", 0), Fake)
    s.requests, s.flip, s.fail_at, s.template = [], flip, fail_at, template
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


quiet = lambda *a, **k: None
tmp = tempfile.mkdtemp()
f = os.path.join(tmp, "a.json")
N = 6

SA, ua = start(False)
ra = cb.run_conversation(ua, "A", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, save_answers=f)
saved = json.load(open(f))
check(len(saved["answers"]) == N and saved["answers"][0].startswith("R2 none") and saved["arm"] == "A", f"--save-answers: {N} answers saved with the arm ({saved['answers'][:2]})")
check(not any("agree" in t for t in ra["turns"]), "a run without --force-answers records no agreement fields")

SF, uf = start(True)
rf = cb.run_conversation(uf, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet)
check(SF.requests[-1] != SA.requests[-1], "B free-running: its history drifts from A's (answers carry the earlier answer)")

ST, ut = start(True)
rt = cb.run_conversation(ut, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, force_answers=f)
check(ST.requests == SA.requests, "B forced on A's answers: every request equals A's request, turn by turn")
ag = [t["agree"] for t in rt["turns"]]
check(all(t["forced"] for t in rt["turns"]) and len(ag) == N, "every turn is marked forced and carries agree")
check(all(a["identical"] for a in ag[:2]), "turns before B's picks change agree completely")
late = [a for a in ag if not a["identical"]]
check(len(late) >= 1 and all(a["common_prefix_tokens"] == 4 and a["own_tokens"] == 6 and a["ref_tokens"] == 6 for a in late),
      f"a changed pick is found at its token: 4 tokens agree, then GAMMA vs gamma ({[a['common_prefix_tokens'] for a in ag]})")
check(all(0 < a["match_ratio"] < 1 for a in late) and all(a["match_ratio"] == 1.0 for a in ag if a["identical"]), "match_ratio is 1.0 when identical and between 0 and 1 when not")

# the forced run's own answers can still be saved (they differ from the reference), and a bad file is refused
g = os.path.join(tmp, "b.json")
SB, ub = start(True)
cb.run_conversation(ub, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, save_answers=g, force_answers=f)
own = json.load(open(g))["answers"]
check(own != saved["answers"] and own[0] == saved["answers"][0], "--save-answers beside --force-answers stores this run's OWN answers, not the reference's")
bad = os.path.join(tmp, "bad.json"); open(bad, "w").write('{"x": 1}')
try:
    cb.load_answers(bad); check(False, "a file with no answers list is refused")
except ValueError:
    check(True, "a file with no answers list is refused")

# critic 7d636f2a med 3: the reference file names its settings, picks and requests; a forced run never mixes in free turns
check(saved.get("complete") is True and len(saved["attempts"]) == N and len(saved["prompt_sha256"]) == N, "--save-answers records the turn picks, request hashes and the end of the run")
check(all(t.get("prompt_identical") for t in rt["turns"]), "the forced run checks each request against the reference's hash")
def refused(path, **kw):
    try:
        cb.run_conversation(start(False)[1], "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, force_answers=path, **kw)
        return ""
    except ValueError as ex:
        return str(ex)
old = os.path.join(tmp, "old.json"); json.dump({"answers": saved["answers"]}, open(old, "w"))
check("older --save-answers" in refused(old) or "did not finish" in refused(old), "a reference with no picks or request hashes (older file) is refused")
part = os.path.join(tmp, "part.json"); json.dump(dict(saved, complete=False), open(part, "w"))
check("did not finish" in refused(part), "an unfinished reference is refused")
check("temperature" in refused(f, temperature=0.7), "a reference run with another temperature is refused (its prompts would not be the same)")
sp = os.path.join(tmp, "short.json")
json.dump(dict(saved, answers=saved["answers"][:2], attempts=saved["attempts"][:2], prompt_sha256=saved["prompt_sha256"][:2], depth_after=saved["depth_after"][:2]), open(sp, "w"))
SS, us = start(False)
rs = cb.run_conversation(us, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, force_answers=sp)
check(len(rs["turns"]) == 2 and rs["stop_reason"] == "reference answers ended", f"the run stops where the reference ends, no free turns after it ({rs['stop_reason']})")

# critic b16e4ae9 high 3: a reference that stopped on an error is never complete, so it cannot force a run
ef = os.path.join(tmp, "err.json")
SE, ue = start(False, fail_at=1)
re_ = cb.run_conversation(ue, "A", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, quiet, save_answers=ef)
ej = json.load(open(ef))
check(re_["stop_reason"].startswith("error") and len(ej["answers"]) == 1 and ej["complete"] is False, f"an error after one good turn: the answers file says complete False ({ej.get('complete')}, {re_['stop_reason']})")
check("did not finish" in refused(ef), "and a forced run refuses it")
# critic b16e4ae9 med: the effective reasoning setting, model and template are compared too, and a forced run cut short is not 'identical'
TPL = "{% if reasoning_effort %}{{ reasoning_effort }}{% endif %}"
rf_ = os.path.join(tmp, "eff.json")
SR, ur = start(False, template=TPL)
cb.run_conversation(ur, "A", 1 << 20, 32, 42, "", "m", 30, None, N, None, True, False, quiet, save_answers=rf_)
check(json.load(open(rf_)).get("reasoning_effort_sent") == "none" and json.load(open(rf_)).get("template_sha256"), "the reference records the reasoning effort it sent and the template hash")
try:
    cb.run_conversation(start(False, template=TPL)[1], "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, True, False, quiet, force_answers=rf_, reasoning_effort="high")
    msg = ""
except ValueError as ex:
    msg = str(ex)
check("reasoning_effort_sent" in msg, f"a forced run that would send another reasoning effort is refused ({msg[:120]})")
try:
    cb.run_conversation(start(False)[1], "B", 1 << 20, 32, 42, "", "other-model", 30, None, N, None, False, False, quiet, force_answers=f)
    msg = ""
except ValueError as ex:
    msg = str(ex)
check("model" in msg, "a forced run against another model name is refused")
SC, uc = start(True)
rc_ = cb.run_conversation(uc, "B", 1 << 20, 32, 42, "", "m", 30, None, 2, None, False, False, quiet, force_answers=f)
LOG = []
cb.run_conversation(ut, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, False, False, lambda *a, **k: LOG.append(" ".join(map(str, a))), force_answers=f)
check(any("chat template of this run and the reference run is unknown" in x for x in LOG), f"N3: the warning names whose template is unknown ({[x for x in LOG if 'template' in x][:2]})")
check(rt.get("forced_template_known") is False and rt["forced_prompts_identical"] is False,
      "critic c355c01f: no template from /props on either run: the forced run is not called identical (no evidence of the same rendering)")
SK, uk = start(True, template=TPL)
rk = cb.run_conversation(uk, "B", 1 << 20, 32, 42, "", "m", 30, None, N, None, True, False, quiet, force_answers=rf_)
check(rk.get("forced_template_known") is True and rk["forced_prompts_identical"] is True, "with the same known template on both runs a full replay is identical")
check(len(rc_["turns"]) == 2 and rc_["forced_prompts_identical"] is False, "a forced run that stops after 2 of 6 reference turns is not called identical")
# critic b16e4ae9 med: the record says the temperature the runs had
check(cb.temp_of([{}]) == "not recorded" and "not recorded" in cb.sampler_of([{}]), "an older run file without a temperature: not recorded, not greedy (critic c355c01f low)")
check(cb.temp_of([{"temperature": 0.0}]) == 0.0 and cb.sampler_of([{"temperature": 0.0}]).startswith("greedy") and cb.sampler_of([{"temperature": 0.7}]) == "sampled at temperature 0.7"
      and cb.temp_of([{"temperature": 0.0}, {"temperature": 0.7}]) == "mixed", "the protocol's temperature and sampler come from the runs, not a fixed 0 / greedy")
check(rc_.get("temperature") == 0.0, "each run records its temperature")

print("conversation bench answers test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
