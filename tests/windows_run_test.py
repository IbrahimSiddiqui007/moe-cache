#!/usr/bin/env python3
"""windows_run_test suite (12 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/windows_run_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: audit_test ====
#!/usr/bin/env python3
"""GUI-043: the audit's scoring (bin/moe_cache_audit.py) against a scripted fake llama-server: positions, same-top share, probabilities, unknown probabilities,
cancel, errors, and the character ranges of the changed words. Standard library only.
   python3 tests/audit_test.py"""
import http.server, json, math, os, sys, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_audit as au  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# ---- a fake server: words are tokens; the "exact model" wants the sequence EXACT after the prompt ----
FAKE = r"""
import http.server, json, threading
VOCAB = {w: i + 100 for i, w in enumerate("<s> <u> the cat sat on a mat dog ran fast hat ate fish café !".split())}
INV = {v: k for k, v in VOCAB.items()}
EXACT = [VOCAB[w] for w in "the cat sat on a mat".split()]
calls = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.reply({"status": "ok"} if self.path == "/health" else {"tokens": []} if self.path == "/slots" else {}, 200)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        calls.append((self.path, body))
        if self.headers.get("Authorization") == "Bearer wrong":
            return self.reply({"error": "no"}, 401)
        if self.path == "/apply-template":
            return self.reply({"prompt": "<u> " + " ".join(m["content"] for m in body["messages"])})
        if self.path == "/tokenize":
            words = body["content"].split()
            toks = [{"id": VOCAB[w], "piece": ("" if (i == 0 and not body["add_special"]) else " ") + w} for i, w in enumerate(words)] if not body["add_special"] else \
                   [{"id": VOCAB["<s>"], "piece": "<s>"}] + [{"id": VOCAB[w], "piece": " " + w} for w in words]
            return self.reply({"tokens": toks})
        if self.path == "/completion":
            if body.get("n_probs", 0) < 1: return self.reply({"content": ""})
            ids = body["prompt"]
            k = len(ids) - 2                                            # the prompt "<s> <u>" is two tokens
            ex = EXACT[k]
            others = [(100 + (ex + j) % 15, -2.0 - j) for j in range(1, body["n_probs"])]
            tops = [{"id": ex, "token": INV[ex], "logprob": -0.1}] + [{"id": i, "token": INV[i], "logprob": lp} for i, lp in others]
            return self.reply({"completion_probabilities": [{"id": ex, "token": INV[ex], "logprob": -0.1, "top_logprobs": tops}], "tokens_cached": len(ids) - 1})
        self.reply({}, 404)
    def reply(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
def serve(port):
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
"""
ns = {}
exec(FAKE, ns)
VOCAB, calls = ns["VOCAB"], ns["calls"]
srv = ns["serve"](0)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}"

# ---- pieces of the protocol ----
check(au.render_prompt(url, [{"role": "user", "content": "hi"}]) == "<u> hi", "apply-template: the prompt the chat template makes")
check(au.tokenize(url, "the cat", special=False) == [{"id": VOCAB["the"], "piece": "the"}, {"id": VOCAB["cat"], "piece": " cat"}], "tokenize: ids and pieces")

# ---- an answer that differs from the exact one at positions 2 and 5 ----
answer = "the cat ran on a hat"                                        # exact: the cat sat on a mat
res = au.score(url, "<u>", answer, top=3)
check(res["n"] == 6 and res["same"] == 4 and abs(res["same_pct"] - 100 * 4 / 6) < 1e-9 and res["mismatches"] == [2, 5], f"same top token 4 of 6, positions 2 and 5 differ ({res['same']}/{res['n']}, {res['mismatches']})")
t2 = res["tokens"][2]
check(t2["piece"] == " ran" and t2["exact_piece"] == "sat" and not t2["same"] and abs(t2["exact_p"] - math.exp(-0.1)) < 1e-9, f"position 2: answer 'ran', exact 'sat' with its probability ({t2['piece']}, {t2['exact_piece']})")
check(res["tokens"][0]["same"] and abs(res["tokens"][0]["p"] - math.exp(-0.1)) < 1e-9, "a position that agrees: the exact probability of the answer's token is the top probability")
known = [r for r in res["tokens"] if r["p"] is not None]
unknown = [r for r in res["tokens"] if r["p"] is None]
check(len(known) + len(unknown) == 6 and res["unknown_p"] == len(unknown), f"positions whose token is outside the top 3 have no probability ({len(unknown)} unknown)")
check(all(r["p_below"] is not None and r["p_below"] <= math.exp(-2.0) + 1e-12 for r in unknown), "...but a bound: less likely than the last of the top list")
check(res["mean_logloss"] is not None and res["mean_logloss"] > 0 and res["prompt_tokens"] == 2 and res["truncated"] is False, "summary: mean log-loss over the known positions, prompt length, not truncated")
cs = [b for p, b in calls if p == "/completion"]
check(len(cs) == 6 and all(b["n_predict"] == 1 and b["temperature"] == 0 and b["cache_prompt"] is True for b in cs) and cs[0]["prompt"] == [VOCAB["<s>"], VOCAB["<u>"]] and cs[3]["prompt"][-3:] == [VOCAB["the"], VOCAB["cat"], VOCAB["ran"]],
      "one /completion per position, the answer so far as token ids, the prompt cache on, greedy")

# ---- progress, cancel, truncation, errors ----
seen = []
au.score(url, "<u>", "the cat", progress=lambda d, n: seen.append((d, n)))
check(seen == [(1, 2), (2, 2)], f"progress after each position ({seen})")
state = {"n": 0}
def cancel():
    state["n"] += 1
    return state["n"] > 2
try:
    au.score(url, "<u>", answer, cancel=cancel); ok = False
except au.AuditError as e:
    ok = "cancelled" in str(e)
check(ok, "cancel stops the audit")
check(au.score(url, "<u>", answer, max_tokens=3)["truncated"] is True and au.score(url, "<u>", answer, max_tokens=3)["n"] == 3, "a long answer is cut at max_tokens and says so")
for bad, what in ((lambda: au.score(url, "<u>", "", top=3), "an empty answer"), (lambda: au.score(url, "<u>", "the cat", key="wrong"), "a wrong API key"), (lambda: au.score("http://127.0.0.1:1", "<u>", "the"), "no server")):
    try:
        bad(); ok = False
    except au.AuditError:
        ok = True
    check(ok, f"{what} is an AuditError, not a crash")

# ---- character ranges ----
rs = au.char_ranges(res["tokens"], answer)
check(rs == [[7, 11, 2], [16, 20, 5]] and [answer[a:b] for a, b, _ in rs] == [" ran", " hat"], f"the changed words as character ranges ({rs})")
ans2 = "the café ran"
toks2 = [{"i": 0, "piece": "the", "same": True}, {"i": 1, "piece": " café", "same": False}, {"i": 2, "piece": " ran", "same": True}]
r2 = au.char_ranges(toks2, ans2)
check(r2 == [[3, 8, 1]] and ans2[3:8] == " café", f"ranges count characters, not bytes ({r2})")
check(au.char_ranges([{"i": 0, "piece": "x", "same": False}], "different text") == [], "pieces that do not add up to the text give no ranges (nothing invented)")

# ---- the job: a second exact-mode server beside the running one, or pause-and-restore (the launcher is faked by the same server) ----
import tempfile, time, socket as _s
TMP = tempfile.mkdtemp(prefix="moe-audit-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache"); os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")
import moe_cache_ui as ui  # noqa: E402
LAUNCH = FAKE + r"""
import sys, time
port = int(sys.argv[sys.argv.index("--port") + 1])
srv = serve(port)
threading.Thread(target=srv.serve_forever, daemon=True).start()
print("njae: web UI and API will be at http://127.0.0.1:%d" % port, flush=True)
print("ARGS " + " ".join(sys.argv[1:]), flush=True)
time.sleep(600)
"""
ui.LAUNCHER = [sys.executable, "-c", LAUNCH]
gg = os.path.join(TMP, "fake.gguf"); open(gg, "wb").write(b"GGUF" + b"\0" * 64)
def free():
    k = _s.socket(); k.bind(("127.0.0.1", 0)); p = k.getsockname()[1]; k.close(); return p
main_port = free()
audit_ports = []                                       # the exact-mode server's ports, as the OS assigned them (not the fixed 8190-8199 range another run may hold)
def _audit_port(self, near):
    p = free(); audit_ports.append(p); return p
ui.AuditJob.free_port = _audit_port
main = ui.Runner()
check(not ui.audit_plan(main, 1024)["ok"], "the plan says 'start the model first' when no server runs")
main.start({"model": gg, "mode": "fast", "engine": "auto", "mtp": True, "agent": True, "no_warm": False, "leave_room": False, "no_long_prompt": False, "approx": "safe", "port": main_port, "ctx": 4096, "ram": 1.5,
            "llama_server": "llama-server"})
t0 = time.time()
while main.state != "ready" and time.time() - t0 < 60: time.sleep(0.3)
check(main.state == "ready", "the fake 'server' is ready")
pl = ui.audit_plan(main, 1024)
check(pl["ok"] and pl["mode"] == "beside" and "next to the running one" in pl["why"], f"small model: beside ({pl['why'][:70]})")
big = ui.audit_plan(main, 10 ** 15)
check(big["ok"] and big["mode"] == "pause" and "stopped for the audit" in big["why"] and "started again afterwards" in big["why"], "model too big for the free RAM: pause-and-audit, with the consequences said")

job = ui.AuditJob()
msgs = [{"role": "user", "content": ""}]          # the fake template makes "<u> " of it: the prompt is exactly two tokens
job.start(main, 1024, msgs, "the cat ran on a hat")
t0 = time.time()
while job.state not in ("done", "error", "cancelled") and time.time() - t0 < 120: time.sleep(0.3)
check(job.state == "done" and job.mode == "beside", f"beside: the audit finishes ({job.state} {job.message})")
r = job.result
check(r and r["n"] == 6 and r["same"] == 4 and r["n_mismatches"] == 2 and r["mismatches"] == [2, 5] and r["flags"] == "001001" and r["ranges"] == [[7, 11, 2], [16, 20, 5]], f"beside: the summary the page gets ({r and (r['same'], r['mismatches'], r['ranges'])})")
check(r["detail"]["2"]["exact"] == "sat" and r["detail"]["2"]["piece"] == " ran", "beside: both tokens of a changed position")
log = [l for _, l in main.log]
check(main.state == "ready", "beside: the running server is untouched")
time.sleep(1.5)
check(audit_ports and all(not ui.mc.port_busy(p) for p in audit_ports), "beside: the exact-mode server is stopped afterwards")

job2 = ui.AuditJob()
job2.start(main, 1024, msgs, "the cat sat")
t0 = time.time()
while job2.state not in ("done", "error", "cancelled") and time.time() - t0 < 120: time.sleep(0.2)
check(job2.state == "done" and job2.result["same"] == 3, "a second audit after the first works")

args2 = ui.server_args(dict(main.settings, mode="exact", mtp=False, agent=False, approx="", no_warm=True, port=8190, api_key="", no_long_prompt=True))
check("--exact" in args2 and "--agent" not in args2 and "--fast" not in args2 and "--approx" not in args2, f"the audit's server is started in exact mode, no agent, no approximate tier ({[a for a in args2 if a.startswith('--')]})")

# pause-and-restore
job3 = ui.AuditJob()
old_pid = main.pid
job3.start(main, 10 ** 15, msgs, "the cat ran")
t0 = time.time()
while job3.state not in ("done", "error", "cancelled") and time.time() - t0 < 120: time.sleep(0.3)
check(job3.state == "done" and job3.mode == "pause" and job3.result["n"] == 3, f"pause: the audit finishes ({job3.state} {job3.message})")
t0 = time.time()
while main.state != "ready" and time.time() - t0 < 60: time.sleep(0.3)
check(main.state == "ready" and main.settings.get("port") == main_port and main.settings.get("mode") == "fast" and main.settings.get("approx") == "safe", f"pause: the server is started again with its own settings ({main.state}, {main.settings.get('mode')})")

# cancel
job4 = ui.AuditJob()
job4.start(main, 1024, msgs, "the cat sat on a mat " * 1)
job4.cancel()
t0 = time.time()
while job4.state not in ("done", "error", "cancelled") and time.time() - t0 < 60: time.sleep(0.2)
check(job4.state in ("cancelled", "done"), f"cancel ends the job ({job4.state})")
# R15-01: a conversation with an image is no longer refused: the images become [image WxH] placeholders
import base64, struct, zlib
def _png(w, h):
    def ch(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(b"\0" * (h * (1 + 3 * w)))) + ch(b"IEND", b"")
PNG_URL = "data:image/png;base64," + base64.b64encode(_png(37, 19)).decode()
job5 = ui.AuditJob()
try:
    job5.start(main, 1024, [{"role": "user", "content": "x", "images": [PNG_URL]}], "the cat", max_tokens=100000)
    ok = True
except ValueError as e:
    ok = False
job5.cancel()
t0 = time.time()
while job5.state not in ("done", "error", "cancelled") and time.time() - t0 < 60: time.sleep(0.2)
check(ok and job5.notes and "placeholder" in job5.notes[0] and "1 image " in job5.notes[0], f"a conversation with an image is accepted, the result says the images were placeholders ({job5.notes})")
check(job5.max_tokens == ui.AUDIT_MAX_TOKENS_LIMIT, "a request may ask for more tokens, up to the limit")
main.stop()

# ---- the page ----
page = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("data-audit=" in page and "/api/audit/start" in page and "/api/audit/plan" in page and "function buildMsgs(c, upto)" in page and "const msgs = buildMsgs(c, c.messages.length);" in page,
      "the page: the audit chip, the plan and start routes, one function builds the messages for a new answer and for an audit")
check("askConfirm(" in page.split("async function startAudit")[1].split("async function pollAudit")[0], "the page asks before it starts anything (plan text and the in-page confirm bar, GUI-1037)")


# ---- R15-01: images, the thinking part, the larger cut ----
check(au.MAX_TOKENS == 16384 and ui.AUDIT_MAX_TOKENS == 16384, "the audit scores 16384 tokens (was 4096)")
check(au.image_size(PNG_URL) == (37, 19), "image size from a PNG header")
gif = "data:image/gif;base64," + base64.b64encode(b"GIF89a" + struct.pack("<HH", 640, 480) + b"\0" * 20).decode()
check(au.image_size(gif) == (640, 480), "image size from a GIF header")
jpeg = b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9 + b"\xff\xc0" + struct.pack(">H", 17) + b"\x08" + struct.pack(">HH", 768, 1024) + b"\x03" + b"\0" * 9
check(au.image_size("data:image/jpeg;base64," + base64.b64encode(jpeg).decode()) == (1024, 768), "image size from a JPEG start-of-frame (after a JFIF segment)")
webp = b"RIFF\0\0\0\0WEBPVP8X" + b"\0" * 8 + (299).to_bytes(3, "little") + (199).to_bytes(3, "little")
check(au.image_size("data:image/webp;base64," + base64.b64encode(webp).decode()) == (300, 200), "image size from a WebP (VP8X) header")
check(au.image_size("data:image/png;base64,AAAA") is None and au.image_size("nonsense") is None, "an unreadable image has no size, no exception")
msgs_i, n_i = au.with_image_placeholders([{"role": "user", "content": "what is this", "images": [PNG_URL, "data:image/png;base64,AAAA"]}, {"role": "assistant", "content": "a cat"}])
check(n_i == 2 and msgs_i[0]["content"] == "what is this\n[image 37x19] [image]" and "images" not in msgs_i[0] and msgs_i[1] == {"role": "assistant", "content": "a cat"}, f"images become placeholders in the text ({msgs_i[0]['content']!r})")
check(au.with_image_placeholders([{"role": "user", "content": "", "images": [PNG_URL]}])[0][0]["content"] == "[image 37x19]", "an image-only message becomes just the placeholder")

TPL = r"""
import http.server, json
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = ""
        for i, m in enumerate(body["messages"]):
            out += "<|im_start|>" + m["role"] + "\n"
            if m["role"] == "assistant" and m.get("reasoning_content") and MODE == "think":
                out += "<think>\n" + m["reasoning_content"] + "\n</think>\n\n"
            out += m["content"] + "<|im_end|>\n"
        out += "<|im_start|>assistant\n"
        b = json.dumps({"prompt": out}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
"""
for mode in ("think", "nothink"):
    g = {"MODE": mode}
    exec(TPL, g)
    sv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), g["H"])
    threading.Thread(target=sv.serve_forever, daemon=True).start()
    u2 = f"http://127.0.0.1:{sv.server_address[1]}"
    conv = [{"role": "user", "content": "hi"}]
    pr = au.render_prompt(u2, conv)
    txt, how = au.answer_with_reasoning(u2, conv, pr, "Hello there", "The user says hi.", None)
    if mode == "think":
        check(txt == "<think>\nThe user says hi.\n</think>\n\nHello there" and how == "chat template", f"the thinking part is scored as the model's own template writes it ({txt!r})")
    else:
        check(txt.endswith("\n</think>\n\nHello there") and "The user says hi." in txt and how.startswith("reasoning +"), f"a template that drops the thinking part: the fall-back form says so ({how[:30]})")
    check(au.answer_with_reasoning(u2, conv, pr, "Hello there", "", None) == ("Hello there", "answer only"), "no thinking part: the answer alone")
    if mode == "think":
        for word in ("assistant", "user", "think", "<|im_end|>"):
            t2, how2 = au.answer_with_reasoning(u2, conv, pr, word, "I reason about it.", None)
            check(t2 == "<think>\nI reason about it.\n</think>\n\n" + word and how2 == "chat template", f"an answer that is also a word of the template's closing tags is not cut at the wrong place ({word!r} -> {t2[-30:]!r})")
    sv.shutdown()
summ = ui.audit_summary({"n": 3, "same": 3, "same_pct": 100.0, "mean_logloss": 0.1, "unknown_p": 0, "truncated": False, "prompt_tokens": 5, "seconds": 1.0, "mismatches": [], "tokens": [
    {"i": 0, "piece": "ab", "same": False, "exact_piece": "x", "exact_p": .5, "p": .1, "p_below": None}, {"i": 1, "piece": "cd", "same": True}, {"i": 2, "piece": "ef", "same": False, "exact_piece": "y", "exact_p": .5, "p": .1, "p_below": None}]},
    "abcdef", content_offset=4)
check(summ["ranges"] == [[0, 2, 2]] and summ["think_ranges"] == [[0, 2, 0]] and summ["content_offset"] == 4, f"ranges inside the answer are shifted to start at 0 ({summ['ranges']}, {summ['think_ranges']})")
summ2 = ui.audit_summary({"n": 1, "same": 0, "same_pct": 0.0, "mean_logloss": None, "unknown_p": 0, "truncated": False, "prompt_tokens": 5, "seconds": 1.0, "mismatches": [0], "tokens": [
    {"i": 0, "piece": "ab", "same": False, "exact_piece": "x", "exact_p": .5, "p": .1, "p_below": None}]}, "abcdef"[:2], content_offset=2)
check(summ2["think_ranges"] == [[0, 2, 0]] and summ2["ranges"] == [], "a changed token inside the thinking part goes to think_ranges")
check('reasoning: m.think || ""' in page and "else if (last0) out.push" in page and "data-audit=" in page, "the page sends the thinking part and offers the audit for answers that have one")

print("audit_test:", "FAILED" if fails else "ok", f"({len(fails)} failed)" if fails else "")
sys.exit(1 if fails else 0)
# ==== end: audit_test ====
# ==== case: autotune_test ====
#!/usr/bin/env python3
"""LAUNCHER-994: measured auto-tune (bin/moe_cache_autotune.py + autotune_stage / autotune_probe in bin/moe_cache.py). Fake timings and a fake llama-server (a small
HTTP script); no model weights, no real server.
   python3 tests/autotune_test.py"""
import contextlib, io, json, os, stat, sys, tempfile, time, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import atexit, shutil
_tmp_dirs = []                      # every mkdtemp folder of this test (fake 18 GB models inside): removed at exit (CI disk, 2026-12-03)
def _mkdtemp_clean(**kw):
    d = tempfile.mkdtemp(**kw)
    _tmp_dirs.append(d)
    return d
atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in _tmp_dirs])

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py
import moe_cache_autotune as at  # noqa: E402
import launch_plan_test as lpt  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

BASE_CMD = ["llama-server", "-m", "m.gguf", "--port", "8080", "-c", "65536", "-ub", "4096", "-b", "4096", "--n-cpu-moe", "20", "-ctk", "q8_0", "-ctv", "q8_0"]
BASE_ENV = [("MOE_CACHE_PRELOAD", "1")]

# --- candidates ---
c = at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)
check(c[0].id == "C0" and not c[0].edits and 2 <= len(c) <= 4, f"candidates: C0 first, 2-4 in all ({[x.id for x in c]})")
check(len({x.id for x in c}) == len(c), "candidate ids are unique")
c = at.build_candidates(BASE_CMD, BASE_ENV, {"ncmoe": "yours", "kv": "yours", "ub": "yours"}, 65536)
check([x.id for x in c] == ["C0", "ramlock", "np1"], f"locked dimensions are not tuned ({[x.id for x in c]})")
c = at.build_candidates(BASE_CMD, BASE_ENV, {d: "x" for d in ("ncmoe", "kv", "ub", "ramlock", "np")}, 65536)
check(len(c) == 1, "everything locked: only the plan as it is")
# LAUNCHER-1043: the 1.5k-token probe cannot judge the KV type or a batch above its own length: the measured long-prompt default (-ub 4096, q8_0 KV) is never undone
for ctx_ in (8192, 65536, 262144):
    check(not any("kv" in x.id or "kv" in x.dims for x in at.build_candidates(BASE_CMD, BASE_ENV, {}, ctx_, n_layers=40)), f"never a KV candidate (ctx {ctx_})")
for plan_ub, want in (("4096", []), ("2048", []), ("1024", []), ("750", ["ub1500"]), ("512", ["ub1024"]), ("256", ["ub512"]), ("128", ["ub256"])):
    cmd_ = [t if t != "4096" else plan_ub for t in BASE_CMD]
    got = [x.id for x in at.build_candidates(cmd_, BASE_ENV, {}, 65536, n_layers=40) if x.id.startswith("ub")]
    check(got == want, f"-ub candidates for a plan of {plan_ub}: {got} (only upward, never above the {at.PROMPT_TOKENS}-token probe prompt)")
check(not any(e.get("flag") in ("-ctk", "-ctv") for x in at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40) for e in x.edits), "no candidate edits -ctk / -ctv")

# --- apply_edits ---
cand = {x.id: x for x in at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)}
cmd, env, sk = at.apply_edits(BASE_CMD, BASE_ENV, cand["ncmoe-2"].edits)
check(at.flag_value(cmd, "--n-cpu-moe") == "18" and not sk, "ncmoe-2 is a delta on the current plan (20 -> 18)")
cmd, env, sk = at.apply_edits(BASE_CMD[:-4] + ["--n-cpu-moe", "12"], BASE_ENV, cand["ncmoe-2"].edits)
check(at.flag_value(cmd, "--n-cpu-moe") == "10", "the same delta on a plan of 12 gives 10 (a changed GPU memory later cannot carry 18 over)")
cmd, env, sk = at.apply_edits(BASE_CMD, BASE_ENV, cand["ncmoe-2"].edits, locked={"ncmoe": "yours"})
check(cmd == BASE_CMD and sk == ["ncmoe"], "a locked dimension is skipped and named")
SMALL_CMD = [t if t != "4096" else "512" for t in BASE_CMD]
cmd, env, sk = at.apply_edits(SMALL_CMD, BASE_ENV, {x.id: x for x in at.build_candidates(SMALL_CMD, BASE_ENV, {}, 65536, n_layers=40)}["ub1024"].edits)
check(cmd.count("-ub") == 1 and at.flag_value(cmd, "-ub") == "1024", "ub edit replaces, never duplicates")
cmd, env, sk = at.apply_edits(BASE_CMD, BASE_ENV, at.Candidate("r", "r", [{"dim": "ramlock", "env": k, "value": v} for k, v in at.RAMLOCK_ENV]).edits)
check(dict(env).get("MOE_CACHE_RAM_LOCK") == "1" and dict(env).get("MOE_CACHE_PRELOAD") == "1", "env edits add to the environment")

# --- locked_dims ---
A = lambda **k: types.SimpleNamespace(**dict(dict(ub="auto", exact=False, n_cpu_moe=None, hybrid=False), **k))
check(set(at.locked_dims(A(), ["m.gguf"], {})) == {"np"}, "no user flags: only the slot count is locked (LAUNCHER-1464: -np 1 only on request)")
check("np" not in at.locked_dims(A(), ["m.gguf"], {"MOE_CACHE_TUNE_NP1": "1"}), "NJAE_TUNE_NP1=1: -np 1 is tried (LAUNCHER-1464)")
check("np" in at.locked_dims(A(), ["m.gguf"], {"MOE_CACHE_TUNE_NP1": "0"}) and "np" in at.locked_dims(A(), ["m.gguf"], {"MOE_CACHE_TUNE_NP1": "off"}), "NJAE_TUNE_NP1=0/off: not tried")
import moe_cache_approx as _ax
_ax.token_mode("tune-ub")["status"] = "lost"
check("ub" in at.locked_dims(A(), ["m.gguf"], {}), "tune-ub row marked lost: the -ub candidate is not tried (the table decides, LAUNCHER-1464)")
_ax.token_mode("tune-ub")["status"] = "kept"
_r = {"rows": [], "total_s": 10, "budget_s": 180, "picked": "ub1024", "changed": True, "why": "faster"}
check(any("answers can differ slightly" in x for x in at.summary_lines(_r)) and any("answers can differ slightly" in x for x in at.summary_lines(_r, cached=True)),
      "a -ub pick says the answers can differ, measured or cached (LAUNCHER-1464)")
check(not any("answers can differ" in x for x in at.summary_lines(dict(_r, picked="ramlock"))), "a pick that does not change -ub says nothing about answers")
l = at.locked_dims(A(), ["m.gguf", "--", "-ub", "512", "-np", "2", "--n-cpu-moe", "8", "-ctk", "f16"], {"MOE_CACHE_RAM_LOCK": "1"})
check(set(l) == {"ub", "np", "ncmoe", "kv", "ramlock"}, f"user flags and env lock their dimensions ({sorted(l)})")
check("ub" in at.locked_dims(A(ub="1024"), [], {}), "--ub N locks ub")
check("ramlock" in at.locked_dims(A(), [], {}, windows=True), "RAM_LOCK is Linux only")
check("np" in at.locked_dims(A(), [], {}, agent=True), "agent mode keeps its slots")

# --- tune(): picking ---
def timings(table):
    def runner(cand, left, n):
        r = table.get(cand.id)
        if isinstance(r, Exception):
            raise r
        return dict(r, decode_n=n) if r else {"ok": False, "error": "x"}
    return runner
class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
cands = at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)
ids = [x.id for x in cands]
T = {"C0": dict(ok=True, load_s=10, prompt_tps=300, decode_tps=20)}
clk = Clock()
def run_t(table, step=20.0, budget=180.0, agent=False, clk=None):
    clk = clk or Clock()
    def runner(cand, left, n):
        clk.t += step
        return timings(table)(cand, left, n)
    return at.tune(cands, runner, agent=agent, budget_s=budget, clock=clk)
T[ids[1]] = dict(ok=True, load_s=10, prompt_tps=420, decode_tps=21)           # +40 % prompt: clearly faster
T[ids[2]] = dict(ok=True, load_s=10, prompt_tps=290, decode_tps=19)
r = run_t(T)
check(r["picked"] == ids[1] and r["changed"] and r["state"] == "tuned", f"the fastest candidate is picked ({r['picked']})")
check("faster" in r["why"] and "tok/s" in r["why"], "the reason names the numbers")
T2 = dict(T); T2[ids[1]] = dict(ok=True, load_s=10, prompt_tps=310, decode_tps=20.4)       # +2 %: inside the noise margin
r = run_t(T2)
check(r["picked"] == "C0" and not r["changed"] and "stays" in r["why"], "a gain under 5 % keeps the plan as it is")
T3 = dict(T); T3[ids[1]] = None; T3[ids[2]] = RuntimeError("boom")
r = run_t(T3)
check(r["picked"] == "C0" and sum(x["status"] == "failed" for x in r["rows"]) >= 2, "failed and raising candidates are dropped, the start is not")
r = run_t({"C0": None})
check(r["state"] == "too_slow" and r["picked"] == "C0" and len(r["rows"]) == 1, "C0 not measurable: too_slow, nothing picked, nothing else tried")
# budget: each probe 70 s; C0 takes 70, a second would end at 140 (fits), the third needs more than the 40 s left
r = run_t(T, step=70.0)
done = [x["id"] for x in r["rows"] if x["status"] == "measured"]
check(done == ids[:2] and any("no time left" in str(x.get("error")) for x in r["rows"]), f"the 180 s budget stops later candidates ({done})")
check(r["total_s"] <= 180.0 + 1e-6 + 70, "total time is within budget plus the last probe")
# short probe: C0 took 60 s with 512 tokens at 20 tok/s (25.6 s decode, 34 s load+prompt); at 140 s used, 40 s left -> room for ~ (40 - 39) s decode
T4 = {i: dict(T["C0"], prompt_tps=300 + 40 * k, decode_tps=20) for k, i in enumerate(ids)}
clk = Clock(); steps = iter([60, 60, 60, 60])
def runner4(cand, left, n):
    clk.t += next(steps); return dict(T4[cand.id], decode_n=n)
r = at.tune(cands, runner4, budget_s=130.0, clock=clk)
sp = [x for x in r["rows"] if x.get("short_probe")]
check(all((x["decode_n"] or 0) < at.DECODE_TOKENS for x in sp), "a decode probe cut short says so (short_probe, decode_n < 512)")
check(all((x["decode_n"] or 0) >= at.SHORT_MIN for x in r["rows"] if x["status"] == "measured"), "no decode figure below 64 tokens is used")
full = [x for x in run_t(T)["rows"] if x["status"] == "measured"]
check(all(x["decode_n"] == 512 and not x["short_probe"] for x in full), "with time to spare every decode probe is 512 tokens")
# agent mode weights the prompt more
Tq = {"C0": dict(ok=True, prompt_tps=100, decode_tps=30), ids[1]: dict(ok=True, prompt_tps=130, decode_tps=24), ids[2]: None}
check(run_t(Tq, agent=True)["picked"] == ids[1] and run_t(Tq, agent=False)["picked"] in ("C0", ids[1]), "agent mode scores a long prompt")

# --- the baseline is measured twice (C0 runs cold) ---
seen = {"C0": 0}
def cold_runner(cand, left, n):
    clk.t += 20
    if cand.id == "C0":
        seen["C0"] += 1
        return dict(ok=True, load_s=5, prompt_tps=250 if seen["C0"] == 1 else 340, decode_tps=17 if seen["C0"] == 1 else 23, decode_n=n)    # the first run is cold
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n)                                                               # +20 % over the cold C0 only
clk = Clock()
r = at.tune(cands, cold_runner, clock=clk)
_ids = [x["id"] for x in r["rows"]]
check("C0b" in _ids and r["rows"][_ids.index("C0b")]["status"] == "measured" and _ids[-1] in ("C0b", "confirm") and (_ids[-1] != "confirm" or _ids[-2] == "C0b"),
      "the plan as it is runs a second time (C0b) when the budget allows; the leader's confirm run, if any, comes after it")

check(r["picked"] == "C0" and not r["changed"] and "moved" in r["why"], "a candidate that only beats the COLD baseline is not picked; the why names the baseline spread")
check(r.get("baseline_spread", 0) > 0.05, "the baseline spread is stored")
# --- LAUNCHER-1225 step 2: the leader is confirmed by a second run after C0b (A B .. A B); both of its runs must win ---
def confirm_case(second, budget=180.0):
    """C0 20 tok/s both runs; candidate ids[1] 25 tok/s on its first run, `second` tok/s (or a failure for None) on its confirm run."""
    n_ = {"x": 0}
    def runner(cand, left, n):
        clk.t += 20
        if cand.id == "C0":
            return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n)
        if cand.id == ids[1]:
            n_["x"] += 1
            if n_["x"] == 2:
                return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=second, decode_n=n) if second else dict(ok=False, error="llama-server stopped while loading")
            return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=25, decode_n=n)
        return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=19, decode_n=n)
    c_ = Clock()
    def runner2(cand, left, n):
        globals()["clk"] = c_
        return runner(cand, left, n)
    globals()["clk"] = c_
    return at.tune(cands, runner2, clock=c_, budget_s=budget)
r = confirm_case(24.5)
_ids = [x["id"] for x in r["rows"]]
check(_ids[-2:] == ["C0b", "confirm"] and r["rows"][-1]["of"] == ids[1] and r["picked"] == ids[1] and "confirmed by a second run" in r["why"],
      f"a lead that holds on its confirm run is picked ({_ids}, {r['picked']})")
r = confirm_case(20.2)
check(r["picked"] == "C0" and "the best other was" in r["why"] and r.get("confirm_spread", 0) > 0.05, f"a lead that falls back to the baseline on its confirm run is not picked ({r['picked']}: {r['why'][:120]})")
r = confirm_case(None)
check(r["picked"] == "C0" and "confirm run failed" in r["why"], "a lead whose confirm run does not load is not picked")
r = confirm_case(24.5, budget=75.0)
check("confirm" not in [x["id"] for x in r["rows"]] and r["picked"] == "C0" and not r["changed"] and "no time was left for its confirm run" in r["why"],
      f"no time for the confirm run: the one-run leader is NOT picked, the plan as it is stays ({r['picked']}: {r['why'][:140]})")
check(" at 0 %" not in r["why"] and "faster in its one run" in r["why"] and "decode 25.0 vs 20.0 tok/s" in r["why"] and "was not confirmed" in r["why"] and "no candidate was" not in r["why"],
      f"INKLING-1250 (r3b 'ub256 at 0 %'): the one-run lead is said with its own figures, not as 0 % [{r['why'][:300]}]")
r = at.tune(cands, lambda c, l, n: (clk.__setattr__("t", clk.t + 20), dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n))[1], clock=Clock())
check("confirm" not in [x["id"] for x in r["rows"]], "the plan as it is leads: no confirm run (nothing to confirm)")
seen["C0"] = 0; clk = Clock()
r = at.tune(cands, cold_runner, clock=clk, budget_s=70.0)
check(all(x["id"] != "C0b" for x in r["rows"]), "no time for the second baseline run: not attempted")

# --- a gain inside twice the baseline's own spread is not a verdict (LAUNCHER-1045, margin part) ---
seen = {"C0": 0}
def noisy(cand, left, n):
    clk.t += 20
    if cand.id == "C0":
        seen["C0"] += 1
        return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20 if seen["C0"] == 1 else 18.8, decode_n=n)       # the baseline moves 6 %
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=22.0, decode_n=n)                                         # about 6 % better score than the better baseline run: over 5 %, under 2 x the spread
clk = Clock()
r = at.tune(cands, noisy, clock=clk)
check(r["picked"] == "C0" and not r["changed"], f"a 6 % gain on a baseline that moves 6 % is not picked ({r['picked']}, spread {r.get('baseline_spread')})")
seen["C0"] = 0; clk = Clock()
def clear(cand, left, n):
    clk.t += 20
    if cand.id == "C0":
        seen["C0"] += 1
        return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20 if seen["C0"] == 1 else 18.8, decode_n=n)
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=25, decode_n=n)                                            # +25 %: far outside the spread
r = at.tune(cands, clear, clock=clk)
check(r["changed"] and r["picked"] != "C0", "a 25 % gain is still picked")

# --- cache file ---
with tempfile.TemporaryDirectory() as tmp:
    parts = at.key_parts("m.gguf:1:2", 65536, {"cpu": "x"}, {}, False, "plugin")
    check(at.load(tmp, parts) is None, "no file: no stored pick")
    res = run_t(T)
    p = at.save(tmp, parts, res)
    check(os.path.isfile(p) and os.path.dirname(p).endswith("autotune"), "stored in <cache>/autotune/<key>.json")
    got = at.load(tmp, parts)
    check(got and got["picked"] == ids[1] and at.pick_edits(got) == at.Candidate.from_dict(got["rows"][1]).edits, "stored pick reads back")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 131072, {"cpu": "x"}, {}, False, "plugin")) is None, "another context: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 65536, {"cpu": "y"}, {}, False, "plugin")) is None, "another machine: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:3", 65536, {"cpu": "x"}, {}, False, "plugin")) is None, "another model file: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 65536, {"cpu": "x"}, {"ub": "yours"}, False, "plugin")) is None, "other user flags: another key")
    check(at.load(tmp, at.key_parts("m.gguf:1:2", 65536, {"cpu": "x"}, {}, False, "plugin", {"ram": "8"})) is None, "another --ram / --vram cap: another key")
    d = json.load(open(p)); d["version"] = 0; json.dump(d, open(p, "w"))
    check(at.load(tmp, parts) is None, "an old schema version is ignored")
    open(p, "w").write("{broken")
    check(at.load(tmp, parts) is None, "a broken file is ignored, never an error")

# --- autotune_stage through the launcher ---
tmp = _mkdtemp_clean(prefix="autotune-")
model = os.path.join(tmp, "m.gguf"); lpt.make_synthetic_model(model)
ls = os.path.join(tmp, "llama-server"); open(ls, "w").close()
saved = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.port_busy = lambda port: False
class M(lpt.FakeMachine):
    def physical_cores(self): return 8
    def other_llama_servers(self): return []
    def list_devices(self, ls): return "Available devices:\n  CUDA0: Fake GPU (8188 MiB, 7600 MiB free)\n"
calls = []
def fake_runner(cmd, env, left, n):
    calls.append((cmd, env, left, n))
    ub = at.flag_value(cmd, "-ub"); nc = at.flag_value(cmd, "--n-cpu-moe")
    fast = (nc == "18")                                   # fewer CPU expert layers is the fast one in this fake
    return dict(ok=True, load_s=5, prompt_tps=400 if fast else 300, decode_tps=22 if fast else 20, decode_n=n)
def stage(argv=("--dry",), probe=True, retune=False, exact=False, stock=False, runner=fake_runner, machine=None, **k):
    a = types.SimpleNamespace(exact=exact, stock=stock, retune=retune, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=probe, **k)
    out = []
    r = mc.autotune_stage(a, list(argv), list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, machine or M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=runner)
    return r + (out,)
# LAUNCHER-1185 end to end (re-critic 9b4e97a6): a stored pick from a walk the budget cut is measured again at the next real start, its try counted once
def _tune_files():
    d = os.path.join(mc.CACHE_DIR, "autotune")
    return [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json")] if os.path.isdir(d) else []
try:
    stage()
    fs = _tune_files()
    for f in fs:
        j = json.load(open(f)); j.update(walk_cut=True, walk_cut_tries=1); json.dump(j, open(f, "w"))
    calls.clear()
    _o = at.save
    seen_tries = []
    def _spy(cd, parts, res):
        seen_tries.append(res.get("walk_cut_tries"))
        return _o(cd, parts, res)
    at.save = _spy
    try:
        cmd, env, info, out = stage()
    finally:
        at.save = _o
    check(fs and calls and any("measured again now" in t for t in out), f"a cut pick is measured again at the next real start ({len(calls)} loads)")
    check(seen_tries[:1] == [2], f"the try is counted once when it starts (stored tries {seen_tries})")
finally:
    for f in _tune_files():
        os.unlink(f)
    calls.clear()
# DeepSeek ab0493e3 item 1 + LAUNCHER-1466: no line and no counted try when this start cannot measure; a re-measure cut again counts once;
# a re-measure that measures nothing keeps the held pick
def _cut_store(tries=1):
    stage()
    for f in _tune_files():
        j = json.load(open(f)); j.update(walk_cut=True, walk_cut_tries=tries); json.dump(j, open(f, "w"))
class _Busy(M):
    def other_llama_servers(self): return [{"pid": 4242, "name": "llama-server"}]
try:
    _cut_store()
    calls.clear()
    cmd, env, info, out = stage(machine=_Busy(tmp))
    tries_now = [json.load(open(f)).get("walk_cut_tries") for f in _tune_files()]
    check(not calls and tries_now == [1] and not any("measured again now" in t for t in out),
          f"another llama-server runs: no 'measured again' line, no counted try, the held pick is used ({tries_now}, {len(calls)} loads)")
    _orig_tune = at.tune
    at.tune = lambda *a_, **k_: dict(_orig_tune(*a_, **k_), walk_cut=True)        # this re-measure is cut again
    try:
        cmd, env, info, out = stage()
    finally:
        at.tune = _orig_tune
    tries_now = [json.load(open(f)).get("walk_cut_tries") for f in _tune_files()]
    check(tries_now == [2], f"a re-measure that is cut again stores tries 2 (counted once, not twice: {tries_now})")
    for f in _tune_files():
        os.unlink(f)
    _cut_store()
    held = [json.load(open(f)) for f in _tune_files()]
    at.tune = lambda *a_, **k_: dict(_orig_tune(*a_, **k_), state="too_slow", picked="C0", changed=False)
    try:
        cmd, env, info, out = stage()
    finally:
        at.tune = _orig_tune
    after = [json.load(open(f)) for f in _tune_files()]
    check(after and held and after[0].get("tune_id") == held[0].get("tune_id") and after[0].get("state") != "too_slow",
          "a re-measure that ends too_slow does not overwrite the held cut pick")
    check(at.same_tune({"tune_id": "a"}, {"tune_id": "a"}) and not at.same_tune({"tune_id": "a"}, {"tune_id": "b"})
          and not at.same_tune({"tuned_at": "x", "total_s": 1}, {"tuned_at": "x", "total_s": 2}), "same_tune: by tune_id, else tuned_at and total_s")
finally:
    for f in _tune_files():
        os.unlink(f)
    calls.clear()
try:
    cmd, env, info, out = stage(probe=False)
    check(info["state"] == "pending" and cmd == BASE_CMD and not calls and not out, "dry-run / plan-json: no stored pick -> nothing measured, nothing said, plan unchanged")
    cmd, env, info, out = stage()
    check(info["state"] == "tuned" and info["picked"] != "C0" and at.flag_value(cmd, "--n-cpu-moe") == "18", f"first real start measures and applies the fastest ({info['picked']})")
    check(len(calls) >= 2 and calls[0][0] == BASE_CMD, f"C0 was measured first with the plan's own command ({len(calls)} probes)")
    check(any("picked" in l for l in out) and any("tok/s" in l for l in out), "the launcher output says what was picked and why, with the numbers")
    n = len(calls)
    cmd, env, info, out = stage()
    check(info["state"] == "cached" and len(calls) == n and at.flag_value(cmd, "--n-cpu-moe") == "18", "second start uses the stored pick, no probe")
    check(any("cached" in l and "--retune" in l for l in out), "the cached line names --retune")
    cmd, env, info, out = stage(probe=False)
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18", "dry-run / plan-json show and apply the stored pick")
    cmd, env, info, out = stage(retune=True)
    check(len(calls) > n and info["state"] == "tuned", "--retune measures again")
    check(any("--retune: measuring again" in l for l in out) and not any("first start" in l for l in out), f"--retune says it is measuring again, not 'first start' ({[l for l in out if 'trying' in l and 'plans' in l][:1]})")
    n = len(calls)
    cmd, env, info, out = stage(exact=True)
    check(info["state"] == "off" and cmd == BASE_CMD and len(calls) == n and out == ["njae: auto-tune: off (--exact)"], f"--exact: the tuner is off, the plan is untouched, one line says so ({out})")
    cmd, env, info, out = stage(stock=True)
    check(info["state"] == "off" and cmd == BASE_CMD and out == ["njae: auto-tune: off (--stock)"], f"--stock: the tuner is off and says so ({out})")
    os.environ["MOE_CACHE_NO_AUTOTUNE"] = "1"
    r_off = stage()
    check(r_off[2]["state"] == "off" and r_off[3] == ["njae: auto-tune: off (NJAE_NO_AUTOTUNE is set)"] and r_off[0] == BASE_CMD, f"NJAE_NO_AUTOTUNE=1 skips it (scripts, CI) and says so ({r_off[3]})")
    check(stage(probe=False)[3] == ["njae: auto-tune: off (NJAE_NO_AUTOTUNE is set)"], "...also in a dry-run / plan-json")
    del os.environ["MOE_CACHE_NO_AUTOTUNE"]
    # a user flag wins even against a stored pick: tuned with ncmoe free, then the user passes --n-cpu-moe 20
    cmd, env, info, out = stage(argv=("--", "--n-cpu-moe", "20"))
    check(at.flag_value(cmd, "--n-cpu-moe") == "20", "your --n-cpu-moe after -- wins (its own key: measured without ncmoe)")
    check("ncmoe" in (info.get("locked") or {}), "the output lists what was left alone")
    calls.clear()
    cmd, env, info, out = stage(argv=("--", "--n-cpu-moe", "20", "-ub", "4096", "-ctk", "q8_0", "-np", "1"), runner=fake_runner)
    check(all("ncmoe-2" not in str(c) for c in calls) and all(at.flag_value(c[0], "--n-cpu-moe") == "20" and at.flag_value(c[0], "-ub") == "4096" for c in calls),
          "probes never touch a dimension you set")
    class Busy(M):
        def other_llama_servers(self): return [(1, 2**30)]
    cmd, env, info, out = stage(retune=True, machine=Busy(tmp))
    check(info["state"] == "skipped" and cmd == BASE_CMD, "another llama-server running: not measured, tried again next start")
    # too slow: stored, not retried, --retune retries
    def slow(cmd, env, left, n): return {"ok": False, "error": "the load did not finish in the time left"}
    for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")):
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage(runner=slow)
    check(info["state"] == "too_slow" and cmd == BASE_CMD, "a model too slow to load in the budget: plan untouched")
    calls.clear()
    cmd, env, info, out = stage(runner=fake_runner)
    check(info["state"] == "too_slow" and not calls and any("not tried again" in l for l in out), "...and it is not retried at every start")
    cmd, env, info, out = stage(runner=fake_runner, retune=True)
    check(info["state"] == "tuned" and calls, "--retune tries it again")
    # LAUNCHER-994 review: a pick that puts more on the GPU (--n-cpu-moe -2) is applied only with as much free GPU memory as on the day it was measured; picks expire after 30 days
    import json as _json, time as _time
    _dir = os.path.join(mc.CACHE_DIR, "autotune")
    for f in os.listdir(_dir):
        os.unlink(os.path.join(_dir, f))
    calls.clear()
    cmd, env, info, out = stage(machine=M(tmp, free_mib=7600))
    check(info["state"] == "tuned" and at.flag_value(cmd, "--n-cpu-moe") == "18", f"room test setup: tuned with 7600 MiB free, pick ncmoe-2 (state {info['state']}, total {info.get('total_s')} s of {info.get('budget_s')}, rows {[(r['id'], r['status'], r.get('took_s'), str(r.get('error') or '')[:50]) for r in info.get('rows', [])]})")
    _f = os.path.join(_dir, [f for f in os.listdir(_dir) if f.endswith(".json")][0])
    _rec = _json.load(open(_f))
    check(_rec.get("free_vram_mib") == 7600, f"the stored result records the free GPU memory it was measured with ({_rec.get('free_vram_mib')} MiB)")
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18", "same free GPU memory: the pick is applied")
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7300))
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18", "300 MiB less (inside the 512 MiB slack): still applied")
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=5000))
    check(info["state"] == "cached" and cmd == BASE_CMD and any("more on the GPU" in l and "4.9 GiB" in l and "7.4 GiB" in l and "--n-cpu-moe" in l for l in out) and info.get("held_back") and info.get("changed") is False,
          f"the desktop took 2.6 GiB since: the part that puts more on the GPU is NOT applied (the plan's own --n-cpu-moe stays), the line gives both figures, the result is marked unchanged ({out})")
    class _NoVram(M):
        def free_vram_bytes(self): return None
    cmd, env, info, out = stage(probe=False, machine=_NoVram(tmp))
    check(info["state"] == "cached" and cmd == BASE_CMD and info.get("held_back") and any("cannot be compared" in l for l in out), "free GPU memory not readable now: the part that adds GPU use is not applied, says so")
    _old = dict(_rec); _old.pop("free_vram_mib"); _json.dump(_old, open(_f, "w"))
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "pending" and cmd == BASE_CMD and any("no record of the free GPU memory" in l for l in out), "a result stored without the free-memory figure (older version) counts as stale: not applied, says it is measured again")
    n = len(calls)
    cmd, env, info, out = stage(machine=M(tmp, free_mib=7600))
    check(info["state"] == "tuned" and len(calls) > n and _json.load(open(_f)).get("free_vram_mib") == 7600, "...and the next real start measures again and records the figure (no dead end)")
    _rec = _json.load(open(_f))
    # expiry
    def _age(days):
        r = dict(_rec); r["tuned_at"] = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(_time.time() - days * 86400)); _json.dump(r, open(_f, "w"))
    _age(29)
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "cached", "a pick 29 days old is used")
    _age(45)
    cmd, env, info, out = stage(probe=False, machine=M(tmp, free_mib=7600))
    check(info["state"] == "pending" and cmd == BASE_CMD and any("45 days old" in l and "expire after 30 days" in l for l in out), f"a pick 45 days old is not used (plan unchanged); the line says why ({out})")
    n = len(calls)
    cmd, env, info, out = stage(machine=M(tmp, free_mib=7600))
    check(info["state"] == "tuned" and len(calls) > n and _json.load(open(_f))["tuned_at"] >= _time.strftime("%Y-%m-%d"), "a real start measures again after the expiry and stores a fresh result")
    check(at.PICK_MAX_AGE_DAYS == 30 and at.pick_age_days({}) is None and at.pick_age_days({"tuned_at": "garbage"}) is None, "pick_age_days: unreadable date -> None (such a pick does not expire)")
    # a machine whose GPU memory cannot be read at all: tuned and replayed consistently (the pick is applied at every start, nothing is held back)
    for f in os.listdir(_dir):
        os.unlink(os.path.join(_dir, f))
    cmd, env, info, out = stage(machine=_NoVram(tmp))
    check(info["state"] == "tuned" and at.flag_value(cmd, "--n-cpu-moe") == "18", "GPU memory not readable: first start measures and applies the pick")
    cmd, env, info, out = stage(probe=False, machine=_NoVram(tmp))
    check(info["state"] == "cached" and at.flag_value(cmd, "--n-cpu-moe") == "18" and not info.get("held_back"), "...and the next start applies the stored pick too (nothing to compare, nothing held back)")
finally:
    mc.CACHE_DIR, mc.port_busy = saved


# --- LAUNCHER-1042 / 1044 / TEST-1046: commit interplay, guard stop, model size ---
tmp2 = _mkdtemp_clean(prefix="autotune-b-")
saved2 = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp2, "cache"); mc.port_busy = lambda port: False
def stage2(runner, probe=True, machine=None, size=None, avail=None, fits=None, **k):
    a = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=probe, **k)
    out = []
    r = mc.autotune_stage(a, ["--dry"], list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, machine or M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t),
                          runner=runner, size=size, avail=avail, fits=fits)
    return r + (out,)
def stored_files():
    d = os.path.join(mc.CACHE_DIR, "autotune")
    return os.listdir(d) if os.path.isdir(d) else []
try:
    # 1044: the model size
    seen_ = []
    def counting(cmd, env, left, n):
        seen_.append(cmd); return fake_runner(cmd, env, left, n)
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=5e9, avail=3e9)
    check(info["state"] == "skipped" and not seen_ and cmd == BASE_CMD and not stored_files() and any("skipped" in l and "budget" in l for l in out),
          "bigger than the memory the server may use (spill): no probe, one clear line, nothing stored")
    cmd, env, info, out = stage2(counting, probe=False, size=5e9, avail=3e9)
    check(info["state"] == "skipped" and not out and "bigger than the memory" in info["lines"][0], "dry-run / plan-json / control page: the plan says the model will not be tuned (not 'the first start measures')")
    # LAUNCHER-1225 step 2 (replaces the 40 %-of-RAM part of 1044): a 30B (18.6 GB) on a 32 GB machine with 24 GB for the server is tuned
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=18.6e9, avail=24e9)
    check(info["state"] == "tuned" and len(seen_) > 2, f"an 18.6 GB model on a 32 GB computer (over 40 % of its RAM, fits the server's memory) is tuned ({len(seen_)} loads)")
    check(any("tuning now, once" in l and f"{at.BUDGET_S:.0f} s" in l and "later starts skip this" in l for l in out), "a first start says how long tuning takes and that it happens once")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage2(counting, size=5e9, avail=20e9)
    check(info["state"] == "tuned" and seen_, "a model of 5 GB on 32 GB RAM is tuned")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # a stored pick is still applied for a big model (only the measuring is skipped)
    cmd, env, info, out = stage2(fake_runner, size=5e9, avail=20e9)
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=5e9, avail=3e9)
    check(info["state"] == "cached" and not seen_, "a stored pick is still used when the size rule would skip measuring")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # the dense spill rule set -ub and -np: the tuner leaves both alone (critic of 59abd70)
    seen_.clear()
    cmd, env, info, out = stage2(counting, size=5e9, avail=20e9, spill_locked=True)
    check({"ub", "np"} <= set(info["locked"]) and all(at.flag_value(c, "-np") == at.flag_value(BASE_CMD, "-np") and at.flag_value(c, "-ub") == at.flag_value(BASE_CMD, "-ub") for c in seen_),
          f"dense spill rule on: ub and np locked, no probe changes them ({sorted(info['locked'])})")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # the load-time gate (critic of 59abd70): C0's load is capped at SLOW_LOAD_S; a load that hits the cap stops there, nothing else is loaded, nothing is stored
    seen_.clear(); caps = []
    def slow(cmd, env, left, n, load_cap=None):
        seen_.append(cmd); caps.append(load_cap)
        return {"ok": False, "slow_load": True, "load_s": 60.4, "error": "the load took over 60 s"} if load_cap else fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage2(slow, size=18.6e9, avail=24e9)
    check(caps[:1] == [at.SLOW_LOAD_S] and len(seen_) == 1 and cmd == BASE_CMD and info["state"] == "slow_load" and not stored_files(),
          f"C0 is loaded with a {at.SLOW_LOAD_S:.0f} s load cap; at the cap: one load, the plan stays, nothing stored ({len(seen_)} loads, {info['state']}, caps {caps})")
    check(any("60 s" in l and "next start tries again" in l for l in out), "...and the line says the limit and that the next start tries again")
    seen_.clear(); caps.clear()
    cmd, env, info, out = stage2(slow, size=18.6e9, avail=24e9)
    check(info["state"] == "slow_load" and len(seen_) == 1, "...so the next start measures again (it is not stored as too slow for good)")
    seen_.clear(); caps.clear()
    def warm(cmd, env, left, n, load_cap=None):
        seen_.append(cmd); caps.append(load_cap); return fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage2(warm, size=18.6e9, avail=24e9)
    check(info["state"] == "tuned" and len(seen_) > 2 and caps[0] == at.SLOW_LOAD_S and all(c is None for c in caps[1:]), "a warm load under the cap: tuned as usual (only C0 carries the cap)")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # 1042: the commit check on every command that is loaded
    asked = []
    def fits_no_gpu_more(c_cmd, c_env):          # the candidate with 2 more expert layers on the GPU needs more commit than is free
        asked.append(at.flag_value(c_cmd, "--n-cpu-moe"))
        return (False, "free commit 4.1 GB after the load, under the 6 GB line") if at.flag_value(c_cmd, "--n-cpu-moe") == "18" else (True, "")
    seen_.clear()
    cmd, env, info, out = stage2(counting, fits=fits_no_gpu_more)
    check(asked and "18" in asked and all(at.flag_value(c, "--n-cpu-moe") != "18" for c in seen_), "a candidate the commit check refuses is never loaded")
    check(any("commit check" in l and "ncmoe-2" in l for l in out), "...and the line says which and why")
    check(info["state"] == "tuned" and at.flag_value(cmd, "--n-cpu-moe") != "18", "the pick is one of the candidates that passed")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    seen_.clear()
    cmd, env, info, out = stage2(counting, fits=lambda c, e: (False, "free commit 9 GB, the load needs 30 GB"))
    check(info["state"] == "skipped" and not seen_ and cmd == BASE_CMD and not stored_files(), "the plan as it is refused or shrunk by the commit check: nothing is loaded, nothing stored")
    # no commit check configured (Linux, --no-commit-check): everything fits
    seen_.clear()
    cmd, env, info, out = stage2(counting, fits=lambda c, e: (True, ""))
    check(info["state"] == "tuned" and len(seen_) >= 3, "a commit check that passes everything leaves the tune as before")
    for f in stored_files(): os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    # 1042: a guard stop aborts the whole tune and stores nothing
    runs_ = []
    def guard_runner(cmd, env, left, n):
        runs_.append(cmd)
        if len(runs_) == 2:
            return {"ok": False, "error": "llama-server stopped while loading (exit 1)", "guard_stop": "memory guard: free commit 1.2 GB, under the 2 GB line"}
        return fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage2(guard_runner)
    check(len(runs_) == 2, f"after the first guard stop no further plan is loaded ({len(runs_)} loads)")
    check(info["state"] == "aborted" and info["picked"] == "C0" and cmd == BASE_CMD, "...the plan as it is runs")
    check(not stored_files(), "...and nothing is stored (the next start tries again)")
    check(any("memory guard" in l and "aborted" in l for l in out), "...and the launcher says so")
    c0calls = []
    ck_ = Clock()
    def guard_on_c0b(cand, left, n):
        ck_.t += 20
        if cand.id == "C0":
            c0calls.append(1)
            if len(c0calls) == 2:
                return {"ok": False, "guard_stop": "memory guard: free commit 1.0 GB"}
        return dict(T["C0"], decode_n=n)
    cands_ = at.build_candidates(BASE_CMD, BASE_ENV, {}, 65536, n_layers=40)
    r_ = at.tune(cands_[:2], guard_on_c0b, clock=ck_)
    check(r_["state"] == "aborted" and r_["rows"][-1]["id"] == "C0b" and r_["rows"][-1]["status"] == "stopped", "a guard stop on the second baseline run aborts the tune too")
    r_ = at.tune(cands, lambda c, left, n: {"ok": False, "guard_stop": "g"} if c.id == "C0" else dict(T["C0"], decode_n=n), clock=Clock())
    check(r_["state"] == "aborted" and len(r_["rows"]) == 1, "a guard stop on the first plan aborts too")
finally:
    mc.CACHE_DIR, mc.port_busy = saved2


# --- LAUNCHER-1045 (rest) / 1041 / TEST-1046 rest: failing stored pick, tuning lock, key coverage, progress, end state ---
# the lock
with tempfile.TemporaryDirectory() as lk:
    ok1, h1 = at.acquire_lock(lk)
    ok2, h2 = at.acquire_lock(lk)
    check(ok1 and not ok2 and h2 == os.getpid(), "tuning lock: the second launcher does not get it and learns who holds it")
    at.release_lock(lk)
    check(at.acquire_lock(lk)[0], "tuning lock: free again after release")
    at.release_lock(lk)
    # a lock of a dead process is taken over
    json.dump({"pid": 2 ** 22 + 12345, "t": time.time()}, open(at.lock_path(lk), "w"))
    check(at.acquire_lock(lk, alive=lambda pid: False)[0], "tuning lock: a dead holder's lock is taken over")
    at.release_lock(lk)
    json.dump({"pid": os.getpid(), "t": time.time() - at.LOCK_STALE_S - 5}, open(at.lock_path(lk), "w"))
    check(at.acquire_lock(lk)[0], "tuning lock: a lock older than the budget allows is taken over")
    at.release_lock(lk)
    json.dump({"pid": 1, "t": time.time()}, open(at.lock_path(lk), "w"))
    at.release_lock(lk)
    check(os.path.exists(at.lock_path(lk)), "release_lock leaves a lock that is not ours")
    open(at.lock_path(lk), "w").close()      # an empty file is a half-created lock (mkstemp+link): held while it is young
    ok, h = at.acquire_lock(lk)
    check(not ok and h is None, "tuning lock: a young empty lock file counts as held (no pid to report)")
    old_t = time.time() - at.LOCK_STALE_S - 5          # the same file, abandoned: stale by its mtime, taken over
    os.utime(at.lock_path(lk), (old_t, old_t))
    ok, h = at.acquire_lock(lk)
    check(ok and h is None and json.load(open(at.lock_path(lk)))["pid"] == os.getpid(), "tuning lock: an empty lock older than LOCK_STALE_S is taken over")
    at.release_lock(lk)
    # a filesystem without hard links: os.link raises EPERM, the lock falls back to O_CREAT|O_EXCL
    real_link = os.link
    def no_link(*a, **k): raise PermissionError(1, "Operation not permitted")
    os.link = no_link
    try:
        ok, h = at.acquire_lock(lk)
        check(ok and json.load(open(at.lock_path(lk)))["pid"] == os.getpid(), "tuning lock: no hard links (EPERM): taken with O_CREAT|O_EXCL")
        ok2, h2 = at.acquire_lock(lk)
        check(not ok2 and h2 == os.getpid(), "tuning lock: no hard links: a second launcher still sees it held")
        check(not [x for x in os.listdir(os.path.dirname(at.lock_path(lk))) if x.startswith(".moe_autotune_lock_")], "tuning lock: no temp file left behind")
    finally:
        os.link = real_link
    at.release_lock(lk)

tmp3 = _mkdtemp_clean(prefix="autotune-c-")
saved3 = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp3, "cache"); mc.port_busy = lambda port: False
def stage3(runner, probe=True, retune=False, **k):
    a = types.SimpleNamespace(exact=False, stock=False, retune=retune, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=probe, **k)
    out = []
    r = mc.autotune_stage(a, ["--dry"], list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=runner)
    return r + (out,)
try:
    # the lock held by another launcher: nothing is measured
    at.acquire_lock(mc.CACHE_DIR)
    asked3 = []
    cmd, env, info, out = stage3(lambda c, e, l, n: asked3.append(c) or fake_runner(c, e, l, n))
    check(info["state"] == "skipped" and not asked3 and cmd == BASE_CMD and any("another start" in l for l in out), "concurrent tuners: the second start runs untuned and says why, no probe")
    check(not any(f.endswith(".json") for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune"))), "...and stores nothing")
    at.release_lock(mc.CACHE_DIR)
    cmd, env, info, out = stage3(fake_runner)
    check(info["state"] == "tuned" and not os.path.exists(at.lock_path(mc.CACHE_DIR)), "the lock is released after a tune")
    def boom(c, e, l, n): raise KeyboardInterrupt()
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    try:
        stage3(boom)
    except KeyboardInterrupt:
        pass
    check(not os.path.exists(at.lock_path(mc.CACHE_DIR)), "...and after an interrupt (Ctrl-C while measuring)")
    # the other start finished while this one waited: its pick is used, nothing measured twice
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    stage3(fake_runner)
    n_before = len(calls)
    cmd, env, info, out = stage3(fake_runner)
    check(info["state"] == "cached" and len(calls) == n_before, "a stored pick found: used, no second tuning")

    # progress lines for the control page
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage3(fake_runner)
    prog = [l for l in out if "trying plan" in l]
    check(len(prog) >= 3 and prog[0].startswith("njae: auto-tune: trying plan 1 of ") and " of " in prog[1], f"progress lines 'trying plan N of M' ({prog[:2]})")
    import moe_cache_ui as ui
    check(not any(ui.is_warning(l) for l in prog), "...and the control page does not take them for warnings (it lists them under 'What the launcher decided')")

    # the key covers --cache-ram / --mtp / --fast / the KV type of the plan
    files0 = set(os.listdir(os.path.join(mc.CACHE_DIR, "autotune")))
    def keyed(cmd_, **k):
        a = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True, **k)
        mc.autotune_stage(a, ["--dry"], cmd_, list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda *x, **y: None, runner=fake_runner)
        return set(os.listdir(os.path.join(mc.CACHE_DIR, "autotune"))) - files0
    new0 = keyed(BASE_CMD + ["--cache-ram", "1536"])
    check(len(new0) == 0, "the planner's own --cache-ram (it follows the free commit on Windows) does not change the key")
    a_user = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True)
    before_n = len(os.listdir(os.path.join(mc.CACHE_DIR, "autotune")))
    mc.autotune_stage(a_user, ["--dry", "--cache-ram", "512"], list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda *x, **y: None, runner=fake_runner)
    check(len(os.listdir(os.path.join(mc.CACHE_DIR, "autotune"))) == before_n + 1, "a --cache-ram the user gave: another stored pick")
    new2 = keyed(BASE_CMD, mtp=True)
    check(len(new2) >= 1, "--mtp: another stored pick")
    new3 = keyed(BASE_CMD, fast="kv")
    check(len(new3) >= 1, "--fast: another stored pick")
    new4 = keyed([t if t != "q8_0" else "f16" for t in BASE_CMD])
    check(len(new4) >= 1, "another KV type in the plan: another stored pick")

    # a stored pick that is marked bad is not applied again
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    cmd, env, info, out = stage3(fake_runner)
    check(info["changed"] and at.flag_value(cmd, "--n-cpu-moe") == "18" and info.get("key_parts") and info.get("before") == (BASE_CMD, BASE_ENV), "a tuned start returns what the fall-back needs (key parts, the plan before the pick)")
    check(at.mark_bad(mc.CACHE_DIR, info["key_parts"], "llama-server stopped before it was ready (exit 1) with ncmoe-2"), "mark_bad writes into the stored file")
    n_before = len(calls)
    cmd, env, info, out = stage3(fake_runner)
    check(info["state"] == "bad" and cmd == BASE_CMD and not info["changed"] and len(calls) == n_before and any("not used again" in l and "--retune" in l for l in out),
          "a bad pick is not applied again, nothing is measured, the line names --retune")
    cmd, env, info, out = stage3(fake_runner, retune=True)
    check(info["state"] == "tuned" and info["changed"], "--retune replaces the bad pick")
finally:
    mc.CACHE_DIR, mc.port_busy = saved3

# the fall-back in run_child: a server that does not come up with the picked plan starts once with the plan as it is
fb = os.path.join(tmp, "fb-server.py")
open(fb, "w").write('''
import os, sys, time, json
from http.server import BaseHTTPRequestHandler, HTTPServer
mark, mode, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = int(open(mark).read()) if os.path.exists(mark) else 0
open(mark, "w").write(str(n + 1))
if mode == "dies_loading" or (mode == "dies_loading_once" and n == 0):
    sys.stderr.write("error: failed to load the model\\n"); sys.exit(1)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
srv = HTTPServer(("127.0.0.1", port), H); srv.timeout = 0.2
t0 = time.time()
while time.time() - t0 < (3.5 if mode == "dies_late" else 2.5):
    srv.handle_request()
sys.exit(1 if mode == "dies_late" else 0)
''')
def free_port():
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); return sk.getsockname()[1]
def run_fb(mode, tune=True, expect_plugin=False):
    mark = os.path.join(tmp, f"fb_{mode}_{tune}_{expect_plugin}"); port = free_port(); asked_ = []
    def tune_retry(rc, seen):
        asked_.append(rc); return [sys.executable, fb, mark, "ok", str(port)], dict(os.environ)
    with contextlib.redirect_stderr(io.StringIO()):
        rc = mc.run_child([sys.executable, fb, mark, mode, str(port)], dict(os.environ), port=port, expect_plugin=expect_plugin, allow_sleep=True, tune_retry=tune_retry if tune else None)
    return rc, len(asked_), int(open(mark).read())
rc, asked_n, starts = run_fb("dies_loading_once")
check(rc == 0 and asked_n == 1 and starts == 2, f"failing stored pick: the server dies loading, the plan as it is starts once and runs (rc {rc}, fall-back asked {asked_n}x, started {starts}x)")
rc, asked_n, starts = run_fb("dies_loading")
check(rc == 0 and asked_n == 1 and starts == 2, f"...the fall-back is asked once, not in a loop (rc {rc}, started {starts}x)")
rc, asked_n, starts = run_fb("dies_late")
check(rc == 1 and asked_n == 0 and starts == 1, f"a server that was ready and died later is NOT a bad pick (stock engine too): no fall-back (rc {rc}, asked {asked_n}x)")
import inspect
_rco = inspect.getsource(mc.run_child_once)
# the ready check (the nested `def check`, started on a thread) has no 15-minute cap; checked over all of run_child_once, so a moved or renamed helper cannot make
# the check vacuous or raise (LAUNCHER-1480: the split on "def check" raised IndexError when the source moved under a running suite)
check("def check" in _rco and "range(900)" not in _rco, "the ready check has no 15-minute cap")
rc, asked_n, starts = run_fb("dies_loading_once", tune=False)
check(rc == 1 and starts == 1, "no pick applied (no tune_retry): the failure is reported as before")

# end to end through a launch plan: a stored pick, a server that does not load, the fall-back command and env, the bad mark, the end-state line
open(os.path.join(tmp, "libggml-moe-cache.so"), "w").close()
class Big(M):
    def mem_total(self): return 64 * 2 ** 30
saved4 = (mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.run_child, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp3, "cache2"); mc.port_busy = lambda port: False; mc.WINDOWS = False
ref = {"n": None}
def runner_rel(cmd_, env_, left_, n_, record=None):          # fewer CPU expert layers than the first (the plan as it is) is the fast one, whatever the planner chose
    nc = int(at.flag_value(cmd_, "--n-cpu-moe")); ref["n"] = nc if ref["n"] is None else ref["n"]
    fast = nc < ref["n"]
    return dict(ok=True, load_s=5, prompt_tps=400 if fast else 300, decode_tps=22 if fast else 20, decode_n=n_)
mc.autotune_probe = runner_rel
saved_floor = mc.walk_floor
_floors = []
def _floor_spy(*a_, **k_):
    _floors.append(saved_floor(*a_, **k_))
    return None                # this block tests the fall-back mechanics: the walk's fit limit on the fake GPU is tested in placement_test
mc.walk_floor = _floor_spy
try:
    def make_plan():
        ref["n"] = None
        a, ex, argv = mc.parse_server([model, "--llama-server", ls, "--ram", "40", "--no-pin", "--always-plugin", "--ctx", "65536"])
        a.autotune_probe = True
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mc.launch_plan(a, ex, argv, machine=Big(tmp), quiet=True)
    plan = make_plan()
    t = plan.autotune
    check(t and t["state"] == "tuned" and t["changed"] and "--n-cpu-moe" in plan.cmd, f"launch plan with a fresh tune: {t and t['state']} picked {t and t.get('picked')}")
    fbk = plan.tune_fallback() if plan.tune_fallback else None
    check(fbk and at.flag_value(fbk[0], "--n-cpu-moe") != at.flag_value(plan.cmd, "--n-cpu-moe") and at.flag_value(fbk[0], "--n-cpu-moe") == at.flag_value(t["before"][0], "--n-cpu-moe"),
          f"the fall-back command is the plan without the pick (n-cpu-moe {fbk and at.flag_value(fbk[0], '--n-cpu-moe')} instead of {at.flag_value(plan.cmd, '--n-cpu-moe')})")
    seen_run = {}
    def fake_run_child(cmd_, env_, **kw):
        seen_run["first"] = cmd_
        new = kw["tune_retry"](1, {"ready": False})
        seen_run["second"] = new
        return 0
    mc.run_child = fake_run_child
    plan2 = make_plan()
    plan2.a.dry_run = False
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            mc.run_launch_plan(plan2)
        except SystemExit:
            pass
    second = seen_run.get("second")
    check(second and at.flag_value(second[0], "--n-cpu-moe") == at.flag_value(t["before"][0], "--n-cpu-moe"), "run_launch_plan hands run_child a fall-back that starts the plan as it is")
    cmd_c, env_c, info_c, out_c = (None,) * 4
    a_c, ex_c, argv_c = mc.parse_server([model, "--llama-server", ls, "--ram", "40", "--no-pin", "--always-plugin", "--ctx", "65536", "--dry-run"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        plan3 = mc.launch_plan(a_c, ex_c, argv_c, machine=Big(tmp), quiet=True)
    check(plan3.autotune["state"] == "bad" and f"--n-cpu-moe {at.flag_value(t['before'][0], '--n-cpu-moe')}" in " ".join(plan3.cmd), "after the fall-back the next start (dry-run too) runs the plan as it is and says the pick is bad")
    # the end-state line when the commit stage changes the picked plan
    for f in [f for f in os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if f.endswith(".json")]:
        os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f))
    real_stage = mc.commit_stage
    # the probes' own commit check (commit_fits, quiet) passes every plan; the real stage after the pick moves the expert layers
    mc.commit_stage = lambda a_, cmd_, env_, argv_, model_, ctx_, ncmoe_, ub_, kv_, gpu_, machine_, mm_=0: (
        (list(cmd_), ncmoe_, ub_, kv_, None) if getattr(mc._TL, "quiet", 0) > 0 else (at.set_flag(list(cmd_), "--n-cpu-moe", "25"), "25", ub_, kv_, None))
    try:
        a, ex, argv = mc.parse_server([model, "--llama-server", ls, "--ram", "40", "--no-pin", "--always-plugin", "--ctx", "65536"])
        a.autotune_probe = True
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            plan4 = mc.launch_plan(a, ex, argv, machine=Big(tmp), quiet=False)
        check("the commit check changed the picked plan" in buf.getvalue() and plan4.autotune.get("final_differs"), "end state: a pick the commit check changes is said with the numbers that run")
    finally:
        mc.commit_stage = real_stage
finally:
    mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.run_child, mc.WINDOWS = saved4
    mc.walk_floor = saved_floor

# --- the real commit check (commit_fits over commit_stage) on a Windows fake machine ---
class WM(M):
    windows = True
    def __init__(self, tmp, limit, free): super().__init__(tmp); self.lim, self.fr = limit, free
    def win_commit(self): return (self.lim, self.fr)
    def win_memory(self): return (32e9, 20e9)
    def nvidia_reports(self): return False
a_w = types.SimpleNamespace(exact=False, stock=False, no_commit_check=False, ub="auto", n_cpu_moe=None, hybrid=False, vram=None)
mc.WINDOWS, wsave = True, mc.WINDOWS
try:
    wcmd = [ls, "-m", model, "--port", "8080", "-c", "65536", "-ub", "512", "-b", "2048", "--n-cpu-moe", "20", "--cache-ram", "2048", "-ngl", "99"]
    ok_big, _w = mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 70e9))
    check(ok_big, f"commit_fits: plenty of free commit -> fits ({_w[:60]})")
    ok_small, why_ = mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))
    check(not ok_small and why_, f"commit_fits: 3 GB free -> does not fit, with the reason ({why_[:70]})")
    n0 = len(getattr(mc._TL, "notes", ()))
    mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))
    check(len(getattr(mc._TL, "notes", ())) == n0, "commit_fits says nothing and leaves the plan's notes alone")
    # review finding 6: a flag the user gave after `--` locks the commit check's layout choice like one before it (the launcher passes argv + the flags after `--`)
    r_free = mc.commit_stage(a_w, list(wcmd), [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))[4]
    r_lock = mc.commit_stage(a_w, list(wcmd), [], ["m", "-ngl", "30"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))[4]
    check(r_free and "not changed" not in r_free and r_lock and "given by you are not changed" in r_lock, "commit_stage: -ngl from the user's own flags locks the weights layout (finding 6)")
    check("given by you are not changed" in (mc.commit_stage(a_w, list(wcmd), [], ["m"] + mc.split_equals_flags(["--n-gpu-layers=30"]), model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))[4] or ""),
          "commit_stage: `--n-gpu-layers=30` after -- (split) locks it too")
    src = launcher_src.read_launcher_src()
    check(src.count("list(argv) + user_extra, model, ctx, ncmoe") >= 1 and "= commit_stage(a, cmd, env, argv, model" not in src, "the launch plan hands commit_stage argv + the user's flags after -- (finding 6 call site)")
    a_w.no_commit_check = True
    ok_nc, _w = mc.commit_fits(a_w, wcmd, [], ["m"], model, 65536, "20", "512", False, None, WM(tmp, 80e9, 3e9))
    check(ok_nc, "--no-commit-check: everything fits (the user's choice)")
finally:
    mc.WINDOWS = wsave

# --- the real probe reports a guard stop ---
dead = os.path.join(tmp, "dead-llama-server.py")
open(dead, "w").write("import sys, time\ntime.sleep(0.3)\nsys.exit(1)\n")
orig_guard = mc.start_commit_guard
mc.start_commit_guard = lambda p, env, *a, **k: types.SimpleNamespace(stopped="memory guard: free commit 1.0 GB", min_free=1e9, soft=6e9, label="commit")
try:
    r = mc.autotune_probe([sys.executable, dead, "--port", "1"], dict(os.environ), 20, 512)
    check(not r["ok"] and "memory guard" in r.get("guard_stop", ""), f"the real probe carries the guard's stop text ({r.get('guard_stop')!r})")
finally:
    mc.start_commit_guard = orig_guard
r = mc.autotune_probe([sys.executable, dead, "--port", "1"], dict(os.environ), 20, 512)
check(not r["ok"] and not r.get("guard_stop"), "a plain crash is a failed plan, not a guard stop")

# --- the real probe runner against a fake llama-server ---
fake = os.path.join(tmp, "fake-llama-server.py")
open(fake, "w").write('''#!/usr/bin/env python3
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv; port = int(a[a.index("--port") + 1]); ub = a[a.index("-ub") + 1] if "-ub" in a else "0"
time.sleep(0.5)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send(200, {"status": "ok"})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); j = json.loads(self.rfile.read(n))
        assert j.get("cache_prompt") is False
        if j["n_predict"] == 1: self._send(200, {"timings": {"prompt_per_second": 350.0 if ub == "2048" else 250.0, "prompt_n": 1500, "predicted_per_second": 0, "predicted_n": 1}})
        else: self._send(200, {"timings": {"prompt_per_second": 0, "predicted_per_second": 19.5, "predicted_n": j["n_predict"]}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
''')
os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
env = dict(os.environ)
r = mc.autotune_probe([sys.executable, fake, "-ub", "2048", "--port", "1", "--host", "0.0.0.0"], env, 30, 512)
check(r.get("ok") and r["prompt_tps"] == 350.0 and r["decode_tps"] == 19.5 and r["decode_n"] == 512, f"the real probe: prompt + 512-token decode through HTTP ({ {k: r.get(k) for k in ('ok', 'prompt_tps', 'decode_tps', 'decode_n', 'error')} })")
check(r["load_s"] >= 0.4, "the load time is the time until healthy")
r = mc.autotune_probe([sys.executable, fake, "-ub", "2048", "--port", "1"], env, 0.2, 512)
check(not r["ok"] and "time" in r["error"], "a load that outlasts the budget fails cleanly")
r = mc.autotune_probe(["/nonexistent/llama-server"], env, 5, 512)
check(not r["ok"] and "could not start" in r["error"], "a missing binary fails cleanly")
import shutil, subprocess
if shutil.which("pgrep"):
    time.sleep(1)
    left = subprocess.run(["pgrep", "-f", "[f]ake-llama-server.py"], capture_output=True, text=True).stdout.split()
    check(not left, "no probe server is left running")

# --- replay_edits: only the part that puts more on the GPU is held back (partial replay: idea and cases from the outside review of 7c3d024; unknown figures are held back here, not applied) ---
more = {"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}
ram = [{"dim": "ramlock", "env": k, "value": v} for k, v in at.RAMLOCK_ENV]
st = {"picked": "ncmoe-2", "changed": True, "free_vram_mib": 14950, "rows": [{"id": "C0", "edits": []}, {"id": "ncmoe-2", "edits": [more] + ram}]}
e, note = at.replay_edits(BASE_CMD, st, 14.4 * 2**30)
check(e == [more] + ram and note is None, "replay: free GPU memory within the slack of the measured figure: the whole pick applies")
e, note = at.replay_edits(BASE_CMD, st, 12.0 * 2**30)
check(e == ram and note and "12.0 GiB" in note and "14.6 GiB" in note, f"replay: 2.6 GiB less free than when measured: the extra GPU layers are left out, the rest applies ({note})")
c2, _, _ = at.apply_edits(BASE_CMD, BASE_ENV, e)
check(at.flag_value(c2, "--n-cpu-moe") == "20", "replay: the plan's own --n-cpu-moe stays when the GPU part is held back")
e, note = at.replay_edits(BASE_CMD, st, None)
check(e == ram and note and "cannot be compared" in note, "replay: no GPU reading now: the GPU part is held back (cannot be checked)")
e, note = at.replay_edits(BASE_CMD, {k: v for k, v in st.items() if k != "free_vram_mib"}, 2.0 * 2**30)
check(e == ram and note, "replay: a stored pick without the measured figure: the GPU part is held back (the launcher measures such a result again at the next real start)")
e, note = at.replay_edits(BASE_CMD, {k: v for k, v in st.items() if k != "free_vram_mib"}, None)
check(e == [more] + ram and note is None, "replay: no reading when it was measured and none now (GPU memory not readable on this machine): applied, as at the first start")
less = {"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": 2}
e, note = at.replay_edits(BASE_CMD, dict(st, rows=[{"id": "ncmoe-2", "edits": [less]}]), 2.0 * 2**30)
check(e == [less] and note is None, "replay: a pick that uses LESS GPU memory is never held back")
# --- the cache key does not follow the free GPU memory of the moment (gpu_stage writes it into a.vram on Windows AMD / Intel); test from the outside review of 7c3d024 ---
with tempfile.TemporaryDirectory() as tmp_k:
    model_k = os.path.join(tmp_k, "m.gguf"); open(model_k, "wb").write(b"GGUF")
    class MK:
        windows = False
        def list_devices(self, ls): return ""
        def mem_total(self): return 32 * 2**30
        def physical_cores(self): return 8
        def free_vram_bytes(self): return None
    def info_for(vram, **kw):
        a_k = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, vram=vram, autotune_probe=False)
        saved_dir, mc.CACHE_DIR = mc.CACHE_DIR, tmp_k
        try:
            return mc.autotune_stage(a_k, [], list(BASE_CMD), list(BASE_ENV), [], model_k, 65536, "llama-server", MK(), "plugin", 40, say_fn=lambda *x, **y: None, **kw)[2]
        finally:
            mc.CACHE_DIR = saved_dir
    keys = []
    saved_parts = at.key_parts
    at.key_parts = lambda *p, **k: keys.append(saved_parts(*p, **k)) or keys[-1]
    try:
        info_for("14.65", vram_user=None); info_for("13.90", vram_user=None); info_for("12.00", vram_user="12")
        info_for("14.65"); info_for("13.90")
    finally:
        at.key_parts = saved_parts
    check(len(keys) == 5 and keys[0] == keys[1] and "vram" not in keys[0]["limits"], "key: a.vram filled in by the launcher (free memory of the moment) is not part of the key: two starts with different free VRAM share one cache entry")
    check(keys[2]["limits"].get("vram") == "12", "key: the --vram the user gave is")
    check(keys[3] != keys[4], "key: without vram_user (older callers) a.vram counts as the user's, as before")
# and through the launcher: _launch_plan passes the user's --vram (None on Windows AMD / Intel, where gpu_stage fills a.vram in)
# end to end through the launcher (Windows AMD): two plans whose free GPU memory differs ("--list-devices" 15000 vs 13800 MiB) pass the same vram_user (None) to the tuner, so they share one key
with tempfile.TemporaryDirectory() as tmp_w:
    model_w = model          # the synthetic model of this file (do not build a second 18 GB one: on the Windows runner the file is not sparse and the disk ran full)
    lpt.MACHINES["win_f1"] = dict(lpt.MACHINES["win"]); lpt.MACHINES["win_f2"] = dict(lpt.MACHINES["win"], listing=lpt.WIN_LIST.replace("15000 MiB free", "13800 MiB free"))
    seen_vram = []
    _orig_stage = mc.autotune_stage
    mc.autotune_stage = lambda *aa, **kk: (seen_vram.append((aa[0].vram, kk.get("vram_user", "MISSING"))), _orig_stage(*aa, **kk))[1]
    try:
        lpt.run_case("win_f1", ["--ram", "12", "--ctx", "65536"], [], model_w, tmp_w)
        lpt.run_case("win_f2", ["--ram", "12", "--ctx", "65536"], [], model_w, tmp_w)
        lpt.run_case("win_f2", ["--ram", "12", "--ctx", "65536", "--vram", "9"], [], model_w, tmp_w)
    finally:
        mc.autotune_stage = _orig_stage
    check(len(seen_vram) == 3 and seen_vram[0][0] != seen_vram[1][0] and seen_vram[0][1] is None and seen_vram[1][1] is None,
          f"Windows AMD: a.vram is the free memory of the moment ({[x[0] for x in seen_vram[:2]]}) but the tuner gets vram_user None for both ({seen_vram[:2]})")
    check(seen_vram[2][1] == "9", f"...and the user's own --vram 9 is passed as given ({seen_vram[2:]})")
check("vram_user=vram_user" in launcher_src.read_launcher_src(), "the launcher passes vram_user to autotune_stage")

# --- pre-tag (Granite 1B, PC 2026-11-11): the plan's first probe aborts at load with the known ggml-impl.h q8_0 KV abort ---
tmp4 = _mkdtemp_clean(prefix="autotune-d-")
saved4 = (mc.CACHE_DIR, mc.port_busy)
mc.CACHE_DIR = os.path.join(tmp4, "cache"); mc.port_busy = lambda port: False
def stage4(runner, exact=False, argv=("--dry",), fits=None):
    a = types.SimpleNamespace(exact=exact, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True)
    out = []
    r = mc.autotune_stage(a, list(argv), list(BASE_CMD), list(BASE_ENV), [], model, 65536, ls, M(tmp), "plugin", 40, say_fn=lambda t, err=False: out.append(t), runner=runner, fits=fits)
    return r + (out,)
try:
    seen4 = []
    def abort_on_q8(cmd, env, left, n):
        seen4.append(cmd)
        if at.flag_value(cmd, "-ctk") == "q8_0":
            return dict(ok=False, error="llama-server stopped while loading (exit 3221226505)", kv_abort=True)
        return fake_runner(cmd, env, left, n)
    cmd, env, info, out = stage4(abort_on_q8)
    check(info["state"] == "tuned" and len(seen4) >= 3 and at.flag_value(seen4[0], "-ctk") == "q8_0" and at.flag_value(seen4[1], "-ctk") is None and at.flag_value(seen4[1], "-ctv") is None,
          f"load abort with q8_0 KV: the first probe is repeated once with f16 KV and the tune goes on ({info['state']}, {len(seen4)} probes)")
    check(all(at.flag_value(c, "-ctk") is None for c in seen4[1:]) and any("f16 KV cache" in l and "K q8_0 / V q8_0" in l for l in out), f"...the later plans are measured with f16 KV too, and one line says so ({out[:3]})")
    check(at.flag_value(cmd, "-ctk") == "q8_0", "...the plan handed on keeps the launcher's own KV types (the start's own retry decides at load time)")
    # not the known abort (an OOM, a bad flag): no retry, and the stored text does not blame a slow load
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear()
    crash = lambda cmd, env, left, n: (seen4.append(cmd), dict(ok=False, error="llama-server stopped while loading (exit 3221226505)"))[1]
    cmd, env, info, out = stage4(crash)
    check(len(seen4) == 1 and info["state"] == "too_slow" and "takes longer than the budget" not in info["why"] and "stopped while loading" in info["why"],
          f"a crash that is not the known abort: one probe, no f16 retry, the stored text names the crash and does not blame a slow load ({info['why'][:120]})")
    # the user's own KV type is never changed
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear()
    cmd, env, info, out = stage4(abort_on_q8, argv=("--", "-ctk", "q8_0"))
    check(all(at.flag_value(c, "-ctk") == "q8_0" for c in seen4), f"-ctk given by the user: no probe drops it ({len(seen4)} probes)")
    # the commit check refuses the f16 plan: no retry
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear()
    stage4(abort_on_q8, fits=lambda c, e: (at.flag_value(c, "-ctk") == "q8_0", "f16 KV would not fit the commit"))
    check(all(at.flag_value(c, "-ctk") == "q8_0" for c in seen4), "the f16 retry must pass the commit check too: refused -> not loaded")
    # after the retry the LATER plans are f16 too: each f16 command passes the commit check before it is loaded
    shutil.rmtree(os.path.join(mc.CACHE_DIR, "autotune"), ignore_errors=True)
    seen4.clear(); asked_fits = []
    def fits_f16_first(c, e):
        asked_fits.append(at.flag_value(c, "-ctk"))
        return (at.flag_value(c, "-ctk") == "q8_0" or asked_fits.count(None) < 2, "f16 would not fit later")       # the first f16 plan (the retry of C0) fits, later ones do not
    cmd, env, info, out = stage4(abort_on_q8, fits=fits_f16_first)
    check(asked_fits.count(None) >= 2 and sum(at.flag_value(c, "-ctk") is None for c in seen4) == 1,
          f"later plans with f16 KV are checked against the commit before loading, and a refused one is not loaded ({len(seen4)} probes, fits asked about {asked_fits})")
    # the real probe keeps stderr and flags the abort (a fake llama-server that prints the abort line and exits)
    fake = os.path.join(tmp4, "fake_server.py")
    open(fake, "w").write("import sys\nsys.stderr.write('D:/a/llama.cpp/ggml/src\\\\ggml-impl.h:337: fatal error\\n')\nsys.exit(3)\n")
    r = mc._autotune_probe([sys.executable, fake], dict(os.environ), 20, 8, {})
    check(not r["ok"] and r.get("kv_abort") is True, f"_autotune_probe recognises the ggml-impl.h abort in the server's stderr ({r})")
    open(fake, "w").write("import sys\nsys.stderr.write('out of memory\\n')\nsys.exit(3)\n")
    r = mc._autotune_probe([sys.executable, fake], dict(os.environ), 20, 8, {})
    check(not r["ok"] and not r.get("kv_abort"), f"...and does not flag another exit ({r})")
finally:
    mc.CACHE_DIR, mc.port_busy = saved4

# --- LAUNCHER-1169 / LAUNCHER-1225 step 2: opt-in MTP and thread candidates (test switches) ---
import types as _ty
_a = _ty.SimpleNamespace(ub="auto", exact=False, n_cpu_moe=None, hybrid=False, mtp=None, leave_room=False)
_lk = at.locked_dims(_a, ["m.gguf"], {}, engine="stock")
_c = at.build_candidates(["llama-server", "-m", "m", "-t", "8", "-ub", "512"], [], _lk, 65536, None, mtp=True, threads=8)
_ids = [c.id for c in _c]
check("mtp" in _ids and "t6" in _ids and _ids[0] == "C0", f"opt-in: MTP and -t 6 (two fewer than 8) are candidates ({_ids})")
_cm = next(c for c in _c if c.id == "mtp")
_cmd, _, _ = at.apply_edits(["llama-server", "-t", "8"], [], _cm.edits)
check(at.flag_value(_cmd, "--spec-type") == "draft-mtp" and at.flag_value(_cmd, "--spec-draft-n-max") == "2", "the MTP candidate adds --spec-type draft-mtp --spec-draft-n-max 2")
_c0 = at.build_candidates(["llama-server", "-m", "m", "-t", "8"], [], _lk, 65536, None)
check(not any(c.id in ("mtp", "t6") for c in _c0), "switches off (default): no MTP or thread candidate")
_lk2 = at.locked_dims(_ty.SimpleNamespace(**dict(vars(_a), mtp=False)), ["m.gguf", "--no-mtp", "-t", "4"], {}, engine="stock")
check("mtp" in _lk2 and "threads" in _lk2, "your --no-mtp / -t lock those dimensions")
check(not any(c.id in ("mtp", "t6") for c in at.build_candidates(["llama-server", "-t", "8"], [], _lk2, 65536, None, mtp=True, threads=8)), "...and no candidate is built for them")
check("mtp" in at.locked_dims(_ty.SimpleNamespace(**dict(vars(_a), exact=True)), ["m.gguf"], {}, engine="stock"), "--exact locks MTP (it can change tokens)")
check("threads" in at.locked_dims(_ty.SimpleNamespace(**dict(vars(_a), leave_room=True)), ["m.gguf"], {}, engine="stock"), "--leave-room locks the thread count")
check(not any(c.id.startswith("t") for c in at.build_candidates(["llama-server"], [], _lk, 65536, None, threads=3)), "fewer than 4 threads: no thread candidate")
_k, _o = mc.never_filter(_c, {"backend": "vulkan", "model": "dense", "ctx": 131072})
check("mtp" not in [c.id for c in _k] and any("(MTP drafting on a dense model at 128k and up)" in x for x in _o), "dense at 128k: the MTP candidate is vetoed by the never-list")
_k, _o = mc.never_filter(_c, {"backend": "vulkan", "model": "dense", "ctx": 65536})
check("mtp" not in [c.id for c in _k], "dense at 64k: the MTP candidate is vetoed too (DEFAULTS-1613: the MTP row is on, the launcher keeps MTP off on a dense model, so the tuner does too)")
_saved = {k: os.environ.pop(k, None) for k in ("MOE_CACHE_TUNE_MTP", "MOE_CACHE_TUNE_THREADS")}
check(mc.tune_threads_of(["x", "-t", "8"]) is None and mc.tune_mtp_ok(_ty.SimpleNamespace(plan_facts={"model": "dense"}, model="m"), ["x"]) is False, "switches off: no thread count, no MTP")
os.environ["MOE_CACHE_TUNE_THREADS"] = "1"; os.environ["MOE_CACHE_TUNE_MTP"] = "1"
check(mc.tune_threads_of(["x", "-t", "8"]) == 8 and mc.tune_threads_of(["x"]) == mc.physical_cores(), "NJAE_TUNE_THREADS=1: the plan's -t, else the physical cores")
check(mc.tune_mtp_ok(_ty.SimpleNamespace(plan_facts={"model": "moe"}, model="m"), ["x"]) is False, "NJAE_TUNE_MTP=1 on a MoE model: no candidate (dense only)")
check(mc.tune_mtp_ok(_ty.SimpleNamespace(plan_facts={"model": "dense"}, model="/no/such.gguf"), ["x"]) is False, "...unreadable model: no candidate")
for _k2, _v2 in _saved.items():
    os.environ.pop(_k2, None)
    if _v2 is not None:
        os.environ[_k2] = _v2

# --- LAUNCHER-1323: settle_first_start: the plan the next start would make, right after a tune that measured here ---
import types as _t3
def _pl(ncmoe, state, key="K1", compute=1750, engine="stock", ub="2048", refusal=None):
    return _t3.SimpleNamespace(cmd=["llama-server", "-m", "m", "--n-cpu-moe", str(ncmoe), "-ub", ub, "-c", "65536"], env=[], engine=engine, model="m", ctx=65536, commit_refusal=refusal,
                               autotune={"state": state, "key": key}, tuned={"inputs": [{"setting": "gpu_compute_mib", "value": compute}]})
_say = []; _old_say = mc.say; mc.say = lambda t, err=False: _say.append(t)
try:
    # the PC case of 2026-11-28 (35B 64k): first plan 8 with the table's 1750 MiB, the measured re-plan 4 with 676 MiB
    r = mc.settle_first_start(_pl(8, "tuned"), lambda: _pl(4, "cached", compute=676))
    check(mc.arg_after(r.cmd, "--n-cpu-moe") == "4", "tuned here + measured re-plan: the server starts with the re-plan (--n-cpu-moe 8 -> 4)")
    check(any("--n-cpu-moe 8 -> 4" in t and "measured this machine" in t for t in _say), "...and the line names the changed flags, not a guessed cause")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(8, "cached")) is p1, "re-plan identical: the first plan stays")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "tuned")) is p1, "re-plan that measured again (not the stored pick): ignored")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached", key="K2")) is p1, "re-plan reads another stored result (key differs): ignored")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached", refusal="commit too small")) is p1, "re-plan the commit check refuses: ignored")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached", engine="plugin")) is p1, "re-plan with another engine: ignored")
    def _boom():
        raise RuntimeError("x")
    p1 = _pl(8, "tuned"); check(mc.settle_first_start(p1, _boom) is p1, "re-plan raises: the first plan runs")
    for st in ("cached", "off", "skipped", "slow_load", "aborted", "too_slow", "pending", "bad", None):
        p1 = _pl(8, st); check(mc.settle_first_start(p1, lambda: _pl(4, "cached")) is p1, f"tune state {st}: nothing measured here, no re-plan taken")
    p1 = _pl(8, "tuned"); p1.autotune = None; check(mc.settle_first_start(p1, lambda: _pl(4, "cached")) is p1, "no auto-tune info: the first plan runs")
    p1 = _pl(8, "tuned", refusal="no"); check(mc.settle_first_start(p1, lambda: _pl(4, "cached")) is p1, "first plan refused: untouched")
    r = mc.settle_first_start(_pl(8, "tuned", ub="4096"), lambda: _pl(10, "cached", ub="2048", compute=2900))
    check(r.autotune and mc.arg_after(r.cmd, "--n-cpu-moe") == "10", "a stricter plan whose measured buffer is bigger is taken")
finally:
    mc.say = _old_say

# --- LAUNCHER-1323, the ordinary path (R9): two real launch_plan calls in one process, the tune's probe "records" a smaller compute buffer ---
tmp5 = _mkdtemp_clean(prefix="settle-")
model5 = os.path.join(tmp5, "m.gguf"); lpt.make_synthetic_model(model5)
ls5 = os.path.join(tmp5, "llama-server"); open(ls5, "w").close(); open(os.path.join(tmp5, "libggml-moe-cache.so"), "w").close()
saved5 = (mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp5, "cache"); mc.port_busy = lambda port: False; mc.WINDOWS = False
recorded = {"on": False}
def runner5(cmd_, env_, left_, n_, record=None):
    recorded["on"] = True                      # the probe load wrote llama-server's real buffer sizes (Recorder.finish -> loads.json)
    return dict(ok=True, load_s=5, prompt_tps=300, decode_tps=20, decode_n=n_)
mc.autotune_probe = runner5
_real_ml = mc.measured_loads
mc.measured_loads = lambda *a_, **k_: ({"buffers": {u: {"compute_mib": 100} for u in (512, 1024, 2048, 3072, 4096)}} if recorded["on"] else {})
mc.walk_floor = lambda *a_, **k_: None
argv5 = [model5, "--llama-server", ls5, "--ram", "40", "--no-pin", "--always-plugin", "--no-long-prompt", "--ctx", "65536"]
def plan5(extra_args=(), probe=True):
    a_, ex_, ar_ = mc.parse_server(argv5 + list(extra_args))
    a_.autotune_probe = probe
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return mc.launch_plan(a_, ex_, ar_, machine=Big(tmp5), quiet=True)
try:
    for retune in ((), ("--retune",)):
        recorded["on"] = False
        for f_ in [f_ for f_ in (os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if os.path.isdir(os.path.join(mc.CACHE_DIR, "autotune")) else []) if f_.endswith(".json")]:
            os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f_))
        p1 = plan5(retune)
        check(p1.autotune and p1.autotune["state"] == "tuned", f"real path{' --retune' if retune else ''}: the first plan tuned here ({p1.autotune and p1.autotune['state']})")
        g1 = (mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            p2 = mc._replan_from_stored(argv5 + list(retune), Big(tmp5))
        check(p2.autotune["state"] == "cached" and p2.autotune["key"] == p1.autotune["key"], f"real path{' --retune' if retune else ''}: the re-plan replays the stored result (state {p2.autotune['state']}, same key)")
        n1, n2 = int(at.flag_value(p1.cmd, "--n-cpu-moe")), int(at.flag_value(p2.cmd, "--n-cpu-moe"))
        check(n2 < n1, f"real path{' --retune' if retune else ''}: the measured buffer puts layers on the GPU ({n1} -> {n2})")
        # settle with the globals of p2 in place: adopted -> p2; and a kept plan 1 gets its own globals back
        out5 = []; old_say = mc.say; mc.say = lambda t, err=False: out5.append(t)
        try:
            r5 = mc.settle_first_start(p1, lambda: mc._replan_from_stored(argv5 + list(retune), Big(tmp5)))
        finally:
            mc.say = old_say
        check(r5 is not p1 and at.flag_value(r5.cmd, "--n-cpu-moe") == str(n2) and any("the plan the next start would make" in t for t in out5), "real path: settle_first_start hands back the re-plan and says so")
        check(any("managed by the cache" in t and f"experts of {n2} layers" in t for t in out5), "real path (plugin): the settle says how many layers stay on the CPU and that the cache manages them (critic dc358b25 N2)")
        check(mc.settle_line("plugin", 27, 23) == "njae: experts of 23 layers stay on the CPU and are managed by the cache (not the 27 named above: the auto-tune's loads measured this machine)"
              and mc.settle_line("stock", 7, 4) == "njae: after measuring, experts of 4 layers stay on the CPU (the plan first said 7)"
              and "managed by the cache" not in mc.settle_line("stock", 7, 4) and "named above" not in mc.settle_line("stock", 7, 4)
              and mc.settle_line("stock", 3, 0) == "njae: after measuring, all experts fit on the GPU (the plan first said 3)"
              and mc.settle_line("plugin", None, 5) == "njae: experts of 5 layers stay on the CPU and are managed by the cache (the auto-tune's loads measured this machine)"
              and mc.settle_line("stock", 4, 4) is None and mc.settle_line("stock", None, 0) is None, "LAUNCHER-1521: the settle line has its own true wording on the stock engine and for the 0 cases")
        check(any(f"experts of {n2} layers stay on the CPU" in t for t in out5), "LAUNCHER-1521: after a settle the start says how many layers stay on the CPU now")
    mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0] = False, False, False
    def _leaky():
        mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0] = True, True, True
        return _pl2()
    def _pl2():
        q = _pl(8, "cached"); return q
    kept = _pl(8, "tuned"); r = mc.settle_first_start(kept, _leaky)       # re-plan identical -> plan 1 kept
    check(r is kept and (mc.LAUNCHER_CACHE[0], mc.EXPECT_CPU_WORK[0], mc.LOAD_NONE_BY_RULE[0]) == (False, False, False), "plan 1 kept: the module globals the re-plan wrote are put back")
    kept = _pl(8, "tuned"); r = mc.settle_first_start(kept, lambda: (_ for _ in ()).throw(RuntimeError("x")))
    check(r is kept, "re-plan raises: plan 1 kept")
finally:
    mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS = saved5
# no --ram (the default on Windows): the RAM-derived env values move with the free memory between plan 1 and the re-plan and must NOT count as a different plan
class DriftM(Big):
    avail = 24.0e9
    def mem_available(self): return DriftM.avail
tmp6 = _mkdtemp_clean(prefix="settle-ram-"); open(os.path.join(tmp6, "libggml-moe-cache.so"), "w").close()
saved6 = (mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS)
mc.CACHE_DIR = os.path.join(tmp6, "cache"); mc.port_busy = lambda port: False; mc.WINDOWS = False
recorded["on"] = False
mc.autotune_probe = runner5
mc.measured_loads = lambda *a_, **k_: (_ml_small if recorded["on"] else {})
_ml_small = {"buffers": {u: {"compute_mib": 100} for u in (512, 1024, 2048, 3072, 4096)}}
mc.walk_floor = lambda *a_, **k_: None
argv6 = [m for m in argv5 if m not in ("--ram", "40")]
try:
    for measured_small in (False, True):
        for f_ in [f_ for f_ in (os.listdir(os.path.join(mc.CACHE_DIR, "autotune")) if os.path.isdir(os.path.join(mc.CACHE_DIR, "autotune")) else []) if f_.endswith(".json")]:
            os.unlink(os.path.join(mc.CACHE_DIR, "autotune", f_))
        recorded["on"] = False
        _ml_small = ({"buffers": {u: {"compute_mib": 100} for u in (512, 1024, 2048, 3072, 4096)}} if measured_small else {})
        mc.measured_loads = lambda *a_, **k_: (_ml_small if recorded["on"] else {})
        DriftM.avail = 24.0e9
        a_, ex_, ar_ = mc.parse_server(argv6); a_.autotune_probe = True
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            q1 = mc.launch_plan(a_, ex_, ar_, machine=DriftM(tmp6), quiet=True)
        ram1 = dict(q1.env).get("MOE_CACHE_RAM_GIB")
        DriftM.avail = 23.95e9                      # 50 MB less free RAM when the re-plan is made
        out6 = []; old_say = mc.say; mc.say = lambda t, err=False: out6.append(t)
        try:
            r6 = mc.settle_first_start(q1, lambda: mc._replan_from_stored(argv6, DriftM(tmp6)))
        finally:
            mc.say = old_say
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            q2 = mc._replan_from_stored(argv6, DriftM(tmp6))
        check(ram1 is not None and dict(q2.env).get("MOE_CACHE_RAM_GIB") != ram1, "no --ram: the RAM figure of the env really moved between the two plans (the test has teeth)")
        if measured_small:
            check(r6 is not q1 and any("next start would make" in t and "--n-cpu-moe" in t for t in out6), "no --ram, buffers measured smaller: the re-plan is taken and the line names --n-cpu-moe")
        else:
            check(r6 is q1 and not any("next start would make" in t for t in out6), "no --ram, nothing measured differently: only the RAM figure moved -> plan 1 stays, nothing said")
finally:
    mc.CACHE_DIR, mc.port_busy, mc.autotune_probe, mc.measured_loads, mc.walk_floor, mc.WINDOWS = saved6
# the live parts are ignored one by one
p1 = _t3.SimpleNamespace(cmd=["ls", "--port", "8080", "--cache-ram", "2048", "-ub", "2048"], env=[("MOE_CACHE_RAM_GIB", "12.352"), ("MOE_CACHE_MAX_RAM_GB", "15.41"), ("A", "1")])
p2_ = _t3.SimpleNamespace(cmd=["ls", "--port", "8081", "--cache-ram", "1900", "-ub", "2048"], env=[("MOE_CACHE_RAM_GIB", "12.398"), ("MOE_CACHE_MAX_RAM_GB", "15.46"), ("A", "1")])
check(mc._settle_view(p1.cmd, p1.env) == mc._settle_view(p2_.cmd, p2_.env), "port, --cache-ram value and the RAM-derived env are not part of the compare")
p2_.env[2] = ("A", "2"); check(mc._settle_view(p1.cmd, p1.env) != mc._settle_view(p2_.cmd, p2_.env), "another real env value is")
# a smaller GPU cache is stricter (taken only with a bigger measured buffer)
def _pl4(mib, compute):
    q = _pl(0, "cached" if mib else "tuned", compute=compute); q.cmd = q.cmd + ["--moe-cache-mib", str(mib)]; q.env = []; return q
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    x = _pl4(4000, 1750); x.autotune = {"state": "tuned", "key": "K1"}
    check(mc.settle_first_start(x, lambda: _pl4(3000, 1500)) is x, "a smaller --moe-cache-mib with a SMALLER measured buffer: not taken")
    x = _pl4(4000, 1750); x.autotune = {"state": "tuned", "key": "K1"}
    check(mc.settle_first_start(x, lambda: _pl4(3000, 2500)) is not x, "a smaller --moe-cache-mib with a BIGGER measured buffer: taken")
finally:
    mc.say = _old_say

# full command / environment compared; a stricter re-plan only when the measured compute buffer is bigger; model / ctx mismatch
def _pl3(cmd_extra=(), env=(), ncmoe=8, compute=1750, state="tuned", ctx=65536, model="m", ub="2048"):
    q = _pl(ncmoe, state, compute=compute, ub=ub); q.cmd = q.cmd + list(cmd_extra); q.env = list(env); q.ctx = ctx; q.model = model; return q
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(("--moe-cache-mib", "900"), state="cached"))
    check(r is not p1 and mc.arg_after(r.cmd, "--moe-cache-mib") == "900", "a re-plan that changes only --moe-cache-mib is taken (the full command is compared)")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(env=[("MOE_CACHE_GPU_BLOCK_CAP_MIB", "700")], state="cached"))
    check(r is not p1, "a re-plan that changes only the environment is taken")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(state="cached"))
    check(r is p1, "identical command and environment: plan 1 stays")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(ncmoe=12, compute=1500, state="cached"))
    check(r is p1, "a stricter re-plan with a SMALLER measured compute buffer (a free-memory reading only) is not taken")
    p1 = _pl3(); r = mc.settle_first_start(p1, lambda: _pl3(ncmoe=12, compute=2500, state="cached"))
    check(r is not p1, "a stricter re-plan with a BIGGER measured compute buffer is taken")
    p1 = _pl3(); check(mc.settle_first_start(p1, lambda: _pl3(ncmoe=4, state="cached", ctx=131072)) is p1, "other context: ignored")
    p1 = _pl3(); check(mc.settle_first_start(p1, lambda: _pl3(ncmoe=4, state="cached", model="other")) is p1, "other model: ignored")
finally:
    mc.say = _old_say

# f16 KV -> quantized KV (the Windows commit check after the probes) counts as stricter: taken only with a bigger measured compute buffer
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    x = _pl3(); x.cmd = x.cmd + ["-ctk", "f16", "-ctv", "f16"]
    q = lambda: (lambda y: (setattr(y, "cmd", y.cmd + ["-ctk", "q8_0", "-ctv", "q8_0"]), y)[1])(_pl3(state="cached", compute=1500))
    check(mc.settle_first_start(x, q) is x, "f16 -> q8_0 KV with a SMALLER measured buffer: not taken (no measured reason)")
    x = _pl3(); x.cmd = x.cmd + ["-ctk", "f16", "-ctv", "f16"]
    q = lambda: (lambda y: (setattr(y, "cmd", y.cmd + ["-ctk", "q8_0", "-ctv", "q8_0"]), y)[1])(_pl3(state="cached", compute=2600))
    check(mc.settle_first_start(x, q) is not x, "f16 -> q8_0 KV with a BIGGER measured buffer: taken")
    x = _pl3(); x.cmd = x.cmd + ["-ctk", "q8_0", "-ctv", "q8_0"]
    q = lambda: (lambda y: (setattr(y, "cmd", y.cmd + ["-ctk", "f16", "-ctv", "f16"]), y)[1])(_pl3(state="cached", compute=1500))
    check(mc.settle_first_start(x, q) is not x, "q8_0 -> f16 KV (looser) is taken without a size condition")
finally:
    mc.say = _old_say
def _kvpl(k, v, compute, state):
    y = _pl3(state=state, compute=compute); y.cmd = y.cmd + ["-ctk", k, "-ctv", v]; return y
_old_say = mc.say; mc.say = lambda *a_, **k_: None
try:
    for (k1, v1, k2, v2) in (("q8_0", "q8_0", "q8_0", "q4_0"), ("q8_0", "q8_0", "q4_0", "q4_0"), ("q8_0", "q4_0", "q4_0", "q4_0"), ("f16", "f16", "q8_0", "q4_0")):
        x = _kvpl(k1, v1, 1750, "tuned")
        check(mc.settle_first_start(x, lambda: _kvpl(k2, v2, 1500, "cached")) is x, f"KV {k1}/{v1} -> {k2}/{v2} with a smaller measured buffer: not taken")
        x = _kvpl(k1, v1, 1750, "tuned")
        check(mc.settle_first_start(x, lambda: _kvpl(k2, v2, 2600, "cached")) is not x, f"KV {k1}/{v1} -> {k2}/{v2} with a bigger measured buffer: taken")
    x = _kvpl("q4_0", "q4_0", 1750, "tuned")
    check(mc.settle_first_start(x, lambda: _kvpl("q8_0", "q4_0", 1500, "cached")) is not x, "KV q4_0/q4_0 -> K q8_0 / V q4_0 (a step UP the ladder) is taken freely")
finally:
    mc.say = _old_say
# LAUNCHER-1185: a walk the time budget cut is marked and measured again at the next starts (at most WALK_CUT_TRIES tunes), so the pick does not hang on load times
_t = [0.0]
def _clk():
    return _t[0]
def _run_slow(c, left, n):
    _t[0] += 40.0                                   # every load + probe takes 40 s of the fake clock: the 180 s budget ends the walk after a few steps
    k = int(c.id.split("-")[1]) if c.id.startswith("ncmoe-") else 0
    return {"ok": True, "load_s": 10.0, "prompt_tps": 500.0, "decode_tps": 20.0 + k, "decode_n": n}
rc = at.tune([at.Candidate("C0", "the plan as it is", [])], _run_slow, clock=_clk, walk=20)
check(rc.get("walk_cut") is True and rc["walk"]["end"] == "the time budget ran out", f"a walk the budget cut is marked walk_cut ({rc.get('walk')})")
_t[0] = 0.0
def _run_fast(c, left, n):
    _t[0] += 1.0
    k = int(c.id.split("-")[1]) if c.id.startswith("ncmoe-") else 0
    return {"ok": True, "load_s": 1.0, "prompt_tps": 500.0, "decode_tps": 20.0 + k, "decode_n": n}
rf = at.tune([at.Candidate("C0", "the plan as it is", [])], _run_fast, clock=_clk, walk=3)
check(not rf.get("walk_cut"), f"a walk that reaches its own end is not marked ({rf.get('walk', {}).get('end')})")
check(at.walk_cut_tries(rc, None) == 1 and at.walk_cut_tries(rc, {"walk_cut": True, "walk_cut_tries": 2}) == 3 and at.walk_cut_tries(rf, {"walk_cut": True}) == 0,
      "walk_cut_tries counts the cut tunes in a row (1, then prev + 1; 0 for a walk that ended by itself)")
check(at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": 1}) and at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": 2})
      and not at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": at.WALK_CUT_TRIES}) and not at.walk_cut_retry({"state": "tuned"}) and not at.walk_cut_retry(None),
      f"a cut pick is measured again until {at.WALK_CUT_TRIES} tunes were cut, then it stays")
check(not at.walk_cut_retry({"walk_cut": True, "walk_cut_tries": 1, "bad": {"at": "x"}}), "a cut pick that failed to load (bad) is not measured again by this rule (--retune does it)")
# LAUNCHER-1563: a plan at -ub 4096 / 2048 cannot be ranked against a bigger one by the 1500-token probe: the summary says so instead of looking tuned
for u_, tuned_ in (("4096", True), ("2048", True), ("512", False)):
    cmd_ = list(BASE_CMD); cmd_[cmd_.index("-ub") + 1] = u_
    cs_ = at.build_candidates(cmd_, BASE_ENV, {}, 65536, n_layers=40)
    flagged = getattr(cs_[0], "ub_untested", None)
    res_ = {"rows": [], "ub_untested": flagged, "prompt_tokens": at.PROMPT_TOKENS, "total_s": 1.0, "budget_s": 1.0, "picked": "C0", "changed": False}
    said_ = any("NOT tuned" in x for x in at.summary_lines(res_))
    ub_in = at.flag_value(cmd_, "-ub", "--ubatch-size")
    check(said_ == (int(ub_in) * 2 > at.PROMPT_TOKENS), f"-ub {ub_in}: the summary says the micro-batch was not tuned exactly when the probe cannot rank the next step up (said: {said_})")
check(not any("NOT tuned" in x for x in at.summary_lines({"rows": [], "prompt_tokens": 1500, "total_s": 1.0, "budget_s": 1.0, "picked": "C0", "changed": False, "ub_untested": None})), "no note when -ub was tryable or yours")
check(not hasattr(mc, "_without_port"), "_without_port is gone (unused)")
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
# ==== end: autotune_test ====
# ==== case: connect_agents_test ====
#!/usr/bin/env python3
"""`njae connect codex|pi|openclaw|aider|qwen`: what is printed, what --write merges, the first backup kept, malformed files refused.
No model, no server (server_info / server_models are replaced), temporary HOME; standard library only.
   python3 tests/connect_agents_test.py"""
import re, contextlib, io, json, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-connect-test-")
HOME = os.path.join(TMP, "home"); os.makedirs(HOME)
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
for v in ("CODEX_HOME", "PI_CODING_AGENT_DIR", "LLAMA_API_KEY"):
    os.environ.pop(v, None)
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

try:
    import tomllib
except ImportError:
    tomllib = None
KEY = "k3y-abc123"
mc.server_info = lambda url, key=None: ("fake-moe", 65536)
mc.server_models = lambda url, key=None: ["fake-moe", "second"]
mc.key_for = lambda url, given=None, trusted=False: given or KEY
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def run(*argv):
    """(exit code or message, stdout, stderr) of connect(argv)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = mc.connect(list(argv))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)


def mode(path):
    """The file's POSIX mode; Windows has no such modes (chmod only toggles read-only), so there the privacy check passes as 0o600."""
    return 0o600 if os.name == "nt" else os.stat(path).st_mode & 0o777


check(mc.agent_window(65536) == 57344 and mc.agent_window(131072) == 114688 and mc.agent_window(8192) == 7168, "window = server context minus 12.5 % headroom, whole 1024s")

# ---- Codex CLI ----
cx = os.path.join(HOME, ".codex", "config.toml")
rc, out, _ = run("codex", "--url", "http://127.0.0.1:8080")
check(rc == 0 and 'wire_api = "responses"' in out and "model_context_window = 57344" in out and KEY not in out and not os.path.exists(cx), "codex: preview prints the settings, hides the key, writes nothing")
rc, out, _ = run("codex", "--write")
txt = open(cx).read()
check(rc == 0 and mode(cx) == 0o600 and f'experimental_bearer_token = "{KEY}"' in txt and 'web_search = "disabled"' in txt, "codex: missing file -> written, private, key inside")
if tomllib:
    d = tomllib.loads(txt)
    check(d["model_provider"] == "moe-cache" and d["model"] == "fake-moe" and d["model_providers"]["moe-cache"]["base_url"] == "http://127.0.0.1:8080/v1", "codex: the file parses and holds provider, model, base URL")
check(not os.path.exists(cx + ".bak"), "codex: no backup when there was no file")
put(cx, 'model = "gpt-x"\nmodel_provider = "openai"\n\n[model_providers.mine]\nname = "mine"\nbase_url = "http://h/v1"\n\n[projects."/a"]\ntrust_level = "trusted"\n')
orig = open(cx).read()
rc, _, _ = run("codex", "--write")
txt = open(cx).read()
check(rc == 0 and open(cx + ".bak").read() == orig, "codex: existing file -> first backup is the original")
check("#moe-cache-off# model = \"gpt-x\"" in txt and "[model_providers.mine]" in txt and '[projects."/a"]' in txt, "codex: user's top-level keys commented out, their tables kept")
if tomllib:
    d = tomllib.loads(txt)
    check(d["model"] == "fake-moe" and "mine" in d["model_providers"] and d["projects"]["/a"]["trust_level"] == "trusted", "codex: merged file parses with both providers")
run("codex", "--write", "--api-key", "new-key")
txt = open(cx).read()
check(txt.count("[model_providers.moe-cache]") == 1 and "new-key" in txt and KEY not in txt and open(cx + ".bak").read() == orig, "codex: second connect replaces our block only; backup untouched")
put(cx, '[model_providers.moe-cache]\nbase_url = "x"\n')
rc, _, _ = run("codex", "--write")
check(isinstance(rc, str) and "already defines" in rc and open(cx).read().startswith("[model_providers"), "codex: a hand-written njae provider is refused, file untouched")
if tomllib:
    put(cx, "model = = broken\n")
    rc, _, _ = run("codex", "--write")
    check(isinstance(rc, str) and "not valid TOML" in rc and open(cx).read() == "model = = broken\n", "codex: malformed TOML refused, untouched")
os.remove(cx)

# ---- Pi ----
pm = os.path.join(HOME, ".pi", "agent", "models.json"); ps = os.path.join(HOME, ".pi", "agent", "settings.json")
rc, out, _ = run("pi")
check(rc == 0 and '"contextWindow": 57344' in out and "defaultProvider" in out and KEY not in out and not os.path.exists(pm), "pi: preview")
run("pi", "--write")
d, s = json.load(open(pm)), json.load(open(ps))
p = d["providers"]["moe-cache"]
check(p["api"] == "openai-completions" and p["apiKey"] == KEY and [m["id"] for m in p["models"]] == ["fake-moe", "second"] and p["models"][0]["contextWindow"] == 57344
      and s == {"defaultProvider": "moe-cache", "defaultModel": "fake-moe"} and mode(pm) == 0o600 and mode(ps) == 0o600, "pi: models.json provider + settings.json default written, private")
orig_m = json.dumps({"providers": {"ollama": {"baseUrl": "http://localhost:11434/v1", "api": "openai-completions", "apiKey": "ollama", "models": [{"id": "x"}]}}})
orig_s = json.dumps({"defaultProvider": "anthropic", "defaultModel": "claude-x", "theme": "dark"})
put(pm, orig_m); put(ps, orig_s)
for f in (pm + ".bak", ps + ".bak"):
    os.path.exists(f) and os.remove(f)
run("pi", "--write"); run("pi", "--write")
d, s = json.load(open(pm)), json.load(open(ps))
check("ollama" in d["providers"] and "moe-cache" in d["providers"] and s["theme"] == "dark" and s["defaultProvider"] == "moe-cache", "pi: existing provider and settings kept, ours added")
check(open(pm + ".bak").read() == orig_m and open(ps + ".bak").read() == orig_s, "pi: first backups hold the originals after two connects")
put(pm, "{ // comment\n}")
rc, _, _ = run("pi", "--write")
check(isinstance(rc, str) and "not plain JSON" in rc and open(pm).read() == "{ // comment\n}", "pi: commented file refused, untouched")
put(pm, '{"providers": []}')
rc, _, _ = run("pi", "--write")
check(isinstance(rc, str) and "not an object" in rc, "pi: providers that is not an object refused")
put(pm, "[]")
rc, _, _ = run("pi", "--write")
check(isinstance(rc, str) and "not a Pi models.json object" in rc, "pi: top-level array refused")

# ---- OpenClaw ----
oc = os.path.join(HOME, ".openclaw", "openclaw.json")
rc, out, _ = run("openclaw")
check(rc == 0 and '"primary": "moe-cache/fake-moe"' in out and KEY not in out and not os.path.exists(oc), "openclaw: preview")
run("openclaw", "--write")
d = json.load(open(oc))
check(d["models"]["providers"]["moe-cache"]["baseUrl"] == "http://127.0.0.1:8080/v1" and d["agents"]["defaults"]["model"]["primary"] == "moe-cache/fake-moe"
      and d["models"]["providers"]["moe-cache"]["models"][0]["contextWindow"] == 57344 and mode(oc) == 0o600, "openclaw: provider + primary model written, private")
orig = json.dumps({"models": {"mode": "replace", "providers": {"x": {"baseUrl": "u"}}}, "agents": {"defaults": {"model": "anthropic/claude-x", "workspace": "/w"}}, "gateway": {"port": 1}})
put(oc, orig); os.remove(oc + ".bak") if os.path.exists(oc + ".bak") else None
run("openclaw", "--write"); run("openclaw", "--write")
d = json.load(open(oc))
check(d["models"]["mode"] == "replace" and "x" in d["models"]["providers"] and d["gateway"] == {"port": 1} and d["agents"]["defaults"]["workspace"] == "/w"
      and d["agents"]["defaults"]["model"] == {"primary": "moe-cache/fake-moe"} and open(oc + ".bak").read() == orig, "openclaw: other settings kept, string model turned into primary, first backup kept")
put(oc, "{\n  // json5\n  models: {},\n}")
rc, _, _ = run("openclaw", "--write")
check(isinstance(rc, str) and "not plain JSON" in rc and "json5" in open(oc).read(), "openclaw: JSON5 file refused, untouched")
put(oc, '{"agents": {"defaults": 3}}')
rc, _, _ = run("openclaw", "--write")
check(isinstance(rc, str) and "not an object" in rc, "openclaw: agents.defaults of the wrong type refused")

# ---- Qwen Code ----
qw = os.path.join(HOME, ".qwen", "settings.json")
rc, out, _ = run("qwen")
check(rc == 0 and "MOE_CACHE_API_KEY" in out and KEY not in out and not os.path.exists(qw), "qwen: preview")
run("qwen", "--write")
d = json.load(open(qw))
e = d["modelProviders"]["openai"]
check(d["env"]["MOE_CACHE_API_KEY"] == KEY and [x["id"] for x in e] == ["fake-moe", "second"] and e[0]["generationConfig"]["contextWindowSize"] == 57344
      and d["security"]["auth"]["selectedType"] == "openai" and d["model"]["name"] == "fake-moe" and mode(qw) == 0o600, "qwen: env key, provider entries, auth type, model written, private")
orig = json.dumps({"modelProviders": {"openai": [{"id": "mine", "envKey": "OTHER", "baseUrl": "http://h/v1"}]}, "ui": {"theme": "x"}, "env": {"A": "1"}})
put(qw, orig); os.remove(qw + ".bak") if os.path.exists(qw + ".bak") else None
run("qwen", "--write"); run("qwen", "--write")
d = json.load(open(qw))
check([x["id"] for x in d["modelProviders"]["openai"]] == ["mine", "fake-moe", "second"] and d["ui"] == {"theme": "x"} and d["env"]["A"] == "1" and open(qw + ".bak").read() == orig,
      "qwen: user's entry kept, ours replaced (not duplicated), first backup kept")
put(qw, '{"modelProviders": {"openai": {}}}')
rc, _, _ = run("qwen", "--write")
check(isinstance(rc, str) and "not a list" in rc, "qwen: openai entries of the wrong type refused")
put(qw, "not json")
rc, _, _ = run("qwen", "--write")
check(isinstance(rc, str) and "not plain JSON" in rc and open(qw).read() == "not json", "qwen: malformed file refused, untouched")

# ---- AGENTS-714: numbered backups and --undo ----
put(qw, orig); os.remove(qw + ".bak") if os.path.exists(qw + ".bak") else None
for f in os.listdir(os.path.dirname(qw)):
    if ".bak." in f or f.endswith(".undone"):
        os.remove(os.path.join(os.path.dirname(qw), f))
run("qwen", "--write")                                   # first connect: .bak = the user's file
put(qw, json.dumps({"modelProviders": {"openai": []}, "edited": "after the first connect"}))
run("qwen", "--write")                                   # file differs from .bak: numbered copy .bak.1
check(os.path.isfile(qw + ".bak.1") and "edited" in open(qw + ".bak.1").read() and open(qw + ".bak").read() == orig, "AGENTS-714: a later connect keeps the file as it was in .bak.1, the first .bak stays")
run("qwen", "--write"); run("qwen", "--write")
check(not os.path.exists(qw + ".bak.3"), "AGENTS-714: repeating the same connect makes no further numbered copy")
rc, out, err = run("qwen", "--undo")
check(rc == 0 and open(qw).read() == orig and os.path.isfile(qw + ".undone"), f"AGENTS-714: --undo puts the first backup back and keeps the current file as .undone ({rc})")
os.remove(qw); os.remove(qw + ".bak")
rc, out, err = run("qwen", "--undo")
check(rc == 1 and "nothing to undo" in err, "AGENTS-714: --undo with no backup says so")
rc, _, _ = run("qwen", "--undo", "--write")
check(isinstance(rc, int) or rc is not None, "AGENTS-714: --undo with --write is refused by the argument parser")
cx = os.path.join(HOME, ".codex", "config.toml")
if tomllib:
    put(cx, 'model = "mine"\n'); os.remove(cx + ".bak") if os.path.exists(cx + ".bak") else None
    run("codex", "--write")
    rc, _, _ = run("codex", "--undo")
    check(rc == 0 and open(cx).read() == 'model = "mine"\n', "AGENTS-714: codex --undo restores the user's file")

# ---- AGENTS-714: the Claude settings file is added to .gitignore of a git project ----
gp = os.path.join(TMP, "gitproj"); os.makedirs(os.path.join(gp, ".git"))
check(mc.gitignore_settings_local(gp) is True and open(os.path.join(gp, ".gitignore")).read() == ".claude/settings.local.json\n", "AGENTS-714: a git project gets the line")
check(mc.gitignore_settings_local(gp) is False, "AGENTS-714: the line is not added twice")
npj = os.path.join(TMP, "nogit"); os.makedirs(npj)
check(mc.gitignore_settings_local(npj) is False and not os.path.exists(os.path.join(npj, ".gitignore")), "AGENTS-714: a folder without .git is left alone")

# ---- Aider ----
ac = os.path.join(HOME, ".aider.moe-cache.conf.yml"); am = os.path.join(HOME, ".aider.moe-cache.model.metadata.json")
rc, out, _ = run("aider")
check(rc == 0 and "openai-api-base" in out and KEY not in out and not os.path.exists(ac), "aider: preview")
run("aider", "--write")
y = open(ac).read()
m = json.load(open(am))
check(f'openai-api-key: "{KEY}"' in y and 'model: "openai/fake-moe"' in y and json.dumps(am) in y and m["openai/fake-moe"]["max_input_tokens"] == 57344 and "openai/second" in m
      and m["openai/fake-moe"]["litellm_provider"] == "openai" and mode(ac) == 0o600, "aider: own config + metadata written, private")
put(am, json.dumps({"openai/other": {"max_input_tokens": 1}}))
run("aider", "--write")
check(set(json.load(open(am))) == {"openai/other", "openai/fake-moe", "openai/second"} and json.load(open(am + ".bak")) == {"openai/other": {"max_input_tokens": 1}}, "aider: metadata merged, first backup kept")
put(am, "{broken")
rc, _, _ = run("aider", "--write")
check(isinstance(rc, str) and "not plain JSON" in rc, "aider: malformed metadata refused")
check(not os.path.exists(os.path.join(HOME, ".aider.conf.yml")), "aider: the user's own .aider.conf.yml is never created or touched")

# ---- a server that answers 401 is not "no server" (found with the real agents: temporary HOME without the stored key) ----
_si, _http = mc.server_info, mc.http
mc.server_info = lambda url, key=None: (None, None)
mc.http = lambda url, body=None, api_key=None, timeout=10: (401, "")
rc, _, _ = run("codex")
check(isinstance(rc, str) and "answers 401" in rc and "--api-key" in rc, "401 from the server: the message says it wants its API key")
mc.http = lambda url, body=None, api_key=None, timeout=10: (0, "")
rc, _, _ = run("codex")
check(isinstance(rc, str) and "no llama-server answers" in rc, "unreachable server: still 'no llama-server answers'")
mc.server_info, mc.http = _si, _http

# ---- --config, and the help line ----
alt = os.path.join(TMP, "alt", "c.toml")
run("codex", "--write", "--config", alt)
check(os.path.isfile(alt), "--config PATH writes there")
check("codex|pi|openclaw|aider|qwen" in launcher_src.read_launcher_src().split('"""')[1], "the usage text lists the new agents")
# ---- writer robustness (audit 2026-11-03: AUD-066 .. AUD-078) ----
W = os.path.join(TMP, "w"); os.makedirs(W)

# AUD-066: a symlinked config stays a link; the target is replaced, the backup sits beside the target
if os.name != "nt":
    real = os.path.join(W, "dotfiles", "opencode.json"); link = os.path.join(W, "cfg", "opencode.json")
    put(real, '{"provider": {"mine": {}}}'); os.makedirs(os.path.dirname(link)); os.symlink(real, link)
    rc, _, _ = run("opencode", "--write", "--config", link)
    check(rc == 0 and os.path.islink(link) and "moe-cache" in json.load(open(real))["provider"] and os.path.isfile(real + ".bak") and not os.path.exists(link + ".bak"),
          "opencode: a symlinked config stays a link, the real file is merged, the backup is beside it")
    real = os.path.join(W, "dotfiles", "settings.local.json"); link = os.path.join(W, "cfg", "settings.local.json")
    put(real, '{"permissions": {}}'); os.symlink(real, link)
    rc, _, _ = run("claude", "--write", "--config", link)
    check(rc == 0 and os.path.islink(link) and json.load(open(real))["env"]["ANTHROPIC_MODEL"] == "fake-moe", "claude: a symlinked settings file stays a link")
    real = os.path.join(W, "dotfiles", "qwen.json"); link = os.path.join(W, "cfg", "qwen.json")
    put(real, '{"ui": 1}'); os.symlink(real, link)
    rc, _, _ = run("qwen", "--write", "--config", link)
    check(rc == 0 and os.path.islink(link) and json.load(open(real))["ui"] == 1 and os.path.isfile(real + ".bak"), "qwen: a symlinked config stays a link (shared writer)")

# AUD-070: CRLF kept, non-ASCII not escaped, final newline
oc = os.path.join(W, "crlf", "opencode.json")
os.makedirs(os.path.dirname(oc))
open(oc, "wb").write('{\r\n  "theme": "dunkel-ü"\r\n}\r\n'.encode("utf-8"))
rc, _, _ = run("opencode", "--write", "--config", oc)
raw = open(oc, "rb").read()
check(rc == 0 and raw.endswith(b"\r\n") and b"\n" not in raw.replace(b"\r\n", b"") and "dunkel-ü".encode("utf-8") in raw and b"\\u00" not in raw, "opencode: CRLF kept, non-ASCII not escaped, final newline")
fresh = os.path.join(W, "fresh", "opencode.json")
run("opencode", "--write", "--config", fresh)
check(open(fresh, "rb").read().endswith(b"}\n"), "opencode: a new file ends with a newline")
cxc = os.path.join(W, "crlf", "config.toml")
open(cxc, "wb").write(b'model = "x"\r\n[projects."/a"]\r\ntrust_level = "trusted"\r\n')
if tomllib:
    rc, _, _ = run("codex", "--write", "--config", cxc)
    raw = open(cxc, "rb").read()
    check(rc == 0 and b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), "codex: CRLF file stays CRLF")

# AUD-071: the opencode backup is the first file, not re-copied when the file has no moe-cache provider
oc = os.path.join(W, "second", "opencode.json")
put(oc, '{"theme": "first"}')
run("opencode", "--write", "--config", oc)
put(oc, '{"theme": "second"}')                       # the user replaced the file by one without our provider
run("opencode", "--write", "--config", oc)
check(json.load(open(oc + ".bak")) == {"theme": "first"}, "opencode: a second connect on a file without our provider keeps the first backup")

# AUD-072: an OSError is a message, not a traceback
dirasfile = os.path.join(W, "isdir", "opencode.json"); os.makedirs(dirasfile)
rc, _, _ = run("opencode", "--write", "--config", dirasfile)
check(isinstance(rc, str) and "opencode was not connected" in rc, f"opencode: a directory where the file should be -> one message ({str(rc)[:100]})")
bad = os.path.join(W, "cp1252", "config.toml"); os.makedirs(os.path.dirname(bad))
open(bad, "wb").write(b'# caf\xe9\nmodel = "x"\n')
if tomllib:
    rc, _, _ = run("codex", "--write", "--config", bad)
    check(isinstance(rc, str) and "not UTF-8" in rc and open(bad, "rb").read().startswith(b"# caf\xe9"), "codex: a file that is not UTF-8 -> a message, untouched")

# AUD-069: no TOML check below Python 3.11 -> codex --write refuses
_tl = sys.modules.get("tomllib", "absent"); sys.modules["tomllib"] = None
rc, _, _ = run("codex", "--write", "--config", os.path.join(W, "notoml", "config.toml"))
if _tl == "absent":
    del sys.modules["tomllib"]
else:
    sys.modules["tomllib"] = _tl
check(isinstance(rc, str) and "Python 3.11" in rc and not os.path.exists(os.path.join(W, "notoml", "config.toml")), "codex --write without tomllib: refused with the reason, nothing written")

# AUD-073: Pi writes both files or neither
if os.name != "nt":
    pd = os.path.join(W, "pi"); os.makedirs(os.path.join(pd, "settings.json"))          # a directory where settings.json should be
    rc, _, _ = run("pi", "--write", "--config", os.path.join(pd, "models.json"))
    check(isinstance(rc, str) and not os.path.exists(os.path.join(pd, "models.json")) and not [f for f in os.listdir(pd) if f.endswith(".tmp")],
          f"pi: when settings.json cannot be written models.json is not left behind, no temporary files remain ({str(rc)[:80]})")

# AUD-078: the ambient LLAMA_API_KEY goes only to a server on this machine
seen = []
_kf = mc.key_for
mc.key_for = lambda url, given=None, trusted=False: (seen.append((url, given)) or given)
os.environ["LLAMA_API_KEY"] = "ENVKEY"
run("pi", "--url", "http://remote.example:8080")
run("pi", "--url", "http://127.0.0.1:8080")
run("pi", "--url", "http://remote.example:8080", "--api-key", "TYPED")
del os.environ["LLAMA_API_KEY"]
mc.key_for = _kf
check(seen == [("http://remote.example:8080", None), ("http://127.0.0.1:8080", "ENVKEY"), ("http://remote.example:8080", "TYPED")],
      f"LLAMA_API_KEY is not sent to a remote --url (a typed --api-key is) ({seen})")

# AUD-068: previews of hermes / opencode / claude never print the key
for ag in ("hermes", "opencode", "claude"):
    rc, out, err = run(ag)
    check(rc == 0 and KEY not in out + err and "<your API key" in out + err, f"{ag}: the preview hides the key")

# AUD-077: the Claude settings backup is not beside the project file
proj = os.path.join(W, "proj"); cl = os.path.join(proj, ".claude", "settings.local.json")
put(cl, '{"env": {"ANTHROPIC_API_KEY": "mine"}}')
rc, out, _ = run("claude", "--write", "--config", cl)
bk = mc.claude_backup_path(cl)
check(rc == 0 and not os.path.exists(cl + ".bak") and json.load(open(bk))["env"] == {"ANTHROPIC_API_KEY": "mine"}, "claude: the backup of the project's settings file is outside the project folder")
os.makedirs(os.path.join(W, "repo", "." + "git")); os.makedirs(os.path.join(W, "repo", "sub"))
# the project root itself gets no hint about ITS OWN folder; a marker (.git / .claude) further up, e.g. ~/.claude when TMPDIR is under the home folder, may give another hint
_h_root = mc.project_folder_hint(os.path.join(W, "repo")) or ""
check(os.path.join(W, "repo") in (mc.project_folder_hint(os.path.join(W, "repo", "sub")) or "") and ("inside the project " + os.path.join(W, "repo")) not in _h_root,
      "claude: a sub-folder of a project gets a hint (the project root gets none about itself)")

# AUD-067 / 073 / 074: Hermes through a stand-in `hermes` (a script that keeps its config as a JSON file)
if os.name != "nt":
    hb = os.path.join(W, "hbin"); os.makedirs(hb)
    hc = os.path.join(W, "hermes-config.yaml")
    fake = os.path.join(hb, "hermes")
    open(fake, "w").write('#!/usr/bin/env python3\nimport json, os, sys\nC = %r\n'
                          'a = sys.argv[1:]\nopen(C + ".argv", "a").write(" ".join(a) + "\\n")\nd = json.load(open(C)) if os.path.exists(C) else {}\n'
                          'if a[:2] == ["config", "path"]: print(C)\n'
                          'elif a[:2] == ["config", "get"]: print(d.get(a[2], ""))\n'
                          'elif a[:2] == ["config", "set"]:\n'
                          '    if os.environ.get("FAKE_HERMES_FAIL") == a[2]: print("boom", file=sys.stderr); sys.exit(1)\n'
                          '    d[a[2]] = a[3]; json.dump(d, open(C, "w"))\n' % hc)
    os.chmod(fake, 0o755)
    os.environ["PATH"] = hb + os.pathsep + os.environ["PATH"]
    json.dump({"model.provider": "openrouter", "model.default": "gpt-x", "model.base_url": "https://openrouter.ai/api/v1"}, open(hc, "w"))
    orig_h = open(hc).read()
    rc, out, err = run("hermes", "--write")
    check(rc == 0 and open(hc + ".bak").read() == orig_h and json.load(open(hc))["model.provider"] == "custom", "hermes: --write sets the model and backs up the old config")
    check(KEY not in out + err, "hermes: the key is not printed")
    # AGENTS-036: the key is never an argument of `hermes config set`; it is in Hermes' .env (0600) and config.yaml points at it
    argv_log = open(hc + ".argv").read()
    envf = os.path.join(W, ".env")
    check(KEY not in argv_log and "model.api_key ${MOE_CACHE_API_KEY}" in argv_log, "hermes: no hermes command line holds the key; model.api_key is ${MOE_CACHE_API_KEY}")
    check(open(envf).read() == f"MOE_CACHE_API_KEY={KEY}\n" if re.fullmatch(r"[A-Za-z0-9._~+/=:@-]+", KEY) else KEY in open(envf).read(), "hermes: the key is in Hermes' .env")
    check(os.name == "nt" or oct(os.stat(envf).st_mode & 0o777) == "0o600", "hermes: the .env is mode 0600")
    open(envf, "w").write("OPENROUTER_API_KEY=keep\nexport MOE_CACHE_API_KEY=old\nMOE_CACHE_API_KEY=older\n")
    run("hermes", "--write")
    txt = open(envf).read()
    check(txt.count("MOE_CACHE_API_KEY=") == 1 and "OPENROUTER_API_KEY=keep" in txt and "old" not in txt.replace(KEY, ""), "hermes: other .env lines are kept, the key line is replaced, not duplicated")
    mc.put_env_line(envf, "X_KEY", 'a b"c\\d')
    check('X_KEY="a b\\"c\\\\d"' in open(envf).read(), "hermes: a key with odd characters is quoted")
    run("hermes", "--write")                                                      # our own setting again: no new backup
    check(len([f for f in os.listdir(W) if f.startswith("hermes-config.yaml.bak")]) == 1 and open(hc + ".bak").read() == orig_h, "hermes: a second connect does not bury the first backup")
    json.dump({"model.provider": "custom", "model.default": "ollama-m", "model.base_url": "http://127.0.0.1:11434/v1"}, open(hc, "w"))   # the user's own local server
    orig2 = open(hc).read()
    run("hermes", "--write")
    baks = sorted(f for f in os.listdir(W) if f.startswith("hermes-config.yaml.bak"))
    check(len(baks) == 2 and open(hc + ".bak").read() == orig_h and any(open(os.path.join(W, f)).read() == orig2 for f in baks if f != "hermes-config.yaml.bak"),
          f"hermes: the user's own local server is backed up too, the first .bak is never overwritten ({baks})")
    os.environ["FAKE_HERMES_FAIL"] = "model.default"
    rc, _, _ = run("hermes", "--write")
    del os.environ["FAKE_HERMES_FAIL"]
    check(isinstance(rc, str) and "partly set up" in rc and "model.provider" in rc and "model.default" in rc, f"hermes: a failure half-way says what is done and what is not ({str(rc)[:120]})")

# ---- jsonc / BOM / UTF-16 opencode.jsonc (PowerShell 5.1 '>' writes UTF-16), and backups private from the first byte ----
os.environ.pop("XDG_CONFIG_HOME", None)      # CI sets it: the default opencode folder must be the one under HOME
ocd = os.path.join(HOME, ".config", "opencode"); os.makedirs(ocd, exist_ok=True)
ocj = os.path.join(ocd, "opencode.json"); occ = ocj + "c"

open(occ, "wb").write(b"\xef\xbb\xbf" + b'{"model": "mine"}')      # a BOM, as Notepad writes it
rc, out, err = run("opencode", "--write")
check(rc == 0 and not os.path.exists(ocj) and json.load(open(occ, encoding="utf-8-sig"))["provider"]["moe-cache"]["name"] == "moe-cache",
      f"opencode: a UTF-8 BOM opencode.jsonc is still plain JSON: it is written into ({rc}, {err.strip()[-120:]})")
for f in (ocj, occ, ocj + ".bak", occ + ".bak"):
    if os.path.exists(f):
        os.remove(f)

open(occ, "wb").write('{"model": "mine"}'.encode("utf-16"))        # what PowerShell 5.1's '>' produces
rc, out, err = run("opencode", "--write")
check(rc == 0 and "is not UTF-8 (save it as UTF-8)" in err, f"opencode: a UTF-16 .jsonc gives a warning, no traceback ({rc}, {err.strip()[-160:]})")
check(json.load(open(ocj))["provider"]["moe-cache"]["name"] == "moe-cache" and open(occ, "rb").read().startswith(b"\xff\xfe"),
      "opencode: the settings fall back to opencode.json, the .jsonc is not edited")
for f in (ocj, occ, ocj + ".bak", occ + ".bak"):
    if os.path.exists(f):
        os.remove(f)
os.rmdir(ocd)

# backups must be 0600 from the first byte, not the source's mode (a copy2 + chmod pair leaves the source's mode in between)
src = os.path.join(W, "privbak", "cfg.json"); os.makedirs(os.path.dirname(src))
put(src, '{"a": 1}')
if os.name != "nt":
    os.chmod(src, 0o644)
    mc.keep_first_backup(src)
    check((os.stat(src + ".bak").st_mode & 0o777) == 0o600 and open(src + ".bak").read() == '{"a": 1}',
          "keep_first_backup: the backup is 0600 although the source is 0644, content identical")
put(src, '{"a": 2}')
if os.name != "nt":
    os.chmod(src, 0o644)
    mc.keep_numbered_backup(src)
    check((os.stat(src + ".bak.1").st_mode & 0o777) == 0o600 and open(src + ".bak.1").read() == '{"a": 2}',
          "keep_numbered_backup: the numbered backup is 0600, content identical")
cls = os.path.join(W, "privclaude", "settings.local.json"); os.makedirs(os.path.dirname(cls))
put(cls, '{"env": {}}')
if os.name != "nt":
    os.chmod(cls, 0o644)
cbak = mc.write_claude_settings(cls, {"ANTHROPIC_MODEL": "fake-moe"})
check(mode(cbak) == 0o600 and json.load(open(cbak)) == {"env": {}}, "claude: the first backup is private (0600) even when the source is wider")

# ---- Windows only: the key folder just created gets icacls (POSIX does nothing); the run is only recorded here ----
_kd = os.path.join(TMP, "keydir-probe")
runs, real_run, real_w = [], mc.subprocess.run, mc.WINDOWS
class _R:
    returncode = 0
def _rec(*a, **k):
    runs.append(a[0] if a else k.get("args")); return _R()
mc.subprocess.run = _rec
mc.WINDOWS = True
real_user = os.environ.get("USERNAME"); os.environ["USERNAME"] = "tester"
try:
    mc.harden_key_dir(_kd)
    n_ok = list(runs); runs.clear()
    del os.environ["USERNAME"]; mc.harden_key_dir(_kd)      # no user name: nothing is run (removing inheritance without a grant would lock the user out)
    n_nouser = list(runs); runs.clear()
finally:
    mc.WINDOWS = real_w
    mc.subprocess.run = real_run
    if real_user is not None: os.environ["USERNAME"] = real_user
check(len(n_ok) == 2 and n_ok[0][1:] == [_kd, "/grant:r", "tester:(OI)(CI)F"] and n_ok[1][1:] == [_kd, "/inheritance:r"] and "icacls" in os.path.basename(n_ok[0][0]).lower(),
      f"Windows: harden_key_dir grants the user FIRST, then removes the inherited entries ({n_ok})")
check(n_nouser == [], f"Windows: without a user name harden_key_dir runs nothing ({n_nouser})")
runs.clear()
mc.subprocess.run = _rec; mc.WINDOWS = False
try:
    mc.harden_key_dir(_kd)
finally:
    mc.WINDOWS = real_w; mc.subprocess.run = real_run
check(runs == [], f"POSIX: harden_key_dir runs nothing ({runs})")

# ---- PACKAGING-832 #24: connect AGENT --remove takes out only what connect wrote ----
def rj(p):
    return json.load(open(p))


# opencode: the user's own provider and default model stay / come back
oc = mc.agent_config_paths("opencode")[0]
put(oc, json.dumps({"model": "mine/own", "provider": {"mine": {"name": "mine"}}, "theme": "dark"}))
for f in (oc + ".bak", oc + ".removed"):
    if os.path.exists(f):
        os.remove(f)
run("opencode", "--write")
check(rj(oc)["model"].startswith("moe-cache/") and "moe-cache" in rj(oc)["provider"], "remove: opencode connected")
put(oc, json.dumps(dict(rj(oc), edited_later="keep me")))
rc, out, err = run("opencode", "--remove")
d = rj(oc)
check(rc == 0 and d["model"] == "mine/own" and list(d["provider"]) == ["mine"] and d["theme"] == "dark" and d["edited_later"] == "keep me" and os.path.isfile(oc + ".removed"),
      f"remove: opencode drops our provider, gives the old default model back, keeps later edits ({rc} {err})")
rc, out, err = run("opencode", "--remove")
check(rc == 1 and "nothing to remove" in err, "remove: a second --remove says nothing to remove")
put(oc, json.dumps({"provider": {"moe-cache": {}}, "model": "moe-cache/x"})); os.remove(oc + ".bak")
run("opencode", "--remove")
check(rj(oc) == {}, "remove: opencode with no recorded old model drops the model line")
rc, _, _ = run("opencode", "--remove", "--write")
check(rc != 0, "remove: --remove with --write is refused")

# claude: only the ANTHROPIC lines go; a file left empty is deleted, the copy goes to the cache folder (the key)
cl = os.path.join(TMP, "proj", ".claude", "settings.local.json")
put(cl, json.dumps({"permissions": {"allow": ["Bash"]}, "env": {"MY_VAR": "1"}}))
run("claude", "--config", cl, "--write")
check(rj(cl)["env"].get("ANTHROPIC_BASE_URL"), "remove: claude connected")
rc, out, err = run("claude", "--config", cl, "--remove")
d = rj(cl)
check(rc == 0 and d == {"permissions": {"allow": ["Bash"]}, "env": {"MY_VAR": "1"}} and not os.path.exists(cl + ".removed") and "removed" in out,
      f"remove: claude drops the ANTHROPIC lines only, no key copy next to the project file ({rc} {err})")
os.remove(cl)
run("claude", "--config", cl, "--write")
rc, out, err = run("claude", "--config", cl, "--remove")
check(rc == 0 and not os.path.exists(cl), "remove: claude file that only held our lines is deleted")

# qwen
qw = mc.agent_config_paths("qwen")[0]
for f in os.listdir(os.path.dirname(qw)) if os.path.isdir(os.path.dirname(qw)) else []:
    os.remove(os.path.join(os.path.dirname(qw), f))
put(qw, json.dumps({"env": {"X": "1"}, "modelProviders": {"openai": [{"id": "own", "envKey": "OWN_KEY"}]}, "ui": 1}))
run("qwen", "--write")
rc, out, err = run("qwen", "--remove")
d = rj(qw)
check(rc == 0 and d["modelProviders"]["openai"] == [{"id": "own", "envKey": "OWN_KEY"}] and d["env"] == {"X": "1"} and d["ui"] == 1 and "model" not in d,
      f"remove: qwen drops our entries and key, keeps the user's own provider ({rc} {err})")

# pi: both files
pm, ps = mc.agent_config_paths("pi")
for f in (pm, ps):
    for g in (f, f + ".bak", f + ".removed"):
        if os.path.exists(g):
            os.remove(g)
put(pm, json.dumps({"providers": {"mine": {"baseUrl": "x"}}})); put(ps, json.dumps({"defaultProvider": "other", "theme": "t"}))
run("pi", "--write")
check(rj(ps)["defaultProvider"] == "moe-cache", "remove: pi connected")
rc, out, err = run("pi", "--remove")
check(rc == 0 and list(rj(pm)["providers"]) == ["mine"] and rj(ps) == {"defaultProvider": "other", "theme": "t"}, f"remove: pi drops provider in models.json and puts the user's earlier default back in settings.json ({rc} {err})")

# openclaw
oclaw = mc.agent_config_paths("openclaw")[0]
for g in (oclaw, oclaw + ".bak", oclaw + ".removed"):
    if os.path.exists(g):
        os.remove(g)
put(oclaw, json.dumps({"models": {"providers": {"mine": {}}}, "gateway": {"port": 1}}))
run("openclaw", "--write")
rc, out, err = run("openclaw", "--remove")
d = rj(oclaw)
check(rc == 0 and d == {"models": {"providers": {"mine": {}}}, "gateway": {"port": 1}}, f"remove: openclaw back to the user's content ({rc} {err} {d})")

# aider: its own files go; the user's metadata entries stay
ac, am = mc.agent_config_paths("aider")
for g in (ac, am, ac + ".removed", am + ".removed", ac + ".bak", am + ".bak"):
    if os.path.exists(g):
        os.remove(g)
put(am, json.dumps({"openai/mine": {"max_tokens": 5, "litellm_provider": "openai", "input_cost_per_token": 0.001}}))
run("aider", "--write")
rc, out, err = run("aider", "--remove")
check(rc == 0 and not os.path.exists(ac) and list(rj(am)) == ["openai/mine"], f"remove: aider drops its conf file and its model entries, keeps the user's ({rc} {err})")

# codex: our blocks go, the user's keys commented out by connect are live again, CRLF kept
if tomllib:
    cx = os.path.join(HOME, ".codex", "config.toml")
    for g in (cx, cx + ".bak", cx + ".removed"):
        if os.path.exists(g):
            os.remove(g)
    put(cx, 'model = "mine"\n[tui]\nx = 1\n')
    run("codex", "--write")
    rc, out, err = run("codex", "--remove")
    check(rc == 0 and open(cx).read() == 'model = "mine"\n[tui]\nx = 1\n' and os.path.isfile(cx + ".removed"), f"remove: codex drops our blocks and restores the commented-out keys ({rc} {err})")

rc, _, err = run("hermes", "--remove")
check(isinstance(rc, str) and "config.yaml.bak" in rc, "remove: hermes points at its backup")

# critic fixes: the user's own earlier settings come back, a user's own Claude gateway is never touched, bad TOML is refused, CRLF kept, copies not overwritten
own = os.path.join(TMP, "own", ".claude", "settings.local.json")
put(own, json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://corp.example/gw", "ANTHROPIC_AUTH_TOKEN": "corp"}}))
rc, out, err = run("claude", "--config", own, "--remove")
check(rc == 1 and rj(own)["env"]["ANTHROPIC_BASE_URL"] == "https://corp.example/gw", "remove: claude leaves a gateway that connect did not write")
put(own, json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://corp.example/gw", "ANTHROPIC_AUTH_TOKEN": "corp", "KEEP": "1"}}))
run("claude", "--config", own, "--write")
rc, out, err = run("claude", "--config", own, "--remove")
check(rc == 0 and rj(own)["env"] == {"ANTHROPIC_BASE_URL": "https://corp.example/gw", "ANTHROPIC_AUTH_TOKEN": "corp", "KEEP": "1"}, f"remove: claude puts the user's own ANTHROPIC values back from the first backup ({rc} {err} {rj(own)})")
run("claude", "--config", own, "--write"); run("claude", "--config", own, "--remove")
rm = [f for f in os.listdir(os.path.join(HOME, "..", "cache", "moe-cache", "backups")) if ".removed" in f] if os.path.isdir(os.path.join(HOME, "..", "cache", "moe-cache", "backups")) else []
check(len(rm) >= 2, f"remove: a second remove keeps the first .removed copy ({rm})")

qw = mc.agent_config_paths("qwen")[0]
for g in os.listdir(os.path.dirname(qw)):
    os.remove(os.path.join(os.path.dirname(qw), g))
put(qw, json.dumps({"security": {"auth": {"selectedType": "qwen-oauth"}}, "model": {"name": "qwen3-coder"}}))
run("qwen", "--write")
rc, out, err = run("qwen", "--remove")
check(rc == 0 and rj(qw) == {"security": {"auth": {"selectedType": "qwen-oauth"}}, "model": {"name": "qwen3-coder"}}, f"remove: qwen puts the user's login type and model back ({rj(qw)})")

oclaw = mc.agent_config_paths("openclaw")[0]
for g in (oclaw, oclaw + ".bak"):
    if os.path.exists(g):
        os.remove(g)
put(oclaw, json.dumps({"agents": {"defaults": {"model": "anthropic/claude-x"}}}))
run("openclaw", "--write")
rc, out, err = run("openclaw", "--remove")
check(rc == 0 and rj(oclaw) == {"agents": {"defaults": {"model": "anthropic/claude-x"}}}, f"remove: openclaw puts a plain-string default model back ({rj(oclaw)})")

if tomllib:
    cx = os.path.join(HOME, ".codex", "config.toml")
    for g in os.listdir(os.path.dirname(cx)):
        os.remove(os.path.join(os.path.dirname(cx), g))
    open(cx, "wb").write(b'model = "mine"\r\n[tui]\r\nx = 1\r\n')
    run("codex", "--write")
    rc, out, err = run("codex", "--remove")
    check(rc == 0 and open(cx, "rb").read() == b'model = "mine"\r\n[tui]\r\nx = 1\r\n', f"remove: codex keeps CRLF line ends ({open(cx, 'rb').read()!r})")
    put(cx, 'model = "mine"\n'); run("codex", "--write")
    t = open(cx).read().replace("# <<< moe-cache\n\n#moe-cache-off#", "# <<< moe-cache\nmodel = \"later\"\n#moe-cache-off#", 1)
    put(cx, t)
    before = open(cx).read()
    rc, out, err = run("codex", "--remove")
    check(isinstance(rc, str) and "invalid TOML" in rc and open(cx).read() == before, f"remove: codex refuses when the restored key would be a duplicate ({rc})")

print("\n%d failed" % len(fails) if fails else "\nall ok")
sys.exit(1 if fails else 0)
# ==== end: connect_agents_test ====
# ==== case: connect_check_test ====
#!/usr/bin/env python3
"""`njae connect NAME --check` against a small fake server (standard library http.server), every agent's path: it answers correctly, refuses the
key, omits tool calls, returns a malformed tool call, has a smaller context, lacks --jinja or an endpoint, or is not running. No model, temporary HOME.
   python3 tests/connect_check_test.py"""
import contextlib, http.server, io, json, os, sys, tempfile, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-check-test-")
HOME = os.path.join(TMP, "home"); os.makedirs(HOME)
WORK = os.path.join(TMP, "work"); os.makedirs(WORK)
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["LOCALAPPDATA"] = HOME      # hermes keeps its files in %LOCALAPPDATA%\\hermes on Windows
HERMES_DIR = "hermes" if os.name == "nt" else ".hermes"
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
for v in ("CODEX_HOME", "PI_CODING_AGENT_DIR", "LLAMA_API_KEY", "XDG_CONFIG_HOME", "HERMES_HOME", "OPENCODE_CONFIG"):
    os.environ.pop(v, None)
os.chdir(WORK)
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

KEY, MODEL = "k3y-abc123", "fake-moe"
MODE = {"m": "ok", "ctx": 65536}
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def authed(self):
        if MODE["m"] == "badkey" and self.headers.get("Authorization") != "Bearer " + KEY:
            self.send(401, {"error": {"message": "Invalid API Key"}})
            return False
        return True

    def do_GET(self):
        if not self.authed():
            return
        if self.path == "/v1/models":
            self.send(200, {"data": [{"id": MODEL}]})
        elif self.path == "/props":
            self.send(200, {"default_generation_settings": {"n_ctx": MODE["ctx"]}})
        else:
            self.send(404, {"error": "nope"})

    def do_POST(self):
        if not self.authed():
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        proto = {"/v1/chat/completions": "chat", "/v1/responses": "responses", "/v1/messages": "messages"}.get(self.path)
        if not proto or (MODE["m"] == "noendpoint" and proto != "chat"):
            return self.send(404, {"error": "not found"})
        if body.get("model") != MODEL:
            return self.send(400, {"error": {"message": "model not found"}})
        if MODE["m"] == "midsys" and proto == "chat" and any(m.get("role") == "system" for m in (body.get("messages") or [])[1:]):
            return self.send(500, {"error": {"message": "\n------\nWhile executing CallExpression at line 109, column 9 in source:\nSystem message must be at the beginning.", "type": "server_error"}})
        raw = json.dumps(body)
        tools = bool(body.get("tools"))
        if tools and MODE["m"] == "nojinja":
            return self.send(500, {"error": {"message": "tools param requires --jinja flag"}})
        got_result = any(t in raw for t in ('"role": "tool"', "function_call_output", "tool_result"))
        call = tools and not got_result and MODE["m"] != "notools"
        args = '{"path": "notes.txt"}' if MODE["m"] != "malformed" else '{"path": '
        ev = []
        if proto == "chat":
            if call:
                ev = [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": args[:8]}}]}}]},
                      {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[8:]}}]}}]}]
            else:
                ev = [{"choices": [{"delta": {"content": "Hello there friend"}}]}]
        elif proto == "responses":
            if call:
                ev = [{"type": "response.output_item.added", "item": {"type": "function_call", "id": "i1", "call_id": "c1", "name": "read_file", "arguments": ""}},
                      {"type": "response.function_call_arguments.delta", "item_id": "i1", "delta": args},
                      {"type": "response.output_item.done", "item": {"type": "function_call", "id": "i1", "call_id": "c1", "name": "read_file", "arguments": args}}]
            else:
                ev = [{"type": "response.output_text.delta", "delta": "Hello there friend"}, {"type": "response.completed"}]
        else:
            if call:
                ev = [{"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "read_file", "input": {}}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": args[:8]}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": args[8:]}}]
            else:
                ev = [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello there friend"}}]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for e in ev:
            self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
        if MODE["m"] == "streamerr":      # AGENTS-626: the reply dies with an error after some text
            self.wfile.write(b"data: " + json.dumps({"error": {"message": "decode failed: out of memory"}, "type": "error"}).encode() + b"\n\n")
            return
        self.wfile.write(b"data: [DONE]\n\n")


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_port}"
mc.key_for = lambda url, given=None, trusted=False: given or KEY
AGENTS = ["hermes", "opencode", "claude", "codex", "pi", "openclaw", "aider", "qwen"]


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = mc.connect(list(argv))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def result(agent, *extra):
    rc, out, err = run(agent, "--check", "--json", *extra)
    try:
        return rc, json.loads(out)
    except ValueError:
        print(out, err)
        return rc, {"steps": [], "verdict": out + err, "ok": False}


def steps(j):
    return {s["step"]: s for s in j["steps"]}


def setup(agent):
    """Write the agent's config the way `connect --write` does (hermes: by hand, it needs the hermes program)."""
    MODE.update(m="ok", ctx=65536)
    if agent == "hermes":
        os.makedirs(os.path.join(HOME, HERMES_DIR), exist_ok=True)
        open(os.path.join(HOME, HERMES_DIR, "config.yaml"), "w").write(
            f"model:\n  provider: custom\n  base_url: {URL}/v1\n  default: {MODEL}\n  context_length: 65536\n  api_key: {KEY}\nother:\n  base_url: x\n")
        return 0
    return run(agent, "--write", "--url", URL, "--api-key", KEY)[0]


for ag in AGENTS:
    print(f"-- {ag}")
    check(setup(ag) == 0, f"{ag}: config written")
    rc, j = result(ag)
    st = steps(j)
    check(rc == 0 and j["ok"] and all(s["result"] in ("pass", "skip") for s in j["steps"]), f"{ag}: all steps pass ({[(s['step'], s['result']) for s in j['steps']]})")
    check(st["config"]["result"] == "pass" and j["config_written"] and j["url"] == URL and j["model"] == MODEL, f"{ag}: URL and model read from the agent's own config")
    check(st["models"]["result"] == "pass" and st["chat"]["result"] == "pass", f"{ag}: models and chat pass ({j['protocol']})")
    check(st["tool call"]["result"] == ("skip" if ag == "aider" else "pass"), f"{ag}: tool call " + ("skipped, text only" if ag == "aider" else "round trip passes"))
    check(st["window"]["result"] in ("pass",) or ag == "claude" and st["window"]["result"] == "pass", f"{ag}: window fits ({st['window']['detail']})")
    check(j["protocol"] == {"codex": "responses", "claude": "messages"}.get(ag, "chat"), f"{ag}: protocol {j['protocol']}")
    # failures
    if ag != "aider":
        for mode, step, word in (("notools", "tool call", "--agent"), ("malformed", "tool call", "malformed"), ("nojinja", "tool call", "--jinja")):
            MODE["m"] = mode
            rc, j = result(ag)
            check(rc == 1 and steps(j)[step]["result"] == "fail" and word in (j["verdict"] + steps(j)[step]["detail"]), f"{ag}: {mode} -> tool call fails with a fix ({j['verdict'][:70]})")
    if ag in ("codex", "claude"):
        MODE["m"] = "noendpoint"
        rc, j = result(ag)
        check(rc == 1 and steps(j)["chat"]["result"] == "fail" and "no /v1/" in j["verdict"], f"{ag}: missing endpoint named")
        check(steps(j)["tool call"]["result"] == "skip", f"{ag}: later steps skipped after the first failure")
    # window: the agent's config says 57344 (hermes 65536), the server has less
    if ag != "claude":
        MODE.update(m="ok", ctx=8192)
        rc, j = result(ag)
        check(rc == 1 and steps(j)["window"]["result"] == "fail" and "window" in j["verdict"], f"{ag}: smaller server context -> window fails ({j['verdict'][:80]})")
    else:
        MODE.update(m="ok", ctx=8192)
        rc, j = result(ag)
        check(rc == 1 and steps(j)["window"]["result"] == "fail", "claude: server context under 64000 fails")
    # key: the server now wants KEY, the config holds another one
    MODE.update(m="badkey", ctx=65536)
    cfgs = {"codex": ".codex/config.toml", "pi": ".pi/agent/models.json", "openclaw": ".openclaw/openclaw.json", "qwen": ".qwen/settings.json",
            "aider": ".aider.moe-cache.conf.yml", "opencode": ".config/opencode/opencode.json", "hermes": HERMES_DIR + "/config.yaml", "claude": None}
    path = os.path.join(WORK, ".claude", "settings.local.json") if ag == "claude" else os.path.join(HOME, cfgs[ag])
    good = open(path).read()
    open(path, "w").write(good.replace(KEY, "wrong-key") if ag != "qwen" else good.replace(KEY, "wrong-key"))
    rc, j = result(ag)
    check(rc == 1 and steps(j)["models"]["result"] == "fail" and "key" in j["verdict"], f"{ag}: wrong key -> models fails, fix names the key ({j['verdict'][:70]})")
    open(path, "w").write(good)
    # model name: config names another model
    MODE["m"] = "ok"
    mpath = os.path.join(os.path.dirname(path), "settings.json") if ag == "pi" else path      # Pi names its default model in settings.json
    mgood = open(mpath).read()
    open(mpath, "w").write(mgood.replace(MODEL, "other-model"))
    rc, j = result(ag)
    check(rc == 1 and "name" in j["verdict"] and steps(j)["models"]["result"] == "fail", f"{ag}: wrong model name -> mismatch named ({j['verdict'][:70]})")
    open(mpath, "w").write(mgood)

print("-- a chat template that refuses a system message in the middle of the conversation (AGENTS-992)")
for ag in AGENTS:
    setup(ag)
    rc0, j0 = result(ag)
    check(("system messages" in steps(j0)) == (ag == "claude"), f"{ag}: the system-message step is run for claude only")
    if ag == "claude":
        check(steps(j0)["system messages"]["result"] == "pass" and rc0 == 0, "claude: a server that accepts a mid-conversation system message passes the step")
        MODE["m"] = "midsys"
        rc, j = result(ag)
        sm = steps(j)["system messages"]
        check(rc == 1 and not j["ok"] and sm["result"] == "fail" and "beginning" in sm["detail"] and "chat template" in j["verdict"] and "--chat-template-file" in j["verdict"],
              f"claude: HTTP 500 'System message must be at the beginning' -> the step fails and the fix names the template ({j['verdict'][:90]})")
        check(steps(j)["chat"]["result"] == "pass" and steps(j)["tool call"]["result"] == "pass", "claude: plain chat and the tool call still pass (only the system case fails)")
        MODE["m"] = "ok"
    else:
        MODE["m"] = "midsys"
        rc, j = result(ag)
        check(rc == 0, f"{ag}: not affected by the template check")
        MODE["m"] = "ok"

print("-- a stream that dies with an error after some text (AGENTS-626 a)")
for ag in ("opencode", "codex", "claude"):
    setup(ag)
    MODE["m"] = "streamerr"
    rc, j = result(ag)
    ch = steps(j)["chat"]
    check(rc == 1 and not j["ok"] and ch["result"] == "fail" and "out of memory" in ch["detail"], f"{ag}: text then error -> chat FAIL with the error text ({ch['result']}: {ch['detail'][:60]})")
    MODE["m"] = "ok"

print("-- the YAML reader: comments and flow style (AGENTS-626 b)")
import moe_cache_check as cc  # noqa: E402
ycfg = os.path.join(TMP, "y.yml")


def rd(agent, text):
    open(ycfg, "w", encoding="utf-8").write(text)
    return cc.read_config(agent, ycfg)


a = rd("aider", "# header comment\nopenai-api-base: http://h:1/v1   # trailing\nopenai-api-key: 'k#1'  # the key\nmodel: openai/m1\n"
                "extra: {a: 1}\nlist: [x, y]\n  # indented comment\nread: [a.md, b.md] # c\n")
check(a == {"url": "http://h:1/v1", "key": "k#1", "model": "m1", "window": None}, f"aider: comments, a quoted # and flow values: {a}")
check(rd("aider", "openai-api-base: \"http://h:2/v1\" # q\nmodel: openai/m2\n")["url"] == "http://h:2/v1", "aider: quoted value with a trailing comment")
check(rd("aider", "# openai-api-base: http://no\nmodel: x\n") is None, "aider: a commented-out key is not read")
hh = rd("hermes", "# top\nmodel:  # the model block\n  # a comment line\n  provider: custom   # ours\n  base_url: \"http://h:3/v1\"  # url\n  default: m3\n"
                  "  api_key: 'k2'\n  context_length: 65536 # tokens\n  extra: {a: 1}\n  list: [x, y]\nother: {z: 1}\n")
check(hh == {"url": "http://h:3/v1", "key": "k2", "model": "m3", "window": 65536}, f"hermes: block with comments and flow values: {hh}")
hf = rd("hermes", "model: {provider: custom, base_url: 'http://h:4/v1', default: m4, context_length: 8192, tags: [x, y]}  # flow\n")
check(hf == {"url": "http://h:4/v1", "key": cc._clean_key(None), "model": "m4", "window": 8192}, f"hermes: the model block in flow style: {hf}")

print("-- no server / no config yet")
srv.shutdown(); srv.server_close()
rc, j = result("codex", "--url", URL)
check(rc == 1 and steps(j)["models"]["result"] == "fail" and "server MODEL.gguf --agent" in j["verdict"] and "on-demand" in j["verdict"], "nothing answers -> how to start a server")
os.remove(os.path.join(HOME, ".codex", "config.toml"))
rc, j = result("codex", "--url", URL)
check(steps(j)["config"]["result"] == "skip" and not j["config_written"], "no config yet: reported as a skip, not a failure of the config")
rc, out, _ = run("codex", "--check", "--url", URL)
check(rc == 1 and "step" in out and "result" in out and "FAIL" in out, "table output has the columns and a verdict")
rc, out, err = run("aider", "--json")
check(rc not in (0, None), "--json without --check is refused")

print("FAIL" if fails else "ok", len(fails), "failed" if fails else "")
sys.exit(1 if fails else 0)
# ==== end: connect_check_test ====
# ==== case: models_catalogue_test ====
#!/usr/bin/env python3
"""The model catalogue (models.json): its shape and sources, the one fit rule (8/16/24 GB GPUs x 16/32/64 GB RAM x 32k/64k/256k context), pick and launch
reading it, `njae models`, and that docs/reference/models.md is what tools/gen_models_md.py makes from it. No model, no llama-server, no network.
   python3 tests/models_catalogue_test.py"""
import contextlib, io, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-cat-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(TMP, "home")
os.environ.pop("OLLAMA_MODELS", None)
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tools"))
import moe_cache as mc  # noqa: E402
import moe_cache_catalogue as cat  # noqa: E402
import moe_cache_pick as pk  # noqa: E402
import moe_cache_models as mm  # noqa: E402
import moe_cache_launch as ln  # noqa: E402
import gen_models_md as gen  # noqa: E402
pk.OLLAMA_SYSTEM_ROOTS = []

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GIB = 2**30
def machine(ram_gib, vram_gib, kind="SSD", build=11966, local=None, disk_gb=800):
    t = ram_gib * GIB
    return {"os": "test", "ram_total": t, "ram_cap": t - max(4 * GIB, t / 8), "gpu": "GPU" if vram_gib else None, "vram": vram_gib * GIB if vram_gib else None,
            "disk_path": "/models", "disk_free": disk_gb * 1e9, "disk_kind": kind, "avx2": True, "avx512": False, "llama_build": build, "local": local or {}}

def v(spec, k, ctx, use):
    return pk.fit(spec, k, ctx, use)["verdict"]

# ---- the file ----
doc = cat.load()
check(cat.problems(doc) == [], "models.json: every entry complete, bytes = sum of the shards, every number has machine, date and source (" + "; ".join(cat.problems(doc)) + ")")
ids = [m["id"] for m in doc["models"]]
check(ids == list(pk.MODELS) and len(ids) == 10, f"the picker's MODELS are the catalogue's ({len(ids)} models)")
check(all(f["sha256"] and re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for m in doc["models"] for f in m["files"]), "every shard has its sha256 (the HF LFS oid)")
check(all(m["hf"]["revision"] and m["license"] for m in doc["models"]), "every model has an HF revision and a licence")
check(all(re.search(r"RESULTS \d|claim |benchmarks/|docs/", r["source"]) for m in doc["models"] for r in m["measured"]), "every measured number names its RESULTS section, claim or file")
check(pk.MODELS["gpt-oss-120b"]["sha256"] == "582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d" and pk.MODELS["deepseek-v41-flash"]["link"][0].endswith("00006-of-00006.gguf")
      and pk.MODELS["deepseek-v41-flash"]["min_free"] == 240e9 and pk.MODELS["qwen3.6-35b"]["ollama"] == "qwen3.6:35b-a3b", "legacy view keeps sha256, link, min_free and the Ollama tag")
bad = json.loads(json.dumps(doc)); bad["models"][0]["measured"][0]["source"] = ""
check(any("source" in p for p in cat.problems(bad)), "a number without a source is refused")

# ---- the fit rule ----
pc = machine(32, 16)
check(v(pc, "bolt", 65536, "agents") == "fits" and v(pc, "bolt", 131072, "agents") == "fits" and v(pc, "bolt", 262144, "agents") == "fits", "32 GB + 16 GB GPU: Bolt fits at 64k, 128k and 256k (measured to 228k tokens)")
check(v(pc, "flash-next-iq3_xxs", 32768, "chat") == "fits" and v(pc, "flash-next-q2_0", 32768, "chat") == "fits", "32 GB + 16 GB GPU: both Flash-Next files fit for chat")
check(v(pc, "flash-next-iq3_xxs", 262144, "agents") == "tight" and "longer than any we ran" in pk.fit(pc, "flash-next-iq3_xxs", 262144, "agents")["reason"], "IQ3_XXS at 256k: tight, 'longer than any we ran' (only Q2_0 was run at 256k)")
check(v(pc, "flash-next-q2_0", 262144, "agents") == "fits", "Q2_0 at 256k: fits (RESULTS 64, 67)")
check(v(pc, "deepseek-v41-flash", 32768, "chat") == "tight" and v(pc, "deepseek-v41-flash", 65536, "agents") == "no", "DeepSeek: tight for chat (never run), no for agents")
small = machine(16, 8)
check(v(small, "flash-next-q2_0", 32768, "chat") == "no" and v(small, "flash-next-q2_0", 16384, "chat") == "tight", "16 GB + 8 GB GPU: Q2_0 no at 32k, tight at 16k (--fast only)")
check(v(small, "bolt", 65536, "agents") == "no" and v(small, "glm-5.3", 32768, "chat") == "no", "16 GB: Bolt and GLM do not fit in the memory the server may use: no")
check(v(small, "qwen3.6-35b", 65536, "agents") == "fits", "16 GB + 8 GB GPU: Qwen3.6 fits (measured at 12 GB + 8 GB GPU)")
check(v(machine(32, 8), "bolt", 65536, "agents") == "tight" and v(machine(32, 8), "flash-next-q2_0", 32768, "chat") == "tight", "32 GB + 8 GB GPU: Bolt and Q2_0 tight (measured only with a 16 GB GPU)")
check(v(machine(32, 0), "flash-next-q2_0", 32768, "chat") == "no" and v(machine(32, 0), "bolt", 65536, "agents") == "tight", "no GPU: Flash-Next no (needs 6 GiB of VRAM), Bolt tight")
check(v(machine(64, 24), "glm-5.3", 32768, "chat") == "no" and v(machine(128, 16), "glm-5.3", 32768, "chat") == "fits", "GLM: no at 64 GB, fits at 128 GB")
check(v(machine(32, 16, kind="HDD"), "flash-next-q2_0", 32768, "chat") == "no" and v(machine(32, 16, kind="HDD"), "bolt", 65536, "agents") == "fits", "hard disk: bigger-than-RAM models no, a model that fits is fine")
check(v(machine(32, 16, kind=None), "flash-next-q2_0", 32768, "chat") == "tight", "drive type unknown: bigger-than-RAM models tight")
check(v(machine(32, 16, build=11000), "bolt", 65536, "agents") == "no" and "b11966" in pk.fit(machine(32, 16, build=11000), "bolt", 65536, "agents")["reason"], "llama.cpp b11000: Bolt no, the reason names b11966")
check(v(machine(32, 16, build=None), "bolt", 65536, "agents") == "tight", "llama.cpp build unknown: Bolt tight")
check(v(machine(8, 0), "qwen3.6-35b", 262144, "agents") == "no" and "KV cache" in pk.fit(machine(8, 0), "qwen3.6-35b", 262144, "agents")["reason"], "8 GB RAM, no GPU, 256k: the KV cache alone does not fit: no")
check(v(machine(32, 16), "gpt-oss-120b", 65536, "agents") == "tight", "gpt-oss at 64k for agents: tight (untested)")

# the full grid, every model: each answer is one of the three and has a reason; verdicts only get worse as the machine shrinks
rank = {"fits": 0, "tight": 1, "no": 2}
grid_ok = True
for k in pk.CAT:
    for use in pk.USES:
        for ctx in (32768, 65536, 262144):
            last = None
            for ram in (64, 32, 16):
                for vram in (24, 16, 8):
                    f = pk.fit(machine(ram, vram), k, ctx, use)
                    grid_ok &= f["verdict"] in rank and bool(f["reason"])
            for ram in (64, 32, 16):            # at a fixed GPU, less RAM never fits better
                a, b = (pk.fit(machine(r, 16), k, ctx, use)["verdict"] for r in (ram, ram // 2 if ram > 16 else 16))
                grid_ok &= rank[b] >= rank[a] or a == b
check(grid_ok, "8/16/24 GB GPU x 16/32/64 GB RAM x 32k/64k/256k x every use: always a verdict and a reason; less RAM never fits better")

# ---- pick and launch read it ----
SERIES = [(8, 16), (16, 16), (24, 16), (8, 32), (16, 32), (24, 32), (8, 64), (16, 64), (24, 64)]     # (vram, ram)
ok = True
for vram, ram in SERIES:
    for use in pk.USES:
        r = pk.recommend(machine(ram, vram), use)
        ok &= r["fit"]["verdict"] in ("fits", "tight") and set(r["fit"]) == {"verdict", "reason", "reasons"} and all("fit" in a for a in r["alternatives"])
check(ok, "pick: every recommendation on the grid carries a fit verdict (never 'no') and its alternatives too")
r = pk.recommend(pc, "chat")
check(r["id"] == "flash-next-iq3_xxs" and r["fit"]["verdict"] == "fits" and r["alternatives"][0]["id"] == "flash-next-q2_0", "PC chat: IQ3_XXS stays the default Flash-Next file, Q2_0 the faster sibling, verdict fits")
r = pk.recommend(pc, "agents")
check(r["id"] == "bolt" and r["ctx"] == 131072 and r["fit"]["verdict"] == "fits", "PC agents: Bolt at 128k, fits")
with contextlib.redirect_stdout(io.StringIO()) as out:
    pk.pick(["--use", "agents", "--json", "--models-dir", TMP])
js = json.loads(out.getvalue())
check(js["recommendations"][0]["fit"]["verdict"] in rank and js["recommendations"][0]["fit"]["reason"], "pick --json: the recommendation has fit.verdict and fit.reason")
lines = "\n".join(ln.candidate_lines(1, r, True))
check("fit for this PC: fits (" in lines, "launch: the candidate card shows the fit verdict and reason")
check(ln.pk.MODELS is pk.MODELS, "launch reads the picker's catalogue view")

# ---- the models command ----
def run_models(argv, spec):
    with contextlib.redirect_stdout(io.StringIO()) as o:
        mm.models(argv, spec)
    return o.getvalue()
here = os.path.join(TMP, "m", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
os.makedirs(os.path.dirname(here)); open(here, "wb").write(b"x")
spec = machine(32, 16, local={"qwen3.6-35b": here})
txt = run_models([], spec)
check("FITS  bolt" in txt and "downloaded: " + here in txt and "not downloaded" in txt, "models: verdict, downloaded path and 'not downloaded'")
check("speed figures follow in a later release" in txt and "tok/s" not in txt, "models: v0.3.9 shows no speed figure (SHOW_MEASURED_SPEED False)")
check("glm-5.3" not in txt and "do not fit this PC" in txt, "models: what does not fit is hidden and counted")
check("glm-5.3" in run_models(["--all"], spec), "models --all: lists the models that do not fit")
rows = json.loads(run_models(["--json", "--all"], spec))
check([r["id"] for r in rows["models"]][:1] == ["qwen3.6-35b"] or rows["models"][0]["fit"]["verdict"] == "fits", "models --json: sorted fits, tight, no")
check({"id", "name", "fit", "bytes", "downloaded", "path", "speed", "license", "source"} <= set(rows["models"][0]) and rows["ctx"] == 65536 and rows["use"] == "agents", "models --json: the fields")
q = next(r for r in rows["models"] if r["id"] == "qwen3.6-35b")
check(q["downloaded"] and q["path"] == here and q["bytes"] == 1, "models --json: a downloaded model reports its path and the file's own size")
g = next(r for r in json.loads(run_models(["--json", "--all"], machine(16, 8)))["models"] if r["id"] == "glm-5.3")
check(g["speed"] is None and "not measured on a PC like this one" in run_models(["--all"], machine(16, 8)), "models: 'not measured' where nothing was measured on a PC like this")
check("fit" in json.loads(run_models(["--json", "--use", "chat", "--ctx", "32768"], spec))["models"][0] and json.loads(run_models(["--json", "--ctx", "32768"], spec))["ctx"] == 32768, "models --ctx / --use")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "models", "--help"], capture_output=True, text=True, env=dict(os.environ))
check(r.returncode == 0 and "--all" in r.stdout, "njae models is wired in (--help)")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "--help"], capture_output=True, text=True, env=dict(os.environ))
check("njae models" in r.stdout + r.stderr, "moe_cache.py help lists models")

# ---- the doc and the tools ----
check(gen.main(["--check"]) == 0, "docs/reference/models.md is what tools/gen_models_md.py makes from models.json")
changed = json.loads(json.dumps(doc)); changed["models"][0]["quant"] = "Q9_X"
check(gen.apply(open(gen.DOC, encoding="utf-8").read(), gen.render(changed)) != open(gen.DOC, encoding="utf-8").read(), "the doc check notices a changed JSON")
src = open(os.path.join(HERE, "tools", "check_model_links.py"), encoding="utf-8").read()
check("moe_cache_catalogue" in src and "pick.MODELS" not in src, "tools/check_model_links.py reads the catalogue")
for f in ("tools/make_release.sh", "tools/make_windows_kit.sh"):
    check("models.json" in open(os.path.join(HERE, f), encoding="utf-8").read(), f"{f} ships models.json")

# a damaged or incomplete models.json: one plain sentence, no traceback (AUD-040)
for label, text in (("cut-off JSON", open(os.path.join(HERE, "models.json"), encoding="utf-8").read()[:500]),
                    ("a model without its files", json.dumps({"schema": 1, "machines": {}, "models": [{"id": "x"}]})),
                    ("not an object", "[1, 2]")):
    bad = os.path.join(TMP, "bad_models.json"); open(bad, "w", encoding="utf-8").write(text)
    r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "models"], capture_output=True, text=True,
                       env=dict(os.environ, MOE_CACHE_MODELS_JSON=bad), timeout=60)
    check(r.returncode != 0 and "Traceback" not in r.stderr and "model catalogue" in (r.stdout + r.stderr), f"{label}: `models` says the catalogue is damaged, no traceback")

print("models catalogue test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
# ==== end: models_catalogue_test ====
# ==== case: multigpu_test ====
#!/usr/bin/env python3
"""Checks for planner/multigpu.py (prototype, no GPU and no model download: a synthetic MoE header and fixed card sizes).
   python3 tests/multigpu_test.py
Rules that must hold: one card gives the same N as gguf_plan.tune(); a second card never puts more experts on the CPU; every card stays inside its own
memory; the split counts add up to layers + 1 and reproduce llama.cpp's own slot-to-card rule; an iGPU-sized second card changes little."""
import os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan, multigpu            # noqa: E402
import launch_plan_test as lp         # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def llama_cpp_cards(counts_ts, n_layers):
    """llama.cpp's rule (src/llama-model.cpp): slot il goes to the first card whose normalised cumulative split is above il / (n_layers + 1)."""
    tot = sum(counts_ts)
    cum, s = [], 0.0
    for c in counts_ts:
        s += c
        cum.append(s)
    cum = [x / tot for x in cum]
    out = []
    for il in range(n_layers + 1):
        f = il / (n_layers + 1)
        out.append(next(k for k, x in enumerate(cum) if x > f))
    return out

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "m.gguf")
    lp.make_synthetic_model(model)              # 40 layers, 3 x [2048, 512, 256] Q4_K experts each, small attention
    lay = gguf_plan.model_layout(model)
    L, e = lay["n_layers"], lay["expert_bytes_per_layer"]
    check(L == 40 and e > 0, f"synthetic layout: {L} layers, {e / 1e6:.0f} MB experts per layer")

    # one card = today's tune()
    for gib in (4, 6, 8, 12, 16, 24):
        t = gguf_plan.tune(model, 8192, free=gib * GIB, want_cache=False)
        m = multigpu.plan(model, 8192, [gib * GIB])
        check(m is not None and m["n_cpu_moe"] == min(t["n_cpu_moe"], L), f"one {gib} GiB card: N {m['n_cpu_moe']} = tune() {min(t['n_cpu_moe'], L)}")

    # a second card never hurts, and the cards stay inside their memory
    for f0, f1 in ((8, 8), (8, 4), (16, 8), (24, 12), (12, 24), (6, 6)):
        one = multigpu.plan(model, 8192, [f0 * GIB])
        two = multigpu.plan(model, 8192, [f0 * GIB, f1 * GIB])
        check(two["n_cpu_moe"] <= one["n_cpu_moe"], f"{f0}+{f1} GiB: N {two['n_cpu_moe']} <= {one['n_cpu_moe']} with the first card alone")
        counts = [int(x) for x in two["tensor_split"].split(",")]
        check(sum(counts) == L + 1, f"{f0}+{f1} GiB: -ts {two['tensor_split']} adds up to {L + 1} slots")
        check(all(p * GIB <= f * GIB for p, f in zip(two["per_card_gib"], (f0, f1))), f"{f0}+{f1} GiB: planned use {two['per_card_gib']} inside the cards")
        cards = llama_cpp_cards(counts, L)
        check([cards.count(k) for k in range(2)] == counts, f"{f0}+{f1} GiB: llama.cpp's slot rule gives exactly the planned counts {counts}")

    # two cards of one size hold about what one card of the sum would (minus one more compute buffer + reserve)
    one16 = multigpu.plan(model, 8192, [16 * GIB])
    two8 = multigpu.plan(model, 8192, [8 * GIB, 8 * GIB])
    check(0 <= two8["n_cpu_moe"] - one16["n_cpu_moe"] <= 8, f"2 x 8 GiB: N {two8['n_cpu_moe']} vs one 16 GiB card {one16['n_cpu_moe']} (the second card pays its own buffers)")

    # not enough memory for the rest of the model: all experts on the CPU, no split
    tiny = multigpu.plan(model, 8192, [1 * GIB, 1 * GIB])
    check(tiny["n_cpu_moe"] == L and tiny["tensor_split"] == "", "1 + 1 GiB: all experts stay on the CPU, no -ts")

    # LAUNCHER-1303/1236 critic: cut_block=False (--exact, MOE_CACHE_GPU_CHUNKS=0) keeps the first card's full block room below 32k = the old plan (block share 1 at every context)
    keep_share = gguf_plan.block_weight_share
    pairs = ((8, 8), (8, 4), (16, 8), (6, 6), (12, 6))
    try:
        gguf_plan.block_weight_share = lambda ctx: 1.0
        olds = {(c, p): multigpu.plan(model, c, [p[0] * GIB, p[1] * GIB]) for c in (4096, 8192) for p in pairs}
    finally:
        gguf_plan.block_weight_share = keep_share
    offbad, cut_differs = [], False
    for (c, p), o in olds.items():
        x = multigpu.plan(model, c, [p[0] * GIB, p[1] * GIB], cut_block=False)
        if (x["n_cpu_moe"], x["ub"], x["tensor_split"], x["per_card_gib"]) != (o["n_cpu_moe"], o["ub"], o["tensor_split"], o["per_card_gib"]):
            offbad.append((c, p))
        cut_differs |= multigpu.plan(model, c, [p[0] * GIB, p[1] * GIB])["n_cpu_moe"] < o["n_cpu_moe"]
    check(not offbad, f"cut_block=False at 4k/8k: the old multi-GPU plan (full block room on the first card) ({offbad or 'all equal'})")
    check(cut_differs, "the switch matters: with the cut (default) some 4k/8k pair keeps fewer expert layers on the CPU")
    la = multigpu.launch_args([{"dev": "CUDA0", "free_mib": 8192}, {"dev": "CUDA1", "free_mib": 8192}], model, 4096, cut_block=False)
    check(la["n_cpu_moe"] == olds[(4096, (8, 8))]["n_cpu_moe"], "launch_args passes cut_block through")
    src = launcher_src.read_launcher_src()
    check('kw["cut_block"] = block_cut_on(a)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the first card' in src, "the launcher's --multi-gpu path uses the one-card switch (block_cut_on)")

    # a dense model (no experts) is not this planner's job
    check(multigpu.plan(model, 8192, [8 * GIB], layout={"n_layers": 0, "expert_bytes_per_layer": 0, "other_bytes": 1e9}) is None, "dense model: None (llama-fit-params / --fit)")

# MG2: llama-fit-params output against the plan (fake tool text; the real tool prints 'DEVICE model context compute' in MiB)
txt = "CUDA0 9000 1500 1300 \nCUDA1 5000 800 900 \nHost 68651 0 222 \nnoise 1 2\n"
check(multigpu.parse_fit_print(txt) == {"CUDA0": (9000, 1500, 1300), "CUDA1": (5000, 800, 900)}, "fit-print: two cards parsed, Host and noise skipped")
cards2 = [{"dev": "CUDA0", "free_mib": 14000}, {"dev": "CUDA1", "free_mib": 6900}]
r = multigpu.fit_check("x", "m.gguf", 8192, 1024, ["--device", "CUDA0,CUDA1", "-ts", "20,21"], 12, cards2, runner=lambda cmd: txt)
check(r and r["rows"] == [("CUDA0", 11800, 14000), ("CUDA1", 6700, 6900)] and r["over"] == ["CUDA1"], "fit_check: CUDA1 projected 6700 of 6900 MiB leaves under 256 MiB -> over")
check(multigpu.fit_check("x", "m.gguf", 8192, 1024, [], 0, cards2, runner=lambda cmd: "junk") is None, "fit_check: no figures -> None (the plan stands)")
def boom(cmd): raise OSError("no tool")
check(multigpu.fit_check("x", "m.gguf", 8192, 1024, [], 0, cards2, runner=boom) is None, "fit_check: tool error -> None")
cmdseen = []
multigpu.fit_check("x", "m.gguf", 8192, 2048, ["--device", "A,B", "-ts", "1,2"], 7, cards2, kv_q8=True, runner=lambda c: cmdseen.append(c) or "")
check("-ts" in cmdseen[0] and "--n-cpu-moe" in cmdseen[0] and cmdseen[0][cmdseen[0].index("--n-cpu-moe") + 1] == "7" and "-ctk" in cmdseen[0], "fit_check: the plan's own flags are passed")

# LAUNCHER-813: the MTP draft (or a draft model) is kept on the card that holds the last slot
LAY = {"n_layers": 10, "expert_bytes_per_layer": 1 * GIB, "other_bytes": 1 * GIB, "cpu_only_bytes": 0}
def split_layout(lay, loaded=False):
    return multigpu.plan("x.gguf", 8192, [8 * GIB, 8 * GIB], layout=lay, kv=0, compute_mib=400,
                         draft_mib=0, mtp_head_loaded=loaded)

sparse = dict(LAY, expert_bytes_by_layer={i: GIB for i in range(2, 10)})
with_head = dict(sparse, n_layers=11, mtp_blocks=1, other_bytes=2 * GIB, mtp_other_bytes=GIB,
                 expert_bytes_by_layer={i: GIB for i in range(2, 11)})
check(split_layout(with_head) == split_layout(sparse), "an unloaded MTP head uses no split slots or weights")
check(sum(split_layout(sparse)["per_card_gib"]) == 9, "dense prefix layers consume no expert bytes")
check(sum(map(int, split_layout(with_head, True)["tensor_split"].split(","))) == 12, "a loaded head keeps its slot")
p0 = multigpu.plan("x.gguf", 8192, [6 * GIB, 6 * GIB], layout=LAY, kv=0, compute_mib=400, draft_mib=0)
pd = multigpu.plan("x.gguf", 8192, [6 * GIB, 6 * GIB], layout=LAY, kv=0, compute_mib=400, draft_mib=2048)
check(p0 and pd and pd["n_cpu_moe"] > p0["n_cpu_moe"] and "draft memory on the last card" in pd["why"][0], f"two cards: a 2 GiB draft costs expert layers ({p0['n_cpu_moe']} -> {pd['n_cpu_moe']}) and is named ({pd['why'][0]})")
counts = [int(x) for x in pd["tensor_split"].split(",")]
check(counts[-1] > 0 and pd["per_card_gib"][-1] <= 6, f"the draft sits on the last card used, inside its memory ({pd['per_card_gib']})")
check(multigpu.fill_with_draft(4, 0, 0.1 * GIB, 1 * GIB, [10 * GIB, 1 * GIB], 0.5 * GIB) == multigpu.fill_with_draft(4, 0, 0.1 * GIB, 1 * GIB, [10 * GIB, 1 * GIB], 0.5 * GIB)
      and max(i for i, c in enumerate(multigpu.fill_with_draft(4, 0, 0.1 * GIB, 1 * GIB, [10 * GIB, 1 * GIB], 0.5 * GIB)) if c) in (0, 1), "fill_with_draft gives a fill whose last used card holds the draft")
check(multigpu.fill_with_draft(2, 0, 0.1 * GIB, 1 * GIB, [1.5 * GIB, 1.5 * GIB], 2 * GIB) is None, "no card can take the draft: no fill (the planner then moves experts to the CPU)")

# MULTIGPU-1699 P1: leave out a card the bandwidth model says slows decode (spec-sheet bandwidth; a model, not measured)
QLAY = {"n_layers": 40, "expert_bytes_per_layer": 277715353.6, "other_bytes": 2091551232, "cpu_only_bytes": 417177600}      # Qwen3.6-35B-A3B UD-IQ3_XXS header numbers
QKW = dict(layout=QLAY, kv=2 * GIB, compute_mib=600)
def cards_of(*spec):
    return [{"dev": f"Vulkan{i}", "name": n, "free_mib": int(f * 1024)} for i, (n, f) in enumerate(spec)]
chk_bw = multigpu.spec_bandwidth
check(chk_bw("NVIDIA GeForce RTX 4070 Ti SUPER") == 672 and chk_bw("NVIDIA GeForce RTX 4070") == 504 and chk_bw("AMD Radeon RX 9070 XT") == 640 and chk_bw("AMD Radeon RX 6600 XT") == 256,
      "spec table: the longest pattern wins (4070 Ti SUPER 672, 4070 504, 9070 XT 640, 6600 XT 256)")
check(chk_bw("NVIDIA GeForce RTX 4060 Laptop GPU") is None and chk_bw("RTX A") is None and chk_bw("AMD Radeon(TM) Graphics") is None, "spec table: laptop / unlisted / iGPU names are unknown (None)")
for nm, spec, kept_n in (("9070 XT + 6600 (one much slower card)", (("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4)), 1),
                         ("4070 + 3060 (same class)", (("NVIDIA GeForce RTX 4070", 11.2), ("NVIDIA GeForce RTX 3060", 11.2)), 2),
                         ("3090 + 3060", (("NVIDIA GeForce RTX 3090", 23.0), ("NVIDIA GeForce RTX 3060", 11.2)), 2),
                         ("4070 Super + 4060 (8 GiB): dropping the 4060 is -3.9 % at 50 GB/s CPU and +7.1 % at 80 (critic 45e23a56 F1), so it stays", (("NVIDIA GeForce RTX 4070 SUPER", 11.2), ("NVIDIA GeForce RTX 4060", 7.4)), 2)):
    cs = cards_of(*spec)
    kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, active=8 / 256)
    check(len(kept) == kept_n and note, f"pick_cards {nm}: {len(kept)} card(s) kept ({note[:70]}...)")
    if kept_n == len(cs):
        base = multigpu.plan("x.gguf", 65536, [c["free_mib"] * 2**20 for c in cs], **QKW)
        check(p["tensor_split"] == base["tensor_split"] and p["n_cpu_moe"] == base["n_cpu_moe"], f"{nm}: all kept = today's plan exactly (-ts {p['tensor_split']}, N {p['n_cpu_moe']})")
# slow card dropped: the kept plan is the one-card plan of the kept card and is modelled faster than the two-card plan
cs = cards_of(("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4))
kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, active=8 / 256)
two = multigpu.plan("x.gguf", 65536, [c["free_mib"] * 2**20 for c in cs], **QKW)
t2 = multigpu.decode_seconds(two, [640, 224], active=8 / 256)
t1 = multigpu.decode_seconds(p, [640], active=8 / 256)
check(kept[0]["name"].endswith("9070 XT") and t1 < t2 * 0.99, f"slow card left out: modelled {t1 * 1e3:.2f} ms vs {t2 * 1e3:.2f} ms per token with both")
# unknown bandwidth, drop off, one card: today's answer
kept, p, note = multigpu.pick_cards(cards_of(("NVIDIA RTX A", 15.0), ("AMD Radeon RX 6600", 7.4)), "x.gguf", 65536, QKW, active=8 / 256)
check(len(kept) == 2 and "no bandwidth for NVIDIA RTX A" in note, "unknown card: all cards, the note names it")
kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, drop=False, active=8 / 256)
check(len(kept) == 2 and note is None and p["tensor_split"] == two["tensor_split"], "drop off (--exact / --no-mg-drop): today's plan, no note")
kept, p, note = multigpu.pick_cards(cs, "x.gguf", 65536, QKW, active=None)
check(len(kept) == 2 and "ordered by free memory" in note, "no expert share (unreadable header): all cards")
check(multigpu.decode_seconds(two, [640, 0], active=8 / 256) is None and multigpu.decode_seconds(two, [640, 224], active=None) is None, "decode_seconds gives None, not a guess, without bandwidth or expert share")
# no drop for equal cards at any size; a 3 % margin keeps near-ties
eq = cards_of(("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 9070 XT", 15.0))
kept, p, note = multigpu.pick_cards(eq, "x.gguf", 65536, QKW, active=8 / 256)
check(len(kept) == 2, "two equal cards: both kept")

# critic 45e23a56 F1: the sign of a drop depends on the assumed CPU path: 4070 Super + 4060 loses at 40 GB/s, 9070 XT + 6600 gains at both
for nm, spec, sign in (("4070 Super + 4060", (("NVIDIA GeForce RTX 4070 SUPER", 11.2), ("NVIDIA GeForce RTX 4060", 7.4)), "mixed"), ("9070 XT + 6600", (("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4)), "gain")):
    cs2 = cards_of(*spec)
    bw2 = [multigpu.spec_bandwidth(c["name"]) for c in cs2]
    full2 = multigpu.plan("x.gguf", 65536, [c["free_mib"] * 2**20 for c in cs2], **QKW)
    one2 = multigpu.plan("x.gguf", 65536, [cs2[0]["free_mib"] * 2**20], **QKW)
    gs = [1 - multigpu.decode_seconds(one2, bw2[:1], cpu_bw=cb, active=8 / 256) / multigpu.decode_seconds(full2, bw2, cpu_bw=cb, active=8 / 256) for cb in (40.0, 80.0)]
    check((min(gs) < 0.03) if sign == "mixed" else (min(gs) >= 0.03), f"{nm}: modelled gain of dropping the second card at 40 / 80 GB/s CPU = {gs[0] * 100:.1f} % / {gs[1] * 100:.1f} % ({'not' if sign == 'mixed' else ''} at least 3 % at both)")
kept2, p2, note2 = multigpu.pick_cards(cards_of(("AMD Radeon RX 9070 XT", 15.0), ("AMD Radeon RX 6600", 7.4)), "x.gguf", 65536, QKW, active=8 / 256)
check("prefill not modelled" in note2 and "more expert layers stay on the CPU" in note2, "the drop line says decode only, prefill not modelled, and how many expert layers move to the CPU")

if fails:
    print(f"\n{len(fails)} FAILED")
    sys.exit(1)
print("\nall ok")
# ==== end: multigpu_test ====
# ==== case: launch_test ====
#!/usr/bin/env python3
"""njae launch (bin/moe_cache_launch.py): the guided start's decisions on a fake machine, with fake pick output and answers piped in.
No model, no llama-server, no network, nothing downloaded or started: Deps is replaced by a fake that records what would have run.
   python3 tests/launch_test.py"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-launch-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(TMP, "home")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_launch as L  # noqa: E402
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GIB = 2**30
MODEL = os.path.join(TMP, "models", "big.gguf")
os.makedirs(os.path.dirname(MODEL)); open(MODEL, "wb").write(b"x")

def rec(id_, name, size_gb, local=None, ctx=65536, use="agents", measured=None, fits=True, warns=()):
    return {"id": id_, "name": name, "use": use, "size": size_gb * 1e9, "ctx": ctx, "args": ["--ctx", str(ctx)], "engine": "stock llama.cpp (fits in RAM)",
            "measured": measured or "untested on this class of machine", "untested": not measured, "key": [("decode", "42 tok/s")] if measured else [],
            "why": [f"{name} fits"], "warnings": list(warns), "alternatives": [], "memory": {}, "local": local, "fits_disk": fits, "disk_missing": 0 if fits else 30e9,
            "download": None if local or not fits else {"size": size_gb * 1e9, "source": "https://huggingface.co/x/y", "folder": os.path.join(TMP, "dl"),
                                                        "steps": ["hf download x/y --include \"y.gguf\" --local-dir \"" + os.path.join(TMP, "dl") + "\""], "command": "hf download x/y"}}

class FakeProc:
    def __init__(self, cmd, dies=False):
        self.cmd, self.returncode, self.dies, self.waited = cmd, None, dies, False
        if dies: self.returncode = 3
    def poll(self): return self.returncode
    def wait(self, timeout=None): self.waited = True; self.returncode = 0; return 0
    def terminate(self): pass

class Fake(L.Deps):
    def __init__(self, answers=(), llama="/kit/llama/llama-server", local_first=False, agents=("opencode", "claude"), hf=True, dies=False, up_after=2):
        super().__init__()
        self.lines, self.answers, self.asked, self.started, self.connected, self.downloaded = [], list(answers), [], [], [], []
        self.llama_path, self.agents, self.hf, self.dies, self.up_after, self.polls = llama, agents, hf, dies, up_after, 0
        self.recs = [rec("bolt", "Alpha 35B", 22, local=MODEL if local_first else None, measured="decode 42 tok/s"), rec("qwen3.6-35b", "Beta 20B", 12, local=MODEL + ".b"), rec("flash-next-q2_0", "Gamma 8B", 5)]
        self.say = self.lines.append
        self.ask_fn = self._ask
    def _ask(self, q, default=""):
        self.asked.append(q)
        a = self.answers.pop(0) if self.answers else ""
        return a.strip().lower() or default
    def llama(self): return {"path": self.llama_path, "source": "test"}
    def machine(self, dirs, lp):
        return {"os": "test", "ram_total": 32 * GIB, "ram_cap": 28 * GIB, "gpu": "Test GPU", "vram": 8 * GIB, "disk_path": "/models", "disk_free": 300e9,
                "disk_kind": "SSD", "avx2": True, "avx512": False, "llama_build": 12064, "local": {}}
    def recommend(self, spec, use, model=None):
        r = next((x for x in self.recs if model in (None, x["id"])), self.recs[0])
        r = dict(r, use=use); r["alternatives"] = [{"id": "qwen3.6-35b", "name": "Beta 20B", "why": "smaller, already here"}, {"id": "flash-next-q2_0", "name": "Gamma 8B", "why": "smallest"}] if model is None else []
        return r
    def find_local(self, dirs): return {"bolt": MODEL}
    def which(self, n): return ("/bin/" + n) if (n == "hf" and self.hf) or n in self.agents else None
    def download(self, r): self.downloaded.append(r["id"]); return 0
    verify_err = None
    def verify(self, r, say): self.verified = getattr(self, "verified", []) + [r["id"]]; return self.verify_err
    def start(self, cmd): self.started.append(cmd); self.proc = FakeProc(cmd, self.dies); return self.proc
    def up(self, url, on_demand): self.polls += 1; return self.polls > self.up_after
    served = None
    def served_model(self, url): return self.served or os.path.basename(self.started[-1][3])       # the model the fake child was started with
    def connect(self, argv): self.connected.append(argv)
    def sleep(self, s): pass
    def text(self): return "\n".join(self.lines)

def run(fake, *argv):
    return L.launch(list(argv), fake)

# ---- 1. an interactive walk-through: agents, the 2nd model (already here), start the server, connect opencode but not claude ----
f = Fake(answers=["2", "2", "1", "y", "n"])
rc = run(f)
t = f.text()
check(rc == 0, "interactive walk-through ends 0")
check("RAM:" in t and "Test GPU" in t and "8.0 GiB" in t and "llama-server:  /kit/llama/llama-server" in t, "step 1 shows RAM, GPU/VRAM and the llama-server")
check(t.index("1) Alpha") < t.index("2) Beta") < t.index("3) Gamma"), "step 2 lists up to three models")
check("tok/s" not in t and "speed: figures follow in a later release" in t, "no speed figure in 0.3.9: the launch walk-through says they follow in a later release")
check("on this PC: no (download 22.0 GB" in t and "on this PC: yes" in t, "each model says whether it is already downloaded")
check(len(f.started) == 1 and f.started[0][2:4] == ["server", MODEL + ".b"] and "--agent" in f.started[0] and "65536" in f.started[0], f"it started the server for the chosen model in agent mode ({f.started[0][2:] if f.started else None})")
check(f.downloaded == [], "nothing was downloaded (the chosen model was here)")
check(f.connected == [["opencode", "--url", "http://127.0.0.1:8080", "--write"]], f"only the agent answered 'y' was connected ({f.connected})")
check(f.proc.waited, "it stays in the foreground until the server ends")
print("\n----- sample transcript (interactive, answers: 2, 2, 1, y, n) -----"); print(t); print("----- end of sample -----\n")

# ---- 2. a model that is not here: no download without an explicit yes ----
f = Fake(answers=["", "1", "", "n"])             # use=chat, model 1 (needs download), answer n
rc = run(f, "--start", "no")
check(rc == 2 and f.downloaded == [] and "Not downloaded" in f.text() and "hf download x/y" in f.text(), "download refused: the exact command is printed, nothing downloaded")
f = Fake(answers=["", "1", "y", "", ""])
rc = run(f)
check(f.downloaded == ["bolt"] and rc == 0 and f.started and f.started[0][3] == MODEL, "download only after 'y', then the downloaded file is started")
f = Fake()
rc = run(f, "--yes", "--use", "agents")
check(rc == 0 and f.downloaded == [] and f.started and f.started[0][3] == MODEL + ".b", "--yes alone never downloads; it takes the model that is already here")
f = Fake()
rc = run(f, "--yes", "--model", "bolt")
check(rc == 2 and f.downloaded == [] and f.started == [] and "--download" in f.text(), "--yes --model <not here>: prints the command, mentions --download, downloads nothing")
f = Fake()
rc = run(f, "--yes", "--model", "bolt", "--download")
check(rc == 0 and f.downloaded == ["bolt"] and f.started, "--download is the explicit yes")
_nh = L.needs_hf
L.needs_hf = lambda r: True           # a catalogue row without sha256 + bytes still goes through `hf`
f = Fake(hf=False, answers=["", "1", "y"])
rc = run(f)
check(rc == 2 and f.downloaded == [] and "pip install -U huggingface_hub" in f.text(), "no hf tool (row fetched by `hf`): says how to get it, downloads nothing")
L.needs_hf = _nh
f = Fake(hf=False, answers=["", "1", "y"])
rc = run(f)
check("pip install -U huggingface_hub" not in f.text() and f.downloaded, "no hf tool, row with sha256 + bytes: our own resumable download runs, `hf` is not asked for (critic m8)")
f = Fake(answers=["", "1"])
f.recs[0]["fits_disk"] = False; f.recs[0]["download"] = None; f.recs[0]["disk_missing"] = 30e9
rc = run(f)
check(rc == 1 and "too little room" in f.text() and f.started == [], "not enough disk: said plainly, nothing started")

# ---- 3. scripts: flags only ----
f = Fake()
rc = run(f, "--yes", "--model", MODEL)
check(rc == 0 and f.asked == [] and f.started[0][2:] [:2] == ["server", MODEL] and "--agent" not in f.started[0] and "32768" in f.started[0], "--yes --model FILE: no question asked, chat server started")
check(f.connected == [], "...and no agent connected without --agent")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
check(rc == 0 and "--agent" in f.started[0] and f.connected == [["opencode", "--url", "http://127.0.0.1:8080", "--write"]], "--agent opencode: agent mode, connects only that one")
f = Fake(agents=("opencode", "claude", "hermes"))
rc = run(f, "--yes", "--model", MODEL, "--agent")
check([c[0] for c in f.connected] == ["hermes", "opencode"] and "launch claude" in f.text(), f"bare --agent: every agent found except claude, which gets no config file (AGENTS-865) ({[c[0] for c in f.connected]})")
class FakeBadConnect(Fake):       # audit row 28: a connect that fails with a write error (not SystemExit) is a message, not a traceback
    def connect(self, argv): raise PermissionError("config is read-only")
f = FakeBadConnect(agents=("opencode",))
try:
    rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode"); err = None
except Exception as e:
    rc, err = None, e
check(err is None and rc == 0 and "could not connect opencode: config is read-only" in f.text(), f"a connect that raises OSError: said, the launch goes on ({err!r}, rc {rc})")
f = Fake(agents=())
rc = run(f, "--yes", "--model", MODEL, "--agent", "claude")
check(rc == 0 and f.connected == [] and "not installed" in f.text(), "--agent NAME that is not installed: said, skipped")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "on-demand", "--port", "9090", "--use", "agents")
check(f.started[0][2:] == ["on-demand", MODEL, "--port", "9090", "--ctx", "65536", "--agent"], f"--start on-demand: the listener on the chosen port, with the chosen context and agent mode (AUD-042) ({f.started[0][2:]})")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "on-demand", "--use", "chat")
check("--agent" not in f.started[0] and "32768" in f.started[0], "on-demand for plain chat: no --agent, the chat context")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--dry-run")
check(rc == 0 and f.started == [] and "nothing was started" in f.text(), "--dry-run starts nothing")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "no")
check(rc == 0 and f.started == [], "--start no: prints the commands only")
# LAUNCHER-1222 (4) and (2): --dry-run and --start no reach step 5 and say what it offers; a plain-chat start names the short `launch --agent` line and the connect step
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--dry-run", "--use", "agents")
t = f.text()
check(rc == 0 and "5/5  Coding agents (nothing connected: --dry-run)" in t and "connect opencode|claude --url http://127.0.0.1:8080 --write" in t and f.connected == [],
      "--dry-run shows step 5 with the connect command for the agents found, connects nothing")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "no", "--use", "chat")
t = f.text()
check("5/5" in t and "launch --agent" in t and "stop this server" not in t and "connect opencode|claude" in t, "--start no, plain chat: step 5 names `launch --agent` and the connect step")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--use", "chat")
t = f.text()
check("stop this server and run" in t and "launch --agent" in t and "connect opencode|claude" in t and f.connected == [], "plain chat with agents found: `launch --agent`, then connect is offered")
f = Fake(agents=())
rc = run(f, "--yes", "--model", MODEL, "--dry-run")
check("none of hermes, opencode, claude found" in f.text(), "--dry-run with no agent installed says so in step 5")
# the command word: the installer's command (install.json / .installed) when moe-cache is not on the PATH
import tempfile, json as _json
_saved_here, _saved_which = L.mc.HERE, L.shutil.which
try:
    with tempfile.TemporaryDirectory() as td:
        kit = os.path.join(td, "root", "kit"); os.makedirs(kit)
        shim = os.path.join(td, "root", "bin", "moe-cache.cmd"); os.makedirs(os.path.dirname(shim)); open(shim, "w").close()
        L.mc.HERE = kit
        L.shutil.which = lambda n: None
        check(L.command_word().startswith('"') and "moe_cache.py" in L.command_word(), "no record, not on the PATH: interpreter and file")
        with open(os.path.join(td, "root", "install.json"), "w", encoding="utf-8") as fh:
            _json.dump({"command": shim}, fh)
        check(L.command_word() == shim, f"install.ps1 record (-NoPath): the installed command's full path ({L.command_word()})")
        os.remove(os.path.join(td, "root", "install.json"))
        cur = os.path.join(td, "pre", "current"); os.makedirs(cur); sh2 = os.path.join(td, "b in", "moe-cache"); os.makedirs(os.path.dirname(sh2)); open(sh2, "w").close()
        with open(os.path.join(td, "pre", ".installed"), "w") as fh:
            fh.write(f"version=9\nprefix={td}/pre\ncommand={sh2}\n")
        L.mc.HERE = cur
        check(L.command_word() == f'"{sh2}"', f"install.sh record: the command, quoted when the path has a space ({L.command_word()})")
        L.shutil.which = lambda n: "/usr/bin/moe-cache" if n == "moe-cache" else None
        check(L.command_word() == "moe-cache", "on the PATH: just njae")
finally:
    L.mc.HERE, L.shutil.which = _saved_here, _saved_which

# ---- 3b. the download is checked against models.json (AUD-030) ----
f = Fake(); f.verify_err = "the downloaded file does not match the catalogue: x. Nothing was started."
rc = run(f, "--yes", "--model", "bolt", "--download")
check(rc == 1 and f.downloaded == ["bolt"] and f.started == [] and "does not match" in f.text(), "a download whose checksum is wrong is not started")
f = Fake(); f.verify_err = "bad"
rc = run(f, "--yes", "--model", "bolt", "--download", "--no-verify")
check(rc == 0 and f.started and not getattr(f, "verified", None), "--no-verify skips the check")
f = Fake()
rc = run(f, "--yes", "--model", "bolt", "--download")
check(rc == 0 and f.verified == ["bolt"] and "checksum ok" in f.text(), "a good download is verified, then started")
# the real check, on small files and a fake catalogue entry
import hashlib
D = os.path.join(TMP, "vdl"); os.makedirs(D)
open(os.path.join(D, "a.gguf"), "wb").write(b"hello model")
good = hashlib.sha256(b"hello model").hexdigest()
real = L.Deps()
orig = L.pk.CAT
L.pk.CAT = {"t": {"files": [{"name": "a.gguf", "path": "a.gguf", "bytes": 11, "sha256": good}]}}
lines = []
r_ = {"id": "t", "download": {"folder": D}}
check(real.verify(r_, lines.append) is None, "Deps.verify: a file with the right sha256 passes")
L.pk.CAT = {"t": {"files": [{"name": "a.gguf", "path": "a.gguf", "bytes": 11, "sha256": "0" * 64}]}}
check("do not match" in (real.verify(r_, lines.append) or ""), "Deps.verify: a wrong sha256 is reported")
L.pk.CAT = {"t": {"files": [{"name": "b.gguf", "path": "b.gguf", "bytes": 11, "sha256": good}]}}
check("missing" in (real.verify(r_, lines.append) or ""), "Deps.verify: a missing file is reported")
L.pk.CAT = orig

f = Fake(); rc = run(f, "--yes", "--model", MODEL, "--agent", "claude")
check(f.connected == [] and "launch claude --url http://127.0.0.1:8080" in f.text(), "--agent claude: no settings file written, the key-free `launch claude` line is printed (AGENTS-865, replaces the AUD-083 export lines)")
f = Fake(); rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
check("export ANTHROPIC" not in f.text(), "...and only for Claude Code")

# ---- 3c. waiting for the model (AUD-041) ----
class Wait(Fake):
    def up(self, url, od): return False
f = Wait(); rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode", "--wait", "4")
check(f.connected == [] and "not answering yet" in f.text() and "ready:" not in f.text(), "--wait runs out: no agent is connected to a server that is still loading")
class Ctrl(Fake):
    def up(self, url, od): raise KeyboardInterrupt
f = Ctrl(); f.terminated = False
rc = run(f, "--yes", "--model", MODEL)
check(rc == 130 and "stopped while loading" in f.text() and f.connected == [], "Ctrl+C while loading: no traceback, the server is stopped, exit 130")

class Boom(Fake):
    def up(self, url, od): raise OSError("boom")
f = Boom(); f.terminated = False
rc = run(f, "--yes", "--model", MODEL)
check(rc == 1 and "hit an error while waiting" in f.text() and "OSError" in f.text() and f.proc.waited and f.connected == [], "review 12: an error other than Ctrl+C while loading stops the child (stop_child waits for it) and exits 1, no traceback")
class Sig(Fake):
    def start(self, cmd):
        p = super().start(cmd); p.wait = lambda timeout=None: -2; return p
f = Sig(); rc = run(f, "--yes", "--model", MODEL)
check(rc == 130, f"review 13: a child ended by Ctrl+C (wait() = -2) exits 130, not 254 (got {rc})")
f = Fake(); rc = run(f, "--yes", "--model", MODEL)
check(rc == 0, "review 13: a child that ends 0 still exits 0")

# ---- 3d. LAUNCHER-690: ready needs our own live child and our own model ----
class Squat(Fake):
    def up(self, url, od): return True                  # something answers on the port from the start
f = Squat(); f.dies = True
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
check(rc == 1 and "ready:" not in f.text() and f.connected == [], "our child died but something else answers on the port: not ready, no agent connected")
f = Squat(); f.served = "some-other-model.gguf"
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode", "--wait", "4")
check("ready:" not in f.text() and f.connected == [] and "some-other-model.gguf" in f.text() and "another server may hold the port" in f.text(), "another model answers: not ready, and the message names it")
f = Fake(); f.served = os.path.basename(MODEL).replace(".gguf", "-00001-of-00003.gguf")
rc = run(f, "--yes", "--model", MODEL)
check("ready:" in f.text(), "our own model (first shard name of a split file) answers: ready")
f = Fake(); rc = run(f, "--yes", "--model", MODEL)
check("ready:" in f.text(), "our child alive and our model: ready, as before")
# agent mode starts the server with --alias (default_alias: the file name; an Ollama blob: its tag), so that is the name /v1/models reports
f = Fake(); f.served = "my-agent-alias"; _da = L.mc.default_alias; L.mc.default_alias = lambda p: "my-agent-alias"
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
L.mc.default_alias = _da
check("ready:" in f.text() and f.connected, f"the server reports its alias (agent mode): ready ({f.text()[-160:]!r})")
_blob = os.path.join(TMP, "models", "sha256-" + "a" * 64); open(_blob, "wb").write(b"x")
f = Fake(); f.served = "qwen3.6-35b-a3b"; L.mc.default_alias = lambda p: "qwen3.6-35b-a3b"
rc = run(f, "--yes", "--model", _blob, "--agent", "opencode")
L.mc.default_alias = _da
check("ready:" in f.text(), "an Ollama blob (sha256-... file name) served under its tag: ready")
f = Fake(); f.served = "unrelated-alias"
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode", "--wait", "4")
check("ready:" not in f.text(), "an alias that is not ours: still not ready")

# ---- 4. things that go wrong ----
f = Fake(llama=None)
rc = run(f, "--yes", "--model", MODEL)
check(rc == 1 and f.started == [] and "NOT FOUND" in f.text() and "LLAMA_SERVER" in f.text(), "no llama-server: stops at step 1 with the way out")
f = Fake(dies=True)
rc = run(f, "--yes", "--model", MODEL)
check(rc == 1 and "exit code 3" in f.text() and "doctor" in f.text(), "the server dies while loading: exit code and `doctor` are named")
f = Fake()
rc = run(f, "--yes", "--model", os.path.join(TMP, "nope.gguf"))
check(rc == 1 and f.started == [], "--model FILE that does not exist: stops")
f = Fake()
rc = run(f, "--yes", "--model", "no-such-candidate")
check(rc == 1 and f.started == [], "--model NAME that is unknown: stops and lists the names")
f = Fake(answers=[])            # EOF on every question: the defaults
rc = run(f)
check(rc == 2 or rc == 0, "closed input takes the defaults and never downloads")
check(f.downloaded == [], "...no download on EOF")

# ---- 5. the real command line ----
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "launch", "--help"], capture_output=True, text=True, timeout=60)
check(r.returncode == 0 and "--yes" in r.stdout and "--agent" in r.stdout and "--download" in r.stdout, "`njae launch --help` lists the flags")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py")], capture_output=True, text=True, timeout=60)
check("launch" in (r.stdout + r.stderr), "the command overview names launch")
env = dict(os.environ, LLAMA_SERVER=os.path.join(TMP, "no-such"))
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "launch", "--yes", "--model", MODEL, "--dry-run"], capture_output=True, text=True, timeout=120, env=env, stdin=subprocess.DEVNULL)
check(r.returncode in (0, 1) and "This PC" in r.stdout, f"the real command runs on this machine without crashing (exit {r.returncode})")

print("FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: launch_test ====
# ==== case: real_room_test ====
#!/usr/bin/env python3
"""LAUNCHER-1131 second half (audit ranks 4 and 5): paging detector, learned ceiling, "every load is a measurement" (planner/real_room.py). Fake counters and recorded log lines, no server.
   python3 tests/real_room_test.py"""
import json, os, struct, sys, tempfile, time, types
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-realroom-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"       # LAUNCHER-1131 is opt-in (owner 2026-11-25): the tests below run with it on; the default-off check is after the F4 block
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc   # noqa: E402
import gguf_plan as gp   # noqa: E402
import real_room as rr   # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def make_dense(path, n_layers=24, d=2048):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 131072)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

def line(pid, kind, mib):
    return f"\\\\pc\\gpu process memory(pid_{pid}_luid_0x0_0x1_phys_0)\\{kind} usage|{mib * 1048576}"

# --- the ceiling store ---
d = os.path.join(TMP, "store")
check(rr.room_ceiling(d, "GPU A") is None, "store: nothing learned -> no ceiling")
check(rr.room_learn(d, "GPU A", 13300, 100, now=1000) is False and rr.room_ceiling(d, "GPU A", now=1000) is None, "learn: shared 100 MiB is not paging")
check(rr.room_learn(d, "GPU A", 13200, 1700, now=1000) is True and rr.room_ceiling(d, "GPU A", now=1001) == 13200, "learn: shared 1700 MiB is paging, the dedicated figure becomes the ceiling")
check(rr.room_ceiling(d, "GPU B", now=1001) is None and rr.room_ceiling(d, "GPU A", now=1000 + rr.ROOM_KEEP_S + 5) is None, "the ceiling belongs to its GPU and expires after 30 days")
rr.room_learn(d, "GPU A", 13300, 0, now=2000)
check(rr.room_ceiling(d, "GPU A", now=2001) == 13200, "a start without paging inside the ceiling keeps it")
rr.room_learn(d, "GPU A", 14000, 0, now=3000)
check(rr.room_ceiling(d, "GPU A", now=3001) is None, "no paging with more dedicated memory than the ceiling: it goes")
d2 = os.path.join(TMP, "store2")
check(rr.room_learn(d2, "GPU S", 9000, 400, now=1000, room_mib=13300) is False and rr.room_ceiling(d2, "GPU S", now=1001) is None, "shared 400 MiB with dedicated far below the room is staging: no ceiling")
rr.room_learn(d2, "GPU S", 13200, 1700, now=1000, room_mib=13300)
check(rr.room_ceiling(d2, "GPU S", now=1001) == 13200, "paging with dedicated near the room counts")
rr.room_learn(d2, "GPU S", 11000, 0, now=2000, room_mib=15000)
check(rr.room_ceiling(d2, "GPU S", now=2001) is None, "a pre-load room clearly above the ceiling: the ceiling goes")
open(os.path.join(d, "gpu_room.json"), "w").write("not json")
dp = os.path.join(TMP, "pinned_1744")
check(rr.room_learn(dp, "GPU P", 13200, 663, now=1000, room_mib=13505) is True, "LAUNCHER-1744 F3: before, the PC's 663 MiB of pinned host buffers alone read as paging")
dp2 = os.path.join(TMP, "pinned_1744b")
check(rr.room_learn(dp2, "GPU P", 13200, 663, now=1000, room_mib=13505, pinned_mib=663.0) is False and rr.room_ceiling(dp2, "GPU P", now=1001) is None, "LAUNCHER-1744 F3: with the pinned sizes known they are subtracted: no paging, no ceiling")
check(rr.room_learn(dp2, "GPU P", 13200, 1100, now=1000, room_mib=13505, pinned_mib=663.0) is True, "LAUNCHER-1744 F3: 437 MiB beyond the pinned buffers is still paging")
said_p = []
rd = iter(["\\GPU Process Memory(pid_5_luid_0x0_0x1_phys_0)\\Dedicated Usage|13841203200;\\GPU Process Memory(pid_5_luid_0x0_0x1_phys_0)\\Shared Usage|1153433600"] * 3)
kp = [0]
rr.watch_room(5, "GPU Q", os.path.join(TMP, "q"), said_p.append, lambda: (kp.__setitem__(0, kp[0] + 1) or kp[0] < 8), lambda: True, sampler=lambda pid: next(rd, ""), sleep=lambda s: None,
              room_mib=13505, pinned=lambda: 663.0)
check(any("paging" in m and "437 MiB" in m for m in said_p), f"LAUNCHER-1744 F3: the paging line names the MiB beyond the pinned buffers ({said_p[:1]})")
check(rr.room_ceiling(d, "GPU A") is None and rr.room_learn(d, "GPU A", 13000, 900) is True and rr.room_ceiling(d, "GPU A") == 13000, "a damaged store file is ignored and replaced")

# --- the watcher ---
said = []
reads = iter([line(7, "dedicated", 13100) + ";" + line(7, "shared", 90), line(7, "dedicated", 13200) + ";" + line(7, "shared", 1800), line(7, "dedicated", 13200) + ";" + line(7, "shared", 1900)])
got, n = [], [0]
def alive():
    n[0] += 1
    return n[0] < 40
rr.watch_room(7, "GPU W", os.path.join(TMP, "w"), said.append, alive, lambda: True, sampler=lambda pid: next(reads, ""), sleep=lambda s: None, on_reading=lambda ded, sha: got.append((ded, sha)))
check(len(said) == 1 and said[0].startswith("njae: warning:") and "paging" in said[0] and "1800 MiB" in said[0], f"watcher: one warning when paging starts, none for the clean first reading ({len(said)})")
check(rr.room_ceiling(os.path.join(TMP, "w"), "GPU W") == 13200 and got[0] == (13100.0, 90.0), "watcher: ceiling = dedicated of the first paging reading; on_reading gets the first reading")
said2, ev, n2 = [], [], [0]
def alive3():
    n2[0] += 1
    return n2[0] < 30
rr.watch_room(8, "GPU X", os.path.join(TMP, "x"), said2.append, alive3, lambda: True, sampler=lambda pid: (ev.append(1) or ""), sleep=lambda s: None)
check(len(said2) == 1 and "paging watch" in said2[0] and len(ev) == 3, f"watcher: gives up after 3 readings without a counter, and says so ({len(ev)})")
said2.clear()
k = [0]
rr.watch_room(9, "GPU Y", os.path.join(TMP, "y"), said2.append, lambda: (k.__setitem__(0, k[0] + 1) or k[0] < 4), lambda: False, sampler=lambda pid: 1 / 0, sleep=lambda s: None)
check(not said2, "watcher: nothing is read before the server is ready")

# --- the load measurement ---
REAL = """0.02.329.072 I load_tensors: offloaded 65/65 layers to GPU
0.02.329.080 I load_tensors:        Vulkan0 model buffer size =     0.00 MiB
0.02.329.081 I load_tensors:    Vulkan_Host model buffer size =     0.00 MiB
0.05.100.080 I load_tensors:      Vulkan0 model buffer size = 11500.25 MiB
0.05.100.081 I load_tensors:   CPU_Mapped model buffer size =   500.00 MiB
0.05.200.552 I llama_context:  Vulkan_Host  output buffer size =     0.95 MiB
0.05.200.691 I llama_kv_cache:    Vulkan0 KV buffer size =  1024.00 MiB
0.05.200.699 I llama_kv_cache: size = 1024.00 MiB ( 65536 cells,  16 layers,  1/1 seqs), K (q4_0):  512.00 MiB, V (q4_0):  512.00 MiB
0.05.200.710 I llama_memory_recurrent:    Vulkan0 RS buffer size =   149.62 MiB
0.05.333.547 I sched_reserve:    Vulkan0 compute buffer size =   801.50 MiB
0.05.333.548 I sched_reserve: Vulkan_Host compute buffer size =    30.01 MiB""".splitlines()
b = rr.parse_load_buffers(REAL)
check(b["gpu"] == {"model": 11500.25, "kv": 1024.0, "rs": 149.62, "compute": 801.5} and abs(b["cpu"]["model"] - 500.0) < 1e-6 and b["offloaded"] == (65, 65),
      f"parse: the last line per device and kind wins (the zero-size planning pass is dropped); host buffers are CPU ({b})")
check(rr.parse_load_buffers(["nothing here"]) is None, "parse: no buffer line -> None")
mdl = os.path.join(TMP, "dense-7b-Q4.gguf"); make_dense(mdl)
cmd = ["no-such-llama-server", "-m", mdl, "-c", "65536", "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512", "-np", "1", "--port", "8080"]
check(rr.cmd_facts(cmd) == (mdl, 65536, "q4_0", "q4_0", 512, 1) and rr.cmd_facts(["x"]) is None and rr.cmd_facts(["-m", "a", "-c", "1024"])[2:4] == ("f16", "f16"),
      "cmd_facts: model, ctx, KV types (f16 default), ub, np")
# main 12-19 N1: the slots the server really ran: 4 when -np is not given (or -1), else LLAMA_ARG_N_PARALLEL
_np_env = os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
try:
    n_def = rr.cmd_facts(["x", "-m", "m.gguf"])[5]; n_auto = rr.cmd_facts(["x", "-m", "m.gguf", "-np", "-1"])[5]
    os.environ["LLAMA_ARG_N_PARALLEL"] = "2"
    n_env = rr.cmd_facts(["x", "-m", "m.gguf"])[5]; n_flag = rr.cmd_facts(["x", "-m", "m.gguf", "-np", "3"])[5]
finally:
    os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
    if _np_env is not None:
        os.environ["LLAMA_ARG_N_PARALLEL"] = _np_env
check((n_def, n_auto, n_env, n_flag) == (4, 4, 2, 3), f"N1 cmd_facts np: default 4, -np -1 = 4, LLAMA_ARG_N_PARALLEL 2, the flag wins ({n_def}, {n_auto}, {n_env}, {n_flag})")
# main 12-19 N4: a version-1 record is not used, and that is said once
d4 = os.path.join(TMP, "v1note"); os.makedirs(d4, exist_ok=True)
old = rr._measure_file(d4, rr.measure_key(mdl, 4096, "f16", "f16", "GPU X", version=1))
os.makedirs(os.path.dirname(old), exist_ok=True)
json.dump({"version": 1, "t": time.time(), "model_mib": 100.0}, open(old, "w"))
import io as _io, contextlib as _cl
_e = _io.StringIO()
del rr._OLD_NOTE_SAID[:]
with _cl.redirect_stderr(_e):
    g1 = rr.measure_load(d4, mdl, 4096, "f16", "f16", "GPU X"); g2 = rr.measure_load(d4, mdl, 4096, "f16", "f16", "GPU X")
check(g1 is None and g2 is None and _e.getvalue().count("older njae (version 1) is not used") == 1,
      f"N4: a version-1 measurement is not used and the note is printed once ({_e.getvalue()!r})")
cd = os.path.join(TMP, "meas")
key = rr.measure_save(cd, cmd, "Vulkan0 GPU", b, 13100, 80, now=5000)
m = rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=5001)
check(key and m and m["model_mib"] == 11500.25 and m["dedicated_mib"] == 13100 and m["shared_mib"] == 80 and m["compute_mib"] > 800, "measure: saved and read back for the exact plan")
check(rr.measure_load(cd, mdl, 65536, "q8_0", "q8_0", "Vulkan0 GPU", now=5001) is None and rr.measure_load(cd, mdl, 32768, "q4_0", "q4_0", "Vulkan0 GPU", now=5001) is None
      and rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Other GPU", now=5001) is None, "measure: another KV type, context or GPU has none")
check(rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=5000 + rr.MEASURE_KEEP_S + 5) is None, "measure: older than 90 days is dropped")
part = dict(b, offloaded=(40, 65))
check(rr.measure_save(cd, cmd, "Vulkan0 GPU", part) is None and rr.measure_save(cd, ["x"], "d", b) is None, "measure: a partial offload or a missing model says nothing about the all-on-GPU need: not stored")
need, same = rr.measured_need_gib(m, 512)
check(abs(need - (11500.25 + 1024 + 149.62 + 801.5) / 1024) < 1e-9 and same, "measured_need_gib: model + KV + recurrent + compute")
need2, same2 = rr.measured_need_gib(m, 4096, 0.2)
check(not same2 and abs(need2 - (11500.25 + 1024 + 149.62) / 1024 - 0.2) < 1e-9, "measured_need_gib: another ubatch size takes the table's compute figure")
need3, _ = rr.measured_need_gib(dict(m, compute_mib=50.0), None, 0.8)
check(abs(need3 - (11500.25 + 1024 + 149.62) / 1024 - 0.8) < 1e-9, "measured_need_gib: a small measured compute buffer never plans below the table's fixed figure")
exe = os.path.join(TMP, "llama-server-a"); open(exe, "w").write("x" * 10)
exe2 = os.path.join(TMP, "llama-server-b"); open(exe2, "w").write("x" * 99)
cmdx = [exe] + cmd[1:]
rr.measure_save(cd, cmdx, "Vulkan0 GPU", b, now=6000)
check(rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=6001, exe=exe) and rr.measure_load(cd, mdl, 65536, "q4_0", "q4_0", "Vulkan0 GPU", now=6001, exe=exe2) is None,
      "measure: a measurement belongs to its llama-server binary")

# --- the dense fit uses it ---
ctx = 16384
f_tab = gp.dense_gpu_fit(mdl, ctx, 64 * GIB, "q4_0", 0.0, 0.0, 0.20)
f_mea = gp.dense_gpu_fit(mdl, ctx, 64 * GIB, "q4_0", 0.0, 0.0, 0.20, measured_gib=13.0)
check(not f_tab.get("measured") and f_mea["measured"] and abs(f_mea["need_gib"] - 13.0) < 1e-9 and f_mea["fits"] and not gp.dense_gpu_fit(mdl, ctx, 12 * GIB, "q4_0", 0.0, 0.0, 0.20, measured_gib=13.0)["fits"],
      "dense_gpu_fit: measured_gib replaces the table sum")
mc.CACHE_DIR = os.path.join(TMP, "launcher_cache")
mc.REAL_ROOM.clear()
a = types.SimpleNamespace(vram="15.04", room_gib=None, gpu_margin=None)
class M:
    windows = True
    def free_vram_bytes(self): return None
t0 = mc.dense_gpu_fit_pair(a, mdl, ctx, M(), with_q4=True)
check(t0 and not t0[3].get("measured"), "dense_gpu_fit_pair: no GPU known / nothing stored -> the tables")
mc.REAL_ROOM["device"] = "AMD Radeon RX 9070 XT"
cmd2 = ["no-such-llama-server", "-m", mdl, "-c", str(ctx), "-ctk", "q4_0", "-ctv", "q4_0"]
rr.measure_save(mc.CACHE_DIR, cmd2, "AMD Radeon RX 9070 XT", {"gpu": {"model": 9000.0, "kv": 700.0, "rs": 100.0, "compute": 500.0}, "cpu": {}, "offloaded": (24, 24)})
t1 = mc.dense_gpu_fit_pair(a, mdl, ctx, M(), with_q4=True)
check(t1 and t1[3]["measured"] and not t1[1].get("measured") and abs(t1[3]["need_gib"] - (9000 + 700 + 100 + 500) / 1024) < 0.3, f"dense_gpu_fit_pair: the q4_0 rung uses the stored load, the others the tables ({t1[3]['need_gib']:.2f} GiB)")

# --- gpu_stage: the learned ceiling lowers the room ---
class SM:
    windows = True
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    others = 2400
    def gpu_process_text(self): return line(100, "dedicated", self.others) if self.others else ""
def stage(m, **kw):
    a = types.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None, **kw)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    try:
        mc.gpu_stage(a, "llama-server", True, m)
    finally:
        mc.say = sv
    return a, said
a1, s1 = stage(SM())
check(abs(a1.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and mc.REAL_ROOM.get("room_mib") == 15400 - 2400 - 300, f"gpu_stage: the pre-load room as before; the watcher gets room_mib {mc.REAL_ROOM.get('room_mib')}")
rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
a2, s2 = stage(SM())
check(abs(a2.room_gib - 12000 / 1024) < 0.01 and any("before the card paged" in x for x in s2), f"gpu_stage: a learned ceiling below the pre-load room wins ({getattr(a2, 'room_gib', None)})")
m0 = SM(); m0.others = 0
a3, s3 = stage(m0)
check(abs(a3.room_gib - 12000 / 1024) < 0.01 and any("could not be read" in x for x in s3), "gpu_stage: counters unreadable -> the ceiling still applies")

# --- critic F1: the plan's -ub reaches the stored measurement (the wiring, not only the function) ---
mc.CACHE_DIR = os.path.join(TMP, "f1_cache"); mc.REAL_ROOM.clear(); mc.REAL_ROOM["device"] = "AMD Radeon RX 9070 XT"
cmd512 = ["no-such-llama-server", "-m", mdl, "-c", str(ctx), "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512"]
rr.measure_save(mc.CACHE_DIR, cmd512, "AMD Radeon RX 9070 XT", {"gpu": {"model": 9000.0, "kv": 700.0, "rs": 100.0, "compute": 500.0}, "cpu": {}, "offloaded": (24, 24)})
n512 = mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 512); n4096 = mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 4096)
check(abs(n512 - (9000 + 700 + 100 + 500) / 1024) < 1e-6, "F1: a plan at the measured -ub (512) uses the stored compute buffer")
check(abs(n4096 - ((9000 + 700 + 100) / 1024 + 0.20 + 0.15 * 7)) < 1e-6 and n4096 > n512, f"F1: a plan at -ub 4096 does NOT use the compute buffer measured at 512 (table figure for 4096: {n4096:.2f} GiB, not {n512:.2f})")
mk = lambda **kw: types.SimpleNamespace(vram="15.04", room_gib=None, gpu_margin=None, **kw)
tt = mc.dense_gpu_fit_pair(mk(ub="4096"), mdl, ctx, M(), with_q4=True); t5 = mc.dense_gpu_fit_pair(mk(ub="auto"), mdl, ctx, M(), with_q4=True)
check(tt and t5 and tt[3]["need_gib"] > t5[3]["need_gib"] + 0.5, f"F1: dense_gpu_fit_pair passes the plan's ub (4096: {tt[3]['need_gib']:.2f} GiB, default 512: {t5[3]['need_gib']:.2f} GiB)")
tu = mc.dense_gpu_fit_pair(mk(ub="auto", plan_ub=4096), mdl, ctx, M(), with_q4=True)
check(tu and abs(tu[3]["need_gib"] - tt[3]["need_gib"]) < 1e-6, "F1: the user's own -ub after `--` (plan_ub) counts the same")

# --- LAUNCHER-1839 part 3 r2 on a REAL dense header (the synthetic 24-layer dense GGUF, not a faked layout): model_layout counts expert layers only (0 here),
#     so the room stage must find the layers through ffn_layers; before this fix a real dense model never learned (found 12-27) ---
import gguf_plan as _gp  # noqa: E402
check(_gp.model_layout(mdl)["n_layers"] == 0 and len(_gp.ffn_layers(mdl)[0]) == 24, "the dense header: model_layout n_layers 0 (expert layers only), ffn_layers reads its 24 layers")
def stage_dense():
    a = types.SimpleNamespace(vram=None, cpu_only=False, gpu_margin=None, model=mdl, ctx=65536)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    try:
        mc.gpu_stage(a, "llama-server", True, SM())
    finally:
        mc.say = sv
    return a
_cdd = mc.CACHE_DIR; mc.CACHE_DIR = os.path.join(TMP, "dense_real_header")
ad = stage_dense()
check(mc.REAL_ROOM.get("dense_learn") is True and getattr(ad, "dense_ffn_k", None) is None, "a real dense header: the stage marks a dense start (so its spill is learned); nothing learned yet")
_cfg = mc.REAL_ROOM["demand_config"]
rr.dense_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", _cfg, 0, 600, _gp.ffn_layer_mib(mdl))
ad = stage_dense()
check(getattr(ad, "dense_ffn_k", 0) >= 2 and "last" in (getattr(ad, "dense_ffn_line", "") or ""), f"with a dense record: the next start of the shape gets a learned count ({getattr(ad, 'dense_ffn_k', None)})")
mc.CACHE_DIR = _cdd

# --- critic F4: the off switch ---
os.environ["MOE_CACHE_LEARN_ROOM"] = "0"
check(mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 512) is None, "F4: NJAE_LEARN_ROOM=0: a stored measurement is not used")
mc.CACHE_DIR = os.path.join(TMP, "f4_cache"); rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
a4, s4 = stage(SM())
check(abs(a4.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and not mc.REAL_ROOM.get("device") and not any("before the card paged" in x for x in s4), "F4: NJAE_LEARN_ROOM=0: the learned ceiling is ignored, no watcher device (the pre-load room stays)")
del os.environ["MOE_CACHE_LEARN_ROOM"]

# --- default off (owner 2026-11-25): without MOE_CACHE_REAL_ROOM=1 nothing learned or measured is used; the plan's room is the pre-load room ---
del os.environ["MOE_CACHE_REAL_ROOM"]
check(not rr.enabled(), "default: real-room learning is off")
check(mc.measured_need(mdl, ctx, ("q4_0", "q4_0"), 512) is None, "default off: a stored measurement is not used")
mc.CACHE_DIR = os.path.join(TMP, "f4_cache")      # holds a learned ceiling of 12000 MiB (stored above)
a4b, s4b = stage(SM())
check(abs(a4b.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and not mc.REAL_ROOM.get("device") and not any("before the card paged" in x for x in s4b), "default off: the learned ceiling is ignored, no watcher device (the pre-load room stays)")
os.environ["MOE_CACHE_REAL_ROOM"] = "1"

# --- critic F2: a stale ceiling is dropped at the start when the room is back ---
mc.CACHE_DIR = os.path.join(TMP, "f2_cache"); rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 10000, 2000)
a5, s5 = stage(SM())              # pre-load room 12700 MiB > 10000 + 1024: the ceiling is stale
check(abs(a5.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and rr.room_ceiling(mc.CACHE_DIR, "AMD Radeon RX 9070 XT") is None and any("ceiling is dropped" in x for x in s5), "F2: room 13.3 GiB against a learned 9.8 GiB: planned with the room, the ceiling is gone at once")
rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
a6, s6 = stage(SM())              # ceiling 12000 is within 1024 of the room 12700: it stands
check(abs(a6.room_gib - 12000 / 1024) < 0.01 and any("learned" in x and "ago" in x for x in s6) and rr.room_ceiling(mc.CACHE_DIR, "AMD Radeon RX 9070 XT") == 12000, "F2: a ceiling within 1 GiB of the room stands, and the line says how old it is")

# --- critic F4: see and reset ---
mc.CACHE_DIR = os.path.join(TMP, "f4b_cache"); rr.room_learn(mc.CACHE_DIR, "AMD Radeon RX 9070 XT", 12000, 2000)
rr.measure_save(mc.CACHE_DIR, cmd512, "AMD Radeon RX 9070 XT", {"gpu": {"model": 9000.0, "kv": 700.0, "rs": 100.0, "compute": 500.0}, "cpu": {}, "offloaded": (24, 24)})
lt = rr.learned_text(mc.CACHE_DIR)
check(any("11.72 GiB" in x for x in lt) and any("1 stored load measurement" in x for x in lt), f"F4: learned_text shows the ceiling and the measurements ({lt})")
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    mc.room_cmd([])
    mc.room_cmd(["--reset"])
    mc.room_cmd([])
out = buf.getvalue()
after = out.split("forgot 2 file(s)")[-1]     # LAUNCHER-1725: on Windows the DXGI lines follow the learned part, so the check reads that part, not the last line
check("11.72 GiB" in out and "forgot 2 file(s)" in out and "nothing learned yet" in after and "11.72 GiB" not in after, "F4: `njae room` shows, `--reset` forgets, then there is nothing")

# --- LAUNCHER-1154: labels and the "other programs moved" invalidation ---
check(rr.const_label("ROOM_KEEP_S", "NEAR_ROOM_MIB") == "our-PC constants: ROOM_KEEP_S 30 d, NEAR_ROOM_MIB 1024 MiB" and set(rr.OUR_PC_CONSTANTS) >= {"GPU_PAGED_MIB", "NEAR_ROOM_MIB", "ROOM_KEEP_S", "OTHERS_MOVED_MIB"}, "1154: const_label names each figure as our-PC constant")
src = open(os.path.join(HERE, "planner", "real_room.py"), encoding="utf-8").read()
check("our-PC constants" in src and "OUR_PC_CONSTANTS" in src, "1154: the constants are labelled in the code")
mc.CACHE_DIR = os.path.join(TMP, "m1_cache"); DEV = "AMD Radeon RX 9070 XT"
rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2400)
check(rr.others_moved(mc.CACHE_DIR, DEV, 2400 + 1024) is None and rr.others_moved(mc.CACHE_DIR, DEV, 2400 - 1024) is None, "1154: a move of exactly OTHERS_MOVED_MIB (up or down) is not notable")
check(rr.others_moved(mc.CACHE_DIR, DEV, 2400 + 1025) == (2400.0, 3425.0) and rr.others_moved(mc.CACHE_DIR, DEV, 100) == (2400.0, 100.0), "1154: a move above OTHERS_MOVED_MIB, up or down, is reported with both figures")
check(rr.others_moved(mc.CACHE_DIR, DEV, None) is None, "1154: no reading now: no comparison")
check(rr.room_ceiling(mc.CACHE_DIR, DEV, now=time.time() + rr.ROOM_KEEP_S + 5) is None and rr.others_moved(mc.CACHE_DIR, DEV, 9000, now=time.time() + rr.ROOM_KEEP_S + 5) is None, "1154: an expired ceiling is not reported as moved (it is already gone)")
mc.CACHE_DIR = os.path.join(TMP, "m2_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000)
check(rr.others_moved(mc.CACHE_DIR, DEV, 9000) is None, "1154: a ceiling stored without the others' figure (older start) cannot be compared: it stands")
# through gpu_stage: others held 2400 (SM default); a ceiling stored when they held 400 is dropped, one stored at 2000 stands
mc.CACHE_DIR = os.path.join(TMP, "m3_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=400)
a7, s7 = stage(SM())
check(rr.room_ceiling(mc.CACHE_DIR, DEV) is None and abs(a7.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and any("held 0.4 GiB" in x and "now" in x and "dropped" in x and "our-PC constants: OTHERS_MOVED_MIB 1024 MiB" in x for x in s7), f"1154: gpu_stage drops a ceiling when the others' use moved (400 -> 2400 MiB), plans with the room, says why and labels the constant ({[x for x in s7 if 'dropped' in x]})")
mc.CACHE_DIR = os.path.join(TMP, "m4_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2000)
a8, s8 = stage(SM())
check(rr.room_ceiling(mc.CACHE_DIR, DEV) == 12000 and abs(a8.room_gib - 12000 / 1024) < 0.01 and any("our-PC constants: ROOM_KEEP_S 30 d" in x for x in s8), "1154: others 2000 -> 2400 MiB: the ceiling stands, and the plan line labels the 30 days as our-PC constant")
check(mc.REAL_ROOM.get("others_mib") == 2400, "1154: the start remembers the others' use for the watcher")
# the watcher stores the others' figure with a new ceiling and drops it with the ceiling
mc.CACHE_DIR = os.path.join(TMP, "m5_cache"); rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2400)
check(json.load(open(os.path.join(mc.CACHE_DIR, "gpu_room.json")))[DEV].get("others_mib") == 2400, "1154: room_learn stores the others' figure with the ceiling")
rr.room_learn(mc.CACHE_DIR, DEV, 15000, 0)
check(rr.room_ceiling(mc.CACHE_DIR, DEV) is None and "others_mib" not in json.load(open(os.path.join(mc.CACHE_DIR, "gpu_room.json")))[DEV], "1154: a dropped ceiling takes the others' figure with it")
# the paging warning and `room` text carry the labels
rr.room_learn(mc.CACHE_DIR, DEV, 12000, 2000, others_mib=2400)
lt2 = rr.learned_text(mc.CACHE_DIR)
check(any("our-PC constants: ROOM_KEEP_S 30 d, OTHERS_MOVED_MIB 1024 MiB" in x for x in lt2), "1154: `njae room` labels the constants it names")
said_w, nw = [], [0]
def alive_w():
    nw[0] += 1
    return nw[0] < 10
rr.watch_room(7, "GPU V", os.path.join(TMP, "v"), said_w.append, alive_w, lambda: True, sampler=lambda pid: line(7, "dedicated", 12000) + ";" + line(7, "shared", 2000), sleep=lambda s: None, others_mib=1800)
check(len(said_w) == 1 and "our-PC constants: GPU_PAGED_MIB 300 MiB, NEAR_ROOM_MIB 1024 MiB" in said_w[0], "1154: the paging warning labels GPU_PAGED_MIB and NEAR_ROOM_MIB as our-PC constants")
check(json.load(open(os.path.join(TMP, "v", "gpu_room.json")))["GPU V"].get("others_mib") == 1800, "1154: the watcher stores the others' figure it was given")

# --- LAUNCHER-1861 (b): the room waits for a llama-server that is still freeing the card (counters re-read while one holds it) ---
mc.CACHE_DIR = os.path.join(TMP, "settle_cache")       # a fresh store: no learned ceiling, the room below is the plain pre-load room
_real_settle_s = mc.ROOM_SETTLE_S
mc.ROOM_SETTLE_S = 20


class SMS:
    """SM whose counters change read by read (a dying server gives the card back over a few seconds)."""
    windows = True
    reads, n = [], 0
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    def gpu_process_text(self):
        t = self.reads[min(self.n, len(self.reads) - 1)]; self.n += 1
        return t


def settle_stage(reads, servers, **kw):
    """stage() with a fake other_llama_servers and a fake clock that advances by the slept amount (no test really sleeps); kw reach the planned options `a`
    (dry_run / plan_json for the plan-only case); -> (a, the said lines, reads of the counters)."""
    m = SMS(); m.reads = list(reads)
    real_ols, real_time = mc.other_llama_servers, mc.time

    class FT:
        def __init__(self, real): self._r, self.t = real, 1000.0
        def monotonic(self): return self.t
        def sleep(self, s): self.t += s
        def __getattr__(self, k): return getattr(self._r, k)
    mc.other_llama_servers, mc.time = (lambda: list(servers)), FT(real_time)
    try:
        a, said = stage(m, **kw)
    finally:
        mc.other_llama_servers, mc.time = real_ols, real_time
    return a, said, m.n


game = line(100, "dedicated", 2400)
sv = lambda mib: line(777, "dedicated", mib)
# a: no llama-server listed (only a game): no re-read, the room as before, no new line
a_a, s_a, n_a = settle_stage([game], [])
check(abs(getattr(a_a, "room_gib", 0) - (15400 - 2400 - 300) / 1024) < 0.01 and n_a == 1
      and not any("GPU room: waited" in x or "another llama-server" in x or "still holds" in x for x in s_a),
      f"a: only a game on the card: one read, the room as before, no line ({n_a} reads)")
# b: a dying server holds 11 GiB for 3 reads, then it is gone: the room is planned from the last reading
a_b, s_b, n_b = settle_stage([sv(11000) + ";" + game] * 3 + [game], [(777, 1 << 30)])
check(abs(a_b.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and n_b == 4
      and any("GPU room: waited 3 s for a stopping llama-server (pid 777) to free 10.7 GiB of the card" in x for x in s_b),
      f"b: the room comes from the last reading and one line says the wait ({n_b} reads, {[x for x in s_b if 'waited' in x]})")
# c: a live second server that is GROWING (6000 -> 6200 -> 6400 -> 6600 MiB, one read each): the figure does not fall, so the wait stops after the
# 3 re-reads with the "another llama-server" line (the old steady-spread rule would have waited the full 20 s for it) and it counts as other programs
a_c, s_c, n_c = settle_stage([line(778, "dedicated", mib) + ";" + game for mib in (6000, 6200, 6400, 6600)], [(778, 1 << 30)])
check(abs(a_c.room_gib * 1024 - 6100) < 1 and n_c == 4
      and any("GPU room: another llama-server (pid 778) holds 6.4 GiB of this card: planning with what is left" in x for x in s_c)
      and not any("still holds" in x for x in s_c),
      f"c: a growing second server stops the wait after the 3 re-reads (not the limit) and counts as other programs ({n_c} reads, {[x for x in s_c if 'llama-server' in x]})")
# c2: a dying server whose hold FALLS read by read (11000 -> 9000 -> 7000 -> gone): the wait goes on while the figure falls, and the ended case ends it
a_c2, s_c2, n_c2 = settle_stage([sv(11000) + ";" + game, sv(9000) + ";" + game, sv(7000) + ";" + game, game], [(777, 1 << 30)])
check(abs(a_c2.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and n_c2 == 4
      and any("GPU room: waited 3 s for a stopping llama-server (pid 777) to free 10.7 GiB of the card" in x for x in s_c2)
      and not any("another llama-server" in x for x in s_c2),
      f"c2: a falling hold is waited for to the end, not counted as a live server ({n_c2} reads, {[x for x in s_c2 if 'waited' in x]})")
# c3: a plan-only run (--dry-run / --plan-json; the control page's describe and plan calls plan with --plan-json) starts no server: no settle wait
# even with a dying server listed (one read, no line) -- no start of ours is about to claim the card
for _plan_only in ("dry_run", "plan_json"):
    a_c3, s_c3, n_c3 = settle_stage([sv(11000) + ";" + game], [(777, 1 << 30)], **{_plan_only: True})
    check(n_c3 == 1 and not any("GPU room: waited" in x or "another llama-server" in x or "still holds" in x for x in s_c3),
          f"c3: a plan-only run ({_plan_only} set) with a dying server listed: one read, no wait, no line ({n_c3} reads)")
# d: still changing at the limit: the line names the hold and the room the plan uses
a_d, s_d, n_d = settle_stage([sv(11000 - 100 * k) + ";" + game for k in range(21)], [(777, 1 << 30)])
check(n_d == 21 and abs(a_d.room_gib - 3700 / 1024) < 0.01
      and any("GPU room: llama-server (pid 777) still holds 8.8 GiB of this card after 20 s: planning with 3.61 GiB; stop it, or start again when it has ended" in x for x in s_d),
      f"d: a server still changing at the limit: one line says what it still holds and what the plan uses ({n_d} reads, {[x for x in s_d if 'still holds' in x]})")
# e: MOE_CACHE_ROOM_SETTLE_S=0: no wait even with a server listed
mc.ROOM_SETTLE_S = 0
a_e, s_e, n_e = settle_stage([sv(11000) + ";" + game], [(777, 1 << 30)])
check(n_e == 1 and not any("(pid 777)" in x for x in s_e), f"e: the settle wait off: one read, no line ({n_e} reads)")
mc.ROOM_SETTLE_S = _real_settle_s
# f: pid_dedicated_mib parses pid and MiB and filters by luid like others_dedicated_mib
tf = sv(11000) + ";" + game + ";" + line(55, "dedicated", 300).replace("luid_0x0_0x1", "luid_0x0_0x2") + ";" + line(777, "shared", 40)
check(gp.pid_dedicated_mib(tf) == {777: 11000.0, 100: 2400.0, 55: 300.0} and gp.pid_dedicated_mib(tf, luid=(0, 1)) == {777: 11000.0, 100: 2400.0}
      and gp.pid_dedicated_mib("") == {} and gp.pid_dedicated_mib(line(777, "shared", 40)) == {},
      "f: pid_dedicated_mib: pid -> MiB, the luid filter like others_dedicated_mib, shared use and no counters count nothing")
# critic-2 N1 on 1e8ddfa7 (LAUNCHER-1937): with the pinned figure now compute + output only (154 MiB on the PC's dense 80k screen), the learned room sees that plan's
# real residual: the clean runs (shared 308-367 MiB, 154-213 beyond) stay under GPU_PAGED_MIB and are not paging; the 09:22 start (shared 2718) is paging
d9 = tempfile.mkdtemp(prefix="moe-realroom-1937-")
check(all(rr.room_learn(d9, "GPU A", 14811, sh, now=3000, room_mib=14221, pinned_mib=154.28) is False for sh in (308.0, 335.0, 367.0)) and rr.room_ceiling(d9, "GPU A", now=3001) is None,
      "LAUNCHER-1937: the clean dense screen (residual 154-213 MiB beyond compute + output) is not paging and learns no ceiling")
check(rr.room_learn(d9, "GPU A", 14100, 2718.0, now=3000, room_mib=14221, pinned_mib=154.28) is True, "LAUNCHER-1937: the 09:22 shared figure (2564 beyond compute + output) is paging")
sys.exit(1 if fails else 0)
# ==== end: real_room_test ====
# ==== case: oom_retry_test ====
#!/usr/bin/env python3
"""GPU out-of-memory at load (desktop PC 2026-10-30: planned with 13.4 GiB free, another program took some, llama-server died with
ErrorOutOfDeviceMemory): run_child starts the server once more with the command oom_retry() returns. Fake servers, no model.
   python3 tests/oom_retry_test.py"""
import os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
from no_core_dump import PRELUDE  # noqa: E402  (fakes that kill themselves write no core dump: tests/no_core_dump.py)

TMP = tempfile.mkdtemp(prefix="oom-test-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

for line in ("ggml_vulkan: Device memory allocation of size 940714752 failed.", "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
             "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 940.00 MiB on device 0: cudaMalloc failed: out of memory",
             "CUDA error: out of memory", "llama_model_load: error loading model: unable to allocate Vulkan0 buffer"):
    check(bool(mc.GPU_OOM_RE.search(line)), "recognised: " + line[:60])
for line in ("llama_model_load: error loading model: unable to allocate CPU buffer", "srv  log: model loaded", "error: invalid argument"):
    check(not mc.GPU_OOM_RE.search(line), "not a GPU out-of-memory: " + line[:60])

fake = os.path.join(TMP, "fake.py")
open(fake, "w").write(PRELUDE + '''
import os, sys
mark = sys.argv[1]; mode = sys.argv[2]
n = int(open(mark).read()) if os.path.exists(mark) else 0
open(mark, "w").write(str(n + 1))
if mode == "oom_once" and n == 0:
    sys.stderr.write("ggml_vulkan: Device memory allocation of size 940714752 failed.\\nfailed to load model\\n"); sys.exit(1)
if mode == "oom_always":
    sys.stderr.write("ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\\n"); sys.exit(1)
if mode == "kv_abort_once" and n == 0:       # llama.cpp b12064 + Granite 1B + q8_0 K and V: the scheduler's hash set is full in the --fit probe, at any context
    sys.stderr.write("/home/runner/work/llama.cpp/llama.cpp/ggml/src/ggml-impl.h:330: fatal error\\n"); os.abort()
if mode == "kv_abort_always":
    sys.stderr.write("/home/runner/work/llama.cpp/llama.cpp/ggml/src/ggml-impl.h:330: fatal error\\n"); sys.exit(1)
if mode == "other":
    sys.stderr.write("error: something else\\n"); sys.exit(1)
sys.stderr.write("moe-cache: fake ok, extra=%s\\n" % sys.argv[3:]); sys.exit(0)
''')
def run(mode, retry=True):
    mark = os.path.join(TMP, f"m_{mode}_{retry}")
    calls = []
    def oom_retry():
        calls.append(1)
        return [sys.executable, fake, mark, mode, "retried"]
    rc = mc.run_child([sys.executable, fake, mark, mode], dict(os.environ), oom_retry=oom_retry if retry else None)
    return rc, len(calls), int(open(mark).read())

rc, calls, starts = run("oom_once")
check(rc == 0 and calls == 1 and starts == 2, f"out of memory once: retried once and succeeded (rc {rc}, retry asked {calls}x, started {starts}x)")
rc, calls, starts = run("oom_always")
check(rc == 1 and calls == 1 and starts == 2, f"out of memory twice: one retry only (rc {rc}, started {starts}x)")
rc, calls, starts = run("other")
check(rc == 1 and calls == 0 and starts == 1, f"another failure: no retry (rc {rc}, started {starts}x)")
rc, calls, starts = run("oom_once", retry=False)
check(rc == 1 and starts == 1, f"no oom_retry given (user fixed the plan): fails as before (rc {rc})")

# the llama.cpp abort in the scheduler with a q8_0 KV cache the launcher chose (found with the 131072 default on Granite 1B, 2026-11-07): one retry with the f16 KV cache
check(bool(mc.GGML_ABORT_RE.search("D:/a/llama.cpp/llama.cpp/ggml/src\\ggml-impl.h:330: fatal error")) and bool(mc.GGML_ABORT_RE.search("/x/ggml/src/ggml-impl.h:301: fatal error")),
      "recognised: the ggml-impl.h fatal error line (Windows and Linux paths)")
check(not mc.GGML_ABORT_RE.search("ggml.c:1234: GGML_ASSERT(x) failed") and not mc.GGML_ABORT_RE.search("srv: fatal error in the web ui"), "not recognised: other asserts and unrelated text")
# the command of the f16 retry (the launcher's own kv_retry closure uses kv_retry_cmd; tests adopted from the outside review of 7c3d024): every quantized type of the KV ladder is dropped, not only q8_0
base = ["llama-server", "-m", "m.gguf", "-c", "65536"]
new, was = mc.kv_retry_cmd(base + ["-ctk", "q8_0", "-ctv", "q8_0", "--port", "8080"])
check(new == base + ["--port", "8080"] and was == "K q8_0 / V q8_0", f"f16 retry: q8_0 / q8_0 is dropped ({was})")
new, was = mc.kv_retry_cmd(base + ["-ctk", "q8_0", "-ctv", "q4_0"])
check(new == base and was == "K q8_0 / V q4_0", f"f16 retry: K q8_0 / V q4_0 drops both (V q4_0 used to stay: a f16 / q4_0 retry announced as f16) ({was})")
new, was = mc.kv_retry_cmd(base + ["-ctk", "q4_0", "-ctv", "q4_0"])
check(new == base and was == "K q4_0 / V q4_0", f"f16 retry: q4_0 / q4_0 is dropped (there used to be no retry at all) ({was})")
new, was = mc.kv_retry_cmd(base + ["--cache-type-k", "q8_0", "--cache-type-v", "q4_0"])
check(new == base and was == "K q8_0 / V q4_0", "f16 retry: the long option names count too")
new, was = mc.kv_retry_cmd(base + ["-ctk", "f16", "-ctv", "f16"])
check(new == base + ["-ctk", "f16", "-ctv", "f16"] and was == "", "f16 retry: an f16 cache gives nothing to drop (no retry)")
new, was = mc.kv_retry_cmd(base)
check(new == base and was == "", "f16 retry: no cache type in the command gives nothing to drop")
def run_kv(mode, retry=True):
    mark = os.path.join(TMP, f"kv_{mode}_{retry}")
    calls = []
    def kv_retry():
        calls.append(1)
        return [sys.executable, fake, mark, "kv_abort_always" if mode == "kv_abort_always" else "ok", "f16-kv"]
    rc = mc.run_child([sys.executable, fake, mark, mode], dict(os.environ), kv_retry=kv_retry if retry else None)
    return rc, len(calls), int(open(mark).read())
rc, calls, starts = run_kv("kv_abort_once")
check(rc == 0 and calls == 1 and starts == 2, f"llama.cpp abort with the launcher's q8_0 KV: retried once with f16 and succeeded (rc {rc}, asked {calls}x, started {starts}x)")
_said = []
_say0 = mc.say
mc.say = lambda text, *a_, **k_: (_said.append(text), _say0(text, *a_, **k_))[1]
os.remove(os.path.join(TMP, "kv_kv_abort_once_True"))          # the fake counts its starts in this file: start over so it aborts once more
run_kv("kv_abort_once")
mc.say = _say0
check(any("abort line that triggered the f16 KV retry" in x and "ggml-impl.h:330: fatal error" in x for x in _said), "the f16 KV retry logs which abort line matched")
rc, calls, starts = run_kv("kv_abort_always")
check(rc != 0 and calls == 1 and starts == 2, f"the abort twice: one retry only (rc {rc}, started {starts}x)")
rc, calls, starts = run_kv("kv_abort_once", retry=False)
check(rc != 0 and starts == 1, f"no kv_retry (your own -ctk/-ctv): fails as before, no retry (rc {rc})")
rc, calls, starts = run_kv("other")
check(rc == 1 and calls == 0 and starts == 1, f"another failure: no KV retry (rc {rc}, started {starts}x)")

# LAUNCHER-1029: the commit guard stopped llama-server (TerminateProcess = exit code 1 on Windows, not "quiet") and the log has an out-of-memory line: NO second load.
# run_child_once is replaced by a stub (the same on Windows and Linux): the first load ends with rc 1, an out-of-memory line seen, not ready.
class _Guard:
    def __init__(self, stopped): self.stopped, self.min_free, self.soft, self.label = stopped, 1.8e9, 6e9, "free commit"
def run_guard(stopped, kind="oom"):
    starts, asked = [], []
    def once(cmd, env, port=None, expect_plugin=False, mem_limit=None, allow_sleep=False, final=False, mtp_added=None):
        starts.append(cmd)
        seen = {"plugin": False, "disabled": "", "last": "", "ready": False, "oom": kind == "oom", "kvabort": "ggml-impl.h:330: fatal error" if kind == "kv" else "",
                "guard": _Guard(stopped)}
        return (1 if len(starts) == 1 else 0), seen
    saved = mc.run_child_once
    mc.run_child_once = once
    try:
        rc = mc._run_child(["srv"], {}, None, False, None, False,
                           lambda: (asked.append("oom"), ["srv", "again"])[1], lambda: (asked.append("kv"), ["srv", "kv"])[1])
    finally:
        mc.run_child_once = saved
    return rc, asked, len(starts)
rc, asked, n = run_guard("njae: WARNING: free commit fell to 1.8 GB")
check(rc == 1 and asked == [] and n == 1, f"the commit guard stopped the server (exit 1, out-of-memory line in the log): no retry, one start (rc {rc}, retries asked {asked}, started {n}x)")
rc, asked, n = run_guard("njae: WARNING: free commit fell to 1.8 GB", kind="kv")
check(rc == 1 and asked == [] and n == 1, f"...and no f16 KV retry either (rc {rc}, retries asked {asked}, started {n}x)")
rc, asked, n = run_guard(None)
check(rc == 0 and asked == ["oom"] and n == 2, f"control: the same failure with no guard stop is retried once, as before (rc {rc}, asked {asked}, started {n}x)")
rc, asked, n = run_guard(None, kind="kv")
check(rc == 0 and asked == ["kv"] and n == 2, f"control: the KV abort with no guard stop is retried once, as before (rc {rc}, asked {asked}, started {n}x)")

# LAUNCHER-1200: the cache the launcher chose does not fit at load -> one retry without it (static plan); never for your own --moe-cache-mib or --exact
check(bool(mc.GPU_OOM_RE.search("llama_init_from_model: failed to initialize the context: failed to allocate buffer for MoE cache")), "recognised: the cache buffer failure line")
base = ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "999", "-c", "65536", "--load-mode", "none", "-ub", "2048", "-b", "2048", "--moe-cache-mib", "6500", "--cache-ram", "2048"]
new = mc.cache_fallback_cmd(base, 30, 2048)
check(new is not None and "--moe-cache-mib" not in new and "6500" not in new and new[new.index("--n-cpu-moe") + 1] == "30" and "--cache-ram" in new and new[new.index("-ub") + 1] == "2048",
      "fallback command: cache flag and its value gone, static --n-cpu-moe 30, the rest kept")
new = mc.cache_fallback_cmd(base, 33, 1024)
check(new[new.index("-ub") + 1] == "1024" and new[new.index("-b") + 1] == "2048", "fallback command: a smaller -ub when the static plan needs it, -b stays 2048")
check(mc.cache_fallback_cmd([c for c in base if c not in ("--moe-cache-mib", "6500")], 30, 2048) is None, "no cache flag in the command: nothing to fall back from")
# end to end with a fake server: first start dies with the cache buffer failure, the retry (what oom_retry returns) starts without the cache
fake_cache = os.path.join(TMP, "fake_cache.py")
open(fake_cache, "w").write('''
import os, sys
mark = sys.argv[1]
n = int(open(mark).read()) if os.path.exists(mark) else 0
open(mark, "w").write(str(n + 1))
if "--moe-cache-mib" in sys.argv:
    sys.stderr.write("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 6500.00 MiB on device 0: cudaMalloc failed: out of memory\\nllama_init_from_model: failed to initialize the context: failed to allocate buffer for MoE cache\\n"); sys.exit(1)
sys.stderr.write("fake ok without cache\\n"); sys.exit(0)
''')
def run_cache(launcher_choice, exact=False, engine="stock"):
    """The decision is the launcher's real cache_oom_decision + cache_fallback_cmd (the same functions oom_retry calls), the child is a fake server."""
    mark = os.path.join(TMP, f"mc_{launcher_choice}_{exact}_{engine}")
    start = [sys.executable, fake_cache, mark, "--n-cpu-moe", "999", "-ub", "2048", "--moe-cache-mib", "6500"]
    asked = []
    def oom_retry():
        asked.append(1)
        d = mc.cache_oom_decision(start, launcher_choice, exact, engine)
        return mc.cache_fallback_cmd(start, 30, 2048) if d == "fallback" else None
    rc = mc.run_child(start, dict(os.environ), oom_retry=oom_retry)
    return rc, len(asked), int(open(mark).read())
rc, asked, n = run_cache(True)
check(rc == 0 and asked == 1 and n == 2, f"the launcher's cache fails at load: one retry without it starts (rc {rc}, asked {asked}, started {n}x)")
rc, asked, n = run_cache(False)
check(rc != 0 and n == 1, f"your own --moe-cache-mib after --: no retry at all (rc {rc}, started {n}x)")
rc, asked, n = run_cache(True, exact=True)
check(rc != 0 and n == 1, f"--gpu-cache N with --exact: no retry at all (rc {rc}, started {n}x)")
rc, asked, n = run_cache(True, engine="plugin")
check(rc != 0 and n == 1, f"the plugin engine with a cache: no cache fallback (rc {rc}, started {n}x)")
check(mc.cache_oom_decision(["x", "--n-cpu-moe", "20"], False, False, "stock") is None, "no cache in the command: the older retries apply (decision None)")
# remembered failure: the next plan is smaller or has no cache
check(mc.shrink_known_fail(3000, 0) == 3000 and mc.shrink_known_fail(2000, 3000) == 2000 and mc.shrink_known_fail(3000, 3000) == 2496 and mc.shrink_known_fail(1700, 1700) == 0,
      "shrink_known_fail: unchanged below the failed size, 15 % under it from there, none under 1536 MiB")
sys.path.insert(0, os.path.join(ROOT, "planner"))
import load_record as lr  # noqa: E402
cd = os.path.join(TMP, "lrcache"); kvf = ("f16", "f16")
LK = lambda free=7600, ctx=65536, b="b1", kv=kvf: lr.lookup_cache_fail(cd, "gpu", b, "m1", ctx, kv, "stock", free_now_mib=free)
check(LK() is None, "no failure recorded: None")
check(lr.save_cache_fail(cd, "gpu", "b1", "m1", 65536, kvf, "stock", 3000, 7600) and LK()["fail_mib"] == 3000 and LK()["fails"] == 1, "a failed cache of 3000 MiB is stored and found (1 failure)")
check(LK(8400) is None, "more free GPU memory now (+800 MiB): the failure is not trusted")
check(LK(None) is None, "free memory now unknown: not trusted (the free-memory check is not skipped)")
check(LK(ctx=32768) is None and LK(b="b2") is None and LK(kv=("q8_0", "q8_0")) is None, "another context, build or KV type: not found")
lr.save_cache_fail(cd, "gpu", "b1", "m1", 65536, kvf, "stock", 2500, 7600)
check(LK()["fail_mib"] == 2500 and LK()["fails"] == 2, "a later, smaller failure replaces it; two failures in a row are counted")
# plan_known_cache: the real decision
S = lambda fail, fails=1, ok=None: {"fail_mib": fail, "fails": fails, "ok_mib": ok}
check(mc.plan_known_cache(6500, S(6500)) == 5504 and mc.plan_known_cache(6500, S(6500), 3300) == 3264, "plan: 15 % under the failed size, never over the tuner's own size from today's memory")
check(mc.plan_known_cache(6500, S(6500, 2)) == 0, "plan: after two failures in a row, no cache")
check(mc.plan_known_cache(6500, S(6500, 1, 3200)) == 3200, "plan: a size that loaded before is used directly")
check(mc.plan_known_cache(3000, S(6500)) == 3000 and mc.plan_known_cache(3000, None) == 3000, "plan: a size under the failed one, or no record: unchanged")
# the size that loaded: kept under the failing size, record cleared at or over it
lr.save_cache_fail(cd, "gpu", "b1", "m1", 40000, kvf, "stock", 6500, 7600)
lr.save_cache_ok(cd, "gpu", "b1", "m1", 40000, kvf, "stock", 3200)
check(LK(ctx=40000)["ok_mib"] == 3200 and LK(ctx=40000)["fail_mib"] == 6500, "a size that loaded fine (under the failing one) is recorded next to the failure")
lr.save_cache_ok(cd, "gpu", "b1", "m1", 40000, kvf, "stock", 6500)
check(LK(ctx=40000) is None, "a load with the cache at or over the failing size clears the record")
check(not lr.save_cache_ok(cd, "gpu", "b9", "m1", 65536, kvf, "stock", 3000), "no failure recorded: a good load writes nothing")
# apply_cache_record on a final command, with a real record and a stub machine
class M:
    def gpu_identity(self): return "gpu"
class A: pass
a = A(); a.vram = None; a.vram_user = None; a.plan_free_mib = 7600
mc.load_record_on = lambda: True
mc.CACHE_DIR = os.path.join(TMP, "apply"); mc.LAUNCHER_CACHE[0] = True
mc_lr = lr; mc_lr.build_id = lambda ls: "bX"; mc_lr.model_id = lambda m: "mX"
base = ["llama-server", "-c", "65536", "--n-cpu-moe", "999", "-ub", "2048", "-b", "2048", "--moe-cache-mib", "6500", "-ctk", "q8_0", "-ctv", "q8_0"]
mc_lr.save_cache_fail(mc.CACHE_DIR, "gpu", "bX", "mX", 65536, mc.kv_key(base), "stock", 6500, 7600)
tuned = {"gpu_cache_mib": 3300, "static_n_cpu_moe": 34}
c = list(base); r = mc.apply_cache_record(a, c, M(), "ls", "model", 65536, tuned)
check(r == 3264 and c[c.index("--moe-cache-mib") + 1] == "3264", f"apply on the final command (q8_0 KV key): 6500 planned as the tuner's 3264 (got {r})")
c = [x if x != "q8_0" else "f16" for x in base]; r = mc.apply_cache_record(a, c, M(), "ls", "model", 65536, tuned)
check(r is None and "6500" in c, "a command with another KV type has another key: record not applied")
mc_lr.save_cache_fail(mc.CACHE_DIR, "gpu", "bX", "mX", 65536, mc.kv_key(base), "stock", 5000, 7600)
c = list(base); r = mc.apply_cache_record(a, c, M(), "ls", "model", 65536, tuned)
check(r == 0 and "--moe-cache-mib" not in c and c[c.index("--n-cpu-moe") + 1] == "34" and mc.LAUNCHER_CACHE[0] is False, "after two failures: no cache, the static layers (34), cache flag off")
mc.LAUNCHER_CACHE[0] = False
c = list(base); r = mc.apply_cache_record(a, c, M(), "ls", "model", 65536, tuned)
check(r is None and "6500" in c, "your own cache flag (not the launcher's): never edited")
# fail, ok, fail: the count restarts at 1 (a good load reset it to 0, which must not read as "no count")
lr.save_cache_fail(cd, "gpu", "b1", "m1", 30000, kvf, "stock", 6500, 7600)
lr.save_cache_ok(cd, "gpu", "b1", "m1", 30000, kvf, "stock", 3200)
lr.save_cache_fail(cd, "gpu", "b1", "m1", 30000, kvf, "stock", 6500, 7600)
check(LK(ctx=30000)["fails"] == 1 and mc.plan_known_cache(6500, LK(ctx=30000)) == 3200, f"fail, ok, fail: fails == 1, not 2 (got {LK(ctx=30000)['fails']}); the good size is still used")
# the auto-tune's retry (tune_retry) then the same failure: the other retries still apply to the plan-as-is load, except the KV retry on a cache command
def tune_case(extra_tuned, mode="oom_always"):
    mark = os.path.join(TMP, "m_tune_" + mode + str(len(extra_tuned))); asked = []; kvasked = []
    if os.path.exists(mark): os.remove(mark)
    def tune_retry(rc, seen):
        return ([sys.executable, fake, mark, mode, "tuned"] + extra_tuned, dict(os.environ))
    rc = mc.run_child([sys.executable, fake, mark, "oom_always"], dict(os.environ), oom_retry=lambda: asked.append(1) or [sys.executable, fake, mark, "oom_once_done", "third"],
                      kv_retry=lambda: kvasked.append(1) or None, tune_retry=tune_retry)
    return rc, int(open(mark).read()), len(asked), len(kvasked)
rc, n, asked, kvn = tune_case([])
check(n == 3 and asked == 1, f"tune retry on a command without the cache: the out-of-memory retry still applies (started {n}x, oom_retry asked {asked}x)")
rc, n, asked, kvn = tune_case(["--moe-cache-mib", "3000"])
check(n == 3 and asked == 1 and kvn == 0, f"tune retry on a cache command: the cache fallback (oom_retry) still applies, the KV retry does not (started {n}x, asked {asked}x, kv asked {kvn}x)")
# a KV abort on the plan-as-is load: the KV retry runs for a command without the cache, never for one with it
rc, n, asked, kvn = tune_case([], "kv_abort_always")
check(kvn == 1, f"tune retry, no cache, KV abort: the KV retry is asked (kv asked {kvn}x)")
rc, n, asked, kvn = tune_case(["--moe-cache-mib", "3000"], "kv_abort_always")
check(kvn == 0, f"tune retry, cache command, KV abort: the KV retry is not asked (kv asked {kvn}x)")
# cache_fallback_retry with no free-memory reading: the plan's static layers and ub, nothing recorded; no static plan: one line, no command
ccmd = ["llama-server", "-c", "65536", "--n-cpu-moe", "999", "-ub", "2048", "-b", "2048", "--moe-cache-mib", "3300"]
said = []; real_say = mc.say; mc.say = lambda m, err=False: said.append(m)
recorded = []
try:
    new = mc.cache_fallback_retry(ccmd, None, {"static_n_cpu_moe": 34, "ub": 1024}, lambda tf: 1 / 0, lambda mib, fr: recorded.append((mib, fr)) or True)
    check(new is not None and "--moe-cache-mib" not in new and new[new.index("--n-cpu-moe") + 1] == "34" and new[new.index("-ub") + 1] == "1024" and not recorded,
          "free memory unknown: the plan's static layers (34) and ub (1024), the cache flag gone, nothing recorded")
    check(any("free GPU memory unknown now" in m and "3300 MiB" in m for m in said), "free memory unknown: the line says so")
    new = mc.cache_fallback_retry(ccmd, None, {"static_n_cpu_moe": 34, "ub": 2048}, lambda tf: 1 / 0, lambda mib, fr: True)
    check(new is not None and new[new.index("-ub") + 1] == "2048", "static ub 2048 keeps -ub 2048 (not forced to 1024)")
    said.clear()
    check(mc.cache_fallback_retry(ccmd, None, {}, lambda tf: 1 / 0, lambda mib, fr: recorded.append(1)) is None and not recorded and any("no second try" in m for m in said),
          "no free-memory reading and no static plan: no command, one 'no second try' line, nothing recorded")
    new = mc.cache_fallback_retry(ccmd, (8 * 2**30, 7 * 2**30), None, lambda tf: (30, 1024), lambda mib, fr: recorded.append((mib, fr)) or True)
    check(new is not None and new[new.index("--n-cpu-moe") + 1] == "30" and new[new.index("-ub") + 1] == "1024" and recorded == [(3300, 7168.0)], "free memory known: the tuner's plan, and the failed size recorded with the free memory")
finally:
    mc.say = real_say

# --- LAUNCHER-1182 (b)+(c): the re-plans' free figure and reserve (one function for the MoE re-plan and the cache fallback) ---
import types  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "planner"))
import gguf_plan  # noqa: E402
_A = lambda room=None, **kw: types.SimpleNamespace(**dict(dict(gpu_margin=None, leave_room=False, room_gib=room), **kw))
_G = 2**30
_TF = (16 * _G, 14.65 * _G)          # (total, free) as llama-server reports them after the failed load
f, r = mc.oom_replan_free(_A(), _TF)
check(f == 14.65 * _G and r == max(gguf_plan.desk_reserve_gb(*_TF)[0], 1.0), "re-plan, no room figure: the fresh figure and the desk reserve (unchanged)")
f, r = mc.oom_replan_free(_A(13.08), _TF)
check(f == 13.08 * _G and r == 1.0, f"re-plan on Windows AMD with a measured room: the room, the 1.0 GB retry floor, no desk reserve on top ({f / _G:.2f} GiB, {r} GB)")
f, r = mc.oom_replan_free(_A(13.08, leave_room=True), _TF)
check(f == 13.08 * _G and r == mc.LEAVE_ROOM_VRAM_GB, f"re-plan on the room with --leave-room: {r} GB")
f, r = mc.oom_replan_free(_A(13.08, gpu_margin=3.0), _TF)
check(f == 13.08 * _G and r == 3.0 * _G / 1e9, "re-plan on the room with --gpu-margin: the user's number as given")
f, r = mc.oom_replan_free(_A(15.0), _TF)
check(f == 14.65 * _G, "re-plan: a room larger than the fresh figure is not used")

# --- LAUNCHER-1324: (1) the dense retry takes a fresh reading, a.vram only when the user gave it; (2) llama-server's FREE figure, not the total; (3) the projector's share ---
_lsfree = {"mib": (2 * 1024, 16 * 1024)}                       # free 2 GiB of 16 GiB total, after the failed load
_real = (mc.WINDOWS, mc.list_devices, mc.pick_gpu_full)
mc.WINDOWS, mc.list_devices, mc.pick_gpu_full = True, (lambda ls, ttl=None: "x"), (lambda listing: ("Vulkan0", "AMD Radeon", _lsfree["mib"][0], _lsfree["mib"][1]))
try:
    _M = types.SimpleNamespace(free_vram_bytes=lambda: None)
    _a = types.SimpleNamespace(vram=14.0, vram_user=None)     # Windows auto-detection set a.vram = 14 GiB at plan time; the user gave no --vram
    got = mc.dense_retry_free(_a, _M, "ls")
    check(got == 2 * _G, f"dense retry: stale 14 GiB at plan time, 2 GiB free now, 16 GiB total: the fresh free figure ({None if got is None else got / _G} GiB)")
    got = mc.dense_retry_free(types.SimpleNamespace(vram=14.0, vram_user=14.0), _M, "ls")
    check(got == 14.0 * _G, "dense retry: the user's own --vram wins")
    got = mc.dense_retry_free(_a, _M, "ls", 2 * _G)
    check(got == max(2 * _G - (2 * _G + mc.MMPROJ_VRAM_HEADROOM), 0.0) == 0.0, "dense retry: a 2 GiB projector comes off the fresh figure (floor 0)")
    _lsfree["mib"] = (10 * 1024, 16 * 1024)
    got = mc.dense_retry_free(_a, _M, "ls", 2 * _G)
    check(abs(got - (10 * _G - 2 * _G - mc.MMPROJ_VRAM_HEADROOM)) < 1, f"dense retry: 10 GiB free, 2 GiB projector: {got / _G:.2f} GiB")
finally:
    mc.WINDOWS, mc.list_devices, mc.pick_gpu_full = _real
f, r = mc.oom_replan_free(_A(), _TF, 2 * _G)
check(abs(f - (14.65 * _G - 2 * _G - mc.MMPROJ_VRAM_HEADROOM)) < 1, f"MoE re-plan: the 2 GiB projector and its headroom come off the fresh figure ({f / _G:.2f} GiB)")
f, r = mc.oom_replan_free(_A(13.08), _TF, 2 * _G)
check(abs(f - (13.08 * _G - 2 * _G - mc.MMPROJ_VRAM_HEADROOM)) < 1, "MoE re-plan on the measured room: the projector comes off the room too")
# DEFAULTS-1761 (compact-1 586b23e2 N1): a --ngram of yours on a MoE model: its buffers (a.ngram_moe_bytes, all slots) come off the re-plan's free figure, fresh figure and room alike
f, r = mc.oom_replan_free(_A(ngram_moe_bytes=2**29), _TF)
check(abs(f - (14.65 * _G - 2**29)) < 1, f"MoE re-plan with --ngram: 512 MiB of n-gram buffers come off the fresh figure ({f / _G:.2f} GiB)")
f, r = mc.oom_replan_free(_A(13.08, ngram_moe_bytes=2**29), _TF, 2 * _G)
check(abs(f - (13.08 * _G - 2 * _G - mc.MMPROJ_VRAM_HEADROOM - 2**29)) < 1, f"MoE re-plan on the room with --ngram and a projector: both come off ({f / _G:.2f} GiB)")

# --- LAUNCHER-1324 critic: the three retry reads of the plan's projector bytes are direct reads (a missing attribute fails loudly) and none was dropped ---
import inspect  # noqa: E402
_src = inspect.getsource(mc.run_launch_plan)
check(_src.count("plan.mm_bytes") == 4 and 'getattr(plan, "mm_bytes"' not in _src,
      f"run_launch_plan: oom_replan_free (x2), dense_retry_free and the retry line each read plan.mm_bytes directly ({_src.count('plan.mm_bytes')} reads)")
check("oom_replan_free(a, tf_, plan.mm_bytes)" in _src and "oom_replan_free(a, tf, plan.mm_bytes)" in _src and "dense_retry_free(a, machine, ls, plan.mm_bytes, raw)" in _src,
      "run_launch_plan: each of the three re-plan sites passes the plan's projector bytes")
check("free_source=retry_free_source(machine)" in _src and _src.count("retry_free_source(machine)") == 3,
      "run_launch_plan: all three re-plans name the source of the fresh reading (the gap matches the plan's)")
# the gap follows the reading's label
_gp_run = gguf_plan.subprocess.run
gguf_plan.subprocess.run = lambda cmd, **k: types.SimpleNamespace(stdout="8188, 7742\n")
try:
    gguf_plan.gpu_total_free_bytes()
    check(gguf_plan.LAST_FREE_SOURCE[0] == "nvidia-smi-free", "gpu_total_free_bytes labels its reading (the re-plan's gap source)")
finally:
    gguf_plan.subprocess.run = _gp_run
_win_saved = mc.WINDOWS
mc.WINDOWS = False          # the Linux case on every runner (Windows CI ran it with WINDOWS True: "llama-server", hidden until the disk fix let the step run)
try:
    check(mc.retry_free_source(types.SimpleNamespace(free_vram_source=lambda: "nvidia-smi-free")) == "nvidia-smi-free", "retry_free_source: the machine's label on Linux (also with the user's --vram: the retry reads the card again)")
finally:
    mc.WINDOWS = _win_saved
mc.WINDOWS = True
try:
    check(mc.retry_free_source(types.SimpleNamespace(free_vram_source=lambda: "nvidia-smi")) == "llama-server", "retry_free_source: llama-server's own figure on Windows")
finally:
    mc.WINDOWS = _win_saved
_i = _src.find('REAL_ROOM.pop("dense_k", None)'); _j = _src.find("dense_oom_replan(cmd, model, ctx")
check(0 <= _i and _j > 0 and abs(_i - _j) < 400, "LAUNCHER-1839 (critic fb1ebf75 N1): a dense OOM re-plan drops REAL_ROOM's dense_k at the re-plan, so the record learns nothing from a start whose -ot changed")
# dense_oom_replan passes the label on: a memory.free label takes the 0.08 GiB gap, none the 0.40 GiB gap (a figure between the two answers differently)
_seen_src = []
_real_dfs = gguf_plan.dense_ffn_split
gguf_plan.dense_ffn_split = lambda *a_, **k_: _seen_src.append(k_.get("free_source")) or None
try:
    mc.dense_oom_replan(["llama-server", "-m", "x"], "x", 8192, False, 4 * _G, 0.25, False, free_source="nvidia-smi-free")
finally:
    gguf_plan.dense_ffn_split = _real_dfs
check(_seen_src == ["nvidia-smi-free"], f"dense_oom_replan hands the free_source to dense_ffn_split ({_seen_src})")
_raw = []
mc.WINDOWS, mc.list_devices, mc.pick_gpu_full = True, (lambda ls, ttl=None: "x"), (lambda listing: ("Vulkan0", "AMD Radeon", 10 * 1024, 16 * 1024))
try:
    _fr = mc.dense_retry_free(types.SimpleNamespace(vram=None, vram_user=None), types.SimpleNamespace(free_vram_bytes=lambda: None), "ls", 2 * _G, _raw)
finally:
    mc.WINDOWS, mc.list_devices, mc.pick_gpu_full = _real
check(_raw == [10 * _G] and _fr < _raw[0], "dense retry: the raw free figure (10 GiB) is kept for the retry line, before the projector's share")

# --- LAUNCHER-1324 round 2: DRIVE the oom_retry closure of run_launch_plan (fake plan and machine; dense_oom_replan, tune and the readings stubbed) ---
import threading  # noqa: E402
_MiB = 2**20


def _drive(cmd, *, mm_bytes, vram, vram_user, windows, free_mib=10 * 1024, src="nvidia-smi-free", tf=(16 * _G, 10 * _G), ncmoe_user=None, dense_file=False):
    """run run_launch_plan on a fake plan up to run_child (stubbed: it hands back oom_retry), call oom_retry() once. -> dict(said, dense (free, free_source) or None, tune (free, free_source) or None, new)"""
    out = {"said": [], "dense": None, "tune": None, "new": None}
    a = types.SimpleNamespace(dry_run=False, project=None, agent=False, open=False, no_warm=True, exact=False, vram=vram, vram_user=vram_user, gpu_margin=None, leave_room=False,
                              room_gib=None, allow_sleep=False, cpu_gpu_split=None)
    machine = types.SimpleNamespace(free_vram_bytes=lambda: None if windows else free_mib * _MiB, free_vram_source=lambda: src)
    pl = mc.LaunchPlan()
    pl.a, pl.extra, pl.machine, pl.commit_refusal = a, [], machine, None
    pl.model, pl.ls, pl.port, pl.ctx, pl.host, pl.cmd, pl.env, pl.key_env = "m.gguf", "ls", 8099, 8192, "127.0.0.1", list(cmd), [], []
    pl.method, pl.win_limit, pl.api_key, pl.alias, pl.slotdir, pl.kv_q8, pl.ncmoe_user = "none (stock)", None, "k", "al", None, False, ncmoe_user
    pl.engine, pl.tuned, pl.autotune, pl.tune_fallback, pl.mm_bytes = "stock", None, None, None, mm_bytes
    saved = {n: getattr(mc, n) for n in ("WINDOWS", "port_busy", "loading_line", "llama_patch_line", "run_child", "list_devices", "pick_gpu_full", "dense_oom_replan", "say", "plan_fit_params", "kv_plan_type", "make_load_recorder", "_LOAD_RECORDER", "is_dense_model")}
    gsave = {n: getattr(gguf_plan, n) for n in ("tune", "gpu_total_free_bytes", "model_layout")}
    def fake_dense(c, model, ctx, kvq, free, margin, user_ot, free_source=None):
        out["dense"] = (free, free_source); return list(c) + ["-ot", "x"], "FFN in RAM"
    def fake_tune(model, ctx, **kw):
        out["tune"] = (kw.get("free"), kw.get("free_source")); return {"n_cpu_moe": 30, "ub": 512}
    mc.WINDOWS, mc.port_busy, mc.loading_line, mc.llama_patch_line = windows, (lambda p: False), (lambda m, k=None, p=None: ""), (lambda ls: "")
    mc.list_devices, mc.pick_gpu_full = (lambda ls, ttl=None: "x"), (lambda listing: ("Vulkan0", "AMD Radeon", free_mib, 16 * 1024))
    mc.dense_oom_replan, mc.plan_fit_params, mc.kv_plan_type, mc.make_load_recorder = fake_dense, (lambda ls: None), (lambda extra, kv: None), (lambda p: None)
    mc.say = lambda msg, err=False: out["said"].append(msg)
    mc.is_dense_model = lambda p: dense_file
    mc.run_child = lambda c, e, **kw: out.__setitem__("new", kw["oom_retry"]()) or 0
    gguf_plan.tune, gguf_plan.gpu_total_free_bytes, gguf_plan.model_layout = fake_tune, (lambda: tf), (lambda m: {"n_layers": 40})
    try:
        mc.run_launch_plan(pl)
    finally:
        for n, v in saved.items():
            setattr(mc, n, v)
        for n, v in gsave.items():
            setattr(gguf_plan, n, v)
    return out


_dense_cmd = ["llama-server", "-m", "m.gguf", "-c", "8192"]
_proj = 600 * _MiB
_share = _proj + mc.MMPROJ_VRAM_HEADROOM
r1 = _drive(_dense_cmd, mm_bytes=_proj, vram=14.0, vram_user=None, windows=True)             # Windows: stale 14 GiB plan reading, llama-server says 10 GiB free now
check(r1["dense"] is not None and abs(r1["dense"][0] - (10 * _G - _share)) < 1, f"driven dense retry, projector: dense_oom_replan gets 10 GiB minus the projector share ({r1['dense'] and r1['dense'][0] / _G:.2f} GiB)")
check(r1["dense"] and r1["dense"][1] == "llama-server", f"driven dense retry on Windows, no user --vram: free_source llama-server ({r1['dense'] and r1['dense'][1]})")
_line = next((m for m in r1["said"] if "trying again once" in m), "")
check("now 10.0 GiB free" in _line and "after the vision projector" in _line and f"{(10 * _G - _share) / _G:.1f} GiB of it for the model" in _line, f"driven dense retry line: raw 10.0 GiB first, then the model's share ({_line[-170:]})")
r2 = _drive(_dense_cmd, mm_bytes=0, vram=14.0, vram_user=None, windows=True)
check("after the vision projector" not in next((m for m in r2["said"] if "trying again once" in m), ""), "driven dense retry, no projector: the line has no projector clause")
r3 = _drive(_dense_cmd, mm_bytes=_proj, vram=6.0, vram_user=6.0, windows=False)             # the user's own --vram wins, the label is None like the plan's
check(r3["dense"] and abs(r3["dense"][0] - (6 * _G - _share)) < 1 and r3["dense"][1] is None, f"driven dense retry with the user's --vram: their 6 GiB minus the share, free_source None ({r3['dense']})")
r4 = _drive(_dense_cmd, mm_bytes=_proj, vram=None, vram_user=None, windows=False, free_mib=5 * 1024)
check(r4["dense"] and abs(r4["dense"][0] - (5 * _G - _share)) < 1 and r4["dense"][1] == "nvidia-smi-free", f"driven dense retry on Linux, no --vram: the fresh reading and its label ({r4['dense']})")
_moe_cmd = ["llama-server", "-m", "m.gguf", "-c", "8192", "--n-cpu-moe", "20", "-ub", "1024"]
r5 = _drive(_moe_cmd, mm_bytes=_proj, vram=6.0, vram_user=6.0, windows=False, tf=(16 * _G, 9 * _G), src="nvidia-smi-free")
check(r5["tune"] and abs(r5["tune"][0] - (9 * _G - _share)) < 1 and r5["tune"][1] == "nvidia-smi-free", f"driven MoE re-plan with a user --vram: the fresh reading minus the share, labelled by the reading, not 'user' ({r5['tune']})")
r6 = _drive(_moe_cmd, mm_bytes=_proj, vram=None, vram_user=None, windows=True, tf=(16 * _G, 9 * _G))
check(r6["tune"] and r6["tune"][1] == "llama-server", f"driven MoE re-plan on Windows: free_source llama-server ({r6['tune']})")
check(r5["new"] and "--n-cpu-moe" in r5["new"] and r5["new"][r5["new"].index("--n-cpu-moe") + 1] == "30", "driven MoE re-plan: the new command has the tuner's layer count")

# LAUNCHER-1324 (real laptop out-of-memory, 2026-12-05): with --no-auto-fit a dense model's command keeps --n-cpu-moe; the retry took the expert-model path, moved
# "999 -> 1000 layers of experts" and ran out of memory again
_nofit = ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "999", "-c", "8192", "-ub", "512"]
r7 = _drive(_nofit, mm_bytes=0, vram=None, vram_user=None, windows=False, dense_file=True)
check(r7["dense"] is not None and r7["tune"] is None and r7["new"] and "-ot" in r7["new"], f"dense model with --n-cpu-moe in its command (--no-auto-fit): the dense retry, not the expert re-plan ({r7['dense']}, {r7['tune']})")
r8 = _drive(_nofit, mm_bytes=0, vram=None, vram_user=None, windows=False, dense_file=True, ncmoe_user="5")
check(r8["new"] is None, "your own --n-cpu-moe: no retry, as before")

sys.exit(1 if fails else 0)
# ==== end: oom_retry_test ====
# ==== case: on_demand_test ====
#!/usr/bin/env python3
"""Tests for `njae on-demand` (bin/moe_cache_on_demand.py) with a fake model server: no model, no llama-server; Linux and Windows.

  1. without the key: 401 and the model is not started; /health and /v1/models, /props answer without starting it
  2. the first request starts the server; streaming (SSE) passes through piece by piece; local origins get CORS, other origins do not
  3. idle stop after the set time; the next request starts it again
  4. a server that dies by itself is started again by the next request; an agent that hangs up mid-stream does not break the endpoint
  5. option checks (on-demand owns --port), the systemd unit text, connect's default URL follows the on-demand port
  6. two models (N9): the request's "model" picks one, one runs at a time, a swap waits for a running stream, --add / --remove, connect lists both
  7. the port accepts at once, while the launcher's dry run still checks the options; an early request is answered after it

   python3 tests/on_demand_test.py
"""
import signal, io, contextlib
import atexit, http.client, json, os, shutil, socket, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="od-test-")
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))
os.environ["XDG_CACHE_HOME"] = TMP           # before the import: the key, choice and log go to a scratch folder
os.environ["XDG_CONFIG_HOME"] = TMP
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402
import moe_cache_on_demand as od  # noqa: E402

FAKE = os.path.join(TMP, "fake_server.py")
open(FAKE, "w").write(r'''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
key = os.environ.get("LLAMA_API_KEY")
time.sleep(0.5)                                   # "loading the model"
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        if self.headers.get("Origin") == "http://localhost:3000": self.send_header("Access-Control-Allow-Origin", "http://localhost:3000")
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": return self.send(200, {"status": "ok"})
        if self.headers.get("Authorization") != "Bearer " + key: return self.send(401, {"error": "key"})
        if self.path == "/v1/models": return self.send(200, {"object": "list", "data": [{"id": os.environ.get("FAKE_ID", "fake-real"), "object": "model"}]})
        if self.path == "/props": return self.send(200, {"default_generation_settings": {"n_ctx": 12345}})
        if self.path == "/crash": os._exit(3)
        self.send(404, {})
    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer " + key: return self.send(401, {"error": "key"})
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        open(os.path.join(os.environ["XDG_CACHE_HOME"], "lastreq"), "w").write(json.dumps(req))     # AGENTS-061: what the model server was sent
        if not req.get("stream"):
            return self.send(200, {"choices": [{"message": {"content": "hello " + req["messages"][0]["content"] + " from " + os.environ.get("FAKE_ID", "fake-real")}}]})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked")
        if self.headers.get("Origin") == "http://localhost:3000": self.send_header("Access-Control-Allow-Origin", "http://localhost:3000")
        self.end_headers()
        try:
            for i in range(req.get("n", 5)):
                d = b"data: " + json.dumps({"i": i, "t": time.monotonic()}).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(d), d)); self.wfile.flush(); time.sleep(0.3)
            d = b"data: [DONE]\n\n"; self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(d), d))
        except OSError:
            open(os.path.join(os.environ["XDG_CACHE_HOME"], "hangup"), "w").write("1")
print("fake server on", port, flush=True)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""), flush=True)
    if not ok:
        fails.append(name)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = free_port()
lines = []
choice = {"model": os.path.join(TMP, "Fake-Model-00001-of-00002.gguf"), "args": ["--ctx", "70000"], "env": {}}
b = od.Backend(choice, launcher=[sys.executable, FAKE], idle_min=2 / 60, start_timeout=30, log=lambda m: (lines.append(m), print("     log:", m)))
srv = od.serve(b, PORT)
threading.Thread(target=srv.serve_forever, daemon=True).start()
KEY = mc.stored_key()


def req(method, path, body=None, key=KEY, origin=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    if origin: h["Origin"] = origin
    c.request(method, path, json.dumps(body) if body is not None else None, h)
    return c, c.getresponse()


def get(path, **kw):
    c, r = req("GET", path, **kw)
    out = r.status, r.read().decode(), r
    c.close()
    return out


# Hold one incomplete body while competing requests arrive. No model should start.
srv.body_limit = 10
hold = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
hold.putrequest("POST", "/v1/chat/completions")
hold.putheader("Authorization", "Bearer " + KEY)
hold.putheader("Content-Length", "9")
hold.endheaders()
hold.send(b"x")
end = time.monotonic() + 5
while not srv.body_bytes and time.monotonic() < end:
    time.sleep(0.01)
check("pending body reserves its full length", srv.body_bytes == 9)
for chunked in (False, True):
    client = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    client.request("POST", "/v1/chat/completions", [b"{}"] if chunked else b"{}",
                   {"Authorization": "Bearer " + KEY}, encode_chunked=chunked)
    response = client.getresponse()
    check(f"concurrent body over budget refused, chunked={chunked}", response.status == 503)
    response.read()
    client.close()
hold.close()
end = time.monotonic() + 5
while srv.body_bytes and time.monotonic() < end:
    time.sleep(0.01)
check("disconnect returns the aggregate body reservation", srv.body_bytes == 0)
srv.body_limit = od.Server.body_limit
chat = {"messages": [{"role": "user", "content": "there"}]}

# 1
c, r = req("POST", "/v1/chat/completions", chat, key=None)
check("no key: 401", r.status == 401, r.status); c.close()
c, r = req("POST", "/v1/chat/completions", chat, key="wrong")
check("wrong key: 401", r.status == 401, r.status); c.close()
check("no key: the model was not started", b.p is None and b.state == "idle")
st, body, _ = get("/health", key=None)
check("/health without key, idle", st == 200 and json.loads(body)["on_demand"] == "idle", body)
st, body, _ = get("/v1/models")
check("/v1/models while idle: the alias, without starting", st == 200 and json.loads(body)["data"][0]["id"] == "Fake-Model" and b.p is None, body)
st, body, _ = get("/props")
check("/props while idle: the context from --ctx", st == 200 and json.loads(body)["default_generation_settings"]["n_ctx"] == 70000, body)
st, body, _ = get("/v1/models", key=None)
check("/v1/models without key: 401 (connect finds the stored key this way)", st == 401, st)
c, r = req("OPTIONS", "/v1/chat/completions", origin="http://127.0.0.1:5173")
check("preflight from a local page: allowed", r.getheader("Access-Control-Allow-Origin") == "http://127.0.0.1:5173", r.getheaders()); r.read(); c.close()
c, r = req("OPTIONS", "/v1/chat/completions", origin="https://evil.example")
check("preflight from another site: no CORS header", r.getheader("Access-Control-Allow-Origin") is None, r.getheaders()); r.read(); c.close()


def raw(head, body=b"", key=None, wait=5):
    """Send a hand-made request; returns (first line of the answer, seconds taken)."""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=wait)
    t = time.monotonic()
    s.sendall(head.encode() + (f"Authorization: Bearer {key}\r\n" if key else "").encode() + b"\r\n" + body)
    try:
        first = s.recv(4096).split(b"\r\n")[0].decode()
    except socket.timeout:
        first = "timeout"
    s.close()
    return first, time.monotonic() - t


# audit 2026-10-29 D1: the body is not read before the key matched (a 2 GB Content-Length without key is answered at once, nothing sent)
first, dt = raw("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2000000000\r\n")
check("no key + 2 GB Content-Length: 401 at once, body never read", first.endswith("401 Unauthorized") and dt < 2, (first, dt))
first, dt = raw("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\n", key=KEY)
check("Content-Length -1 with key: 400 at once (not a read to EOF)", first.endswith("400 Bad Request") and dt < 2, (first, dt))
first, dt = raw("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9000000000\r\n", key=KEY)
check("Content-Length above the cap with key: 413", " 413 " in first and dt < 2, (first, dt))
check("on-demand handler has a socket timeout (D2)", (od.Handler.timeout or 0) > 0, od.Handler.timeout)
first, _ = raw("GET / HTTP/1.1\r\nHost: rebind.example:%d\r\n" % PORT)
check("GET / without key from a foreign Host (DNS rebinding): 401, no model list (D3)", first.endswith("401 Unauthorized"), first)
first, _ = raw("GET / HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % PORT)
check("GET / without key from 127.0.0.1: the text page", first.endswith("200 OK"), first)


def host_get(path, host):
    """GET with a hand-set Host header: (status, body)."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    c.putrequest("GET", path, skip_host=1)      # putrequest would add its own Host header: send exactly the one under test
    c.putheader("Host", host)
    c.endheaders()
    r = c.getresponse()
    body = r.read().decode()
    c.close()
    return r.status, body


st, body = host_get("/health", "evil.example")
check("/health with a foreign Host (DNS rebinding): 403 forbidden host", st == 403 and json.loads(body).get("error") == "forbidden host", (st, body))
st, body = host_get("/v1/health", "evil.example")
check("/v1/health with a foreign Host: 403 too", st == 403, (st, body))
st, body = host_get("/health", "127.0.0.1:%d" % PORT)
check("/health with the loopback Host: 200 as before", st == 200 and json.loads(body)["status"] == "ok", (st, body))
st, body = host_get("/health", "localhost:%d" % PORT)
check("/health with localhost as Host: 200", st == 200, (st, body))
check("audit checks did not start the model", b.p is None, b.state)

for p in ("/api/v1/models", "/api/tags", "/v1/props", "/version"):      # Hermes' server-type probes: llama-server's own 404, model not started
    st, body, _ = get(p, key=KEY)
    check(f"{p} while idle: 404 without starting the model", st == 404 and b.p is None, (st, body))
# 2
t0 = time.monotonic()
st, body, r = get("/v1/models", key=KEY)       # still idle: answered locally
c, r = req("POST", "/v1/chat/completions", dict(chat, stream=True), origin="http://localhost:3000")
check("first request starts the server", r.status == 200 and b.state == "ready" and b.p is not None, (r.status, b.state))
check("streaming answer is chunked", (r.getheader("Transfer-Encoding") or "").lower() == "chunked", r.getheaders())
check("CORS header from the server passes through", r.getheader("Access-Control-Allow-Origin") == "http://localhost:3000", r.getheaders())
got = []
while True:
    piece = r.read1(65536)
    if not piece:
        break
    for ln in piece.split(b"\n"):
        if ln.startswith(b"data: {"):
            got.append((time.monotonic(), json.loads(ln[6:])["t"]))
c.close()
check("5 SSE events arrive", len(got) == 5, got)
check("each event arrives when it is sent (not all at the end)", got and max(a - s for a, s in got) < 0.25, [round(a - s, 2) for a, s in got])
st, body, _ = get("/v1/models")
check("/v1/models while ready: the real server's answer", json.loads(body)["data"][0]["id"] == "fake-real", body)
st, body, _ = get("/props")
check("/props while ready: proxied", json.loads(body)["default_generation_settings"]["n_ctx"] == 12345, body)
c, r = req("POST", "/v1/chat/completions", chat, origin="https://evil.example")
body = r.read().decode(); c.close()
check("non-streaming answer", r.status == 200 and "hello there" in body, body)
check("another site's origin gets no CORS header", r.getheader("Access-Control-Allow-Origin") is None, r.getheaders())
check("one start log line", sum("starting" in x for x in lines) == 1, lines)

# 3: a stream that lasts longer than the idle time keeps it running
c, r = req("POST", "/v1/chat/completions", dict(chat, stream=True, n=10))
r.read(); c.close()
check("a 3 s stream with a 2 s idle time: not stopped meanwhile", not any("stopped" in x for x in lines), lines)
pid1 = b.p.pid
t = time.monotonic()
while b.state != "idle" and time.monotonic() - t < 20:
    time.sleep(0.2)
check("idle stop", b.state == "idle" and b.p.poll() is not None, b.state)
check("one stop log line", sum("stopped" in x for x in lines) == 1, lines)
st, body, _ = get("/v1/models")
check("after the stop: the model list from the last run, without starting", json.loads(body)["data"][0]["id"] == "fake-real" and b.state == "idle", body)
c, r = req("POST", "/v1/chat/completions", chat); body = r.read().decode(); c.close()
check("second request starts it again", r.status == 200 and b.state == "ready" and b.p.pid != pid1, (r.status, b.state))

# 4
c, r = req("GET", "/crash")
try:
    r.read()
except Exception:
    pass
c.close()
t = time.monotonic()
while b.p.poll() is None and time.monotonic() - t < 10:
    time.sleep(0.1)
time.sleep(0.5)
check("a server that dies is noticed", b.state == "idle" and any("ended by itself" in x for x in lines), lines[-1:])
c, r = req("POST", "/v1/chat/completions", chat); body = r.read().decode(); c.close()
check("the next request starts it again", r.status == 200 and "hello" in body, body)
c, r = req("POST", "/v1/chat/completions", dict(chat, stream=True, n=20))
r.read1(100)
c.sock.shutdown(socket.SHUT_RDWR); c.close()          # the agent hangs up mid-answer
t = time.monotonic()
while not os.path.exists(os.path.join(TMP, "hangup")) and time.monotonic() - t < 10:
    time.sleep(0.2)
check("a hang-up reaches the server (it stops generating)", os.path.exists(os.path.join(TMP, "hangup")))
c, r = req("POST", "/v1/chat/completions", chat); body = r.read().decode(); c.close()
check("the endpoint still answers after a hang-up", r.status == 200, r.status)
t = time.monotonic()
while b.active and time.monotonic() - t < 5:     # the hung-up stream's thread ends at its next write (the fake sends every 0.3 s)
    time.sleep(0.1)
check("no request is counted as running", b.active == 0, b.active)
# N3: the earlier idle stage asks the plugin (in llama-server, the launcher's child) to give its cache's RAM back, once, and the server stays
import moe_cache_ui as ui
asked = []
_real_child_pid = ui.child_pid      # LAUNCHER-1861 (b): the stops below read the child pid to wait for it; the fake 4242 is restored before them, so no stop waits on a pid this test does not own
ui.child_pid, ui.ask_idle_release = (lambda pid: 4242), (lambda pid: asked.append(pid) or True)
b.idle, b.release, b.released, b.last = 60, 0.5, False, od._clock()      # the code under test's own clock
threading.Thread(target=b.watch, args=(0.2,), daemon=True).start()
t = time.monotonic()
while not asked and time.monotonic() - t < 10:
    time.sleep(0.1)
time.sleep(1)
check("idle release: the plugin is asked once, the server keeps running", asked == [4242] and b.state == "ready" and b.running(), (asked, b.state))
check("idle release: logged", any("RAM goes back to the system" in x for x in lines), lines[-1:])
c, r = req("POST", "/v1/chat/completions", chat); body = r.read().decode(); c.close()
check("idle release: the next request is answered by the same server, and the stage is armed again", r.status == 200 and not b.released, (r.status, b.released))
ui.child_pid = _real_child_pid      # LAUNCHER-1861 (b): see the note above
b.release = 0
b.stop("test end")
srv.shutdown(); srv.server_close()

# 5
env = dict(os.environ)
open(choice["model"], "wb").close()
r = subprocess.run([sys.executable, os.path.join(ROOT, "bin", "moe_cache.py"), "on-demand", choice["model"], "--port", str(free_port()), "--agent"], capture_output=True, text=True, env=env)
check("on-demand refuses launcher options it sets itself", r.returncode != 0 and "--agent" in r.stderr, r.stderr[-300:])
check("model alias drops the shard suffix", od.model_alias("/m/Q-00001-of-00003.gguf", []) == "Q")
check("model alias follows --alias after --", od.model_alias("/m/Q.gguf", ["--ram", "4", "--", "--alias", "mine"]) == "mine")
check("local origins", all(od.local_origin(o) for o in ("http://localhost", "http://127.0.0.1:8070", "https://[::1]:3000")) and
      not any(od.local_origin(o) for o in ("http://localhost.evil.com", "http://evil.com", "null", "")))
u = od.unit_text()
check("systemd unit runs the listener", "ExecStart=" in u and "on-demand" in u and "WantedBy=default.target" in u, u)
check("connect default: 8080 without on-demand", mc.default_agent_url() == "http://127.0.0.1:8080")
od.save_choice({"model": "/m/x.gguf", "args": [], "port": 8123})
check("connect default follows the on-demand port", mc.default_agent_url() == "http://127.0.0.1:8123")

# 6: two models, swapped by the request's model name (N9)
PORT = free_port()
lines.clear()
other = {"model": os.path.join(TMP, "Other-Coder.gguf"), "args": [], "env": {"FAKE_ID": "Other-Coder"}}
mk = lambda c: od.Backend(c, launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=lambda m: (lines.append(m), print("     log:", m)))
A, B = mk(dict(choice, seen={})), mk(other)
pool = od.Pool([A, B], drain_timeout=20)
srv = od.serve(pool, PORT)
threading.Thread(target=srv.serve_forever, daemon=True).start()
st, body, _ = get("/v1/models")
ids = [m["id"] for m in json.loads(body)["data"]]
check("two models: /v1/models lists both, nothing started", ids == ["Fake-Model", "Other-Coder"] and not A.running() and not B.running(), ids)
c, r = req("POST", "/v1/chat/completions", dict(chat, model="Other-Coder")); body = r.read().decode(); c.close()
check("model name picks the second model", r.status == 200 and "from Other-Coder" in body and B.running() and not A.running(), body)
st, body, _ = get("/health", key=None)
check("/health names the running model", json.loads(body).get("model") == "Other-Coder", body)
st, body, _ = get("/v1/models")
check("while one runs: /v1/models still lists both", [m["id"] for m in json.loads(body)["data"]] == ["Fake-Model", "Other-Coder"], body)
c, r = req("POST", "/v1/chat/completions", dict(chat, model="Fake-Model")); body = r.read().decode(); c.close()
check("the other name swaps: first stopped, default started", r.status == 200 and "from fake-real" in body and A.running() and not B.running(), body)
check("the swap is in the log", any("switching from Other-Coder to Fake-Model" in x for x in lines), lines)
c, r = req("POST", "/v1/chat/completions", chat); body = r.read().decode(); c.close()
check("no model name: the running model answers (no swap)", "from fake-real" in body and A.running(), body)
c, r = req("POST", "/v1/chat/completions", dict(chat, model="no-such-model")); body = r.read().decode(); c.close()
check("unknown model name: the running model answers (llama-server ignores the field too)", "from fake-real" in body and not B.running(), body)
c, r = req("POST", "/v1/chat/completions", dict(chat, model="Fake-Model.gguf")); body = r.read().decode(); c.close()
check("the file name with .gguf picks it too", "from fake-real" in body, body)
# a swap waits until the running model's stream has ended
res = {}
def streamer():
    c, r = req("POST", "/v1/chat/completions", dict(chat, model="Fake-Model", stream=True, n=8))
    res["events"] = r.read().decode().count("data: {"); res["end"] = time.monotonic(); c.close()
th = threading.Thread(target=streamer); th.start()
time.sleep(0.6)
c, r = req("POST", "/v1/chat/completions", dict(chat, model="Other-Coder")); body = r.read().decode(); res["swap"] = time.monotonic(); c.close()
th.join(30)
check("a swap waits for the running stream: all 8 events arrive", res.get("events") == 8, res)
check("and the other model answers after the stream ended", "from Other-Coder" in body and res.get("swap", 0) >= res.get("end", 1e18), (body, res))
pool.stop("test end")
srv.shutdown(); srv.server_close()
check("pool stop: nothing left running", not A.running() and not B.running())

# --add / --remove on the remembered choice (the launcher's dry run faked), and connect lists both models for OpenCode
real_launcher = od.LAUNCHER
od.LAUNCHER = [sys.executable, "-c", "pass"]
open(other["model"], "wb").close()
od.save_choice({"model": choice["model"], "args": ["--ctx", "70000"], "env": {}, "port": 8123, "idle": 15})
_ls_env = os.environ.get("LLAMA_SERVER")
os.environ["LLAMA_SERVER"] = os.path.join(TMP, "no-such-llama-server")      # audit 2026-10-29 A1: a missing llama-server is refused at setup
try:
    od.on_demand([other["model"], "--ram", "8", "--add"]); miss = None
except SystemExit as e:
    miss = str(e)
check("on-demand setup refuses a llama-server that does not exist (not a 503 at the first request)", miss and "llama-server not found" in miss, miss)
os.environ["LLAMA_SERVER"] = sys.executable                                   # any existing program: the dry run is faked here
rc = od.on_demand([other["model"], "--ram", "8", "--add"])
c6 = od.load_choice()
check("--add keeps the default and adds the second model", rc == 0 and c6["model"] == choice["model"] and [e["model"] for e in c6["extra"]] == [other["model"]]
      and c6["extra"][0]["args"] == ["--ram", "8"], c6)
od.on_demand([other["model"], "--ram", "12", "--add"])
c6 = od.load_choice()
check("--add again with the same name replaces it (no duplicate)", len(c6["extra"]) == 1 and c6["extra"][0]["args"] == ["--ram", "12"], c6)
try:
    od.on_demand([choice["model"], "--add"]); dup = None
except SystemExit as e:
    dup = str(e)
check("--add of the default's name is refused", dup and "already the default" in dup, dup)
try:
    od.on_demand(["--remove", "Fake-Model"]); rm = None
except SystemExit as e:
    rm = str(e)
check("--remove of the default is refused (replace it instead)", rm and "replaced, not removed" in rm, rm)
check("the added model keeps the full llama-server path (autostart has no shell PATH)", all(e["env"].get("LLAMA_SERVER") == sys.executable for e in od.load_choice()["extra"]), od.load_choice()["extra"])
# TOOLS-1875 I1/Q1/Q2: a relative --llama-server is saved absolute, the LAST of two flags wins (as in the launcher), earlier ones stay as typed
_rel_ls = os.path.join(TMP, "fake-ls-rel")
open(_rel_ls, "w").close(); os.chmod(_rel_ls, 0o755)
_old_cwd = os.getcwd()
os.chdir(TMP)
try:
    od.on_demand([other["model"], "--ram", "9", "--add", "--llama-server", "no-such-first", "--llama-server", "fake-ls-rel"])
finally:
    os.chdir(_old_cwd)
_e = [e for e in od.load_choice()["extra"] if e["model"] == other["model"]][0]
check("on-demand saves a relative --llama-server as the absolute path, using the last of two flags (the first one need not exist)",
      _e["args"] == ["--ram", "9", "--llama-server", "no-such-first", "--llama-server", os.path.join(TMP, "fake-ls-rel")], _e["args"])
# TOOLS-1875 L1: the launcher's parser reads --llama / --llama-s as --llama-server, so on-demand must resolve it the same way (it checked the default server and saved the relative path)
os.chdir(TMP)
try:
    od.on_demand([other["model"], "--ram", "9", "--add", "--llama", "fake-ls-rel"])
    _e2 = [e for e in od.load_choice()["extra"] if e["model"] == other["model"]][0]
    od.on_demand([other["model"], "--ram", "9", "--add", "--llama-s=fake-ls-rel"])
    _e3 = [e for e in od.load_choice()["extra"] if e["model"] == other["model"]][0]
    _l1_miss = ""
    try:
        od.on_demand([other["model"], "--ram", "9", "--add", "--ll", "no-such-abbrev"])
    except SystemExit as e:
        _l1_miss = str(e)
finally:
    os.chdir(_old_cwd)
check("on-demand resolves a shortened --llama flag: saved as the absolute path (the check runs on that program, not the default)",
      _e2["args"] == ["--ram", "9", "--llama-server", os.path.join(TMP, "fake-ls-rel")]
      and _e3["args"] == ["--ram", "9", "--llama-server=" + os.path.join(TMP, "fake-ls-rel")], (_e2, _e3))
check("a shortened --llama naming a missing program is refused as llama-server not found", "llama-server not found: no-such-abbrev" in _l1_miss, _l1_miss)
check("--remove forgets an added model", od.on_demand(["--remove", "Other-Coder"]) == 0 and od.load_choice()["extra"] == [], od.load_choice())
# AUD-029: a user --api-key is not written to on-demand.json (0600, folder 0700), not put on the launcher's argv, and still the listener's key
DUMP = os.path.join(TMP, "plan_dump.json")
od.LAUNCHER = [sys.executable, "-c", "import json,os,sys; json.dump({'argv': sys.argv, 'key': os.environ.get('LLAMA_API_KEY')}, open(sys.argv[1], 'w'))", DUMP]
SECRET = "sekrit-key-0123456789"
os.chmod(mc.CACHE_DIR, 0o755)                 # an existing folder with default permissions
rc = od.on_demand([choice["model"], "--ram", "8", "--status", "--", "--api-key", SECRET])      # --status: remember it, do not listen
saved = open(od.CHOICE_FILE).read()
dump = json.load(open(DUMP))
check("api-key: on-demand.json does not contain the key", rc == 0 and SECRET not in saved and "--api-key" not in saved, saved)
check("api-key: the other options are kept", json.loads(saved)["args"][:2] == ["--ram", "8"], saved)
if os.name != "nt":
    check("api-key: on-demand.json is mode 0600", (os.stat(od.CHOICE_FILE).st_mode & 0o777) == 0o600, oct(os.stat(od.CHOICE_FILE).st_mode))
    check("api-key: the cache folder is tightened to 0700", (os.stat(mc.CACHE_DIR).st_mode & 0o777) == 0o700, oct(os.stat(mc.CACHE_DIR).st_mode))
    check("api-key: the key file is mode 0600", (os.stat(od.CUSTOM_KEY_FILE).st_mode & 0o777) == 0o600)
check("api-key: not in the --plan-json subprocess argv, given by environment", SECRET not in " ".join(dump["argv"]) and dump["key"] == SECRET, dump)
check("api-key: no leftover temp files", not [f for f in os.listdir(mc.CACHE_DIR) if f.endswith(".tmp")], os.listdir(mc.CACHE_DIR))
bk = od.Backend(od.load_choice())
check("api-key: the listener still uses the given key", bk.key == SECRET and SECRET not in " ".join(bk.cmd(1234)), bk.key)
od.on_demand([choice["model"], "--ram", "8", "--status"])
check("api-key: a new default without a key keeps the custom key (SERVER-624)", os.path.exists(od.CUSTOM_KEY_FILE) and od.Backend(od.load_choice()).key == SECRET)
od.on_demand([choice["model"], "--port", "8099", "--status"])          # a port or idle change, as the control page does
check("api-key: a port change keeps the custom key", od.Backend(od.load_choice()).key == SECRET)
# TOOLS-1875 F2: the launcher's parser reads --api as --api-key and --por as --port, so on-demand must too (key in on-demand.json / argv; backend port clash)
SECRET2, K1, K2 = "sekrit-abbrev-777", "first-key-111", "second-key-222"
od.on_demand([choice["model"], "--ram", "8", "--status", "--api", SECRET2])
saved = open(od.CHOICE_FILE).read(); dump = json.load(open(DUMP))
check("F2: a shortened --api KEY is kept out of on-demand.json and the launcher's argv, and is the listener's key",
      SECRET2 not in saved and "--api" not in saved and SECRET2 not in " ".join(dump["argv"]) and dump["key"] == SECRET2 and od.Backend(od.load_choice()).key == SECRET2, (saved, dump))
od.on_demand([choice["model"], "--ram", "8", "--status", "--api-key", K1, "--api-key=" + K2])
saved = open(od.CHOICE_FILE).read(); dump = json.load(open(DUMP))
check("F2: with two --api-key flags none is saved or on the argv, and the last one is the key (as in the launcher)",
      K1 not in saved and K2 not in saved and "--api-key" not in saved and K1 not in " ".join(dump["argv"]) and K2 not in " ".join(dump["argv"])
      and dump["key"] == K2 and od.Backend(od.load_choice()).key == K2, (saved, dump))
for _short, _full in (("--por", "--port"), ("--plan-j", "--plan-json"), ("--dry", "--dry-run"), ("--op", "--open"), ("--agen", "--agent")):
    _own = ""
    try:
        od.on_demand([choice["model"], "--ram", "8", "--status", _short, "9000"])
    except SystemExit as e:
        _own = str(e)
    check(f"F2: {_short} (= {_full}) is refused as an option on-demand sets itself", f"on-demand sets {_full} itself" in _own, _own)
# TOOLS-1900 N1: a word that starts with -- after --api-key is the next option, not the key: it stays on the launcher's argv, where the real launcher refuses it
od.on_demand([choice["model"], "--ram", "8", "--status", "--api-key", "--mtp"])
dump = json.load(open(DUMP))
check("N1: --api-key followed by --mtp keeps both on the launcher's argv (the key is not '--mtp'; the dry run refuses it)",
      "--api-key" in dump["argv"] and "--mtp" in dump["argv"] and dump["key"] != "--mtp", dump)
check("N1: take_api_key_from_args leaves '--api-key --por' alone and still takes a real key after it",
      (lambda a: mc.take_api_key_from_args(a, launcher_words=True) is None and a == ["--api-key", "--por", "9"])(["--api-key", "--por", "9"])
      and (lambda a: mc.take_api_key_from_args(a, launcher_words=True) == "k9" and a == ["--api-key", "--por", "9"])(["--api-key", "--por", "9", "--api-key", "k9"]))
# TOOLS-1900 N2: a choice saved before shortened flags were expanded is read as the launcher reads it when the backend loads it
_old = dict(od.load_choice(), args=["--ram", "8", "--api", "old-key-1", "--por", "9000", "--llama", "x", "--", "--thr", "4"])
_bk = od.Backend(_old)
_cmd = _bk.cmd(1234)
check("N2: Backend of a choice with short flags: the key is taken from --api, no --por/--api reaches the command, the listener's --port stays the only one, flags after -- stay as typed",
      _bk.key == "old-key-1" and "old-key-1" not in " ".join(_cmd) and "--por" not in _cmd and "--api" not in _cmd and "9000" not in _cmd
      and _cmd.count("--port") == 1 and _cmd[_cmd.index("--port") + 1] == "1234" and "--llama-server" in _cmd and _cmd[-2:] == ["--thr", "4"], _cmd)
# TOOLS-1900 F1: after `--` the words belong to the model server's own parser, which always takes the next word as the key, so `-- --api-key --x` still takes (and removes) the key
_a = ["--ram", "8", "--", "--api-key", "--x", "-c", "512"]
check("F1: `-- --api-key --x` takes --x as the key and removes both words, a launcher-side `--api-key --x` is left alone",
      od.take_choice_key(_a) == "--x" and _a == ["--ram", "8", "--", "-c", "512"]
      and (lambda b: od.take_choice_key(b) is None and b == ["--api-key", "--x", "--ram", "8"])(["--api-key", "--x", "--ram", "8"])
      and (lambda b: od.take_choice_key(b) == "z" and b == ["--api-key", "--mtp"])(["--api-key", "--mtp", "--", "--api-key", "z"]))
od.on_demand([choice["model"], "--ram", "8", "--status", "--", "--api-key", "--x"])
dump = json.load(open(DUMP)); saved = open(od.CHOICE_FILE).read()
check("F1: through on_demand(): the key after -- is not on the launcher's argv or in on-demand.json", "--x" not in " ".join(dump["argv"]) and "--x" not in saved and dump["key"] == "--x", (dump, saved))
# TOOLS-1900 F2/F3/F4: a choice saved before the fix (--api KEY, --ct) is masked in --status, read right by Backend, and its key moved to the key file when loaded
import contextlib, io
_old_choice = {"model": choice["model"], "args": ["--ram", "8", "--api", "old-key-9", "--ct", "32768"], "env": {}, "port": 8123, "idle": 15}
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    od.status(_old_choice)       # as an older file is handed over
check("F2: --status never prints a saved key and writes shortened flags out", "old-key-9" not in _buf.getvalue() and "--api-key (hidden)" in _buf.getvalue() and "--ctx 32768" in _buf.getvalue(), _buf.getvalue())
od.save_choice(_old_choice)
_loaded = od.load_choice()
check("F4: loading an old choice moves its key out of on-demand.json into the 0600 key file", "old-key-9" not in open(od.CHOICE_FILE).read() and "old-key-9" not in " ".join(_loaded["args"]) and od.custom_key() == "old-key-9", open(od.CHOICE_FILE).read())
_bk = od.Backend({"model": choice["model"], "args": ["--ram", "8", "--ct", "32768"], "env": {}})
check("F3: Backend of a choice with a shortened --ct reads the context as --ctx", _bk.ctx == 32768, _bk.ctx)
# TOOLS-1900 critic c147c111: N2 (--add with a key is refused), N1/N7 (an added model's key leaves the file), N3 (an existing different key file: one line and a warning, never silent),
# N7 (a second load changes nothing), N9 (files that cannot be written: one line, the key stays)
_refused_add = ""
try:
    od.on_demand([other["model"], "--ram", "9", "--add", "--api-key", "XK-add"])
except SystemExit as e:
    _refused_add = str(e)
check("N2: --add with --api-key is refused with a plain message (the key used to be dropped silently)", "cannot be given with --add" in _refused_add and "XK-add" not in _refused_add, _refused_add)
od.save_custom_key("K-existing")
od.save_choice({"model": choice["model"], "args": ["--ram", "8", "--api", "K-new"], "env": {}, "port": 8123, "idle": 15,
                "extra": [{"model": other["model"], "args": ["--ram", "9", "--api", "XK-dead"], "env": {}}]})
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _l = od.load_choice()
_raw = open(od.CHOICE_FILE).read()
check("N3: an existing different key file is replaced with a warning line, no key value printed",
      od.custom_key() == "K-new" and "WARNING" in _buf.getvalue() and "K-new" not in _buf.getvalue() and "K-existing" not in _buf.getvalue(), _buf.getvalue())
check("N1/N7: an added model's key is dropped from the file and the load says so; the other options are kept",
      "XK-dead" not in _raw and "K-new" not in _raw and "removed the API key of an added model" in _buf.getvalue() and _l["extra"][0]["args"] == ["--ram", "9"], (_raw, _buf.getvalue()))
_mt = os.stat(od.CHOICE_FILE).st_mtime_ns
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    od.load_choice()
check("N7: a second load changes nothing and says nothing", _buf.getvalue() == "" and os.stat(od.CHOICE_FILE).st_mtime_ns == _mt, _buf.getvalue())
od.save_choice({"model": choice["model"], "args": ["--ram", "8", "--api", "K-stuck"], "env": {}, "port": 8123, "idle": 15})
_real_save = od.save_custom_key
def _no_write(k):
    raise OSError("read-only")
od.save_custom_key = _no_write
_buf = io.StringIO()
try:
    with contextlib.redirect_stdout(_buf):
        _l = od.load_choice()
finally:
    od.save_custom_key = _real_save
check("N9: when the key file cannot be written one line says so, the key stays in on-demand.json, and the load still works",
      "could not rewrite" in _buf.getvalue() and "K-stuck" not in _buf.getvalue() and "K-stuck" in open(od.CHOICE_FILE).read() and _l["model"] == choice["model"], _buf.getvalue())
# critic 27d098d5: C1/C9 (the key file was replaced, then the choice write failed: the warning comes at once, not at the end), C4 (a junk `extra` entry), C7 (the failure line once per process), C8
od.save_custom_key("K-old")
od.save_choice({"model": choice["model"], "args": ["--ram", "8", "--api", "K-new2"], "env": {}, "port": 8123, "idle": 15})
_real_sc = od.save_choice
def _no_choice_write(c):
    raise OSError("disk full")
od.save_choice = _no_choice_write
od._LOGGED_ONCE.clear()
_buf = io.StringIO()
try:
    with contextlib.redirect_stdout(_buf):
        od.load_choice()
        od.load_choice()
finally:
    od.save_choice = _real_sc
check("C1/C9: key file replaced and the choice write failed: the WARNING is printed at once, no key value in any line", od.custom_key() == "K-new2" and "WARNING" in _buf.getvalue()
      and "K-old" not in _buf.getvalue() and "K-new2" not in _buf.getvalue(), _buf.getvalue())
check("C7: the failure line is printed once per process, not at every load", _buf.getvalue().count("could not rewrite") == 1, _buf.getvalue())
od.save_choice({"model": choice["model"], "args": ["--ram", "8", "--api", "K-def"], "env": {}, "port": 8123, "idle": 15, "extra": ["junk"]})
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _l = od.load_choice()
check("C4: a junk entry in extra is skipped with one line and the default model's key is still moved", "not an added model" in _buf.getvalue() and "K-def" not in open(od.CHOICE_FILE).read() and od.custom_key() == "K-def", (_buf.getvalue(), open(od.CHOICE_FILE).read()))
od.save_choice({"model": choice["model"], "args": ["--ram", "8", "--por", "9"], "env": {}, "port": 8123, "idle": 15,
                "extra": [{"model": other["model"], "args": ["--api", "XK2"], "env": {}}]})
with contextlib.redirect_stdout(io.StringIO()):
    od.load_choice()
check("C5: when the file is rewritten the default's shortened flags are written out too", json.load(open(od.CHOICE_FILE))["args"] == ["--ram", "8"], open(od.CHOICE_FILE).read())
# critic 68c90cd7: D1/D2 (a hand-edited file with junk: the listener must start, not die after saying "ignored"; never a silent pass)
for _what, _junk in (("a junk entry", {"extra": ["junk"]}), ("a string extra", {"extra": "abc"}), ("a number extra", {"extra": 5}), ("a null extra", {"extra": None})):
    od._LOGGED_ONCE.clear()
    od.save_choice(dict({"model": choice["model"], "args": ["--ram", "8", "--api", "K-junk"], "env": {}, "port": 8123, "idle": 15}, **_junk))
    _buf = io.StringIO()
    with contextlib.redirect_stdout(_buf):
        _c = od.load_choice()
        _pool = od.Pool([od.Backend(e) for e in [_c] + list(_c.get("extra") or [])])          # as the listener builds it
    check(f"D1/D2: {_what} in extra: ignored with a line (none for null), the listener's pool still builds with the default model, its key is moved",
          len(_pool.bs) == 1 and (_what == "a null extra" or "ignored" in _buf.getvalue()) and "K-junk" not in open(od.CHOICE_FILE).read() and od.custom_key() == "K-junk", (_buf.getvalue(), open(od.CHOICE_FILE).read()))
for _what, _text in (("a list at the top", "[1, 2]"), ("a string at the top", '"x"')):
    od._LOGGED_ONCE.clear()
    open(od.CHOICE_FILE, "w").write(_text)
    _buf = io.StringIO()
    with contextlib.redirect_stdout(_buf):
        _c = od.load_choice()
    check(f"D2: {_what} of on-demand.json is no choice: None with one line", _c is None and "does not hold a choice" in _buf.getvalue(), _buf.getvalue())
# critic a142f8d0 E1-E8: clean_choice is the one validator of the whole file. A table of junk shapes: each goes through load_choice, --status, the Pool build as the listener makes it, and
# the recovery command (the model again); none may raise, each prints its exact expected line (once)
_P = "holds options on-demand cannot use: ignored, and left out of the file when it is next saved: "
_M, _O = choice["model"], other["model"]
_base = {"model": _M, "args": ["--ram", "8"], "env": {}, "port": 8123, "idle": 15}
_RISK = " (a possible API key in what was dropped is not used; the file is rewritten now)"
_W = "'args' is not a list of words"
_shapes = [
    # (name, file, the exact phrase(s) after the prefix, what the cleaned default choice must hold or None)
    ("a number among the args is read as text", dict(_base, args=["--ram", 8, "--ctx", "65536"]), "=holds numbers among its options, read as text and written as text when the file is next saved: word 2 of 'args'", {"args": ["--ram", "8", "--ctx", "65536"]}),
    ("a whole-number float among the args is read as '65536', not '65536.0' (H9)", dict(_base, args=["--ctx", 65536.0]), "=holds numbers among its options, read as text and written as text when the file is next saved: word 2 of 'args'", {"args": ["--ctx", "65536"]}),
    ("a dropped word right after a shortened --api drops it too (N2)", dict(_base, args=["--ram", "8", "--api", ["K-zz"]]),
     "word 4 of 'args' is not text: dropped; the --api before it has no value: dropped" + _RISK, {"args": ["--ram", "8"]}),
    ("a dropped word right after --api-key drops that --api-key too (H6)", dict(_base, args=["--ram", "8", "--api-key", ["K-zz"]]),
     "word 4 of 'args' is not text: dropped; the --api-key before it has no value: dropped" + _RISK, {"args": ["--ram", "8"]}),
    ("a huge int as idle (H1)", dict(_base, idle=int("1" + "0" * 400)), "'idle' is not a number of minutes (0 or more)", {"idle": None}),
    ("a bool and a list among the args are dropped alone", dict(_base, args=["--ram", True, "8", ["x"]]), "word 2 of 'args' is not text: dropped; word 4 of 'args' is not text: dropped", {"args": ["--ram", "8"]}),
    ("args as a string", dict(_base, args="--ram 8"), _W, {"args": None}),
    ("args as a string holding a key", dict(_base, args="--api-key K-zz --ram 8"), _W + _RISK, {"args": None}),
    ("a list word holding a key is dropped, the file rewritten", dict(_base, args=["--ram", ["--api-key", "K-zz"]]), "word 2 of 'args' is not text: dropped" + _RISK, {"args": ["--ram"]}),
    ("env as a number", dict(_base, env=5), "'env' is not an object of text", {"env": None}),
    ("env with a number value", dict(_base, env={"LLAMA_SERVER": 5}), "'env' is not an object of text", {"env": None}),
    ("port as a string", dict(_base, port="x"), "'port' is not a port number (1-65535)", {"port": None}),
    ("port as a float", dict(_base, port=8123.0), "'port' is not a port number (1-65535)", {"port": None}),
    ("port too big", dict(_base, port=70000), "'port' is not a port number (1-65535)", {"port": None}),
    ("port NaN", dict(_base, port=float("nan")), "'port' is not a port number (1-65535)", {"port": None}),
    ("idle negative", dict(_base, idle=-1), "'idle' is not a number of minutes (0 or more)", {"idle": None}),
    ("idle NaN", dict(_base, idle=float("nan")), "'idle' is not a number of minutes (0 or more)", {"idle": None}),
    ("idle as a bool", dict(_base, idle=True), "'idle' is not a number of minutes (0 or more)", {"idle": None}),
    ("seen as a list", dict(_base, seen=[1]), "'seen' is not an object of objects", {"seen": None}),
    ("seen with a list value", dict(_base, seen={"/v1/models": [1]}), "'seen' is not an object of objects", {"seen": None}),
    ("seen with a number value", dict(_base, seen={"/props": 5}), "'seen' is not an object of objects", {"seen": None}),
    ("concurrent as text", dict(_base, concurrent="no"), "'concurrent' is not true or false", {"concurrent": None}),
    ("peers as a number", dict(_base, peers=1), "'peers' is not true or false", {"peers": None}),
    ("extra as a string", dict(_base, extra="abc"), "'extra' is not a list", {"extra": []}),
    ("extra as a number", dict(_base, extra=5), "'extra' is not a list", {"extra": []}),
    ("an empty entry", dict(_base, extra=[{}]), "entry 1 of 'extra' is not an added model", {"extra": []}),
    ("an entry with a number as model", dict(_base, extra=[{"model": 5}]), "entry 1 of 'extra' is not an added model", {"extra": []}),
    ("two junk entries", dict(_base, extra=["junk", 7]), "entry 1 of 'extra' is not an added model; entry 2 of 'extra' is not an added model", {"extra": []}),
    ("a junk entry holding a key is dropped, the file rewritten", dict(_base, extra=[{"args": ["--api-key", "K-zz"]}]), "entry 1 of 'extra' is not an added model" + _RISK, {"extra": []}),
    ("an entry with args as a number", dict(_base, extra=[{"model": _O, "args": 5}]), "entry 1 of 'extra': " + _W, {}),
    ("an entry with args as a string", dict(_base, extra=[{"model": _O, "args": "--ram 9"}]), "entry 1 of 'extra': " + _W, {}),
    ("an entry with a number in args", dict(_base, extra=[{"model": _O, "args": ["--ram", 9]}]), "=holds numbers among its options, read as text and written as text when the file is next saved: entry 1 of 'extra': word 2 of 'args'", {}),
    ("args and port both bad", dict(_base, args=5, port=[]), _W + "; 'port' is not a port number (1-65535)", {"args": None, "port": None}),
]
for _name, _file, _want, _holds in _shapes:
    od._LOGGED_ONCE.clear()
    open(od.CHOICE_FILE, "w").write(json.dumps(_file))
    _buf = io.StringIO()
    _err = ""
    _raw_after_load = None
    try:
        with contextlib.redirect_stdout(_buf):
            _c = od.load_choice()
            _raw_after_load = open(od.CHOICE_FILE).read()      # before anything else can rewrite the file (G2)
            od.status(_c)
            _p = od.Pool([od.Backend(e) for e in [_c] + list(_c.get("extra") or [])])
            od.load_choice()                                  # a second load: no second line
            _n_lines = _buf.getvalue().count(od.CHOICE_FILE + " holds ")
            od.on_demand([_M, "--ram", "8", "--status"])      # the recovery command
    except BaseException as e:
        _err = repr(e)
    check(f"E1-E3/E7: {_name}: nothing raises, the listener's pool builds, the recovery command works", not _err and _c is not None and len(_p.bs) == 1 + len(_c.get("extra") or []), _err or _buf.getvalue())
    _full = _want[1:] if _want.startswith("=") else _P + _want
    check(f"E7/E8: {_name}: its one exact line is printed once", ("njae on-demand: " + od.CHOICE_FILE + " " + _full) in _buf.getvalue() and _n_lines == 1, _buf.getvalue())
    check(f"G5/G6: {_name}: the valid options are kept, the bad one is out", _c is not None and all(_c.get(k) == v for k, v in _holds.items()), (_c, _holds))
    if "K-zz" in str(_file):
        check(f"E5/G2/G7: {_name}: the key is not in the file straight after the load, and not used", _raw_after_load is not None and "K-zz" not in _raw_after_load and od.custom_key() != "K-zz", _raw_after_load)
# critic b848307f H2: the command saves only what the validator keeps (idle inf = never stop stays valid); H8: connect and the launcher read the port by the same rule
for _args in (["--port", "70000"], ["--port", "-5"], ["--idle", "-1"], ["--idle", "nan"], ["--idle-release", "-2"], ["--idle", "soon"]):
    _refused = False
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            od.on_demand([_M, "--ram", "8", "--status"] + _args)
    except SystemExit:
        _refused = True
    check(f"H2: the command refuses {' '.join(_args)} (the validator would drop it)", _refused)
od._LOGGED_ONCE.clear()
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    od.on_demand([_M, "--ram", "8", "--status", "--idle", "inf", "--idle-release", "inf", "--port", "8123"])
    _c = od.load_choice()
check("N3: --idle inf is shown as never stopping", "never stops when idle" in _buf.getvalue(), _buf.getvalue())
check("H2: --idle inf (never stop) is saved and kept on the next load, with no line", _c["idle"] == float("inf") and _c["idle_release"] == float("inf") and _c["port"] == 8123 and od.CHOICE_FILE + " holds " not in _buf.getvalue(), (_c, _buf.getvalue()))
for _port, _want_url in ((8123, "http://127.0.0.1:8123"), (70000, "http://127.0.0.1:8080"), (8123.5, "http://127.0.0.1:8080"), (float("inf"), "http://127.0.0.1:8080"), ("x", "http://127.0.0.1:8080")):
    open(od.CHOICE_FILE, "w").write(json.dumps(dict(_base, port=_port)))
    check(f"H8: default_agent_url reads port {_port!r} by the validator's rule", mc.default_agent_url() == _want_url, mc.default_agent_url())
# critic c8c58615 F1/N5: a 307-digit int idle is stored as a float, so --status and the start line cannot overflow; -0 reads as 0
for _idle, _want_txt in ((10 ** 307, "never stops when idle"),   # 1e307 min x 60 s overflows to inf seconds: the true line is "never"
                          (-0.0, "stops after 0 min idle"), (15, "stops after 15 min idle")):
    open(od.CHOICE_FILE, "w").write(json.dumps(dict(_base, idle=_idle)))
    _buf = io.StringIO()
    _err = ""
    try:
        with contextlib.redirect_stdout(_buf):
            _c = od.load_choice()
            od.status(_c)
            _bk = od.Backend(_c, idle_min=_c["idle"])
            _txt = od.idle_stops(_bk.idle)
    except BaseException as e:
        _err = repr(e)
    check(f"F1/N5: idle {str(_idle)[:12]}: stored as a float, --status and the start line do not raise, no -0", not _err and isinstance(_c["idle"], float) and _want_txt in _buf.getvalue() + _txt and "after -0" not in _buf.getvalue() + _txt, _err or (_buf.getvalue(), _txt))
# G3: the rewrite fails: the line says so (no false "rewritten now"), the key stays in the file, nothing raises
od._LOGGED_ONCE.clear()
open(od.CHOICE_FILE, "w").write(json.dumps(dict(_base, args="--api-key K-zz --ram 8")))
_real_sc = od.save_choice
def _no_choice_write2(c):
    raise OSError("read-only")
od.save_choice = _no_choice_write2
_buf = io.StringIO()
try:
    with contextlib.redirect_stdout(_buf):
        _c = od.load_choice()
finally:
    od.save_choice = _real_sc
check("G3: when the rewrite fails the line says the file could not be rewritten and the key stays in it (not 'rewritten now')",
      "could not be rewritten: it stays in it" in _buf.getvalue() and "rewritten now" not in _buf.getvalue() and "K-zz" in open(od.CHOICE_FILE).read() and "K-zz" not in _buf.getvalue(), _buf.getvalue())
# G9: a file that cannot be parsed: one line, no traceback
for _name, _text in (("invalid JSON", "{not json"), ("nested too deep", "[" * 200000)):
    od._LOGGED_ONCE.clear()
    open(od.CHOICE_FILE, "w").write(_text)
    _buf = io.StringIO()
    _err = ""
    try:
        with contextlib.redirect_stdout(_buf):
            _c = od.load_choice()
    except BaseException as e:
        _err = repr(e)
    check(f"G9: {_name}: no traceback, no choice, one line", not _err and _c is None and "could not be read" in _buf.getvalue(), _err or _buf.getvalue())
for _name, _text, _want in (("a top level without a model", json.dumps({"args": []}), "does not hold a choice (no model file name): ignored"),
                            ("a top level with a number as model", json.dumps({"model": 5}), "does not hold a choice (no model file name): ignored"),
                            ("a top level without a model holding a key", json.dumps({"args": ["--api-key", "K-zz"], "port": 9}), "does not hold a choice (no model file name): ignored; a possible API key in it is not used and was removed from the file"),
                            ("a top level without a model with a key in another field (H5)", json.dumps({"port": "x --api-key K-zz", "args": []}), "does not hold a choice (no model file name): ignored; a possible API key in it is not used and was removed from the file"),
                            ("a top level without a model with a key in a field name (K1)", json.dumps({"LLAMA_API_KEY": "sk-zz", "port": 9}), "does not hold a choice (no model file name): ignored; a possible API key in it is not used and was removed from the file"),
                            ("a list at the top", "[1]", "does not hold a choice (not a JSON object): ignored")):
    od._LOGGED_ONCE.clear()
    open(od.CHOICE_FILE, "w").write(_text)
    _buf = io.StringIO()
    _err = ""
    try:
        with contextlib.redirect_stdout(_buf):
            _c = od.load_choice()
            _raw_top = open(od.CHOICE_FILE).read()
            od.on_demand(["--status"])
            od.on_demand([_M, "--ram", "8", "--status"])      # the recovery command replaces the file
    except BaseException as e:
        _err = repr(e)
    check(f"E3/E8: {_name}: no choice, one exact line, no traceback, the recovery command works", not _err and _c is None and (od.CHOICE_FILE + " " + _want) in _buf.getvalue()
          and od.load_choice()["model"] == _M and "K-zz" not in _raw_top and "sk-zz" not in _raw_top, _err or _buf.getvalue())
open(od.CHOICE_FILE, "w").write(json.dumps({"model": _M, "args": None, "env": {}, "port": 8123, "idle": 15, "extra": None, "seen": None, "concurrent": None}))
od._LOGGED_ONCE.clear()
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    od.load_choice()
check("E8/G8: null extra, seen, args and concurrent are no junk: no line", _buf.getvalue() == "", _buf.getvalue())
_a = ["--", "--api-key", "K", "--"]
od.take_choice_key(_a)
check("C8: no run of bare -- is left when the key was all that followed", _a == [], _a)
_a = ["--ram", "8", "--", "--api-key", "T1"]
od.take_choice_key(_a)
check("N12: the key was all that followed the --, so no bare -- is left", _a == ["--ram", "8"], _a)
check("N13: --status hides no launcher-side next option as a key", od.masked_args(["--api-key", "--mtp"]) == ["--api-key", "--mtp"] and od.masked_args(["--api-key", "k", "--", "--api-key", "--x"]) == ["--api-key", "(hidden)", "--", "--api-key", "(hidden)"], od.masked_args(["--api-key", "--mtp"]))
# TOOLS-1900 F9: the launcher's real parser refuses `--api-key --mtp` (a known option is no value)
_refused = False
try:
    with contextlib.redirect_stderr(io.StringIO()):
        mc.server_parser().parse_known_args(["m.gguf", "--api-key", "--mtp"])
except SystemExit:
    _refused = True
check("F9: the launcher's argparse refuses `--api-key --mtp`, so what N1 leaves in the args is refused at the dry run", _refused)
od.on_demand([choice["model"], "--ram", "8", "--status", "--forget-key"])
check("api-key: --forget-key drops it; the launcher's own key applies again", not os.path.exists(od.CUSTOM_KEY_FILE) and od.Backend(od.load_choice()).key == KEY)

# AUD-039: % and $ in a path or XDG_CACHE_HOME are doubled in the systemd unit (otherwise %h / $HOME would be expanded)
_x = os.environ["XDG_CACHE_HOME"]
os.environ["XDG_CACHE_HOME"] = "/home/a%h/b$HOME"
try:
    unit = od.unit_text()
finally:
    os.environ["XDG_CACHE_HOME"] = _x
check("systemd unit: % and $ doubled", "a%%h/b$$HOME" in unit and "a%h/b$HOME" not in unit.replace("a%%h/b$$HOME", ""), unit)
# AUD-045: no fixed .tmp name (a per-process name, created exclusively)
_tmp = "%s.%d.tmp" % (od.CHOICE_FILE, os.getpid())
os.symlink(os.path.join(TMP, "victim"), _tmp) if hasattr(os, "symlink") and os.name != "nt" else None
od.save_choice({"model": "m", "args": []})
check("save_choice: a planted link at the temp name is not followed", not os.path.exists(os.path.join(TMP, "victim")) and not os.path.islink(od.CHOICE_FILE))

if _ls_env is None: os.environ.pop("LLAMA_SERVER", None)
else: os.environ["LLAMA_SERVER"] = _ls_env
od.LAUNCHER = real_launcher
PORT = free_port()
A, B = mk(dict(choice, seen={})), mk(other)
srv = od.serve(od.Pool([A, B]), PORT)
threading.Thread(target=srv.serve_forever, daemon=True).start()
check("connect: server_models lists both on-demand models", mc.server_models(f"http://127.0.0.1:{PORT}", KEY) == ["Fake-Model", "Other-Coder"])
cfg = os.path.join(TMP, "oc.json")
rc = mc.connect(["opencode", "--url", f"http://127.0.0.1:{PORT}", f"--api-key={KEY}", "--write", "--config", cfg])
oc = json.load(open(cfg))
check("connect opencode writes both models, the default selected", rc == 0 and list(oc["provider"]["moe-cache"]["models"]) == ["Fake-Model", "Other-Coder"]
      and oc["model"] == "moe-cache/Fake-Model" and not A.running() and not B.running(), oc.get("model"))
srv.shutdown(); srv.server_close()

# TEST-1827: this file measures every interval with time.monotonic(): the PC's WSL2 steps the WALL clock back (about 2.5 s in some 10 s windows, measured 12-27), which made the 3 s fake dry run read 0.6 s.
# (LAUNCHER-1829: the code under test now keeps its idle clock in time.monotonic() too, so every interval here, b.last in the N3 idle-release block included, is monotonic.)
# 7: the port opens before the option check (a launcher dry run took 16 s on a Windows PC and the port was refused meanwhile); a request
# sent at once waits in the backlog and is answered when the check is done
PORT = free_port()
# LAUNCHER-1857: once (quick 52105973816) this child did not end within 30 s of SIGTERM and could not be reproduced (96 runs under load on the laptop). The child dumps every
# thread's stack on SIGUSR1 into a file, so a stuck exit is reported with where it is stuck (the check below), never only as a timeout.
_dump = os.path.join(TMP, "od-exit-stacks.txt")
code = ("import sys, faulthandler, signal; faulthandler.register(signal.SIGUSR1, file=open(sys.argv[3], 'w'), all_threads=True) if hasattr(signal, 'SIGUSR1') else None; "
        "sys.path.insert(0, sys.argv[1]); import moe_cache_on_demand as od; "
        "od.LAUNCHER = [sys.executable, '-c', 'import time; time.sleep(3)']; sys.exit(od.on_demand(sys.argv[4:]))")
t0 = time.monotonic()
p = subprocess.Popen([sys.executable, "-c", code, os.path.join(ROOT, "bin"), "x", _dump, choice["model"], "--port", str(PORT)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     env=dict(os.environ, LLAMA_SERVER=sys.executable))      # any existing program: setup refuses a missing llama-server (A1)
t_open = None
while time.monotonic() - t0 < 30 and p.poll() is None:
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=0.1).close(); t_open = time.monotonic() - t0; break
    except OSError:
        time.sleep(0.05)
check("on-demand: the port accepts while the options are still checked (3 s fake dry run)", t_open is not None and t_open < 2.5, t_open)
try:
    st, body, _ = get("/health", key=None); t_ans = time.monotonic() - t0
except Exception as e:
    st, body, t_ans = None, str(e), None
check("on-demand: a request sent at once is answered after the check", st == 200 and '"on_demand"' in body and t_ans and t_ans >= 2.5, (st, body, t_ans))
t_term = time.monotonic(); p.terminate()
try:
    p.wait(30); _stuck = None
except subprocess.TimeoutExpired:
    if hasattr(signal, "SIGUSR1"):
        p.send_signal(signal.SIGUSR1); time.sleep(2)
    p.kill(); p.wait(30)
    try:
        _stuck = open(_dump, encoding="utf-8", errors="replace").read()[-6000:] or "(no stack dump written)"
    except OSError:
        _stuck = "(no stack dump written)"
check("on-demand: the listener ends within 30 s of SIGTERM (LAUNCHER-1857; a stuck exit prints its thread stacks)", _stuck is None,
      f"{time.monotonic() - t_term:.1f} s; stacks:\n{_stuck}" if _stuck else None)

# 8 (GUI-776, GUI-777): --remember-only checks and remembers, then RETURNS and never opens the port (the control page runs the listener itself)
PORT = free_port()
code = ("import sys; sys.path.insert(0, sys.argv[1]); import moe_cache_on_demand as od; "
        "od.LAUNCHER = [sys.executable, '-c', 'pass']; sys.exit(od.on_demand(sys.argv[2:]))")
t0 = time.monotonic()
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), choice["model"], "--port", str(PORT), "--remember-only"],
                   capture_output=True, text=True, timeout=60, env=dict(os.environ, LLAMA_SERVER=sys.executable))
check("--remember-only: returns 0 at once, says it remembered the model", r.returncode == 0 and "remembered" in r.stdout and time.monotonic() - t0 < 20, (r.returncode, r.stdout[-200:], r.stderr[-200:]))
check("--remember-only: no listener was left on the port", not mc.port_busy(PORT))
check("--remember-only: the port is remembered", (od.load_choice() or {}).get("port") == PORT, od.load_choice())
# TOOLS-1901: a --hf-token after `--` goes to its own 0600 file and the model server's HF_TOKEN, never into on-demand.json, a printed line or a command line
_HF = "hf_TOOLS1901secret"
_keep_file = open(od.CHOICE_FILE, encoding="utf-8").read()
for _form, _words in (("two words", ["--hf-token", _HF]), ("one word", [f"--hf-token={_HF}"])):
    _a = ["--ram", "8", "--"] + _words + ["--alias", "x"]
    check(f"TOOLS-1901: {_form}: the token is taken out of the words and returned, the rest stays", od.take_choice_key(_a, "--hf-token") == _HF and _a == ["--ram", "8", "--", "--alias", "x"], _a)
check("TOOLS-1901: --status hides the token of a choice saved by an earlier version (the word and the = form)",
      _HF not in " ".join(od.masked_args(["--ram", "8", "--", "--hf-token", _HF, f"--hf-token={_HF}"])) and od.masked_args(["--", "--hf-token", _HF])[-1] == "(hidden)", od.masked_args(["--", "--hf-token", _HF]))
if os.path.exists(od.HF_TOKEN_FILE):
    os.unlink(od.HF_TOKEN_FILE)
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), choice["model"], "--port", str(PORT), "--remember-only", "--", "--hf-token", _HF, "--alias", "tok"],
                   capture_output=True, text=True, timeout=60, env=dict(os.environ, LLAMA_SERVER=sys.executable))
_raw = open(od.CHOICE_FILE, encoding="utf-8").read()
check("TOOLS-1901: the command remembers the model; the token is in neither the file nor its output", r.returncode == 0 and _HF not in _raw and _HF not in r.stdout + r.stderr and "--hf-token" not in _raw, (r.returncode, r.stderr[-200:], r.stdout[-200:]))
check("TOOLS-1901: the token is in its private file (mode 0600 on Linux), the other options stay", od.hf_token() == _HF and "--alias" in _raw and (mc.WINDOWS or oct(os.stat(od.HF_TOKEN_FILE).st_mode & 0o777) == "0o600"), od.hf_token())
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    od.status(od.load_choice())
check("TOOLS-1901: --status does not show the token", _HF not in _buf.getvalue(), _buf.getvalue())
_bk = od.Backend(od.load_choice(), launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=lambda m: None)
check("TOOLS-1901: the backend has the token for HF_TOKEN and its command line has none", _bk.hf_token == _HF and _HF not in " ".join(_bk.cmd(1234)) and "--hf-token" not in " ".join(_bk.cmd(1234)), _bk.cmd(1234))
# an earlier version's file with the token in the options: moved at load, with one line that does not hold the token
os.unlink(od.HF_TOKEN_FILE)
open(od.CHOICE_FILE, "w").write(json.dumps({"model": choice["model"], "args": ["--", "--hf-token", _HF, "--alias", "tok"], "env": {}, "port": 8123, "idle": 15}))
od._LOGGED_ONCE.clear()
_lines = []
_real_log = od.log
od.log = lambda m, *a, **k: _lines.append(m)
try:
    _c = od.load_choice()
finally:
    od.log = _real_log
_raw = open(od.CHOICE_FILE, encoding="utf-8").read()
check("TOOLS-1901: an old choice with the token in its options is moved at load: not in the file, not in the line, in its own file",
      _HF not in _raw and _HF not in str(_c) and od.hf_token() == _HF and any("Hugging Face token" in m and _HF not in m for m in _lines), (_raw, _lines))
os.unlink(od.HF_TOKEN_FILE)
# TOOLS-1912: --idle 0 is kept (it used to be read as "not given"), by the command that remembers and by the one that changes a saved choice
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), choice["model"], "--port", str(PORT), "--idle", "0", "--remember-only"],
                   capture_output=True, text=True, timeout=60, env=dict(os.environ, LLAMA_SERVER=sys.executable))
_c = od.load_choice() or {}
check("TOOLS-1912: --idle 0 with a model is saved as 0, not as 15", r.returncode == 0 and _c.get("idle") == 0, (r.returncode, r.stderr[-200:], _c))
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), choice["model"], "--port", str(PORT), "--remember-only"],
                   capture_output=True, text=True, timeout=60, env=dict(os.environ, LLAMA_SERVER=sys.executable))
check("TOOLS-1912: a later start without --idle keeps the saved 0", (od.load_choice() or {}).get("idle") == 0, od.load_choice())
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), "--status", "--idle", "7"], capture_output=True, text=True, timeout=60)
check("TOOLS-1912: --status --idle 7 changes the saved choice", (od.load_choice() or {}).get("idle") == 7, (r.stderr[-200:], od.load_choice()))
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), "--status", "--idle", "0"], capture_output=True, text=True, timeout=60)
check("TOOLS-1912: --status --idle 0 changes the saved choice to 0", (od.load_choice() or {}).get("idle") == 0, (r.stderr[-200:], od.load_choice()))
# TOOLS-1912 (N4, N7): the listener keeps only an object as what the model server answered, and a failing save does not stop it
_real_http, _real_save = mc.http, od.save_choice
open(od.CHOICE_FILE, "w").write(json.dumps(dict(choice, port=PORT, idle=15)))      # the entry _remember looks for (same model and args)
_calls = []
_bk = od.Backend(dict(choice), launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=lambda m: None)
mc.http = lambda url, *a, **k: (200, "[1, 2]" if url.endswith("/v1/models") else '{"default_generation_settings": {"n_ctx": 4096}}')
try:
    _bk.seen = {}
    _bk._remember(9)
    check("TOOLS-1912 N4: a list answer is not kept, an object answer is", list(_bk.seen) == ["/props"], _bk.seen)
    for _exc in (RecursionError, ValueError, OSError):
        _bk.seen = {}
        def _boom(c, _exc=_exc):
            _calls.append(_exc)
            raise _exc("x")
        od.save_choice = _boom
        _err = ""
        try:
            _bk._remember(9)
        except BaseException as e:
            _err = repr(e)
        check(f"TOOLS-1912 N7: a save that raises {_exc.__name__} does not stop the listener", not _err and "/props" in _bk.seen and _calls[-1:] == [_exc], (_err, _bk.seen, _calls))
finally:
    mc.http, od.save_choice = _real_http, _real_save
# TOOLS-1912 (N5): a file without a model is no choice, so the agents' URL stays at 8080 like the listener's
open(od.CHOICE_FILE, "w").write(json.dumps({"port": 8123}))
check("TOOLS-1912 N5: default_agent_url ignores the port of a file with no model", mc.default_agent_url() == "http://127.0.0.1:8080", mc.default_agent_url())
# batch merge (TOOLS-1901 + TOOLS-1912): --forget-key removes BOTH private files and a remember step without --idle keeps the saved idle time
open(od.CHOICE_FILE, "w").write(json.dumps({"model": choice["model"], "args": [], "env": {}, "port": PORT, "idle": 7}))
od.save_custom_key("k-forget-1")
od.save_hf_token("hf-forget-1")
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), choice["model"], "--port", str(PORT), "--remember-only", "--forget-key"],
                   capture_output=True, text=True, timeout=60, env=dict(os.environ, LLAMA_SERVER=sys.executable))
check("--forget-key: removes the custom key file AND the Hugging Face token file, and keeps the saved idle time (7)",
      r.returncode == 0 and not os.path.exists(od.CUSTOM_KEY_FILE) and not os.path.exists(od.HF_TOKEN_FILE) and (od.load_choice() or {}).get("idle") == 7,
      (r.returncode, r.stderr[-200:], os.path.exists(od.CUSTOM_KEY_FILE), os.path.exists(od.HF_TOKEN_FILE), od.load_choice()))
# critic a7597301 F1: the token the user gave wins over an HF_TOKEN already in the environment, with one line that names no value
od.save_hf_token("b-given-token")
_seen_env, _lines = [], []
_real_popen, _real_hf = od.subprocess.Popen, os.environ.get("HF_TOKEN")
def _grab(cmd, **kw):
    _seen_env.append(kw["env"].get("HF_TOKEN"))
    raise OSError("test: no process")
os.environ["HF_TOKEN"] = "a-env-token"
od.subprocess.Popen = _grab
try:
    _bk = od.Backend(dict(choice, args=[]), launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=_lines.append)
    _bk._life(1234, {}, threading.Event())
    od.save_hf_token("a-env-token")      # the same token in both: no line
    _bk2 = od.Backend(dict(choice, args=[]), launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=_lines.append)
    _n = len(_lines)
    _bk2._life(1234, {}, threading.Event())
finally:
    od.subprocess.Popen = _real_popen
    if _real_hf is None:
        os.environ.pop("HF_TOKEN", None)
    else:
        os.environ["HF_TOKEN"] = _real_hf
    if os.path.exists(od.HF_TOKEN_FILE):
        os.unlink(od.HF_TOKEN_FILE)
check("TOOLS-1901 F1: the given token (b) beats the environment's HF_TOKEN (a) in the server's environment, with one line naming no token",
      _seen_env[:1] == ["b-given-token"] and len([m for m in _lines[:_n] if "HF_TOKEN" in m]) == 1 and not any("a-env-token" in m or "b-given-token" in m for m in _lines), (_seen_env, _lines))
check("TOOLS-1901 F1: the same token in the environment and the file prints no line", _seen_env[1:] == ["a-env-token"] and not [m for m in _lines[_n:] if "HF_TOKEN" in m], (_seen_env, _lines))
open(od.CHOICE_FILE, "w").write(_keep_file)
r = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "bin"), "--remember-only"], capture_output=True, text=True, timeout=60)
check("--remember-only without a model is refused", r.returncode != 0 and "needs the model" in (r.stderr + r.stdout), (r.stderr + r.stdout)[-200:])



# LAUNCHER-005 (A3-16): launcher options before the model do not swallow it
M = "MODEL.gguf"
check("order: --ram 20 MODEL -> MODEL first", od.model_first(["--ram", "20", M]) == [M, "--ram", "20"])
check("order: MODEL first stays", od.model_first([M, "--ram", "20"]) == [M, "--ram", "20"])
check("order: --ctx=8192 --mtp MODEL", od.model_first(["--ctx=8192", "--mtp", M]) == [M, "--ctx=8192", "--mtp"])
check("order: --fast MODEL keeps MODEL as the model; --fast 2 MODEL takes the level", od.model_first(["--fast", M]) == [M, "--fast"] and od.model_first(["--fast", "2", M]) == [M, "--fast", "2"])
check("order: no model word (only option values): unchanged", od.model_first(["--ram", "20", "--status"]) == ["--ram", "20", "--status"])
check("order: --port 8099 --idle 5 MODEL --add", od.model_first(["--port", "8099", "--idle", "5", M, "--add"]) == [M, "--port", "8099", "--idle", "5", "--add"])

# LAUNCHER-005 (A3-13): the port picked for the model server was taken before the launcher bound it: one retry with another port
RACE = os.path.join(TMP, "race_launcher.py")
open(RACE, "w").write(r'''import os, runpy, sys
mark = os.path.join(os.environ["XDG_CACHE_HOME"], "race-once")
if not os.path.exists(mark):
    open(mark, "w").write("1")
    print("njae: port " + sys.argv[sys.argv.index("--port") + 1] + " is already in use (another llama-server, or on-demand)", flush=True)
    sys.exit(2)
sys.argv = [sys.argv[0]] + sys.argv[1:]
runpy.run_path("@FAKE@", run_name="__main__")
'''.replace("@FAKE@", FAKE.replace("\\", "/")))
rl = []
bk2 = od.Backend(dict(choice), launcher=[sys.executable, RACE], idle_min=1, start_timeout=30, log=lambda m: rl.append(m))
t0 = time.monotonic()
try:
    port2 = bk2.ensure("race test")
    ok_race = bool(port2) and bk2.state == "ready"
except Exception as e:
    ok_race, port2 = False, str(e)
check("race: a port taken at launch is retried once with a new port and the model starts", ok_race and any("taken by another program" in m for m in rl), (port2, rl))
bk2._stop_locked("test over") if hasattr(bk2, "_stop_locked") else None


# AGENTS-061: prompt progress for streaming requests (MOE_CACHE_PROMPT_PROGRESS=1, default off)
P = lambda path, obj, on: json.loads(od.with_prompt_progress(path, json.dumps(obj).encode(), on))
check("progress: off by default - the body is not touched", od.with_prompt_progress("/v1/chat/completions", b'{"stream": true}', False) == b'{"stream": true}')
check("progress: a streaming chat request gets return_progress", P("/v1/chat/completions", {"stream": True, "messages": []}, True).get("return_progress") is True)
check("progress: also /completion and /v1/completions", P("/completion", {"stream": True}, True).get("return_progress") is True and P("/v1/completions", {"stream": True}, True).get("return_progress") is True)
check("progress: not without stream, not on other paths", "return_progress" not in P("/v1/chat/completions", {"messages": []}, True) and "return_progress" not in P("/v1/embeddings", {"stream": True}, True)
      and "return_progress" not in P("/v1/chat/completions", {"stream": False}, True))
check("progress: the client's own value stays", P("/v1/chat/completions", {"stream": True, "return_progress": False}, True)["return_progress"] is False)
check("progress: a body that is not JSON, or not an object, passes unchanged", od.with_prompt_progress("/completion", b"not json", True) == b"not json" and od.with_prompt_progress("/completion", b"[1]", True) == b"[1]" and od.with_prompt_progress("/completion", None, True) is None)
# through the listener
PORT2 = free_port()
b3 = od.Backend(dict(choice), launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=lambda m: None)
srv3 = od.serve(b3, PORT2)
threading.Thread(target=srv3.serve_forever, daemon=True).start()
def post2(obj):
    c = http.client.HTTPConnection("127.0.0.1", PORT2, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps(obj), {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    r = c.getresponse(); r.read(); c.close(); return r.status
LAST = os.path.join(TMP, "lastreq")
os.environ["MOE_CACHE_PROMPT_PROGRESS"] = "1"
post2({"messages": [{"role": "user", "content": "x"}], "stream": True, "n": 1})
check("progress: the model server got return_progress for a streaming request through the listener", json.load(open(LAST)).get("return_progress") is True)
post2({"messages": [{"role": "user", "content": "x"}]})
check("progress: and nothing added to a request that does not stream", "return_progress" not in json.load(open(LAST)))
os.environ.pop("MOE_CACHE_PROMPT_PROGRESS")
post2({"messages": [{"role": "user", "content": "x"}], "stream": True, "n": 1})
check("progress: switched off again, the stream request is sent as it came", "return_progress" not in json.load(open(LAST)))
srv3.shutdown(); b3._stop_locked("test over") if hasattr(b3, "_stop_locked") else None

# SERVER-836: stop() during a model load does not wait for the load: 5 s lock wait, then SIGTERM (measured 5.0 s here: the fake server exits at once; bound 10 s so a broken SIGTERM, which would add the 15 s grace, fails), and a stale PID file is not trusted
SLOW = os.path.join(TMP, "slow_server.py"); open(SLOW, "w").write("import time\ntime.sleep(60)\n")
b4 = od.Backend(dict(choice), launcher=[sys.executable, SLOW], idle_min=1, start_timeout=40, log=lambda m: None)
res4 = {}
def _ens():
    try:
        b4.ensure("slow load"); res4["r"] = "started"
    except Exception as e:
        res4["r"] = "error: " + str(e)[:80]
th4 = threading.Thread(target=_ens, daemon=True); th4.start()
for _ in range(100):
    if b4.state == "starting" and b4.p is not None: break
    time.sleep(0.1)
t0 = time.monotonic(); b4.stop("test"); dt4 = time.monotonic() - t0
th4.join(15)
check("SERVER-836: stop() while a model loads returns within the 5 s lock wait (this fake server exits on SIGTERM at once, so the 15 s grace is not reached) and ends the load", dt4 < 10 and not th4.is_alive() and str(res4.get("r", "")).startswith("error") and b4.state == "idle", (round(dt4, 1), res4, b4.state))
# a launcher that ignores SIGTERM during the load: killed after the grace on Linux, never on macOS (no parent-death signal: llama-server would be orphaned)
STUBBORN = os.path.join(TMP, "stubborn_server.py"); open(STUBBORN, "w").write(
    "import os, signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "ready = os.environ.get('STUBBORN_READY')\n"
    "if ready: open(ready, 'w').write('ready')\n"        # the handler is installed: the test may now stop() without racing it
    "time.sleep(60)\n")
if os.name != "nt":
    od.LOAD_STOP_GRACE = 1
    outs = {}
    for n, plat in enumerate(("linux", "darwin")):
        ready = os.path.join(TMP, f"stubborn_ready_{n}")
        os.environ["STUBBORN_READY"] = ready              # one fresh ready file per platform iteration
        bs = od.Backend(dict(choice), launcher=[sys.executable, STUBBORN], idle_min=1, start_timeout=40, log=lambda m: None)
        def _go(b=bs):
            try: b.ensure("stubborn")
            except Exception: pass
        tg = threading.Thread(target=_go, daemon=True); tg.start()
        for _ in range(100):
            if bs.state == "starting" and bs.p is not None: break
            time.sleep(0.1)
        t_ready = time.monotonic()
        while time.monotonic() - t_ready < 10 and not os.path.exists(ready):
            time.sleep(0.05)                              # a stop() sent before the handler is installed is not ignored: wait for it (up to 10 s)
        pp = bs.p; real_plat = sys.platform; sys.platform = plat
        try: bs.stop("test")
        finally: sys.platform = real_plat
        time.sleep(0.3); outs[plat] = pp.poll() is None
        if outs[plat]: pp.kill()
        tg.join(15)
    os.environ.pop("STUBBORN_READY", None)
    check("SERVER-836: a launcher that ignores SIGTERM during a load is killed after the grace on Linux and never on macOS", outs == {"linux": False, "darwin": True}, outs)
real_http = mc.http
mc.http = lambda url, *a, **k: (200, '{"status": "ok", "on_demand": "idle"}')
try:
    open(od.PID_FILE, "w").write(f"{os.getpid()} 9\n")
    stale = od.running_pid()
    kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "on-demand"])
    for _ in range(200):                             # Popen returns after fork, before exec: until then /proc/PID/cmdline is still the test's own (a race under load)
        if not os.path.isdir("/proc") or od._is_listener(kid.pid): break
        time.sleep(0.05)
    open(od.PID_FILE, "w").write(f"{kid.pid} 9\n")
    live = od.running_pid(); kid.kill(); kid.wait()
    open(od.PID_FILE, "w").write(f"{kid.pid} 9\n")
    gone = od.running_pid()
finally:
    mc.http = real_http
    try: os.unlink(od.PID_FILE)
    except OSError: pass
check("SERVER-836: running_pid() does not trust a PID file whose number is another program (or gone)", (stale is None and live == kid.pid and gone is None) if os.path.isdir("/proc") else live == kid.pid, (stale, live, gone))      # no /proc (Windows): the command line cannot be read, the PID file and the health answer stand as before

# LAUNCHER-1861 (b): a stop waits for the stopped llama-server child (the job object kills it asynchronously when the launcher is terminated), so a start that
# follows within seconds plans against a card that is really free; no child pid to read: the stop log line as today
sl = []
bs = od.Backend(dict(choice), launcher=[sys.executable, FAKE], idle_min=1, start_timeout=30, log=lambda m: sl.append(m))
_real_wpg, _real_rs = mc.wait_pid_gone, mc.ROOM_SETTLE_S
mc.ROOM_SETTLE_S = 20


def _alive_for(n):          # alive for the first n polls, gone after
    c = [0]
    def go(pid):
        c[0] += 1
        return c[0] <= n
    return go


def _stop_case(child, alive):
    """Start the fake server, stop it with the faked child pid and alive polls (a fake clock, no real sleep); -> (the stop's log lines, wait_pid_gone calls, the fake clock).
    The stop runs with WINDOWS faked True: _settle_child waits only on Windows, and these cases must run on Linux CI too. The fake covers only the stop: the
    start before it (bs.ensure -> _life) still sees the real platform, which alone passes Popen's Windows-only creationflags."""
    bs.ensure("settle case")
    del sl[:]
    clk = [0.0]
    called = [0]
    ui.child_pid = lambda pid: child
    mc.wait_pid_gone = lambda pid, lim, **k: (called.__setitem__(0, called[0] + 1) or
                                              _real_wpg(pid, lim, alive=alive, clock=lambda: clk[0], sleep=lambda s: clk.__setitem__(0, clk[0] + s)))
    real_windows = od.WINDOWS
    od.WINDOWS = True
    try:
        bs._stop_locked("settle case")
    finally:
        od.WINDOWS = real_windows
    return list(sl), called[0], clk[0]


l1, w1, t1 = _stop_case(4242, _alive_for(6))
check("LAUNCHER-1861 (b): the stop waits for the llama-server child and the log line says the wait",
      w1 == 1 and t1 == 1.5 and any(m.startswith("stopped (settle case)") and "; waited 1.5 s for llama-server (pid 4242) to end" in m for m in l1), l1)
l2, w2, t2 = _stop_case(None, lambda pid: True)
check("LAUNCHER-1861 (b): no child pid to read: no wait, the stop log line exactly as today",
      w2 == 0 and t2 == 0.0 and l2 and l2[-1].startswith("stopped (settle case)") and "; waited" not in l2[-1] and not any("still running" in m for m in l2), l2)
l3, w3, t3 = _stop_case(4242, lambda pid: True)
check("LAUNCHER-1861 (b): a child that never ends: one line says the next start may plan with less GPU memory",
      w3 == 1 and any(f"llama-server (pid 4242) was still running {mc.ROOM_SETTLE_S:g} s after the stop; the next start may plan with less GPU memory" in m for m in l3)
      and any(m.startswith("stopped (settle case)") and "; waited" not in m for m in l3), l3)
mc.wait_pid_gone, ui.child_pid, mc.ROOM_SETTLE_S = _real_wpg, _real_child_pid, _real_rs

# the PID file is written atomically and private: same `PID PORT START` content as before, 0600 from the first byte, no leftover temp file
od.write_pid_file(8099)
parts = open(od.PID_FILE).read().split("\n")
check("PID file: the content parses as before (pid port start, one line)", len(parts) == 2 and parts[1] == "" and parts[0].split()[:2] == [str(os.getpid()), "8099"] and len(parts[0].split()) == 3, parts)
check("PID file: the start token is pid_start's", parts[0].split()[2] == mc.pid_start(os.getpid()), parts)
if os.name != "nt":
    check("PID file: mode 0600", (os.stat(od.PID_FILE).st_mode & 0o777) == 0o600, oct(os.stat(od.PID_FILE).st_mode))
check("PID file: no leftover temp file", not [f for f in os.listdir(mc.CACHE_DIR) if f.endswith(".tmp")], os.listdir(mc.CACHE_DIR))
os.unlink(od.PID_FILE)

# --status with no model chosen yet says so and exits 0 (it ended in a traceback, exit 1)
_saved = open(od.CHOICE_FILE).read() if os.path.exists(od.CHOICE_FILE) else None
if _saved is not None: os.unlink(od.CHOICE_FILE)
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _rc = od.on_demand(["--status"])
check("--status with nothing chosen: exit 0 and says no model is chosen", _rc == 0 and "no model chosen yet" in _buf.getvalue(), (_rc, _buf.getvalue()))
# CLEANUP-1736 critic F10: every listener limit has an override; 0 = no limit; a bad value keeps the default
for k in ("MOE_CACHE_OD_CONNECTIONS", "MOE_CACHE_OD_IN_FLIGHT", "MOE_CACHE_OD_TIMEOUT_S", "MOE_CACHE_OD_BODY_BUDGET_MIB", "MOE_CACHE_OD_PARSE_MIB"):
    os.environ.pop(k, None)
check("limit default when unset", od._od_limit("MOE_CACHE_OD_IN_FLIGHT", 32) == 32)
os.environ["MOE_CACHE_OD_IN_FLIGHT"] = "4"; check("limit override", od._od_limit("MOE_CACHE_OD_IN_FLIGHT", 32) == 4)
os.environ["MOE_CACHE_OD_IN_FLIGHT"] = "0"; check("limit 0 = no limit", od._od_limit("MOE_CACHE_OD_IN_FLIGHT", 32) is None)
os.environ["MOE_CACHE_OD_IN_FLIGHT"] = "lots"; check("a bad value keeps the default", od._od_limit("MOE_CACHE_OD_IN_FLIGHT", 32) == 32)
os.environ.update({"MOE_CACHE_OD_BODY_BUDGET_MIB": "1", "MOE_CACHE_OD_PARSE_MIB": "0", "MOE_CACHE_OD_TIMEOUT_S": "0", "MOE_CACHE_OD_IN_FLIGHT": "2", "MOE_CACHE_OD_CONNECTIONS": "0"})
s2 = od.Server(("127.0.0.1", 0), od.Handler) if hasattr(od, "Handler") else None
if s2 is not None:
    check("the server takes the overrides: 1 MiB budget, no parse limit, no timeout",
          s2.body_limit == 1 << 20 and s2.parse_limit == float("inf") and s2.conn_timeout is None)
    took = [s2.slots.acquire(blocking=False) for _ in range(3)]
    check("NJAE_OD_IN_FLIGHT=2: a third request in flight is refused", took == [True, True, False])
    check("NJAE_OD_CONNECTIONS=0: connections are not limited", all(s2.connections.acquire(blocking=False) for _ in range(200)))
    s2.server_close()
for k in ("MOE_CACHE_OD_CONNECTIONS", "MOE_CACHE_OD_IN_FLIGHT", "MOE_CACHE_OD_TIMEOUT_S", "MOE_CACHE_OD_BODY_BUDGET_MIB", "MOE_CACHE_OD_PARSE_MIB"):
    os.environ.pop(k, None)
check("defaults: 64 / 32 / 60 s / 512 MiB / 32 MiB", od._od_limit("MOE_CACHE_OD_CONNECTIONS", 64) == 64 and od.Server.body_limit == 512 << 20 and od.Server.parse_limit == 32 << 20)

if _saved is not None: open(od.CHOICE_FILE, "w").write(_saved)

print("FAILED: " + ", ".join(fails) if fails else "all on-demand tests passed")
sys.exit(1 if fails else 0)
# ==== end: on_demand_test ====
# ==== case: warm_test ====
#!/usr/bin/env python3
"""Tests for the warm-session saver (bin/moe_cache.py warm_keeper, warm_save_wait; idea N27) with a fake llama-server: no model; Linux and Windows.

  1. warm_save_wait: the old 20 s for small files; +20 s per GB; small growth waits 180 s + 30 s per GB, at most 10 min; new or shorter conversations count as big
  2. warm_keeper: a restored file sets the slot's saved size (a small growth after a restore is not saved at once); a big growth is saved;
     nothing is saved while a slot is processing; every save goes to .new.bin first and replaces the slot's file

   python3 tests/warm_test.py
"""
import json, os, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="warm-test-")
os.environ["XDG_CACHE_HOME"] = TMP
os.environ["XDG_CONFIG_HOME"] = TMP
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402

fails = 0


def check(cond, what):
    global fails
    print(("ok   " if cond else "FAIL ") + what)
    fails += 0 if cond else 1


# 1. the wait rule
W = mc.warm_save_wait
check(W(5000, None, None) == 20, "first save, size unknown: 20 s (the old idle_polls x poll)")
check(abs(W(100_000, None, 70_000) - (20 + 20 * 7.0)) < 1e-6, "first save of a 7 GB slot: 20 s + 20 s per GB = 160 s")
check(abs(W(100_500, 100_000, 70_000) - (180 + 30 * 7.035)) < 1e-6, "small growth (500 tokens) of a 7 GB slot: 180 s + 30 s per GB")
check(W(260_000, 250_000, 70_000) == 600, "small growth of an 18 GB slot: capped at 600 s")
check(W(130_000, 100_000, 70_000) == 20 + 20 * 9.1, "growth by a quarter: big change")
check(W(8_000, 2_500, 1_000) == 20 + 20 * 0.008, "growth by 4096+ tokens: big change")
check(W(40_000, 100_000, 70_000) == 20 + 20 * 2.8, "shorter conversation (a new one in the slot): big change")
check(W(3_000, 2_500, None) == 180, "small growth with the size unknown: 180 s")

# 2. warm_keeper against a fake server
SLOTDIR = os.path.join(TMP, "slots")
os.makedirs(SLOTDIR)
BPT = 10                                     # bytes per token of the fake slot files
state = {"slots": [{"id": 0, "id_task": 1, "n_prompt_tokens": 1000, "is_processing": False}], "saves": [], "restores": []}
lock = threading.Lock()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"status": "ok"})
        if self.path == "/slots":
            with lock:
                return self.reply(200, state["slots"])
        self.reply(404, {})

    def do_POST(self):
        u = urlparse(self.path)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        sid = int(u.path.rsplit("/", 1)[1])
        action = parse_qs(u.query).get("action", [""])[0]
        with lock:
            slot = next(x for x in state["slots"] if x["id"] == sid)
            if action == "save":
                with open(os.path.join(SLOTDIR, body["filename"]), "wb") as f:
                    f.write(b"\0" * (slot["n_prompt_tokens"] * BPT))
                state["saves"].append((sid, slot["n_prompt_tokens"], body["filename"]))
                return self.reply(200, {"n_saved": slot["n_prompt_tokens"]})
            if action == "restore":
                n = os.path.getsize(os.path.join(SLOTDIR, body["filename"])) // BPT
                slot["n_prompt_tokens"] = n
                state["restores"].append((sid, n))
                return self.reply(200, {"n_restored": n})
        self.reply(404, {})


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

TAG = "m-c65536"
with open(os.path.join(SLOTDIR, TAG + "-s0.bin"), "wb") as f:     # a saved conversation of 20,000 tokens from an earlier run
    f.write(b"\0" * (20_000 * BPT))
state["slots"][0]["n_prompt_tokens"] = 0
POLL = 0.05
threading.Thread(target=mc.warm_keeper, args=(port, None, SLOTDIR, TAG), kwargs={"poll": POLL, "idle_polls": 2, "min_tokens": 2048},
                 daemon=True).start()


def wait_for(cond, secs):
    t = time.time() + secs
    while time.time() < t:
        with lock:
            if cond():
                return True
        time.sleep(0.02)
    with lock:
        return cond()


check(wait_for(lambda: state["restores"] == [(0, 20_000)], 3), "restore at start puts the 20,000-token file back into slot 0")
with lock:                                   # the agent's next turn adds 300 tokens: a small change against the restored 20,000
    state["slots"][0].update(id_task=2, n_prompt_tokens=20_300)
check(not wait_for(lambda: state["saves"], 1.0), "small growth after a restore is not saved after the short wait (it waits 180 s)")
with lock:                                   # while a slot is processing nothing is saved, even a big change
    state["slots"][0].update(id_task=3, n_prompt_tokens=40_000, is_processing=True)
check(not wait_for(lambda: state["saves"], 0.5), "nothing is saved while a slot is processing")
with lock:
    state["slots"][0]["is_processing"] = False
check(wait_for(lambda: len(state["saves"]) == 1, 3), "a big growth (20,000 -> 40,000) is saved after the short wait")
with lock:
    s = list(state["saves"])
check(s and s[0][1] == 40_000 and s[0][2].endswith(".new.bin"), "the save goes to the temporary .new.bin name")
check(wait_for(lambda: os.path.getsize(os.path.join(SLOTDIR, TAG + "-s0.bin")) == 40_000 * BPT, 2) and
      not os.path.exists(os.path.join(SLOTDIR, TAG + "-s0.new.bin")), "the slot's file is replaced and the temporary file is gone")
check(not wait_for(lambda: len(state["saves"]) > 1, 0.5), "the same state is not saved twice")

srv.shutdown()
print("all warm-session tests passed" if not fails else f"{fails} warm-session test(s) FAILED")
sys.exit(1 if fails else 0)
# ==== end: warm_test ====
# ==== case: gguf_hostile_test ====
#!/usr/bin/env python3
"""Hostile GGUF headers (audit 2026-10-27): the header readers the launcher and the UI run on every model file they list must refuse lengths that
point past the file, nested arrays and odd alignments without allocating a model-sized buffer, and must not put a path-like architecture name into
a profile file name. No model needed: the files are a few hundred bytes (one is made sparse to look large).
  python3 tests/gguf_hostile_test.py"""
import os, resource, struct, subprocess, sys, tempfile
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import gguf_plan  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv_str(k, v):
    return s(k) + struct.pack("<I", 8) + s(v)


def kv_u32(k, v):
    return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)


def gguf(kvs, n_tensors=0, tensors=b"", pad=0):
    h = b"GGUF" + struct.pack("<IQQ", 3, n_tensors, len(kvs)) + b"".join(kvs) + tensors
    return h + b"\0" * pad


tmp = tempfile.mkdtemp(prefix="gguf-hostile-")


def write(name, data, sparse_to=0):
    p = os.path.join(tmp, name)
    with open(p, "wb") as f:
        f.write(data)
        if sparse_to:
            sparsefile.truncate(f, sparse_to)       # looks like a big model file, takes no disk space
    return p


def refused(fn, path):
    try:
        fn(path)
    except (ValueError, struct.error):
        return True
    except Exception as e:  # noqa: BLE001
        print("    unexpected", type(e).__name__, e)
        return False
    return False


rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
big = 8 << 30   # 8 GiB sparse: an unbounded read of "the rest of the file" would need that much RAM

# a key length of almost the whole (sparse) file
p = write("bigstr.gguf", b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", big - 64), big)
check(refused(gguf_plan.read_tensors, p) and refused(gguf_plan.model_key, p),
      "a string length near the file size is refused (read_tensors, model_key)")

# a uint8 array as long as the file, then a string array as long as the file
arr = s("x.arr") + struct.pack("<I", 9) + struct.pack("<IQ", 0, big + 100)
p = write("bigarr.gguf", gguf([arr]), big)
check(refused(gguf_plan.read_tensors, p), "a byte array that runs past the end of the file is refused")
arr = s("x.arr") + struct.pack("<I", 9) + struct.pack("<IQ", 0, big - 200)
p = write("inarr.gguf", gguf([arr]), big)
check(gguf_plan.read_tensors(p) == [], "a byte array as long as the file (valid) is skipped, not read")
arr = s("x.arr") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 1 << 60)
p = write("strarr.gguf", gguf([arr]))
check(refused(gguf_plan.read_tensors, p), "a string array with 2^60 entries is refused at once")
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
check(rss1 - rss0 < 200 * 1024, f"no big allocation while refusing them (max RSS grew {(rss1 - rss0) // 1024} MB)")

# arrays of arrays: no writer makes them, the old reader recursed as deep as the file said
nested = s("x.nest") + struct.pack("<I", 9) + b"".join(struct.pack("<IQ", 9, 1) for _ in range(5000)) + struct.pack("<IQ", 4, 0)
p = write("nested.gguf", gguf([nested]))
check(refused(gguf_plan.read_tensors, p), "nested arrays are refused (no RecursionError)")

# alignment 0 divided by zero
p = write("align0.gguf", gguf([kv_u32("general.alignment", 0)]))
check(refused(gguf_plan.read_tensors, p), "general.alignment = 0 is refused")
p = write("align3.gguf", gguf([kv_u32("general.alignment", 3)]))
check(refused(gguf_plan.read_tensors, p), "a non-power-of-two alignment is refused")

# too many tensor dimensions
t = s("blk.0.ffn_up_exps.weight") + struct.pack("<I", 1 << 30)
p = write("dims.gguf", gguf([], 1, t))
check(refused(gguf_plan.read_tensors, p), "a tensor with 2^30 dimensions is refused")

# the architecture becomes part of a profile file name
for arch, want in (("../../etc/x", None), ("/tmp/x", None), ("a\\b", None), ("x..y", None), ("qwen3moe", "qwen3moe-48x128"), ("gpt-oss", "gpt-oss-48x128")):
    p = write("arch.gguf", gguf([kv_str("general.architecture", arch), kv_u32(f"{arch}.block_count", 48), kv_u32(f"{arch}.expert_count", 128)]))
    got = gguf_plan.model_key(p)
    check(got == want, f"model_key with architecture {arch!r}: {got!r}")


# LAUNCHER-1186: a tokenizer-sized string array is walked once per file (not once per reader), in blocks, and the readers still see the keys after it
toks = b"".join(s(f"tok{i}" * (1 + i % 7)) for i in range(200000))       # spans many 1 MiB blocks, entries of mixed length
tarr = s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 200000) + toks
p = write("tok.gguf", gguf([kv_str("general.architecture", "qwen3moe"), tarr, kv_u32("qwen3moe.block_count", 48), kv_u32("qwen3moe.expert_count", 128), kv_u32("general.file_type", 15)]))
walks = []
orig = gguf_plan._skip_str_array
gguf_plan._skip_str_array = lambda f, n: (walks.append(n), orig(f, n))[1]
try:
    check(gguf_plan.model_key(p) == "qwen3moe-48x128", "keys after a 200k-entry string array are found")
    gguf_plan.read_tensors(p); gguf_plan.read_meta(p); gguf_plan.sampling_meta(p); gguf_plan.mtp_layers(p)
    check(gguf_plan.read_meta(p)["qwen3moe.expert_count"] == 128 and gguf_plan.sampling_meta(p)["file_type"] == 15, "read_meta / sampling_meta agree after the array")
    check(walks == [200000], f"the tokenizer array was walked once for five readers ({len(walks)} walk(s))")
finally:
    gguf_plan._skip_str_array = orig
p = write("tokcut.gguf", gguf([tarr[:len(tarr) - 3]]))
check(refused(gguf_plan.read_tensors, p), "a string array cut off inside its last entry is refused")

# the planner's own reader (used when the gguf package is missing or fails): same files, clean error, small memory
plan = os.path.join(HERE, "..", "planner", "plan.py")
for name in ("bigstr.gguf", "bigarr.gguf", "strarr.gguf", "nested.gguf", "align0.gguf", "dims.gguf"):
    r = subprocess.run([sys.executable, "-c", "import resource, runpy, struct, sys; sys.argv = sys.argv[1:]\n"
                        "try:\n runpy.run_path(sys.argv[0], run_name='__main__')\n"
                        "except (ValueError, struct.error) as e: print('refused:', type(e).__name__, e)\n"
                        "except BaseException as e: print('other:', type(e).__name__, e)\n"
                        "print('maxrss', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)",
                        plan, os.path.join(tmp, name), "--json"],
                       capture_output=True, text=True, timeout=120, env=dict(os.environ, MOE_PLAN_MINI="1"))
    out = r.stdout + r.stderr
    rss = int(out.rsplit("maxrss", 1)[1].split()[0]) if "maxrss" in out else 1 << 30
    check("refused:" in out and rss < 300 * 1024,
          f"plan.py (built-in reader) refuses {name} with {rss // 1024} MB ({out.strip().splitlines()[0][:90] if out.strip() else r.returncode})")

for f in os.listdir(tmp):
    os.unlink(os.path.join(tmp, f))
os.rmdir(tmp)
print("gguf hostile test:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
# ==== end: gguf_hostile_test ====
