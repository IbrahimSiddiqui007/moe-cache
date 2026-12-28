#!/usr/bin/env python3
"""Tests for `moe_cache.py on-demand` (bin/moe_cache_on_demand.py) with a fake model server: no model, no llama-server; Linux and Windows.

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
    check(f"E7/E8: {_name}: its one exact line is printed once", ("moe-cache on-demand: " + od.CHOICE_FILE + " " + _full) in _buf.getvalue() and _n_lines == 1, _buf.getvalue())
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
    print("moe-cache: port " + sys.argv[sys.argv.index("--port") + 1] + " is already in use (another llama-server, or on-demand)", flush=True)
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
    check("MOE_CACHE_OD_IN_FLIGHT=2: a third request in flight is refused", took == [True, True, False])
    check("MOE_CACHE_OD_CONNECTIONS=0: connections are not limited", all(s2.connections.acquire(blocking=False) for _ in range(200)))
    s2.server_close()
for k in ("MOE_CACHE_OD_CONNECTIONS", "MOE_CACHE_OD_IN_FLIGHT", "MOE_CACHE_OD_TIMEOUT_S", "MOE_CACHE_OD_BODY_BUDGET_MIB", "MOE_CACHE_OD_PARSE_MIB"):
    os.environ.pop(k, None)
check("defaults: 64 / 32 / 60 s / 512 MiB / 32 MiB", od._od_limit("MOE_CACHE_OD_CONNECTIONS", 64) == 64 and od.Server.body_limit == 512 << 20 and od.Server.parse_limit == 32 << 20)

if _saved is not None: open(od.CHOICE_FILE, "w").write(_saved)

print("FAILED: " + ", ".join(fails) if fails else "all on-demand tests passed")
sys.exit(1 if fails else 0)
