#!/usr/bin/env python3
"""agents_test suite (4 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/agents_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: agents_state_test ====
#!/usr/bin/env python3
"""GUI-025: the control page reads OpenCode's and Hermes' config files back to show the real connected state. No agent, no server: fake config folders.
   python3 tests/agents_state_test.py"""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-agents-state-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")
os.environ["HERMES_HOME"] = os.path.join(TMP, "hermes")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write(text)

URL = "http://127.0.0.1:8080"
oc = os.path.join(TMP, "config", "opencode")
hm = os.path.join(TMP, "hermes", "config.yaml")

# nothing written yet
st = ui.agents_state(URL)["agents"]
check([a["agent"] for a in st] == ["opencode", "hermes"] and not any(a["found"] or a["connected"] for a in st), "no config files: neither agent is found or connected")

# OpenCode
block = {"model": "moe-cache/m", "provider": {"moe-cache": {"options": {"baseURL": "http://127.0.0.1:8080/v1"}}}}
put(oc + "/opencode.json", json.dumps(block))
o = ui.opencode_state(URL)
check(o["connected"] and o["found"] and o["model"] == "moe-cache/m" and o["file"].endswith("opencode.json"), "OpenCode: provider at this server and moe-cache/ default model: connected")
check(not ui.opencode_state("http://127.0.0.1:8081")["connected"] and ui.opencode_state("http://127.0.0.1:8081")["found"], "OpenCode: another port: found but not connected")
check(ui.opencode_state("http://localhost:8080/")["connected"], "OpenCode: localhost and a trailing slash are the same server")
check(not ui.opencode_state(None)["connected"], "OpenCode: no server running: not connected")
put(oc + "/opencode.jsonc", '// written by OpenCode Desktop\n{\n  /* mine */ "model": "anthropic/claude", // comment with "quotes"\n  "theme": "x,]",\n}\n')
o = ui.opencode_state(URL)
check(o["found"] and not o["connected"] and o["model"] == "anthropic/claude", "OpenCode: a later opencode.jsonc with its own default model wins: not connected (comments and trailing comma read)")
os.remove(oc + "/opencode.jsonc")
put(oc + "/opencode.json", "{ not json")
check(not ui.opencode_state(URL)["found"], "OpenCode: a broken file is skipped, no error")

# Hermes
put(hm, "# top\nagent:\n  max_turns: 5\nmodel:\n  provider: custom   # ours\n  base_url: \"http://127.0.0.1:8080/v1\"\n  default: 'qwen-x'\n  extra:\n    base_url: nested\n  api_key: ${MOE_CACHE_API_KEY}\nkanban:\n  provider: other\n")
h = ui.hermes_state(URL)
check(h["connected"] and h["found"] and h["model"] == "qwen-x" and h["url"] == "http://127.0.0.1:8080/v1", f"Hermes: custom provider at this server: connected ({h})")
check(not ui.hermes_state("http://127.0.0.1:9999")["connected"] and ui.hermes_state("http://127.0.0.1:9999")["found"], "Hermes: another port: found but not connected")
put(hm, "model:\n  provider: openrouter\n  base_url: https://openrouter.ai/api/v1\n  default: gpt-x\n")
h = ui.hermes_state(URL)
check(not h["found"] and not h["connected"] and h["url"] is None, "Hermes: the user's own OpenRouter setup is not ours")
put(hm, "model: some-name\nother:\n  provider: custom\n")
check(not ui.hermes_state(URL)["found"], "Hermes: `model` as a plain name (no mapping): not connected")
os.remove(hm)
check(not ui.hermes_state(URL)["found"], "Hermes: no config.yaml: not connected")
check(ui.yaml_model_block("model:\n  a: 1\n  b: \"x # y\"\n") == {"a": "1", "b": "x # y"}, "yaml: quoted values keep a # inside")
sys.exit(1 if fails else 0)
# ==== end: agents_state_test ====
# ==== case: autostart_test ====
#!/usr/bin/env python3
"""`njae on-demand --install-autostart / --remove-autostart` (AUD-092) with a FAKE systemctl and a FAKE powershell: no unit is really enabled, no
shortcut is really made. Checks the unit file (ExecStart quoting, Restart, WantedBy), the systemctl calls in order and their failure handling, the
Windows Startup-shortcut call (environment, no console, no second start when the listener runs), and the removal paths. Linux and Windows code paths
both run here (the Windows one with the module's WINDOWS flag set and powershell replaced)."""
import os, stat, sys, tempfile, types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="autostart-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")
os.environ["APPDATA"] = os.path.join(TMP, "appdata")
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc            # noqa: E402
import moe_cache_on_demand as od  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

LOG = os.path.join(TMP, "systemctl.log")
BIN = os.path.join(TMP, "bin")
os.makedirs(BIN)
def fake_systemctl(fail_on=None):
    p = os.path.join(BIN, "systemctl")
    with open(p, "w") as f:
        f.write('#!/bin/sh\necho "$@" >> "%s"\n' % LOG)
        if fail_on:
            f.write('case "$*" in *%s*) echo "boom" >&2; exit 5;; esac\n' % fail_on)
        f.write("exit 0\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
def calls():
    return open(LOG).read().splitlines() if os.path.isfile(LOG) else []
def run(fn, *a):
    out = []
    old = od.say
    od.say = lambda m="": out.append(str(m))
    try:
        return fn(*a), "\n".join(out), None
    except SystemExit as e:
        return None, "\n".join(out), str(e.code)
    finally:
        od.say = old

stops = []
od.stop_running = lambda: stops.append(1)         # the real one signals a listener process
od.WINDOWS = False
os.environ["PATH"] = BIN + os.pathsep + os.environ.get("PATH", "")

# ---- Linux: systemd --user unit ----
fake_systemctl()
rc, out, err = run(od.install_autostart)
unit = od.unit_path()
check(rc == 0 and err is None and os.path.isfile(unit), f"install: unit written to {unit}")
text = open(unit).read() if os.path.isfile(unit) else ""
check("ExecStart=" in text and "on-demand" in text and "moe_cache.py" in text and "Restart=on-failure" in text and "WantedBy=default.target" in text,
      "unit: ExecStart runs `njae on-demand`, Restart=on-failure, WantedBy=default.target")
check("KillMode=mixed" in text, "unit: KillMode=mixed, so a service stop reaches llama-server once, through the launcher (SERVER-1375)")
check("KillMode=mixed" in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "reference", "moe-cache-server.service")).read(), "the example service unit has KillMode=mixed too")
check(f'"{sys.executable}"' in text, "unit: the Python path is quoted (paths with spaces)")
check("StartLimitBurst=5" in text, "unit: a crash loop is limited")
check(calls() == ["--user daemon-reload", f"--user enable --now {od.UNIT}"], f"systemctl: daemon-reload, then enable --now (saw {calls()})")
check("enabled and started" in out, "install prints that it was enabled and started")

open(LOG, "w").close()
fake_systemctl(fail_on="enable")
rc, out, err = run(od.install_autostart)
check(rc is None and err is not None and "enable" in err and "boom" in err, f"systemctl enable failing stops with its message (got {err!r})")

# no systemctl on the machine (no systemd): a message, not a FileNotFoundError traceback
_p = os.environ["PATH"]; os.environ["PATH"] = os.path.join(TMP, "empty-path")
rc, out, err = run(od.install_autostart)
os.environ["PATH"] = _p
check(rc == 0 and err is None and "systemctl not found" in out, f"no systemctl: says so and returns 0 (got rc={rc!r} err={err!r})")

# dry run writes nothing
os.remove(unit)
rc, out, err = run(od.install_autostart, True)
check(rc == 0 and not os.path.exists(unit), "dry run: no unit written")

# XDG_CACHE_HOME is carried into the unit (so the service finds the same key / choice)
check(f"XDG_CACHE_HOME={os.environ['XDG_CACHE_HOME']}" in od.unit_text(), "unit: XDG_CACHE_HOME is passed on")

# ---- Linux: removal ----
fake_systemctl(); open(LOG, "w").close()
run(od.install_autostart); open(LOG, "w").close()
rc, out, err = run(od.remove_autostart)
check(rc == 0 and not os.path.exists(unit), "remove: unit deleted")
check(calls() == [f"--user disable --now {od.UNIT}", "--user daemon-reload"], f"remove: disable --now, then daemon-reload (saw {calls()})")
check(len(stops) == 1, "remove: the running listener is stopped")
rc, out, err = run(od.remove_autostart)
check(rc == 0 and "there was no systemd unit" in out, "remove twice: says there was no unit")

# ---- Windows: Startup shortcut through powershell ----
od.WINDOWS = True
link = od.startup_link()
check(link.startswith(os.environ["APPDATA"]) and link.endswith(od.LINK), "windows: the shortcut lives in the user's Startup folder (no admin rights)")
ps_calls, popens = [], []
def fake_run(cmd, **k):
    ps_calls.append((cmd, k.get("env")))
    if cmd[0] == "powershell" and not FAIL_PS[0]:
        open(k["env"]["MC_LINK"], "w").close()           # what CreateShortcut(...).Save() does
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    return types.SimpleNamespace(returncode=1, stdout="", stderr="access denied")
FAIL_PS = [False]
class FakePopen:
    def __init__(self, cmd, **k): popens.append((cmd, k))
real_run, real_popen = od.subprocess.run, od.subprocess.Popen
od.subprocess.run, od.subprocess.Popen = fake_run, FakePopen
od.running_pid = lambda: None
try:
    rc, out, err = run(od.install_autostart)
    check(rc == 0 and os.path.isfile(link), "windows install: shortcut created")
    cmd, env = ps_calls[0]
    check(cmd[:3] == ["powershell", "-NoProfile", "-NonInteractive"] and env["MC_SCRIPT"].endswith("moe_cache.py") and env["MC_LINK"] == link,
          "windows install: powershell gets the link, python and script through the environment (no quoting through the command line)")
    check(len(popens) == 1 and popens[0][0][-1] == "on-demand" and popens[0][1].get("creationflags") == (0x8 | 0x200 | 0x08000000),
          "windows install: starts the listener now, detached with no console window")
    check("started it now too" in out, "windows install: says it also started it")

    od.running_pid = lambda: 4242
    popens.clear()
    rc, out, err = run(od.install_autostart)
    check(rc == 0 and not popens, "windows install while the listener runs: no second listener")

    FAIL_PS[0] = True
    os.remove(link)
    rc, out, err = run(od.install_autostart)
    check(rc is None and err and "could not create the Startup shortcut" in err and "access denied" in err, "windows install: powershell failing stops with its message")
    FAIL_PS[0] = False

    open(link, "w").close(); stops.clear()
    rc, out, err = run(od.remove_autostart)
    check(rc == 0 and not os.path.exists(link) and len(stops) == 1, "windows remove: shortcut deleted, listener stopped")
    rc, out, err = run(od.remove_autostart)
    check(rc == 0 and "there was no Startup shortcut" in out, "windows remove twice: says there was no shortcut")

    rc, out, err = run(od.install_autostart, True)
    check(rc == 0 and not os.path.exists(link), "windows dry run: nothing created")
finally:
    od.subprocess.run, od.subprocess.Popen = real_run, real_popen
    od.WINDOWS = mc.WINDOWS

print("autostart_test: " + ("PASS" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
# ==== end: autostart_test ====
# ==== case: chat_images_test ====
#!/usr/bin/env python3
"""GUI-009 on the page server, without a model: images in chat requests (content parts, data URLs only), saved chats with images, the vision flag from
llama-server's /props, and the page's own code for images and the context-full warning.
   python3 tests/chat_images_test.py"""
import base64, http.server, json, os, re, shutil, sys, tempfile, threading, urllib.error, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-img-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 64).decode()
JPG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff" + b"\0" * 64).decode()

# ---- chat_request ----
r = ui.chat_request({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "what is this?", "images": [PNG, JPG]}, {"role": "assistant", "content": "a"}]})
u = r["messages"][1]["content"]
check(isinstance(u, list) and u[0] == {"type": "text", "text": "what is this?"} and [p["type"] for p in u] == ["text", "image_url", "image_url"] and u[1]["image_url"]["url"] == PNG,
      "a user message with images becomes text + image_url parts")
check(r["messages"][0]["content"] == "s" and r["messages"][2]["content"] == "a", "messages without images stay plain strings")
check(ui.chat_request({"messages": [{"role": "user", "content": "", "images": [PNG]}]})["messages"][0]["content"] == [{"type": "image_url", "image_url": {"url": PNG}}], "an image-only message has no empty text part")
for bad, what in (([{"role": "user", "content": "x", "images": ["http://evil/x.png"]}], "an http URL"), ([{"role": "user", "content": "x", "images": ["data:text/html;base64,AAAA"]}], "a non-image data URL"),
                  ([{"role": "assistant", "content": "x", "images": [PNG]}], "images on an assistant message"), ([{"role": "user", "content": "x", "images": [PNG] * 9}], "nine images"),
                  ([{"role": "user", "content": "x", "images": "file:///etc/passwd"}], "images that are not a list"), ([{"role": "user", "content": "x", "images": ["data:image/png;base64,AA\"><x"]}], "a URL with markup")):
    try:
        ui.chat_request({"messages": bad}); check(False, "refused: " + what)
    except ValueError:
        check(True, "refused: " + what)
check(ui.chat_request({"messages": [{"role": "user", "content": "x"}]})["messages"][0] == {"role": "user", "content": "x"}, "a plain chat is unchanged")

# ---- saved chats keep the images, only valid ones ----
ui.CHAT_DIR = os.path.join(TMP, "chats")
c = {"id": "img-1", "title": "t", "model": "m", "system": "", "messages": [{"role": "user", "content": "hi", "shown": "hi", "images": [PNG], "files": [{"name": "a.png", "tokens": 100, "image": True}]}], "tokens": 5, "files": []}
ui.save_chat(c)
back = json.load(open(ui.chat_path("img-1"), encoding="utf-8"))
check(back["messages"][0]["images"] == [PNG] and back["messages"][0]["files"][0]["image"] is True, "a saved chat keeps its images and their file entry")
c["messages"][0]["images"] = ["https://example.com/x.png"]
try:
    ui.save_chat(c); check(False, "a chat with a web URL as image is refused")
except ValueError:
    check(True, "a chat with a web URL as image is refused")

# ---- through the server: vision flag and the request llama-server receives ----
SEEN, PROPS = [], {"modalities": {"vision": True}}
class Up(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = json.dumps(PROPS).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')
up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Up)
threading.Thread(target=up.serve_forever, daemon=True).start()
TOKEN = "img-token"
srv = ui.make_server(0, "llama-server", token=TOKEN)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
run = srv.RequestHandlerClass.runner
def req(path, body=None):
    h = {"X-MoeCache-Token": TOKEN}
    if body is not None:
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None, h)
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, x.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
check(json.loads(req("/api/status")[1])["vision"] is None, "status: vision unknown while no model runs")
run.state, run.settings = "ready", {"model": "m.gguf", "port": up.server_address[1], "ctx": 8192}
check(json.loads(req("/api/status")[1])["vision"] is True, "status: vision true when llama-server's /props says modalities.vision")
run.reset({}); run.state, run.settings = "ready", {"model": "m.gguf", "port": up.server_address[1], "ctx": 8192}
PROPS["modalities"] = {"vision": False}; run.vision_at = 0
check(json.loads(req("/api/status")[1])["vision"] is False, "status: vision false for a text-only model")
st, body = req("/api/chat", {"messages": [{"role": "user", "content": "describe", "images": [PNG]}]})
check(st == 200 and SEEN and SEEN[-1]["messages"][0]["content"][1]["image_url"]["url"] == PNG, "/api/chat passes the image to llama-server as an image_url part")
check(req("/api/chat", {"messages": [{"role": "user", "content": "x", "images": ["http://127.0.0.1:1/x"]}]})[0] == 400, "/api/chat refuses a web URL as image")
big = {"messages": [{"role": "user", "content": "x", "images": [PNG]}], "pad": "x" * (ui.MAX_CHAT_BODY + 10)}
try:
    st = req("/api/chat", big)[0]
except Exception:
    st = 413
check(st in (413, 400), "a body over the chat limit is refused")

# ---- the page's own code ----
page = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("async function addImage" in page and "createImageBitmap" in page and 'S.status.vision === false' in page and "--mmproj" in page, "page: images are shrunk in the browser and refused with the --mmproj hint when the model has no encoder")
check("images.length ? { images }" in page and "m.images && m.images.length" in page, "page: images go into the sent message and are kept in the chat")
check('id="ctxwarn"' in page and "The chat is full" in page and "% full" in page, "page: a warning above the input at 85 % and a refusal when the chat is full")
check("@media (max-width: 760px)" in page and "@media (max-width: 1180px)" in page, "page: the narrow layouts are in the stylesheet")

check("#switch, #start { min-width:0; max-width:100%; overflow:hidden; text-overflow:ellipsis" in page, "page: on a phone the Start / Switch button shrinks with an ellipsis (a long model name pushed the page to 560 px)")

shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nchat image tests passed")
sys.exit(1 if fails else 0)
# ==== end: chat_images_test ====
# ==== case: agent_guess_test ====
#!/usr/bin/env python3
"""GUI-016: the page's agent guess and "restored" marking on real chats, without a model.
The texts are what the real OpenCode and Hermes sent (tests/agent_sessions/real_prompts.json, captured by tools/capture_agent_prompts.py in a temp
HOME against a fake OpenAI server). Here they become saved slot files ('ggsq' header + tokens) of a fake llama-server that detokenizes them, and the
page's Runner.sessions() reads them as it does on a real machine. With MOE_REAL_AGENTS=1 and OpenCode / Hermes installed, the capture tool also runs
live and its result is compared with the fixture's first words.
   python3 tests/agent_guess_test.py"""
import http.server, json, os, shutil, struct, subprocess, sys, tempfile, threading
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-guess-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

real = json.load(open(os.path.join(HERE, "tests", "agent_sessions", "real_prompts.json"), encoding="utf-8"))
reqs = real["requests"]
get = lambda agent, kind: next(r for r in reqs if r["agent"] == agent and r["kind"] == kind)
check({(r["agent"], r["kind"]) for r in reqs} == {("OpenCode", "main"), ("OpenCode", "title"), ("Hermes", "main"), ("Hermes", "title")}, "fixture: main and title request of both agents")

# a chat template in front, as llama-server applies it; 4 characters per token (real tokenizers average 3-4: this is the strict side)
def convo(r):
    return "<|im_start|>system\n" + r["system"] + "<|im_end|>\n<|im_start|>user\n" + r["first_user"] + "<|im_end|>\n"
VOCAB, INDEX = [], {}
def tokenize(text):
    ids = []
    for i in range(0, len(text), 4):
        piece = text[i:i + 4]
        if piece not in INDEX:
            INDEX[piece] = len(VOCAB); VOCAB.append(piece)
        ids.append(INDEX[piece])
    return ids

# ---- guess on the real texts, as the page reads them: the first 600 tokens ----
def first600(r):
    return "".join(VOCAB[i] for i in tokenize(convo(r))[:600])
check(ui.guess_agent(first600(get("OpenCode", "main"))) == "OpenCode", "real OpenCode conversation -> OpenCode")
check(ui.guess_agent(first600(get("Hermes", "main"))) == "Hermes", "real Hermes conversation -> Hermes")
check(ui.guess_agent(first600(get("OpenCode", "title"))) is None and ui.guess_agent(first600(get("Hermes", "title"))) is None,
      "their title-making requests name no agent -> no guess (a slot that only made a title stays unlabelled)")
h = get("Hermes", "main")["system"].lower()
check("opencode" in h and "claude code" in h and h.find("hermes") < h.find("opencode") and h.find("hermes") < h.find("claude code"),
      f"Hermes' own prompt also names OpenCode (char {h.find('opencode')}) and Claude Code (char {h.find('claude code')}): the first name must win")
check(ui.guess_agent(get("Hermes", "main")["system"]) == "Hermes" and ui.guess_agent(get("OpenCode", "main")["system"]) == "OpenCode", "whole prompts: still the right agent")
check(ui.guess_agent("Run opencode ... you are Hermes") == "OpenCode" and ui.guess_agent("you are Hermes, not opencode") == "Hermes", "earliest name wins, not list order")
check(ui.guess_agent("") is None and ui.guess_agent(None) is None, "empty text -> no guess")

# ---- the whole path: slot files on disk, a running (fake) server that detokenizes, Runner.sessions() ----
class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.reply([{"id": 0, "is_processing": False, "n_prompt_tokens": 3000, "n_ctx": 65536}]) if self.path == "/slots" else self.send_response(404)
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply({"content": "".join(VOCAB[i] for i in q["tokens"])})
fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=fake.serve_forever, daemon=True).start()

model = os.path.join(TMP, "Fake-Model-Q4_K_M.gguf")
open(model, "wb").write(b"GGUF" + b"\0" * 1000)
settings = {"model": model, "ctx": 65536, "agent": True, "port": fake.server_address[1]}
tag = ui.session_tag(settings)
sd = ui.slot_dir(); os.makedirs(sd, exist_ok=True)
def slot_file(name, text):
    ids = tokenize(text)
    with open(os.path.join(sd, name), "wb") as f:
        f.write(struct.pack("<III", 0x67677371, 4, len(ids)) + struct.pack(f"<{len(ids)}i", *ids) + b"\0" * 2000)
slot_file(tag + "-s0.bin", convo(get("OpenCode", "main")))
slot_file(tag + "-s1.bin", convo(get("Hermes", "main")))
slot_file(tag + "-s2.bin", convo(get("Hermes", "title")))
slot_file(tag + "-s3.bin", convo(get("OpenCode", "main")))

# the launcher's own words for restoring (bin/moe_cache.py): the page matches them with regexes, so keep the two in step
src = launcher_src.read_launcher_src()
check("warm session: restored a saved agent conversation (" in src and ") into slot " in src and "warm session: could not restore " in src,
      "the launcher still prints 'restored ... into slot N' and 'could not restore <file>' (the page reads both)")
r = ui.Runner()
r.state, r.settings, r.auto_key = "ready", settings, None
r.warm = [{"t": 1, "line": "restored a saved agent conversation (3000 tokens) into slot 0 in 1.2 s"},
          {"t": 2, "line": f"could not restore {tag}-s3.bin (HTTP 400): the slot file does not match this model"}]
ss = r.sessions()
by = {f["name"]: f for f in ss["files"]}
check(len(by) == 4 and all(f["this_server"] for f in by.values()), "all four slot files belong to this server")
check(by[tag + "-s0.bin"]["agent"] == "OpenCode" and by[tag + "-s1.bin"]["agent"] == "Hermes" and by[tag + "-s2.bin"]["agent"] is None,
      f"agent column: slot 0 OpenCode, slot 1 Hermes, a title-only slot none ({[by[tag + f'-s{i}.bin']['agent'] for i in range(3)]})")
check(by[tag + "-s0.bin"]["restored"] and not by[tag + "-s1.bin"]["restored"], "restored marking: slot 0 only")
check(by[tag + "-s3.bin"]["restore_failed"] and not by[tag + "-s0.bin"]["restore_failed"], "a file the launcher could not restore is marked")
check(by[tag + "-s3.bin"]["agent"] == "OpenCode" and by[tag + "-s3.bin"]["tokens"] > 600, "the token count is the file's")
r.state = "stopped"
ss = r.sessions()
check(all(f["agent"] is None for f in ss["files"]) and not any(f["restored"] for f in ss["files"]), "model stopped: no guess (the server must detokenize) and nothing marked restored")

# ---- live: the real agents, if installed (MOE_REAL_AGENTS=1) ----
if os.environ.get("MOE_REAL_AGENTS") == "1" and shutil.which("opencode") and shutil.which("hermes"):
    out = os.path.join(TMP, "live.json")
    subprocess.run([sys.executable, os.path.join(HERE, "tools", "capture_agent_prompts.py"), "--out", out], check=True, capture_output=True, timeout=600)
    live = json.load(open(out, encoding="utf-8"))["requests"]
    for agent in ("OpenCode", "Hermes"):
        m = next(x for x in live if x["agent"] == agent and x["kind"] == "main")
        check(ui.guess_agent(first600(m)) == agent, f"live {agent}: the real prompt is still recognised")
else:
    print("  skip live agents (set MOE_REAL_AGENTS=1 with opencode and hermes installed)")

shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nagent guess tests passed")
sys.exit(1 if fails else 0)
# ==== end: agent_guess_test ====
