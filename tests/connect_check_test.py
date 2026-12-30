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
        if self.path == "/v1/messages/count_tokens" and MODE["m"] != "noendpoint":
            return self.send(500, {"error": {"message": "x"}}) if MODE["m"] == "count500" else self.send(404, {"error": "not found"}) if MODE["m"] == "nocount" else self.send(200, {"input_tokens": 12})
        proto = {"/v1/chat/completions": "chat", "/v1/responses": "responses", "/v1/messages": "messages"}.get(self.path)
        if not proto or (MODE["m"] == "noendpoint" and proto != "chat"):
            return self.send(404, {"error": "not found"})
        if body.get("model") != MODEL:
            return self.send(400, {"error": {"message": "model not found"}})
        if MODE["m"] == "midsys" and proto == "chat" and any(m.get("role") == "system" for m in (body.get("messages") or [])[1:]):
            return self.send(500, {"error": {"message": "\n------\nWhile executing CallExpression at line 109, column 9 in source:\nSystem message must be at the beginning.", "type": "server_error"}})
        if proto == "messages" and not body.get("messages") and MODE["m"] == "err500":      # a server that crashes on an empty request
            return self.send(500, {"error": {"message": "boom"}})
        if proto == "messages" and not body.get("messages"):      # LAUNCHER-1942: an error body in the Anthropic shape
            return self.send(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages: at least one message is required"}})
        if proto == "messages" and not body.get("stream"):        # LAUNCHER-1942: the plain (not streamed) message
            return self.send(200, {"id": "m1", "type": "message", "role": "assistant", "model": MODEL, "content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
                                   "usage": {} if MODE["m"] == "msg_badbody" else {"input_tokens": 5, "output_tokens": 3}})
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
        else:       # the Anthropic stream as the SDK reads it (LAUNCHER-1942): message_start, per block start / deltas / stop, message_delta with stop_reason and usage, message_stop
            head = {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "model": MODEL, "content": [], "usage": {"input_tokens": 5, "output_tokens": 0}}}
            if call:
                mid = [{"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "read_file", "input": {}}},
                       {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": args[:8]}},
                       {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": args[8:]}}]
                why = "end_turn" if MODE["m"] == "msg_badstop" else "tool_use"
            else:
                mid = [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                       {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello there friend"}}]
                why = "end_turn"
            ev = ([] if MODE["m"] == "msg_nostart" else [head]) + mid + [{"type": "content_block_stop", "index": 0}, {"type": "message_delta", "delta": {"stop_reason": why}, "usage": {"output_tokens": 9}},
                                                                          {"type": "message_stop"}]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for e in ev:
            if proto == "messages" and MODE["m"] != "msg_noevent":
                self.wfile.write(b"event: " + e["type"].encode() + b"\n")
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

print("-- the Anthropic message shape and the one-click form (LAUNCHER-1942)")
import moe_cache_check as cc  # noqa: E402
setup("claude")
rc, j = result("claude")
check(rc == 0 and steps(j)["messages api"]["result"] == "pass" and "Anthropic shape" in steps(j)["messages api"]["detail"], f"claude: a conformant server passes the messages api step ({steps(j).get('messages api')})")
for ag in ("opencode", "codex"):
    setup(ag)
    check("messages api" not in steps(result(ag)[1]), f"{ag}: the messages api step is run for claude only")
setup("claude")
for mode, word in (("msg_noevent", "event line"), ("msg_nostart", "message_start"), ("msg_badstop", "stop_reason"), ("msg_badbody", "usage")):
    MODE["m"] = mode
    rc, j = result("claude")
    st = steps(j)["messages api"]
    check(rc == 1 and st["result"] == "fail" and word in st["detail"] and steps(j)["chat"]["result"] == "pass" and "Claude Code's SDK" in j["verdict"], f"claude: {mode} -> messages api fails naming '{word}' ({st['detail'][:80]})")
MODE["m"] = "nocount"
rc, j = result("claude")
check(rc == 0 and steps(j)["messages api"]["result"] == "pass" and "count_tokens is not served" in steps(j)["messages api"]["detail"], "claude: no count_tokens endpoint is a note, not a failure")
for mode, word in (("err500", "HTTP 500"), ("count500", "count_tokens answered HTTP 500")):
    MODE["m"] = mode
    rc, j = result("claude")
    st = steps(j)["messages api"]
    check(rc == 0 and st["result"] == "pass" and word in st["detail"], f"claude: {mode} is a note in the messages api step, not a failure (F1: Claude Code never sends those requests) ({st['detail'][-80:]})")
MODE["m"] = "ok"
ok_ev = [("message_start", {"type": "message_start", "message": {"role": "assistant", "usage": {}}}), ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}),
         ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x"}}), ("content_block_stop", {"type": "content_block_stop", "index": 0}),
         ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}), ("message_stop", {"type": "message_stop"})]
check(cc.message_stream_problems(ok_ev) == [] and cc.message_stream_problems([]) == ["the stream held no events"], "message_stream_problems: a conformant stream has none, an empty one is named")
check(any("not message_stop" in p for p in cc.message_stream_problems(ok_ev[:-1])) and any("never stopped" in p for p in cc.message_stream_problems(ok_ev[:3] + ok_ev[4:])), "message_stream_problems: a missing message_stop and a block that never stops are named")
tool_ev = [ok_ev[0], ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c", "name": "n", "input": {}}}), ok_ev[3],
           ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 1}}), ok_ev[5]]
check(cc.message_stream_problems(tool_ev) == [] and any("stop_reason 'tool_use' without" in p for p in cc.message_stream_problems(ok_ev[:4] + [("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}}), ok_ev[5]])),
      "message_stream_problems (N1): a tool_use block cut by max_tokens is fine; stop_reason tool_use without a tool_use block is named")
check(any("outside" in p for p in cc.message_stream_problems(ok_ev[:1] + ok_ev[2:])), "message_stream_problems: a delta without its block start is named")
check(any("usage.output_tokens" in p for p in cc.message_stream_problems(ok_ev[:4] + [("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}), ok_ev[5]])), "message_stream_problems: a message_delta without output_tokens is named")
check(cc.message_body_problems(200, json.dumps({"type": "message", "role": "assistant", "content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})) == []
      and cc.message_body_problems(200, "nope") == ["the answer is not JSON"] and cc.message_body_problems(500, "boom")[0].startswith("HTTP 500"), "message_body_problems: a good body, a non-JSON body and an HTTP error")
# --go = --write then --check (exit 0 when the end-to-end check passes); the file is written, the check runs
sf = os.path.join(WORK, ".claude", "settings.local.json")
if os.path.exists(sf):
    os.remove(sf)
rc, out, err = run("claude", "--go", "--url", URL, "--api-key", KEY)
check(rc == 0 and os.path.exists(sf) and "will work" in out and "messages api" in out, f"connect claude --go: writes the config, then checks it end to end ({rc}, {out[-120:]!r})")
rc, out, err = run("claude", "--go", "--undo")
check(rc not in (0, None) and "--go does not go with" in err, "connect --go with --undo is refused")
setup("claude")

print("-- the YAML reader: comments and flow style (AGENTS-626 b)")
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
