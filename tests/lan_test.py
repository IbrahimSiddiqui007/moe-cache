#!/usr/bin/env python3
"""SERVER-016 (--lan) and GUI-012 (--ui-lan), without a second computer: the address rules (bin/moe_cache_lan.py), the launcher's --lan on a dry run with fake
addresses (NJAE_LAN_ADDRS), and the page server with a fake remote client. docs/guides/lan-access.md has the threat table these checks follow.
   python3 tests/lan_test.py"""
import json, os, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-lan-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_lan as lan  # noqa: E402
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# ---- the address rules ----
for addr, kind in (("127.0.0.1", "loopback"), ("::1", "loopback"), ("192.168.1.20", "private"), ("10.0.0.5", "private"), ("172.16.4.4", "private"), ("172.32.0.1", "public"),
                   ("169.254.3.3", "private"), ("100.101.102.103", "private"), ("203.0.113.5", "public"), ("8.8.8.8", "public"), ("0.0.0.0", "any"), ("::", "any"), ("fd00::1", "private"),
                   ("2001:4860:4860::8888", "public"), ("localhost", "bad"), ("", "bad")):
    check(lan.classify(addr) == kind, f"classify {addr or '(empty)'} -> {kind}")
# the same answer on every Python the launcher runs on (3.8+): a scope id and an IPv4-mapped IPv6 address are handled by the launcher itself
# (critic 79b901ca N3: from 3.8.12 / 3.9.5 on; older patch releases still take a leading-zero IPv4 such as 01.2.3.4, a Python rule the launcher does not override)
for addr, kind in (("::ffff:127.0.0.1", "loopback"), ("::ffff:0.0.0.0", "any"), ("::ffff:10.0.0.1", "private"), ("::ffff:8.8.8.8", "public"), ("fe80::1%eth0", "private"),
                   ("::1%1", "loopback"), ("fe80::1%", "bad"), ("fe80::1%a%b", "bad"), ("1.2.3.4%x", "bad"), ("[::1]", "loopback"), ("1.2.3.04", "bad")):
    check(lan.classify(addr) == kind, f"classify {addr} -> {kind} (any Python)")
check("IPv6 ones" in (lan.check_bind("::ffff:0.0.0.0", ["203.0.113.5"]) or ""), "bind: ::ffff:0.0.0.0 is an IPv6 every-card address: refused as '::' is")
check(lan.pick_address(["203.0.113.5", "172.16.4.4", "192.168.1.20"]) == ("192.168.1.20", None), "pick: a home address first, never the public one")
check(lan.pick_address(["203.0.113.5"])[0] is None and "no private" in lan.pick_address(["203.0.113.5"])[1], "pick: only a public address: nothing to listen on, says so")
check(lan.pick_address(["192.168.1.20", "10.0.0.5"], "10.0.0.5") == ("10.0.0.5", None), "pick: the address the user names")
check(lan.pick_address(["192.168.1.20"], "8.8.8.8")[0] is None and lan.pick_address(["192.168.1.20"], "192.168.1.99")[0] is None, "pick: a public or foreign address is refused")
check(lan.check_bind("192.168.1.20", ["192.168.1.20"]) is None and lan.check_bind("127.0.0.1", []) is None, "bind: private and loopback are fine")
check("public" in (lan.check_bind("8.8.8.8", ["192.168.1.20"]) or "") and lan.check_bind("8.8.8.8", [], True) is None, "bind: a public address needs --allow-public")
check(lan.check_bind("0.0.0.0", ["192.168.1.20"]) is None, "bind: every card is fine when this PC has no public address")
check("public address (203.0.113.5)" in (lan.check_bind("0.0.0.0", ["192.168.1.20", "203.0.113.5"]) or "") and lan.check_bind("0.0.0.0", ["203.0.113.5"], True) is None, "bind: every card is refused when this PC has a public address")
check(lan.check_bind("nonsense", []) is not None, "bind: not an address: refused")
check(not any("KEYVALUE" in l for l in lan.risk_lines("http://192.168.1.20:8080", "/k/api.key")) and any("plain http" in l for l in lan.risk_lines("http://x:1")), "risk lines: plain words, no key")

# ---- the launcher's --lan on a dry run ----
model = os.path.join(TMP, "m.gguf"); open(model, "wb").write(b"GGUF" + b"\0" * 64)
def launcher(addrs, *args, host_env=None):
    # --stock: the LAN gates do not depend on the engine, and without it the stock-or-plugin pick follows this machine's memory (under a 1 GB
    # cgroup, cool_run -B, the 68-byte model no longer "fits" with the 1.5 GB headroom, the plugin path asks for build/ and every check failed)
    env = dict(os.environ, MOE_CACHE_LAN_ADDRS=addrs, LLAMA_API_KEY="")
    env.pop("LLAMA_API_KEY")
    env.pop("LLAMA_ARG_HOST", None)
    if host_env is not None:
        env["LLAMA_ARG_HOST"] = host_env
    r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", model, "--dry-run", "--llama-server", sys.executable, "--stock", *args],
                       capture_output=True, text=True, timeout=120, env=env, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr
KEY = os.path.join(TMP, "cache", "moe-cache", "api.key")
rc, out = launcher("192.168.1.20", "--lan")
check(rc == 0 and not os.path.exists(KEY) and "when the server starts (a dry run writes no file)" in out, "launcher --lan dry run with no key yet: no key file, and says it is made at start (LAUNCHER-2064)")
check("LAN: the API key is stored in" not in out, "launcher --lan dry run with no key yet: the LAN lines do not say a key is stored (critic N1)")
os.makedirs(os.path.dirname(KEY), exist_ok=True)
with open(KEY, "w", encoding="utf-8") as f:
    f.write("lan-test-key-0123456789abcdef\n")      # a stored key, as the first real start leaves it
rc, out = launcher("192.168.1.20", "--lan")
key = open(KEY).read().strip()
check(rc == 0 and "--host 0.0.0.0" in out and "LLAMA_API_KEY=(hidden)" in out, "launcher --lan: listens on every card, key on")
check("http://192.168.1.20:8080" in out and "plain http" in out and "api.key" in out, "launcher --lan: prints the exact address, the key file and the plain-words risk")
check(key != "?" and key not in out, "launcher --lan: the key itself is never printed")
rc, out = launcher("192.168.1.20,203.0.113.5", "--lan")
check(rc != 0 and "public address (203.0.113.5)" in out and "--allow-public" in out, "launcher --lan on a PC with a public address: refused")
rc, out = launcher("192.168.1.20,203.0.113.5", "--lan", "--allow-public")
check(rc == 0 and "--host 0.0.0.0" in out, "launcher --lan --allow-public: allowed")
rc, out = launcher("203.0.113.5", "--lan")
check(rc != 0 and "no private" in out, "launcher --lan with no home-network address: refused")
rc, out = launcher("192.168.1.20,10.0.0.5", "--lan", "--lan-address", "10.0.0.5")
check(rc == 0 and "http://10.0.0.5:8080" in out, "launcher --lan-address picks the address to tell")
rc, out = launcher("192.168.1.20", "--lan", "--", "--host", "192.168.1.20")
check(rc != 0 and "remove --host" in out, "launcher --lan plus --host: refused (one way to say it)")
rc, out = launcher("192.168.1.20", "--", "--host", "8.8.8.8")
check(rc != 0 and "public" in out, "launcher --host with a public address: refused without --allow-public")
rc, out = launcher("192.168.1.20", "--", "--host", "8.8.8.8", "--api-key", "k")
check(rc != 0, "launcher --host public with a key: still refused without --allow-public")
rc, out = launcher("192.168.1.20")
check(rc == 0 and "--host" not in out and "LAN" not in out, "launcher without --lan: no --host, nothing about LAN (default stays 127.0.0.1)")
rc, out = launcher("192.168.1.20", "--", "--host", "192.168.1.20")
check(rc == 0 and "LLAMA_API_KEY=(hidden)" in out and "other computers can reach it" in out and "WARNING" not in out, "launcher --host with a private address and no key: the stored key is forced (no warning needed)")
rc, out = launcher("192.168.1.20", "--", "--host", "0.0.0.0")
check(rc == 0 and "LLAMA_API_KEY=(hidden)" in out, "launcher --host 0.0.0.0 (no --lan): key forced too")
# review finding 1 (REVIEW.md 2026-11-18): llama.cpp b12207 rejects `--host=VALUE` (common/arg.cpp:833, checked by main4), but the launcher must not read it as "no --host": same gates as the space form
rc, out = launcher("192.168.1.20", "--", "--host=8.8.8.8")
check(rc != 0 and "public" in out, "review 1: `--host=8.8.8.8` after -- is refused without --allow-public (the equals form no longer skips the bind gate)")
rc, out = launcher("192.168.1.20", "--", "--host=0.0.0.0")
check(rc == 0 and "LLAMA_API_KEY=(hidden)" in out and "--host=0.0.0.0" not in out and "--host 0.0.0.0" in out, "review 1: `--host=0.0.0.0` forces the key and reaches llama-server in the one working form")
rc, out = launcher("192.168.1.20", "--", "--host=127.0.0.1")
check(rc == 0 and "other computers can reach it" not in out, "review 1: `--host=127.0.0.1`: nothing forced")
rc, out = launcher("192.168.1.20", "--", "--host", "127.0.0.1")
check(rc == 0 and "other computers can reach it" not in out and "LLAMA_API_KEY" not in out, "launcher --host 127.0.0.1: nothing forced")
rc, out = launcher("192.168.1.20", "--", "--host", "::")
check(rc != 0 and "IPv6" in out and "--allow-public" in out, "launcher --host :: is refused like a public address")
rc, out = launcher("192.168.1.20", "--allow-public", "--", "--host", "::")
check(rc == 0 and "LLAMA_API_KEY=(hidden)" in out, "launcher --host :: --allow-public: allowed, key forced")
check(lan.is_loopback_host("") and lan.is_loopback_host("127.0.0.1") and lan.is_loopback_host("localhost") and lan.is_loopback_host("::1") and not lan.is_loopback_host("0.0.0.0") and not lan.is_loopback_host("192.168.1.2") and not lan.is_loopback_host("::"), "is_loopback_host: only this PC counts")
check("IPv6" in (lan.check_bind("::", ["192.168.1.20"]) or "") and lan.check_bind("::", ["192.168.1.20"], True) is None, "bind: :: is refused without --allow-public even when no public IPv4 is known")

# ---- the page server with a fake remote client ----
TOKEN = "lan-token-1"
srv = ui.make_server(0, "llama-server", token=TOKEN, lan_hosts=("192.168.1.20:PORT",))
port = srv.server_address[1]
srv.RequestHandlerClass.lan_hosts = (f"192.168.1.20:{port}",)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"
def req(path, body=None, headers=None, token=TOKEN):
    h = dict(headers or {})
    if token:
        h["X-MoeCache-Token"] = token
    if body is not None:
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None, h)
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, x.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
check(req("/api/status", headers={"Host": f"192.168.1.20:{port}"})[0] == 200, "page: the LAN address with the right token is answered")
check(req("/api/status", headers={"Host": f"192.168.1.21:{port}"})[0] == 403 and req("/api/status", headers={"Host": f"evil.example:{port}"})[0] == 403, "page: any other Host (DNS rebinding, another address) is refused")
check(req("/api/status", headers={"Host": f"192.168.1.20:{port}"}, token=None)[0] == 403 and req("/api/status", headers={"Host": f"192.168.1.20:{port}"}, token="wrong")[0] == 403, "page: the LAN address without the token, or with a wrong one: 403")
check(ui.Handler.lan_hosts == () , "page: without --ui-lan no extra host is accepted (class default)")
H = srv.RequestHandlerClass
local = req("/api/llama", {"path": ""}, headers={"Host": f"127.0.0.1:{port}"})[0]
check(local == 400, f"page: from this PC the llama path route is reachable (400 for an empty path, not 403: {local})")
H.remote = lambda self: True                       # every request now looks like another computer's
HOST = {"Host": f"192.168.1.20:{port}"}
# every route the handler knows, read from its source: a new route that is not in the decision tables below fails this test until someone decides
import inspect, re
get_routes = set(re.findall(r'u\.path == "(/[^"]*)"', inspect.getsource(ui.Handler.do_GET))) | {"/", "/index.html"}
post_routes = set(re.findall(r'self\.path == "(/[^"]*)"', inspect.getsource(ui.Handler.do_POST)))
GET_ALLOWED = {"/", "/index.html", "/api/system", "/api/busy", "/api/pick", "/api/downloads", "/api/download", "/api/models", "/api/plan", "/api/status",
               "/api/bench", "/api/servers", "/api/chats", "/api/log"}
GET_DENIED = {"/api/key", "/api/agents", "/api/sessions", "/api/peek", "/api/share", "/api/ready", "/api/results", "/api/monitor", "/api/mini", "/api/risk", "/api/audit", "/api/audit/plan"}
POST_ALLOWED = {"/api/chat", "/api/chats/save"}
POST_DENIED = {"/api/chats/trash", "/api/folders", "/api/download/start", "/api/download/cancel", "/api/servers/start", "/api/servers/stop", "/api/servers/group", "/api/servers/plan", "/api/llama", "/api/start",
               "/api/pick/use", "/api/command", "/api/sessions/trash", "/api/bench", "/api/share", "/api/share/cancel", "/api/stop", "/api/connect", "/api/audit/start", "/api/audit/cancel"}
check(get_routes == GET_ALLOWED | GET_DENIED, f"routes: every GET route has a remote decision (undecided: {sorted(get_routes ^ (GET_ALLOWED | GET_DENIED))})")
check(post_routes == POST_ALLOWED | POST_DENIED, f"routes: every POST route has a remote decision (undecided: {sorted(post_routes ^ (POST_ALLOWED | POST_DENIED))})")
check(set(ui.REMOTE_GET) == GET_ALLOWED and set(ui.REMOTE_POST) == POST_ALLOWED, "routes: the code's allow-lists are exactly the decided ones")
check(not (GET_ALLOWED & GET_DENIED) and not (POST_ALLOWED & POST_DENIED), "routes: no route is both allowed and denied")
H.remote = lambda self: True                       # every request now looks like another computer's
for path in sorted(GET_DENIED | {"/api/not-a-route", "//api/key", "/api/key/", "/api/key?x=1"}):
    st, out = req(path, headers=HOST)
    check(st == 403 and "not offered to other computers" in out, f"remote GET {path}: 403 ({st})")
for path in sorted(POST_DENIED | {"/api/not-a-route"}):
    st, out = req(path, {}, headers=HOST)
    check(st == 403 and "not offered to other computers" in out, f"remote POST {path}: 403 ({st})")
for path in sorted(GET_ALLOWED - {"/", "/index.html", "/api/plan"}):
    check(req(path, headers=HOST)[0] not in (403, 429), f"remote GET {path}: allowed")
for path in sorted(POST_ALLOWED):
    check(req(path, {}, headers=HOST)[0] not in (403, 429), f"remote POST {path}: allowed (400 for the empty body, not 403)")
st, out = req("/api/key", headers=HOST)
check(st == 403 and "error" in json.loads(out) and "key" not in json.loads(out), "remote: /api/key is 403 with the right token")
H.fails.clear()
codes = [req("/api/status", headers={"Host": f"192.168.1.20:{port}"}, token="guess%d" % i)[0] for i in range(25)]
check(codes[:20] == [403] * 20 and codes[20:] == [429] * 5, f"remote: 20 wrong tokens, then 429 ({set(codes[:20])}, {set(codes[20:])})")
check(req("/api/status", headers={"Host": f"192.168.1.20:{port}"})[0] == 429, "remote: even the right token waits out the minute")
H.fails.clear()
check(req("/api/status", headers={"Host": f"192.168.1.20:{port}"})[0] == 200, "remote: after the minute (cleared here) it works again")
del H.remote
check(req("/api/key", headers={"Host": f"127.0.0.1:{port}"})[0] in (200, 400), "this PC itself still reaches /api/key (the Copy button)")
H.fails.clear()
codes = [req("/api/status", token="guess%d" % i)[0] for i in range(25)]
check(set(codes) == {403}, "this PC: wrong tokens are never locked out (only remote addresses are)")

# TOOLS-1419: wrong tokens arriving on many request threads at once are all counted (the list used to be read and rewritten without a lock)
class _Guesser:
    client_address = ("10.0.0.9", 1)
    def has_token(self): return False
    def remote(self): return True
H.fails.clear()
_old_switch = sys.getswitchinterval(); sys.setswitchinterval(1e-6)
_ts = [threading.Thread(target=lambda: [ui.Handler.token_ok(_Guesser()) for _ in range(150)]) for _ in range(16)]
for t in _ts: t.start()
for t in _ts: t.join()
sys.setswitchinterval(_old_switch)
check(len(ui.Handler.fails["10.0.0.9"]) == 2400, f"remote: 2400 wrong tokens from 16 threads are all counted ({len(ui.Handler.fails['10.0.0.9'])})")
H.fails.clear()

# ---- --ui-lan itself ----
def ui_lan(addrs, *args):
    os.environ["MOE_CACHE_LAN_ADDRS"] = addrs
    try:
        ui.ui(["--no-browser", "--ui-lan", *args])
        return None
    except SystemExit as e:
        return str(e)
    finally:
        os.environ.pop("MOE_CACHE_LAN_ADDRS", None)
check("public address" in (ui_lan("192.168.1.20,203.0.113.5") or ""), "--ui-lan on a PC with a public address: refused")
check("no private" in (ui_lan("203.0.113.5") or ""), "--ui-lan with no home-network address: refused")
page = open(os.path.join(HERE, "bin", "moe_cache_ui.py"), encoding="utf-8").read()
check('host = "0.0.0.0"' in page and 'host="127.0.0.1"' in page and "--ui-lan" in page, "page code: 127.0.0.1 is the default, 0.0.0.0 only inside the --ui-lan branch")

# SECURITY-1231: LLAMA_ARG_HOST in the environment is a bind address llama-server honours: same bind and key gates as --host
rc, out = launcher("192.168.1.20", host_env="8.8.8.8")
check(rc != 0 and "public" in out, "SECURITY-1231: LLAMA_ARG_HOST=8.8.8.8 is refused without --allow-public")
rc, out = launcher("192.168.1.20", host_env="0.0.0.0")
check(rc == 0 and "LLAMA_API_KEY=(hidden)" in out and "other computers can reach it" in out, "SECURITY-1231: LLAMA_ARG_HOST=0.0.0.0 forces the API key")
rc, out = launcher("192.168.1.20", host_env="127.0.0.1")
check(rc == 0 and "other computers can reach it" not in out and "WARNING" not in out, "SECURITY-1231: LLAMA_ARG_HOST=127.0.0.1: nothing forced")
rc, out = launcher("192.168.1.20", "--", "--host", "127.0.0.1", host_env="8.8.8.8")
check(rc == 0, "SECURITY-1231: --host after -- wins over LLAMA_ARG_HOST (llama-server's own order)")
rc, out = launcher("192.168.1.20", host_env="localhost")
check(rc == 0 and "other computers can reach it" not in out and "WARNING" not in out, "SECURITY-1231: LLAMA_ARG_HOST=localhost: accepted, nothing forced")
rc, out = launcher("192.168.1.20", host_env="8.8.8.8")
check("LLAMA_ARG_HOST" in out, "SECURITY-1231: the refusal names LLAMA_ARG_HOST as the source")
# empty value: llama.cpp (arg.cpp, same code in b12207 and the pin tree) throws "--host requires at least one address" for an empty or blank list, so it never binds: no key needed
rc, out = launcher("192.168.1.20", host_env="")
check(rc == 0 and "other computers can reach it" not in out, "SECURITY-1231: LLAMA_ARG_HOST='' : llama-server refuses to start on it, the launcher forces nothing")
# a comma list is a bind list in llama.cpp: any non-loopback member must count
rc, out = launcher("192.168.1.20", host_env="127.0.0.1,0.0.0.0")
check(rc != 0 and "LLAMA_ARG_HOST" in out and "not an IP address" in out, "SECURITY-1231: LLAMA_ARG_HOST='127.0.0.1,0.0.0.0' (a list) is refused, never read as loopback (fails closed)")
rc, out = launcher("192.168.1.20", "--lan", host_env="0.0.0.0")
check(rc == 0 and "--host 0.0.0.0" in out, "SECURITY-1231: --lan with LLAMA_ARG_HOST set still works (the --host --lan adds wins)")

import moe_cache as mc  # noqa: E402
for u, want in (("http://127.0.0.1:8080", True), ("http://[::1]:8080/v1", True), ("http://[::ffff:127.0.0.1]:8080", True), ("localhost:8080", True),
                ("http://127.9.9.9", True), ("http://[::ffff:10.0.0.1]:8080", False), ("http://192.168.1.20:8080", False), ("http://[fe80::1%25eth0]:8080", False),
                ("http://example.com", False), ("http://[::1", False), ("http:// 127.0.0.1:8080", False)):
    check(mc.loopback_url(u) is want, f"critic 79b901ca N2: loopback_url({u!r}) is {want} on every Python (the launcher's own address rules)")

shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nLAN tests passed")
sys.exit(1 if fails else 0)
