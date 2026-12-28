#!/usr/bin/env python3
"""ENGINE-1617 (issue 4): the start check (bin/moe_cache_probe.py + probe_check / _run_child / start_check_config in bin/moe_cache.py). A fake llama-server (a small HTTP
script that answers /health and POST /completion, garbage or good by its own -ub); no model, no GPU.
   python3 tests/start_check_test.py"""
import contextlib, io, json, os, sys, tempfile, time, atexit, shutil
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import moe_cache_probe as pr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))

# --- judge ---
good = {"content": " 41, 42, 43, 44, 45, 46, 47, 48", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
check(pr.judge(json.dumps(good)) == (True, ""), "judge: a normal answer passes")
check(not pr.judge(json.dumps({"content": "", "tokens": []}))[0], "judge: an empty answer fails")
check(not pr.judge(json.dumps({"content": " log log log log.: log log log log.:", "tokens": [7, 8, 7, 8, 7, 8, 7, 8]}))[0], "L3: judge: a two-word loop fails")
check(pr.analyze(json.dumps({"content": " 41 41 41 41 41 41 41 41", "tokens": [5] * 8}))[0] == "garbage", "L3: '41' repeated is garbage, not ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 43, 44, 45, 46, 47, 48,", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}))[0] == "ok", "L3: a count that continues with 41 is ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 41, 42, 41, 42, 41, 42,", "tokens": [1, 2, 1, 2, 1, 2, 1, 2]}))[0] == "garbage", "L3: 41, 42 over and over is a loop, not ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 41, 42,", "tokens": [41, 5, 42, 5, 41, 5, 42, 5]}))[0] == "garbage", "L4: the real shape of 8 tokens ' 41, 42, 41, 42,' (3 distinct ids, the block twice) is a loop in the start check too")
check(pr.analyze(json.dumps({"content": " 41, 42, 43, 44,", "tokens": [41, 5, 42, 5, 43, 5, 44, 5]}))[0] == "ok", "L4: a real count with the same comma ids is still ok")
# review L-a: the digit-split tokenizer of Granite (real ids from the 12-21 laptop run: ' 41, 42, 43, 44,' = [225,38,35,30, 225,38,36,30, ...]): the real count is ok, the same block twice is a loop
check(pr.analyze(json.dumps({"content": " 41, 42, 43, 44,", "tokens": [225, 38, 35, 30, 225, 38, 36, 30, 225, 38, 37, 30, 225, 38, 38, 30]}))[0] == "ok", "L-a: the real Granite count (16 ids, digit-split) stays ok")
check(pr.analyze(json.dumps({"content": " 41, 42, 41, 42,", "tokens": [225, 38, 35, 30, 225, 38, 36, 30, 225, 38, 35, 30, 225, 38, 36, 30]}))[0] == "garbage", "L-a: the digit-split ' 41, 42, 41, 42,' (period 8 in 16 ids) is a loop")
check(not pr.judge(json.dumps({"content": "   \n"}))[0], "judge: a blank answer fails")
check("repeated" in pr.judge(json.dumps({"content": "the the the the", "tokens": [9] * 8}))[1], "judge: one token id repeated 8 times fails")
check("repeated" in pr.judge(json.dumps({"content": " ".join(["ab"] * 8)}))[1], "judge: one word 8 times fails when the server sends no ids")
check(pr.judge(json.dumps({"content": "ab ab ab", "tokens": [1, 2, 1]}))[0], "judge: a short repeat is not garbage (below 8 tokens)")
check(not pr.judge("not json")[0] and not pr.judge("{}")[0], "judge: not JSON / no content fails")
check(pr.judge(json.dumps({"content": "Lyon is not the capital", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}))[0], "judge: a wrong answer is not garbage (the content is never judged)")

# --- request ---
r8 = pr.request(2048); r4 = pr.request(4096)
check(r8["prompt"] == pr.PROBE_PROMPT and r8["n_predict"] == 8 and r8["temperature"] == 0 and r8["cache_prompt"] is False and r8["ignore_eos"] is True, "request: short greedy 8-token request, no prompt cache, EOS ignored")
check(r4["prompt"] == pr.PROBE_PROMPT and len(pr.PROBE_PROMPT.replace(",", " , ").split()) >= 80, "request: the same ~100-token prompt at -ub 4096 (above the plugin's 32 / 64 token block threshold, not a full chunk)")
rl = pr.request(4096, long_chunk=True)
check(len(rl["prompt"].split()) > 2000 and rl["prompt"].endswith(pr.PROBE_PROMPT), "request(long_chunk=True) (tools/long_prompt_ub_check.py only): a prompt of well over one 4096 chunk")
check(pr.analyze(json.dumps(good))[0] == "ok" and pr.analyze(json.dumps({"content": "windows " * 8}))[0] == "garbage" and pr.analyze(json.dumps({"content": "log log log log.:", "tokens": [1, 2, 3, 4, 5, 6]}))[0] == "wrong",
      "analyze: the count continues = ok; one word repeated = garbage; the 6-token 'log log log log.:' of issue 4 = wrong")

# --- cache key ---
m = os.path.join(tmp, "m.gguf"); open(m, "w").write("x"); srv = os.path.join(tmp, "llama-server"); open(srv, "w").write("s")
c0 = [srv, "-m", m, "-ngl", "99", "--n-cpu-moe", "36", "-c", "36864", "-fa", "on", "-ub", "4096", "-b", "4096", "--port", "8093", "--cache-ram", "2048"]
k0 = pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1"})
c1 = list(c0); c1[c1.index("--port") + 1] = "9999"; c1[c1.index("--cache-ram") + 1] = "0"
check(pr.cache_key(m, c1, {"MOE_CACHE_PRELOAD": "1"}) == k0, "key: port and --cache-ram do not change it")
c2 = list(c0); c2[c2.index("-ub") + 1] = "2048"
check(pr.cache_key(m, c2, {"MOE_CACHE_PRELOAD": "1"}) != k0, "key: -ub changes it")
c3 = list(c0); c3[c3.index("--n-cpu-moe") + 1] = "41"
check(pr.cache_key(m, c3, {"MOE_CACHE_PRELOAD": "1"}) != k0, "key: --n-cpu-moe changes it")
check(pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_GPU_MIN_TOKENS": "0"}) != k0, "key: a plugin setting in the environment changes it")
check(pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1", "MOE_CACHE_RAM_GIB": "17.3", "MOE_CACHE_PROFILE": "/x"}) == k0, "key: sizes that follow the free RAM do not change it")
open(m, "w").write("xy")
check(pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1"}) != k0, "key: another model file (size) changes it")
open(srv, "w").write("s2")
k_srv = pr.cache_key(m, c0, {"MOE_CACHE_PRELOAD": "1"})
check(k_srv != k0, "key: another server build (size) changes it")

# --- cache file ---
cd = os.path.join(tmp, "cache"); pr.cache_put(cd, "a", "ok"); pr.cache_put(cd, "b", "bad", "x")
check(pr.cache_get(cd, "a") == "ok" and pr.cache_get(cd, "b") == "bad" and pr.cache_get(cd, "zz") is None, "cache: ok, bad, unknown")
for i in range(pr.CACHE_MAX + 20):
    pr.cache_put(cd, f"k{i}", "ok")
check(len(json.load(open(os.path.join(cd, pr.CACHE_NAME)))) <= pr.CACHE_MAX, "cache: bounded")
open(os.path.join(cd, pr.CACHE_NAME), "w").write("{broken"); check(pr.cache_get(cd, "a") is None, "cache: a broken file reads as empty"); pr.cache_put(cd, "n", "ok"); check(pr.cache_get(cd, "n") == "ok", "cache: and is replaced")

# --- retry_cmd / applies ---
cl = [srv, "-m", m, "-ub", "4096", "-b", "4096", "-c", "1"]
nr = pr.retry_cmd(cl, False, True)
check(nr and nr[nr.index("-ub") + 1] == "2048" and nr[nr.index("-b") + 1] == "2048" and nr[nr.index("-c") + 1] == "1", "retry_cmd: -ub and -b to 2048, the rest stays")
check(pr.retry_cmd(cl, True, True) is None and pr.retry_cmd(cl, False, False) is None, "retry_cmd: your own -ub, or no long-prompt mode: no restart")
check(pr.retry_cmd([srv, "-ub", "2048"], False, True) is None and pr.retry_cmd([srv, "-m", m], False, True) is None, "retry_cmd: nothing to lower at -ub 2048 or with no -ub")
check(pr.applies(cl, {}) and not pr.applies(cl, {}, disabled=True) and not pr.applies(cl, {"MOE_CACHE_PROBE": "0"}) and not pr.applies(cl + ["--embedding"], {}) and not pr.applies(cl + ["--reranking"], {}),
      "applies: --no-probe, MOE_CACHE_PROBE=0, embedding and reranking servers are left alone")

# --- run(): cache hit adds no request, a bad answer is stored, a failed request is no verdict ---
calls = []
def post_good(body, t): calls.append(1); return 200, json.dumps(good)
def post_bad(body, t): calls.append(1); return 200, json.dumps({"content": "", "tokens": []})
def post_500(body, t): calls.append(1); return 500, "x"
cd2 = os.path.join(tmp, "cache2")
check(pr.run(post_good, cd2, "k", 2048) == (True, "", False) and len(calls) == 1, "run: first start asks once and passes")
check(pr.run(post_good, cd2, "k", 2048) == (True, "", True) and len(calls) == 1, "run: second start with the same key asks nothing (cached)")
ok, why, cached = pr.run(post_bad, cd2, "k2", 4096)
check(not ok and pr.cache_get(cd2, "k2") == "bad", f"run: a garbage answer fails and the key is stored bad ({why})")
ok, why, cached = pr.run(post_500, cd2, "k3", 4096)
check(ok and why.startswith("not checked") and pr.cache_get(cd2, "k3") is None, "run: an HTTP error is no verdict (starts, nothing stored)")

# --- the wiring: a fake llama-server child through mc.run_child ---
fake = os.path.join(tmp, "fake-server.py")
open(fake, "w").write('''
import os, sys, time, json
from http.server import BaseHTTPRequestHandler, HTTPServer
A = sys.argv; port, mode, mark, ub = (int(A[A.index('--port') + 1]), A[A.index('--mode') + 1], A[A.index('--mark') + 1], A[A.index('-ub') + 1])
n = int(open(mark).read()) if os.path.exists(mark) else 0
open(mark, "w").write(str(n + 1))
open(mark + ".ub", "a").write(ub + "\\n")
GOOD = {"content": " 41, 42, 43, 44, 45, 46, 47, 48", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
def answer():
    if mode == "garbage_always" or (mode == "garbage_4096" and ub == "4096"): return {"content": "", "tokens": []}
    if mode == "windows_4096" and ub == "4096": return {"content": " ".join(["windows"] * 8), "tokens": [9] * 8}
    if mode == "log_4096" and ub == "4096": return {"content": "log log log log.:", "tokens": [5, 5, 5, 5, 6, 7]}
    if mode == "quirk_always": return {"content": " Paris. The city of lights", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
    if mode == "wrong_4096" and ub == "4096": return {"content": " Paris. The city of lights", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
    if mode == "differs": return {"content": " Paris. The city of lights" if ub == "4096" else " Lyon. The old city", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
    return {"content": " 41, 42, 43, 44, 45, 46, 47, 48", "tokens": [1, 2, 3, 4, 5, 6, 7, 8]}
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        open(mark + ".req", "a").write("1\\n")
        if os.environ.get("FAKE_BLOCKLINE") == ub: print("moe-cache: long-prompt block for 112 tokens: uploading whole expert tensors (shown once)", file=sys.stderr, flush=True)
        body = json.dumps(answer()).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
srv = HTTPServer(("127.0.0.1", port), H); srv.timeout = 0.2
t0 = time.time()
while time.time() - t0 < 3.0:
    srv.handle_request()
sys.exit(0)
''')
import socket
def free_port():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); return sk.getsockname()[1]
def lines(path):
    return open(path).read().split() if os.path.exists(path) else []

EV = []
class Args: pass
def go(mode, ub="4096", ub_user=False, lp=True, cache=None, enabled=True, name="x", replan=None):
    mark = os.path.join(tmp, f"mark_{name}"); port = free_port(); cdir = cache or os.path.join(tmp, f"c_{name}")
    cmd = [sys.executable, fake, "--port", str(port), "--mode", mode, "--mark", mark, "-m", m, "-ub", ub, "-b", ub]
    env = dict(os.environ)
    a = Args(); a.dry_run = False; a.plan_json = False; a.no_probe = not enabled; a.long_prompt = lp; a.ub = ub if ub_user else "auto"
    if replan: a.start_check_replan = lambda: replan(port)
    saved = mc.CACHE_DIR; mc.CACHE_DIR = cdir
    out = io.StringIO()
    try:
        with contextlib.redirect_stderr(out), contextlib.redirect_stdout(out):
            cfg = mc.start_check_config(a, cmd, env, m, port, None, [], ub if ub_user else None)
            kw = dict(probe=cfg["probe"], probe_retry=cfg["retry"]) if cfg else {}
            cmd2 = cmd
            if cfg:
                mc.START_CHECK_DONE.clear()
            rc = mc.run_child(cmd2, env, port=port, expect_plugin=False, allow_sleep=True, **kw)
    finally:
        mc.CACHE_DIR = saved
    EV.append(mc.START_CHECK_DONE.is_set())
    return rc, out.getvalue(), mark

rc, out, mark = go("good", name="good")
check(rc == 0 and len(lines(mark + ".req")) == 1 and "FAILED" not in out, f"good server: starts, one check request (rc {rc})")
rc, out, mark = go("good", name="good", cache=os.path.join(tmp, "c_good"))
check(rc == 0 and len(lines(mark + ".req")) == 1, "a second start with the same settings: no new request (cached; the count is still 1)")
t0 = time.monotonic(); rc, out, mark = go("good", name="good", cache=os.path.join(tmp, "c_good"))
check(len(lines(mark + ".req")) == 1, "cached start sends no request")

rc, out, mark = go("garbage_4096", name="g4096")
check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "starting again once at -ub 2048" in out and "start check passed at -ub 2048" in out,
      f"garbage at -ub 4096 in the long-prompt mode: restarts once at -ub 2048, says so, passes there (rc {rc}, ub {lines(mark + '.ub')})")

rc, out, mark = go("garbage_always", name="gall")
check(rc == 3 and lines(mark + ".ub") == ["4096", "2048"] and "start check FAILED" in out and "again, after the restart at -ub 2048" in out and "--exact" in out and "--no-start-check" in out,
      f"garbage at both: refuses (exit 3) with the fix to try after exactly two starts (rc {rc})")

rc, out, mark = go("garbage_4096", name="guser", ub_user=True)
check(rc == 3 and lines(mark + ".ub") == ["4096"] and "start check FAILED" in out and "--no-start-check" in out,
      f"your own -ub 4096 that gives garbage: no silent change, refused at once (rc {rc})")

# ENGINE-1616 (issue 4): a failed start says which long-prompt block path it took; the refusal quotes the last start's block lines
os.environ["FAKE_BLOCKLINE"] = "4096"
rc, out, mark = go("garbage_always", name="gall_blk")
check(rc == 3 and "the plugin's long-prompt block lines in that start: long-prompt block for 112 tokens: uploading whole expert tensors" in out,
      f"block lines: the failed -ub 4096 start's block line is said before the restart (rc {rc})")
check("printed no long-prompt block line in that start" in out.split("start check FAILED")[-1], "block lines: the refusal after the -ub 2048 start (no block line there) says the plugin printed none")
del os.environ["FAKE_BLOCKLINE"]
check(mc.block_path_note(["moe-cache: a", "moe-cache: b"]) == "moe-cache: the plugin's long-prompt block lines in that start: a | b", "block_path_note: lines joined, prefix dropped")
check("printed no long-prompt block line" in mc.block_path_note(None) and "printed no long-prompt block line" in mc.block_path_note([]), "block_path_note: none")
check("plugin printed no long-prompt block line in that start" in mc.probe_refusal({}, "an empty answer", retried=False) and "Try: --exact" in mc.probe_refusal({}, "x", retried=False),
      "probe_refusal: without block lines it still names the fix to try")

# the two shapes of issue 4, review H1: pure repetition ("windows" x 8) and the 6-token "log log log log.:"
rc, out, mark = go("windows_4096", name="windows"); check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "repeated" in out, f"issue 4 shape 1 (one word repeated): restart at 2048 passes (rc {rc})")
rc, out, mark = go("log_4096", name="log"); check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "start check passed at -ub 2048" in out, f"issue 4 shape 2 (short incoherent 'log log log log.:'): restart at 2048 passes (rc {rc})")
# a model's own wrong answer at both settings is not the mode (review H1): it passes, and the next start is cached ok at the planned setting
rc, out, mark = go("quirk_always", name="quirk")
check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "this model's own answer" in out, f"the same wrong answer at both settings: the model, not the mode: passes (rc {rc})")
check("the check passed" not in out and "not a pass" in out, "L1: the same-answer line says the check could not tell, not 'the check passed' (the cache says indeterminate)")
rc2, out2, mark2 = go("quirk_always", name="quirk", cache=os.path.join(tmp, "c_quirk"))
check(rc2 == 0 and lines(mark2 + ".ub") == ["4096", "2048", "4096"], f"...and the next start goes back to the planned -ub 4096, no restart (ub list {lines(mark2 + '.ub')})")
# wrong at 4096 only, right at 2048: the mode is broken on this file: stay at 2048, and the next start goes there at once
rc, out, mark = go("wrong_4096", name="w4096"); check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "start check passed at -ub 2048" in out, f"a wrong answer only at 4096: restart at 2048 passes (rc {rc})")
check(pr.cache_get(os.path.join(tmp, "c_w4096"), pr.cache_key(m, [sys.executable, fake, "--port", "0", "--mode", "wrong_4096", "--mark", "x", "-m", m, "-ub", "4096", "-b", "4096"], dict(os.environ))) in ("bad", None),
      "(the cached bad key is read by start_check_known_bad: see below)")
# two different wrong answers: no evidence against the mode: NOT cached bad, the next start uses 4096 again (review N6)
rc, out, mark = go("differs", name="differs")
check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "NOT turned off" in out, f"two different wrong answers: a note, the mode stays on for the next start (rc {rc})")
rc2, out2, mark2 = go("differs", name="differs", cache=os.path.join(tmp, "c_differs"))
check(rc2 == 0 and lines(mark2 + ".ub") == ["4096", "2048", "4096"], f"...the next start is back at -ub 4096 (ub list {lines(mark2 + '.ub')})")
# your own -ub, a wrong (not garbage) answer: only a note
rc, out, mark = go("quirk_always", name="quser", ub_user=True); check(rc == 0 and lines(mark + ".ub") == ["4096"] and "only a note" in out, f"your own -ub and a wrong answer: a note, no restart (rc {rc})")

rc, out, mark = go("garbage_always", ub="2048", name="g2048", lp=False)
check(rc == 3 and lines(mark + ".ub") == ["2048"] and "start check FAILED" in out, f"garbage without the long-prompt mode: refused, one start (rc {rc})")

rc, out, mark = go("garbage_always", name="off", enabled=False)
check(rc == 0 and not lines(mark + ".req"), "no check configured (--no-probe): the server just runs, no request")

# --- start_check_config ---
class A: pass
a = A(); a.dry_run = False; a.plan_json = False; a.no_probe = False; a.long_prompt = True; a.ub = "auto"
env0 = {"MOE_CACHE_PRELOAD": "1"}
saved = (mc.CACHE_DIR,); mc.CACHE_DIR = os.path.join(tmp, "cfgc")
try:
    cfg = mc.start_check_config(a, c0, env0, m, 8093, None, [], None)
    check(cfg and cfg["probe"]["run"] and cfg["retry"], "config: a plan with -ub 4096 gets a check and a restart")
    outr = io.StringIO()
    with contextlib.redirect_stdout(outr), contextlib.redirect_stderr(outr):
        ret = cfg["retry"]("an empty answer")
    check(ret and ret[0][ret[0].index("-ub") + 1] == "2048" and "starting again once at -ub 2048" in outr.getvalue() and "an empty answer" in outr.getvalue(),
          "config: the restart is at -ub 2048 and one line says why")
    a.no_probe = True; check(mc.start_check_config(a, c0, env0, m, 8093, None, [], None) is None, "config: --no-probe: none")
    a.no_probe = False; a.dry_run = True; check(mc.start_check_config(a, c0, env0, m, 8093, None, [], None) is None, "config: --dry-run: none")
    a.dry_run = False; check(mc.start_check_config(a, c0 + ["--embedding"], env0, m, 8093, None, [], None) is None, "config: an embedding server: none")
    a.ub = "4096"; cfg = mc.start_check_config(a, c0, env0, m, 8093, None, [], "4096")
    check(cfg["retry"]("x") is None, "config: your own --ub: no restart")
    class Plan: pass
    pl = Plan(); pl.cmd = c0; pl.env = list(env0.items()); pl.key_env = []; pl.extra = []; pl.model = m
    a.ub = "auto"; a.dry_run = False; a.plan_json = False; a.no_probe = False; a.long_prompt = True
    check(mc.start_check_known_bad(a, pl) is False, "known_bad: nothing cached: False")
    k = pr.cache_key(m, c0, dict(os.environ, **env0)); pr.cache_put(mc.CACHE_DIR, k, "bad", "an empty answer")
    check(mc.start_check_known_bad(a, pl) is True, "known_bad: this plan was found bad before: True (the caller plans it again as --ub 2048)")
    a.ub = "4096"; check(mc.start_check_known_bad(a, pl) is False, "known_bad: your own --ub: False")
    a.ub = "auto"; a.no_probe = True; check(mc.start_check_known_bad(a, pl) is False, "known_bad: --no-start-check: False")
    a.no_probe = False; a.long_prompt = False; check(mc.start_check_known_bad(a, pl) is False, "known_bad: no long-prompt mode: False")
finally:
    mc.CACHE_DIR, = saved

check(all(EV), "N1: START_CHECK_DONE is set again after every run (the slot restores wait for it and then go on)")
mc.START_CHECK_DONE.clear(); import threading as _th, time as _tm
_r = []; _t = _th.Thread(target=lambda: (mc.start_check_wait(5), _r.append(1))); _t.start(); _tm.sleep(0.3)
check(not _r, "N1: start_check_wait blocks while a check is pending"); mc.START_CHECK_DONE.set(); _t.join(3); check(_r == [1], "N1: ...and goes on when it is done")
rc, out, mark = go("good", name="n2line")
check("start check passed (" in out and "remembered" in out, "N2: an uncached pass prints one line with its seconds")
# N5: backend path and shards in the key
bp = os.path.join(tmp, "backend.so"); open(bp, "w").write("1")
kk = pr.cache_key(m, c0, {"GGML_BACKEND_PATH": bp}); open(bp, "w").write("12")
check(pr.cache_key(m, c0, {"GGML_BACKEND_PATH": bp}) != kk, "N5: a plugin rebuilt at the same GGML_BACKEND_PATH changes the key")
sh1 = os.path.join(tmp, "big-00001-of-00002.gguf"); sh2 = os.path.join(tmp, "big-00002-of-00002.gguf"); open(sh1, "w").write("a"); open(sh2, "w").write("b")
k1 = pr.cache_key(sh1, [srv, "-m", sh1], {}); open(sh2, "w").write("bb")
check(pr.cache_key(sh1, [srv, "-m", sh1], {}) != k1, "N5: a changed second shard changes the key")
check(mc._with_ub_2048(["-m", "x.gguf", "--", "--reasoning-budget", "0"]) == ["-m", "x.gguf", "--ub", "2048", "--", "--reasoning-budget", "0"], "H1: --ub 2048 lands before the first bare --")
check(mc._with_ub_2048(["-m", "x.gguf"]) == ["-m", "x.gguf", "--ub", "2048"], "H1: no -- : appended")
a_, e_, _ = mc.parse_server(mc._with_ub_2048(["x.gguf", "--", "--reasoning-budget", "0"]))
check(str(a_.ub) == "2048" and "--ub" not in e_, "H1: parsed: a.ub is 2048 and --ub is not in llama-server's extras")
# review batch (outside review, R22): both answers wrong is NEVER cached "ok" (1), the restart is planned again when the launcher can (2), a stop we asked for is clean (LAUNCHER-1623)
cdir = os.path.join(tmp, "c_differs")
vals = {v.get("r") for v in json.load(open(os.path.join(cdir, "start-check.json"))).values()}
check("indeterminate" in vals and "bad" not in vals, f"(1) wrong at both settings with different answers is cached 'indeterminate', not 'ok' and not 'bad' (values {sorted(vals)})")
rc, out, mark = go("wrong_4096", name="replan", replan=lambda port: ([sys.executable, fake, "--port", str(port), "--mode", "good", "--mark", os.path.join(tmp, "mark_replan"), "-m", m, "-ub", "2048", "-b", "2048", "--n-cpu-moe", "20"], dict(os.environ)))
check("planned again for -ub 2048" in out, f"(2) the restart uses the re-planned command when the launcher can plan again (out: {out[-200:]!r})")
# ENGINE-1617c L2: a planner hook that gives nothing, raises or answers for another port falls back to the text swap and says so; the restart still runs at 2048
def _boom(port): raise RuntimeError("planner broke")
for nm, hook in (("none", lambda port: None), ("raises", _boom), ("otherport", lambda port: ([sys.executable, fake, "--port", str(port + 1), "--mode", "good", "--mark", os.path.join(tmp, "mark_otherport"), "-m", m, "-ub", "2048", "-b", "2048"], dict(os.environ)))):
    rc, out, mark = go("wrong_4096", name="fb_" + nm, replan=hook)
    check(rc == 0 and lines(mark + ".ub") == ["4096", "2048"] and "not re-planned" in out and "planned again for -ub 2048" not in out, f"L2: planner hook '{nm}': text swap at -ub 2048, 'not re-planned' (rc {rc}, ub {lines(mark + '.ub')})")
# L2/L3: the real hook (make_replan_2048) on a fixture argv, launch_plan replaced by a recorder: -ub 2048 in the argv, no retune, no fresh fit budget, no measuring; a commit refusal gives None
class _P3: pass
_seen = []
def _fake_plan(a3, e3, v3, machine=None, quiet=False):
    _seen.append((a3, machine, quiet))
    p = _P3(); p.cmd = ["llama-server", "--port", "8080", "-ub", str(a3.ub)]; p.env = [("K", "V")]; p.key_env = []; p.commit_refusal = _refusal[0]
    return p
_refusal = [None]
class _Pl: pass
_pl = _Pl(); _pl.a = Args(); _pl.a.fit_budget = mc.FitBudget([0.0]); _pl.machine = object()
_saved_lp = mc.launch_plan; mc.launch_plan = _fake_plan
try:
    _hook = mc.make_replan_2048(["x.gguf", "--retune", "--ub", "4096"], _pl)
    _res = _hook()
    _refusal[0] = "no room"
    _res_ref = _hook()
finally:
    mc.launch_plan = _saved_lp
_a3 = _seen[0][0]
check(str(_a3.ub) == "2048" and _a3.retune is False and _a3.autotune_probe is False and _a3.fit_budget is _pl.a.fit_budget and _seen[0][1] is _pl.machine and _seen[0][2] is True,
      f"L3: the real replan hook plans at -ub 2048, retune False, no measuring, the first plan's fit budget, the first machine, quiet (ub {_a3.ub}, retune {_a3.retune})")
check(_res and _res[0][-1] == "2048" and _res[1].get("K") == "V" and _res_ref is None, "L2: it returns (cmd, env), and None on a commit refusal")
_refusal[0] = None; _seen.clear(); mc.launch_plan = _fake_plan
try:
    mc.make_replan_2048(mc._with_no_mtp(["x.gguf", "--ub", "4096"]), _pl)()      # DEFAULTS-1613 merge: server() hands the hook the argv of the final plan (argv_final)
finally:
    mc.launch_plan = _saved_lp
check(_seen and _seen[0][0].mtp is False and str(_seen[0][0].ub) == "2048", "the -ub 2048 re-plan of a start planned without MTP (remembered mtp-bad) keeps MTP off")
# critic 09e5f6a7 #6: drive server() itself: the --approx canary steps down, an earlier start was garbage at -ub 4096 and wrong only with MTP: the argv each re-plan and the
# start check's -ub 2048 hook receive carries all three (the stepped-down --approx, --ub 2048, --no-mtp)
import tempfile as _tf
_names = ("launch_plan", "settle_first_start", "approx_canary", "start_check_known_bad", "start_check_mtp_bad", "make_replan_2048", "run_launch_plan", "plan_file_stage", "install_setup_sigterm")
_saved = {k: getattr(mc, k) for k in _names}
_got = {"plans": [], "hook": None}
with _tf.TemporaryDirectory() as _td:
    _gg = os.path.join(_td, "m.gguf"); open(_gg, "wb").write(b"GGUF" + b"\0" * 64)
    class _FP: pass
    def _flp(a_, e_, v_, quiet=False, machine=None):
        _got["plans"].append((a_.approx, str(a_.ub), a_.mtp))
        a_.approx_info = {"tier": a_.approx}
        p = _FP(); p.a = a_; p.commit_refusal = None; p.machine = None; p.cmd = ["llama-server"]; p.env = []; p.key_env = []; p.model = _gg
        return p
    try:
        mc.launch_plan = _flp
        mc.settle_first_start = lambda plan, f: plan
        mc.approx_canary = lambda plan: "safe"
        mc.start_check_known_bad = lambda a_, plan: str(a_.ub) != "2048"
        mc.start_check_mtp_bad = lambda a_, plan: a_.mtp is not False
        mc.make_replan_2048 = lambda argv, plan: _got.__setitem__("hook", list(argv))
        mc.run_launch_plan = lambda plan: 0
        mc.plan_file_stage = lambda a_, plan: None
        mc.install_setup_sigterm = lambda a_: None
        _rc = mc.server([_gg, "--approx", "careful", "--ctx", "8192", "--", "-fa", "on"])
    finally:
        for k, v in _saved.items():
            setattr(mc, k, v)
_h = _got["hook"] or []
check(_rc == 0 and [x[0] for x in _got["plans"]] == ["careful", "safe", "safe", "safe"] and _got["plans"][2][1] == "2048" and _got["plans"][3][1:] == ("2048", False),
      f"server(): first plan, the canary's step-down, the -ub 2048 re-plan and the no-MTP re-plan, each from the one before ({_got['plans']})")
check("--approx=safe" in _h and "--ub" in _h and _h[_h.index("--ub") + 1] == "2048" and "--no-mtp" in _h and _h.index("--no-mtp") < _h.index("--") and "careful" not in _h,
      f"server(): the start check's -ub 2048 hook gets the final argv (stepped-down --approx, --ub 2048, --no-mtp before the bare --) ({_h})")
rc, out, mark = go("wrong_4096", name="noreplan")
check("not re-planned" in out, "(2) without a planner hook the line says the 4096 placement is kept")
import signal as _sg
_buf = io.StringIO()
with contextlib.redirect_stderr(_buf):
    mc.say_exit(1, {"ready": True, "last": "", "user_stop": True}, 1)
    mc.say_exit(1, {"ready": True, "last": "", "user_stop": False}, 1)
check(_buf.getvalue().count("exited after it was ready with code 1") == 1, "LAUNCHER-1623: exit code 1 after a stop we asked for prints nothing; without a stop it still does")
check(pr.request(2048, True)["prompt"] != pr.PROBE_PROMPT and len(pr.request(2048, True)["prompt"]) > 4 * len(pr.PROBE_PROMPT), "(3) the optional long probe (MOE_CACHE_START_CHECK_LONG=1) is longer than one chunk at -ub 2048 too")
check(mc.long_probe_fits(["-c", "8192"], 4096) and not mc.long_probe_fits(["-c", "4096"], 4096) and not mc.long_probe_fits(["-c", "16384", "-np", "4"], 4096)
      and mc.long_probe_fits(["-c", "32768", "-np", "4"], 4096) and mc.long_probe_fits(["-c", "16384", "-np", "4", "-kvu"], 4096) and not mc.long_probe_fits(["-np", "2"], 4096),
      "L4: the long probe needs one slot's context (-c / -np, not with -kvu) of at least -ub + 600")
print("\nstart check tests: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
