#!/usr/bin/env python3
"""TEST-1619: tools/long_prompt_ub_check.py with a fake llama-server (answers /health and /completion; its answer depends on its own -ub). No model, no GPU.
   python3 tests/long_prompt_ub_check_test.py"""
import json, os, stat, subprocess, sys, tempfile, shutil, atexit
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
fake = os.path.join(tmp, "fake-llama-server")
open(fake, "w").write('''#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
A = sys.argv; port = int(A[A.index("--port") + 1]); ub = int(A[A.index("-ub") + 1]); mode = os.environ["FAKE_MODE"]
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        long_ = len(req["prompt"].split()) > 3000
        toks = [11, 12, 13, 14, 15, 16, 17, 18]
        text = " Paris. The capital of Germany"
        if mode == "garbage_4096" and ub == 4096: toks, text = [7] * 8, "......."
        if mode == "differs_4096" and ub == 4096 and long_: toks, text = [11, 12, 13, 14, 15, 16, 17, 99], " Paris. The capital of Spain"
        if mode == "count_2048_only" and long_: toks, text = ([31, 32, 33, 34, 35, 36, 37, 38], " 41, 42, 43, 44, 45, 46, 47, 48") if ub == 2048 else ([11, 12, 13, 14, 15, 16, 17, 18], " Paris. The capital of Germany")
        if mode == "loop_4096" and ub == 4096 and long_: toks, text = [7, 8, 7, 8, 7, 8, 7, 8], " log log log log.: log log log log.:"
        if mode == "count_both_differ" and long_: toks, text = ([31, 32, 33, 34, 35, 36, 37, 38], " 41, 42, 43, 44, 45, 46, 47, 48") if ub == 2048 else ([31, 32, 33, 34, 35, 36, 37, 99], " 41, 42, 43, 44, 45, 46, 47, 49")
        n = 7000 if long_ else 5
        if os.environ.get("FAKE_BLOCKS"):
            nb = {"ok": 23 if not long_ else 23 * (-(-7000 // ub)), "probe_only": 23 if not long_ else 0, "short": 23 if not long_ else 23}[os.environ["FAKE_BLOCKS"]]
            print("moe-cache: VRAM: min free 100 MiB of 200 MiB; %d long-prompt blocks, compute median 1 ms" % nb, flush=True)
            if os.environ.get("FAKE_FALLBACK") and long_: print("moe-cache: long-prompt blocks run on the CPU instead of the GPU: 3 so far (latest reason: no memory)", flush=True)
        body = json.dumps({"content": text, "tokens": toks, "timings": {"prompt_n": n if mode != "short_prompt" else 100}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
HTTPServer(("127.0.0.1", port), H).serve_forever()
''')
os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
tool = os.path.join(HERE, "tools", "long_prompt_ub_check.py")
model = os.path.join(tmp, "m.gguf"); open(model, "w").write("x")
def run(mode, blocks=None, fallback=False, require=False):
    env = dict(os.environ, FAKE_MODE=mode)
    if blocks: env["FAKE_BLOCKS"] = blocks
    if fallback: env["FAKE_FALLBACK"] = "1"
    r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30"] + (["--gpu", "--require-block"] if require else []), env=env, capture_output=True, text=True, timeout=240)
    return r.returncode, r.stdout + r.stderr
import importlib.util
_sp = importlib.util.spec_from_file_location("lpc", tool); lpc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(lpc)
L_PROBE = "moe-cache: VRAM: min free 1 MiB of 2 MiB; 23 long-prompt blocks, compute median 1 ms"
check(lpc.parse_blocks(L_PROBE + "\n" + L_PROBE.replace("23", "46")) == [23, 46], "parse_blocks: per-prompt counts in order")
check(lpc.block_problems(L_PROBE, 4351, 4096), "block_problems: the probe line alone fails (M1)")
check(lpc.block_problems(L_PROBE + "\n" + L_PROBE.replace("23", "46"), 4351, 4096) == [], "block_problems: 46 blocks for 4351 tokens at -ub 4096 (2 micro-batches x 23): pass")
check(lpc.block_problems(L_PROBE + "\n" + L_PROBE.replace("23", "23"), 4351, 4096), "block_problems: 23 blocks for a 2-micro-batch prompt: fail")
check(lpc.block_problems(L_PROBE + "\n" + L_PROBE.replace("23", "69") + "\nmoe-cache: long-prompt blocks run on the CPU instead of the GPU: 3 so far", 4351, 2048), "block_problems: a fallback line fails even with enough blocks")
rc, out = run("good", blocks="ok", require=True); check(rc == 0 and "plugin exit summary" not in out and "(probe, long)" in out, f"--require-block: probe + long counts as expected: pass (rc {rc})")
rc, out = run("good", blocks="probe_only", require=True); check(rc == 1 and "GPU blocks, expected at least" in out, f"--require-block: only the probe ran blocks (long prompt on the CPU): FAIL (rc {rc})")
rc, out = run("good", blocks="ok", fallback=True, require=True); check(rc == 1 and "instead of the GPU" in out, f"--require-block: a fallback line: FAIL (rc {rc})")
rc, out = run("good"); check(rc == 0 and "long_prompt_ub_check: ok" in out and "-ub 4096" in out, f"readable answers at -ub 2048 and 4096: pass (rc {rc})")
rc, out = run("garbage_4096"); check(rc == 1 and "-ub 4096" in out and "FAILED" in out, f"garbage only at -ub 4096: fails (rc {rc})")
rc, out = run("differs_4096"); check(rc == 0 and "no -ub value continued the count" in out and "long_prompt_ub_check: ok" in out, f"another readable long-prompt answer only at -ub 4096, no count anywhere: a note, not a failure (owner 12-21 same meaning) (rc {rc})")
rc, out = run("count_2048_only"); check(rc == 1 and "continues the count at some -ub values and not at others" in out, f"M1: the count at -ub 2048 and a readable non-count at 4096 (another meaning): fails (rc {rc})")
rc, out = run("loop_4096"); check(rc == 1 and "a loop of" in out, f"M1: a two-word loop ('log log log log.:') at -ub 4096 fails (rc {rc})")
rc, out = run("count_both_differ"); check(rc == 0 and "all of them are readable and mean the same" in out, f"the count at both -ub values with a different tail: a note, passes (rc {rc})")
rc, out = run("good"); check(rc == 0 and "no -ub value continued the count" in out and "mean the same" not in out, f"no -ub continues the count: a note only, no 'mean the same' note (L2) (rc {rc})")
def run_rc(mode, extra):
    r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30"] + extra, env=dict(os.environ, FAKE_MODE=mode), capture_output=True, text=True, timeout=240)
    return r.returncode, r.stdout + r.stderr
rc, out = run_rc("good", ["--require-count"]); check(rc == 1 and "--require-count" in out, f"L1: --require-count fails when no -ub continued the count (rc {rc})")
rc, out = run_rc("count_both_differ", ["--require-count"]); check(rc == 0, f"L1: --require-count passes when the count continues at both (rc {rc})")
rc, out = run("garbage_4096"); check("readable" not in out, f"L-a: no 'readable' note when an answer was garbage (rc {rc})")
rc, out = run("short_prompt"); check(rc == 1 and "did not exercise the path" in out, f"a prompt not longer than one chunk is reported, not passed (rc {rc})")
# TEST-1643: started from a background job (SIGINT ignored), the tool must still stop its server at once (it waited 60 s per start before)
import time as _t, signal as _sg
_t0 = _t.time()
r_ = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30"], env=dict(os.environ, FAKE_MODE="good"), capture_output=True, text=True, timeout=240,
                    preexec_fn=lambda: _sg.signal(_sg.SIGINT, _sg.SIG_IGN))
check(r_.returncode == 0 and _t.time() - _t0 < 40, f"TEST-1643: with SIGINT ignored in the parent the run ends in {_t.time() - _t0:.0f} s (under 40 s), rc {r_.returncode}")
r = subprocess.run([sys.executable, tool, "--llama-server", os.path.join(tmp, "nope"), "--model", model], capture_output=True, text=True)
check(r.returncode == 2, "missing server: exit 2")
print("\nlong prompt ub check tests: " + ("all passed" if not fails else f"{len(fails)} FAILED")); sys.exit(1 if fails else 0)
