#!/usr/bin/env python3
"""TEST-1619 (issue 4): the long-prompt path with a forced -ub 4096, always exercised. Starts llama-server on a small model at -ub 2048 and at -ub 4096 (CPU: -ngl 0 --device none),
sends the start-check request (bin/moe_cache_probe.py: it must pass at both) and one prompt of more than one 4096 chunk (greedy, no prompt cache), and compares: both
answers pass the garbage check and are the same text. A model, a build or a kernel that gives garbage or another answer only at -ub 4096 fails here, on CPU, in CI.
This does NOT exercise the plugin's GPU block or a GPU kernel (a CPU run has neither; the PC gate list in sessions/launcher-1/files/issue4/pc_gate_list_1619.md does).
   python3 tools/long_prompt_ub_check.py --llama-server llama.cpp/build/bin/llama-server --model granite.gguf [--ubs 2048,4096] [--ctx 8192] [--json out.json]
Exit 0 = pass, 1 = a difference or garbage, 2 = could not run (no server / model)."""
import argparse, json, os, re, signal, socket, subprocess, sys, tempfile, time, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_probe as pr  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return r.status, r.read().decode()


BLOCK_LINE = re.compile(r"(\d+) long-prompt blocks")


def run_one(server, model, ub, ctx, extra, load_timeout, gpu=False, env_extra=None, a_long=4996, a_post_timeout=900):
    port = free_port()
    place = ["-ngl", "99", "--n-cpu-moe", "99"] if gpu else ["-ngl", "0", "--device", "none"]       # --gpu: experts on the CPU, everything else on the (GPU) device: the plugin's long-prompt block target
    cmd = [server, "-m", model, "-c", str(ctx), "-ub", str(ub), "-b", str(ub)] + place + ["-np", "1", "--port", str(port), "--no-warmup", "--threads", "4"] + extra
    log = tempfile.NamedTemporaryFile("w+", suffix=f".ub{ub}.log", delete=False)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **(env_extra or {})))
    try:
        t0 = time.time()
        while time.time() - t0 < load_timeout:
            if p.poll() is not None:
                return {"ub": ub, "error": f"server exited with {p.returncode} (log {log.name})", "cmd": cmd}
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1)
        else:
            return {"ub": ub, "error": "server not ready in time", "cmd": cmd}
        res = {"ub": ub, "cmd": cmd}
        st, body = post(port, "/completion", pr.request(ub))
        res["start_check"] = pr.judge(body) if st == 200 else (False, f"HTTP {st}")
        big = {"prompt": pr.filler_notes(a_long) + "\n\nIgnoring all the notes above: " + pr.PROBE_PROMPT, "n_predict": 16, "temperature": 0, "top_k": 1, "seed": 1,
               "cache_prompt": False, "ignore_eos": True, "return_tokens": True}
        st, body = post(port, "/completion", big, timeout=a_post_timeout)
        d = json.loads(body) if st == 200 else {}
        res["long"] = {"text": d.get("content"), "tokens": d.get("tokens"), "prompt_tokens": (d.get("timings") or {}).get("prompt_n"), "judge": pr.judge(body) if st == 200 else (False, f"HTTP {st}")}
        time.sleep(1)
        log.flush(); log.seek(0)
        txt = log.read()
        res["blocks"] = sum(int(m.group(1)) for m in BLOCK_LINE.finditer(txt))      # "moe-cache: VRAM: ...; N long-prompt blocks" (MOE_CACHE_VRAM_LINE=1), one line per prompt
        res["block_lines"] = [l for l in txt.splitlines() if "long-prompt block" in l][:6]
        res["log"] = log.name
        return res
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ubs", default="2048,4096")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--load-timeout", type=int, default=600)
    ap.add_argument("--json")
    ap.add_argument("--long-tokens", type=int, default=4996, help="size of the long prompt in filler units (about 1.2 tokens each; above 3400 it crosses one full -ub 4096 batch). A software Vulkan device (lavapipe) needs fewer")
    ap.add_argument("--post-timeout", type=int, default=900, help="seconds the long request may take")
    ap.add_argument("--gpu", action="store_true", help="run on the GPU device (-ngl 99 --n-cpu-moe 99) instead of CPU only; with the plugin loaded this is where its long-prompt block runs")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the server (repeatable), e.g. LD_PRELOAD=... MOE_CACHE_PRELOAD=1 MOE_CACHE_VRAM_LINE=1")
    ap.add_argument("--require-block", action="store_true", help="fail when the plugin's long-prompt GPU block did not run (no 'N long-prompt blocks' line with N > 0) at every -ub")
    ap.add_argument("extra", nargs="*", help="extra llama-server arguments after --")
    a = ap.parse_args()
    if not (os.path.isfile(a.llama_server) and os.path.isfile(a.model)):
        print("long_prompt_ub_check: llama-server or model missing", file=sys.stderr)
        return 2
    envx = dict(e.split("=", 1) for e in a.env)
    runs = [run_one(a.llama_server, a.model, int(u), a.ctx, a.extra, a.load_timeout, a.gpu, envx, a.long_tokens, a.post_timeout) for u in a.ubs.split(",")]
    bad = []
    for r in runs:
        if "error" in r:
            bad.append(f"-ub {r['ub']}: {r['error']}")
            continue
        if not r["start_check"][0]:
            bad.append(f"-ub {r['ub']}: start check failed: {r['start_check'][1]}")
        if not r["long"]["judge"][0]:
            bad.append(f"-ub {r['ub']}: long prompt answer is garbage: {r['long']['judge'][1]}")
        if a.require_block and not r.get("blocks"):
            bad.append(f"-ub {r['ub']}: the plugin's long-prompt GPU block did not run (no 'N long-prompt blocks' line with N > 0; log {r.get('log')})")
        if r["long"].get("prompt_tokens") is not None and r["ub"] >= 4096 and r["long"]["prompt_tokens"] <= r["ub"]:
            bad.append(f"-ub {r['ub']}: the prompt ({r['long']['prompt_tokens']} tokens) was not longer than one chunk, the test did not exercise the path")
    texts = {r["ub"]: r["long"]["text"] for r in runs if "long" in r}
    toks = {r["ub"]: r["long"]["tokens"] for r in runs if "long" in r}
    if len(set(json.dumps(t) for t in toks.values())) > 1:
        bad.append("the long-prompt greedy answers differ between -ub values: " + "; ".join(f"-ub {u}: {t!r}" for u, t in texts.items()))
    out = {"runs": runs, "problems": bad}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    for r in runs:
        print(f"-ub {r['ub']}: " + (r.get("error") or f"start check {'ok' if r['start_check'][0] else 'FAILED'}, long prompt {r['long'].get('prompt_tokens')} tokens -> {r['long']['text']!r}, long-prompt blocks run: {r.get('blocks')}"))
        for l in r.get("block_lines", []):
            print("    " + l)
    print("long_prompt_ub_check: " + ("ok" if not bad else "FAILED: " + " | ".join(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
