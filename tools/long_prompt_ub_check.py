#!/usr/bin/env python3
"""TEST-1619 (issue 4): the long-prompt path with a forced -ub 4096, always exercised. Starts llama-server on a small model at -ub 2048 and at -ub 4096 (CPU: -ngl 0 --device none),
sends the start-check request (bin/moe_cache_probe.py: it must pass at both) and one prompt of more than one 4096 chunk (greedy, no prompt cache), and compares: both
answers pass the garbage and loop checks (empty, one word repeated, 2 words looping) and the long answer is judged by MEANING (owner 12-21: same meaning, not same text): if the count continues with 41 at one
-ub and not at another it fails; a readable but different text is only a note, and so is "no -ub continued the count". A model, a build or a kernel that gives garbage, a loop or the wrong meaning only at -ub 4096 fails here, on CPU, in CI.
This does NOT exercise the plugin's GPU block or a GPU kernel (a CPU run has neither; the PC gate list, kept outside this repository, does).
   python3 tools/long_prompt_ub_check.py --llama-server llama.cpp/build/bin/llama-server --model granite.gguf [--ubs 2048,4096] [--ctx 8192] [--json out.json]
   python3 tools/long_prompt_ub_check.py --llama-server ... --model your.gguf --gpu --bisect-block [--env KEY=VALUE ...]   (ENGINE-1616 / issue 4: the plugin's block or llama.cpp at the top -ub?)
Exit 0 = pass, 1 = garbage, no count with --require-count, a loop, a meaning that differs between -ub values or a failed check, 2 = could not run (no server / model)."""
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
FALLBACK_NOTE = "long-prompt blocks run on the CPU instead of the GPU"        # src/mc_fallback_note.h: "run ... so far" while running, "ran ..." in the exit summary


looping = pr.looping      # one definition, shared with the start check (bin/moe_cache_probe.py)


def parse_blocks(txt):
    """Per-prompt block counts from the plugin's VRAM lines (MOE_CACHE_VRAM_LINE=1 prints one after each prompt: its own count, not a running total)."""
    return [int(m.group(1)) for m in BLOCK_LINE.finditer(txt)]


def block_problems(txt, prompt_tokens, ub):
    """M1 (critic 28be0eb7): the LONG prompt's own VRAM line (the last one) must show at least ceil(prompt_tokens / ub) x the blocks the probe needed for its one micro-batch
    (the first line), and no 'instead of the GPU' line may appear. The probe alone must never satisfy the gate. Returns a list of problems (empty = the block ran)."""
    counts = parse_blocks(txt)
    bad = []
    if len(counts) < 2:
        return [f"expected a VRAM line after the start-check probe and one after the long prompt, found {len(counts)} (is MOE_CACHE_VRAM_LINE=1 set and the plugin loaded?)"]
    probe, long_ = counts[0], counts[-1]
    if probe <= 0:
        bad.append("the start-check probe ran no long-prompt GPU block")
    need = -(-int(prompt_tokens or 0) // ub) * max(probe, 1)
    if long_ < need or long_ <= 0:
        bad.append(f"the long prompt ({prompt_tokens} tokens) ran {long_} GPU blocks, expected at least {need} (= ceil({prompt_tokens}/{ub}) x {probe} per micro-batch)")
    if FALLBACK_NOTE in txt or "long-prompt blocks ran on the CPU instead of the GPU" in txt:
        bad.append("the plugin reports long-prompt blocks that ran on the CPU instead of the GPU")
    return bad


def run_one(server, model, ub, ctx, extra, load_timeout, gpu=False, env_extra=None, a_long=4996, a_post_timeout=900):
    port = free_port()
    place = ["-ngl", "99", "--n-cpu-moe", "99"] if gpu else ["-ngl", "0", "--device", "none"]       # --gpu: experts on the CPU, everything else on the (GPU) device: the plugin's long-prompt block target
    cmd = [server, "-m", model, "-c", str(ctx), "-ub", str(ub), "-b", str(ub)] + place + ["-np", "1", "--port", str(port), "--no-warmup", "--threads", "4"] + extra
    log = tempfile.NamedTemporaryFile("w+", suffix=f".ub{ub}.log", delete=False, encoding="utf-8", errors="replace")   # Windows: not the locale code page
    # TEST-1643: a process started from a background job (nohup, `cmd &`, a CI step) has SIGINT ignored and passes that on; the server then never reacted to the SIGINT below and every start
    # cost the whole 60 s wait (34 starts = about 30 min in tests/long_prompt_ub_check_test.py). The server gets the default SIGINT back.
    kw = {"preexec_fn": lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)} if hasattr(os, "fork") else {}
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **(env_extra or {})), **kw)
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
        res["long"] = {"text": d.get("content"), "tokens": d.get("tokens"), "prompt_tokens": (d.get("timings") or {}).get("prompt_n"), "judge": pr.judge(body) if st == 200 else (False, f"HTTP {st}"),
                      "kind": pr.analyze(body)[0] if st == 200 else "garbage", "loop": looping(d.get("content"), d.get("tokens"))}
        time.sleep(1)
        log.flush(); log.seek(0)
        txt = log.read()
        res["block_counts"] = parse_blocks(txt)       # per prompt: [probe, long prompt] ("moe-cache: VRAM: ...; N long-prompt blocks", MOE_CACHE_VRAM_LINE=1)
        res["blocks"] = res["block_counts"][-1] if res["block_counts"] else 0
        res["block_lines"] = [l for l in txt.splitlines() if "long-prompt block" in l and "uploading only" not in l][:8]
        res["block_problems"] = block_problems(txt, res["long"]["prompt_tokens"], ub)
        # --bisect-block: did the plugin's long-prompt GPU block run at all (an upload line, packed or whole, or a VRAM line with blocks)?
        res["block_ran"] = any("long-prompt block for" in l and "uploading" in l for l in txt.splitlines()) or any(c > 0 for c in res["block_counts"])
        res["log"] = log.name
        return res
    finally:
        if os.name == "nt":
            p.terminate()                     # Windows: Popen.send_signal takes no SIGINT (ValueError); the tool ships in the Windows kit for issue 4
        else:
            p.send_signal(signal.SIGINT)      # a clean stop: the plugin prints its exit summary (blocks on the GPU / fell back) into the log
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.terminate()                 # TEST-1643: then SIGTERM, then kill (a server that ignores SIGINT is not waited for twice)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        log.flush(); log.seek(0)
        for l in log.read().splitlines():
            if "fell back to the CPU" in l or "computed on the GPU" in l or FALLBACK_NOTE in l or "ran on the CPU instead" in l:
                print("    plugin exit summary: " + l)


# ENGINE-1616 (issue 4): --bisect-block runs three arms on the user's own machine and model and reads them against this table, written before any run.
# a = the top -ub with the plugin's long-prompt GPU block on, b = the same -ub with the block off (MOE_CACHE_GPU_MIN_TOKENS=0), c = the lowest -ub with the block on.
# Arm b keeps the plugin loaded (only its long-prompt GPU block is off), so no reading here can blame llama.cpp alone; and every arm puts all experts on the
# CPU with the context and flags given here, so "not reproduced" is about these arms only (critic 8a64b7ae F3, F4).
BISECT_TABLE = {
    (True, False): ("the plugin's long-prompt GPU block at -ub {A} gives garbage on this machine: the same -ub with the block off and -ub {C} with the block are fine", 1),
    (True, True): ("-ub {A} gives garbage with the plugin's long-prompt GPU block off too: not the block (llama.cpp at -ub {A}, or the plugin's other paths)", 1),
    (False, False): ("not reproduced with these arms (all experts on the CPU, the context and flags given here); a launcher plan that differs (experts on the GPU, "
                     "another context) is not covered: add its flags after --", 0),
    (False, True): ("only the block-off arm failed: unexpected; please attach the three logs", 1),
}
BISECT_C_GARBAGE = {     # arm c (the lower -ub) gave garbage; keyed on arm a (critic N2)
    True: ("-ub {C} gives garbage too: not a -ub effect; run once with MOE_CACHE_GPU_MIN_TOKENS=0 at -ub {C} and once without the plugin", 1),
    False: ("-ub {C} gives garbage and -ub {A} does not: not the -ub {A} effect of issue 4; please attach the three logs", 1),
}
NO_BLOCK = ("arm a shows no sign that the plugin's long-prompt GPU block ran (no block line from the plugin in its log): the plugin is not loaded, or its "
            "block did not run. On Windows the kit's ggml-moe-cache-apiN.dll must match its llama.cpp (the kit's own llama.cpp needs -api4.dll): no reading", 2)


def run_garbage(r):
    """An arm's result: True = garbage (its start check failed, its long answer failed the judge, or it loops), False = clean, None = it did not run."""
    if "error" in r:
        return None
    return (not r["start_check"][0]) or (not r["long"]["judge"][0]) or bool(r["long"].get("loop"))


def bisect_reading(results, a_ub, c_ub):
    """results: {"a": run, "b": run, "c": run} (BISECT_TABLE). Returns (reading text, exit code): 0 not reproduced, 1 garbage found, 2 an arm did not run."""
    g = {k: run_garbage(results[k]) for k in ("a", "b", "c")}
    for k in ("a", "b", "c"):
        if g[k] is None:
            return f"arm {k} did not run ({results[k]['error']}): no reading", 2
    if not results["a"].get("block_ran"):
        return NO_BLOCK[0], NO_BLOCK[1]          # critic 8a64b7ae F2: three plain llama.cpp starts would read as a confident answer
    text, rc = BISECT_C_GARBAGE[g["a"]] if g["c"] else BISECT_TABLE[(g["a"], g["b"])]
    return text.format(A=a_ub, C=c_ub), rc


def bisect_block(a, envx, run=None):
    """--bisect-block: arms a, b, c (BISECT_TABLE), each a fresh server start through run_one; prints each arm and the reading. Returns the exit code.
    Each arm gets its own env dict: os.environ is never changed."""
    run = run or run_one
    ubs = sorted({int(u) for u in a.ubs.split(",")})
    if not a.gpu:
        print("long_prompt_ub_check: --bisect-block needs --gpu (the plugin's long-prompt block runs only on a GPU)", file=sys.stderr)
        return 2
    if len(ubs) < 2:
        print("long_prompt_ub_check: --bisect-block needs two different -ub values in --ubs (for example 2048,4096)", file=sys.stderr)
        return 2
    top, low = ubs[-1], ubs[0]
    arms = [("a", top, dict(envx), "block on"), ("b", top, dict(envx, MOE_CACHE_GPU_MIN_TOKENS="0"), "block off"), ("c", low, dict(envx), "block on")]
    results = {}
    for name, ub, env, label in arms:
        try:
            r = run(a.llama_server, a.model, ub, a.ctx, a.extra, a.load_timeout, a.gpu, env, a.long_tokens, a.post_timeout)
        except Exception as e:             # critic 8a64b7ae F1: a crash or a timeout in one arm is "no reading" (exit 2), never "garbage found" (exit 1)
            r = {"ub": ub, "error": f"{type(e).__name__}: {e}"}
        results[name] = r
        g = run_garbage(r)
        if g is None:
            print(f"arm {name} (-ub {ub}, {label}): did not run: {r['error']}")
        else:
            sc = "ok" if r["start_check"][0] else "FAILED: " + str(r["start_check"][1])
            print(f"arm {name} (-ub {ub}, {label}): {'GARBAGE' if g else 'clean'} (start check {sc}; long prompt {r['long'].get('prompt_tokens')} tokens -> {r['long'].get('text')!r})")
        for l in r.get("block_lines", []):
            print("    " + l)
    reading, rc = bisect_reading(results, top, low)
    print("reading: " + reading)
    if a.json:
        json.dump({"mode": "bisect-block", "arms": results, "reading": reading, "exit": rc}, open(a.json, "w", encoding="utf-8"), indent=1)
    return rc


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
    ap.add_argument("--require-count", action="store_true", help="fail when no -ub value continued the count with 41 (for CI: a model that knows the count; without it that case is only a note)")
    ap.add_argument("--require-block", action="store_true", help="fail unless the plugin's long-prompt GPU block ran for the LONG prompt at every -ub (its own VRAM line shows >= ceil(tokens/ub) x the probe's blocks) and no 'instead of the GPU' line appears")
    ap.add_argument("--bisect-block", action="store_true", help="GitHub issue 4: three arms (top -ub block on, top -ub block off, lowest -ub block on) and one reading: the plugin's block or llama.cpp at the top -ub; needs --gpu and two -ub values")
    ap.add_argument("extra", nargs="*", help="extra llama-server arguments after --")
    a = ap.parse_args()
    if not (os.path.isfile(a.llama_server) and os.path.isfile(a.model)):
        print("long_prompt_ub_check: llama-server or model missing", file=sys.stderr)
        return 2
    envx = dict(e.split("=", 1) for e in a.env)
    if a.bisect_block:
        return bisect_block(a, envx)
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
        elif r["long"].get("loop"):
            bad.append(f"-ub {r['ub']}: long prompt answer is a loop: {r['long']['text']!r}")
        if a.require_block:
            for why in r.get("block_problems", []):
                bad.append(f"-ub {r['ub']}: the plugin's long-prompt GPU block: {why} (log {r.get('log')})")
        if r["long"].get("prompt_tokens") is not None and r["ub"] >= 4096 and r["long"]["prompt_tokens"] <= r["ub"]:
            bad.append(f"-ub {r['ub']}: the prompt ({r['long']['prompt_tokens']} tokens) was not longer than one chunk, the test did not exercise the path")
    texts = {r["ub"]: r["long"]["text"] for r in runs if "long" in r}
    toks = {r["ub"]: r["long"]["tokens"] for r in runs if "long" in r}
    notes = []
    kinds = {r["ub"]: r["long"].get("kind") for r in runs if "long" in r}
    if "ok" in kinds.values() and any(k != "ok" for k in kinds.values()):         # the meaning (the count continues with 41) at one -ub and not at another
        bad.append("the long-prompt answer continues the count at some -ub values and not at others: " + "; ".join(f"-ub {u}: {k}" for u, k in kinds.items()))
    elif kinds and "ok" not in kinds.values():
        if a.require_count:
            bad.append("--require-count: no -ub value continued the count with 41: " + "; ".join(f"-ub {u}: {texts.get(u)!r}" for u in kinds))
        notes.append("note: no -ub value continued the count (the model's own answer, or the long prompt is too long for it): " + "; ".join(f"-ub {u}: {texts.get(u)!r}" for u in kinds))
    if len(set(json.dumps(t) for t in toks.values())) > 1 and not bad and "ok" in kinds.values():       # L2: "mean the same" is said only when the count was there
        notes.append("note: the long-prompt greedy answers differ between -ub values (rounding; not a failure, all of them are readable and mean the same): " + "; ".join(f"-ub {u}: {t!r}" for u, t in texts.items()))
    out = {"runs": runs, "problems": bad, "notes": notes}
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=1)
    for r in runs:
        print(f"-ub {r['ub']}: " + (r.get("error") or f"start check {'ok' if r['start_check'][0] else 'FAILED'}, long prompt {r['long'].get('prompt_tokens')} tokens -> {r['long']['text']!r}, long-prompt blocks per prompt (probe, long): {r.get('block_counts')}"))
        for l in r.get("block_lines", []):
            print("    " + l)
    for n in notes:
        print(n)
    print("long_prompt_ub_check: " + ("ok" if not bad else "FAILED: " + " | ".join(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
