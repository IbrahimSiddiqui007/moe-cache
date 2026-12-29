#!/usr/bin/env python3
"""ENGINE-1705 regression test (patches 0127 + 0128): a long prompt with the hand-over on must not run the GPU out of memory (HTTP 500).

The bug: under the hand-over gate (patch 0099) flash attention's dequantized-KV scratch grew in 16 MiB steps and the replaced buffers piled up (0127 frees
them by fence) or the last old + new pair did not fit (0128 sizes the scratch once for the whole KV cache), so a ~60k-token prompt on an 8 GB card ended in
"ErrorOutOfDeviceMemory" and HTTP 500. The trigger is a prefill that runs gated, which needs the long-prompt GPU block off (MOE_CACHE_GPU_MIN_TOKENS=0, the
state the launcher's own plan picked in the failing run) and the expert layers on the CPU.

Needs a Vulkan GPU, a patched llama-server (the kit's patch set) and a MoE model; not in CI (no GPU on the runners). Runs on the ordinary launch path
(bin/moe_cache.py server, drafting off); the test only adds the repro pins below and GGML_VK_HANDOVER_LOG (0127's log file, changes nothing else).

  python3 tests/handover_scratch_gpu_test.py MODEL.gguf --llama-server PATCHED_LLAMA_SERVER [--ctx 65536] [--tokens 60000] [--n-cpu-moe 27] [--control]

Pass: every request answers, the log shows a gated growth (any "HO scratch retire" line, or flash attention's "fa grow: gated 1"), 0127 freed a
retired batch when there were two or more, the presize line (rows R of C with C = the KV cache length) after a flash-attention gated growth, and no
request fails. --selftest checks the verdict on canned logs (no GPU; run by tests/handover_patches_test.sh).
--control runs with both fixes off (GGML_VK_HANDOVER_PRESIZE=0 GGML_VK_HANDOVER_REAP=0) and passes when the bug shows (an HTTP 500 or an out-of-memory
line after a gated growth): it proves the setup reaches the failing path on this machine. Either fix alone can keep this run in memory (laptop 12-28: with
presize off, 0127's reap freed every retired batch and all requests answered), so a control with only one of them off does not show the bug.
--control-one presize|reap turns off only that one (a pass there means the other fix alone protects this run; reported, not a control). On a card with much more memory than the scratch needs the control may not fail; it then says so (exit 3).
Exit 0 pass, 1 fail, 2 setup error, 3 control did not reproduce.
"""
import argparse, glob, json, os, re, signal, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--tokens", type=int, default=60000)
    ap.add_argument("--n-cpu-moe", default="27")
    ap.add_argument("--port", type=int, default=18397)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--control-one", choices=("presize", "reap"))
    ap.add_argument("--keep", default="")
    ap.add_argument("--root", default=HERE, help="the moe-cache folder whose bin/moe_cache.py starts the server (default: this checkout; a kit folder on the PC)")
    a = ap.parse_args()
    if not os.path.isfile(a.model) or not os.access(a.llama_server, os.X_OK):
        print("SETUP: model or llama-server missing"); return 2
    out = a.keep or tempfile.mkdtemp(prefix="ho1705_")
    os.makedirs(out, exist_ok=True)
    log, holog = os.path.join(out, "server.log"), os.path.join(out, "handover_scratch.log")
    open(holog, "w").close()
    env = dict(os.environ, LLAMA_SERVER=a.llama_server, MOE_CACHE_HANDOVER="1", MOE_CACHE_GPU_MIN_TOKENS="0", GGML_VK_HANDOVER_LOG=holog)
    for k in ("GGML_VK_HANDOVER_PRESIZE", "GGML_VK_HANDOVER_REAP"):
        env.pop(k, None)
    if a.control:
        env["GGML_VK_HANDOVER_PRESIZE"] = env["GGML_VK_HANDOVER_REAP"] = "0"
    elif a.control_one:
        env["GGML_VK_HANDOVER_" + a.control_one.upper()] = "0"
    cmd = [sys.executable, os.path.join(a.root, "bin", "moe_cache.py"), "server", a.model, "--ctx", str(a.ctx), "--no-mtp", "--no-ngram",
           "--port", str(a.port), "--n-cpu-moe", str(a.n_cpu_moe)]
    print("start:", " ".join(cmd), "(control)" if a.control else "", flush=True)
    url = f"http://127.0.0.1:{a.port}"

    def post(path, body, timeout):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=timeout))

    errs, stuck = [], []
    with open(log, "w") as lf:
        win = os.name == "nt"   # Windows: no process groups (os.killpg); the teardown is a tree kill by PID (taskkill /T)
        p = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if win else {"start_new_session": True}))
        try:
            for _ in range(1200):
                if p.poll() is not None:
                    break
                try:
                    urllib.request.urlopen(url + "/health", timeout=2); break
                except Exception:
                    time.sleep(1)
            if p.poll() is not None:
                print(f"SETUP: the server exited ({p.returncode}) before it was ready; log {log}"); return 2
            # a long, varied prompt: the repo's own sources (no download, same text on every machine with this checkout)
            text = "".join(open(f, errors="replace").read() for f in sorted(glob.glob(os.path.join(a.root, "bin", "*.py"))))
            toks = post("/tokenize", {"content": text}, 600)["tokens"]
            if len(toks) < a.tokens:
                toks = (toks * (a.tokens // max(len(toks), 1) + 1))
            prompt = toks[:a.tokens]
            base = {"prompt": prompt, "n_predict": 16, "cache_prompt": True, "seed": 1, "top_k": 1}
            for name, extra in (("long", {}), ("again", {})):
                try:
                    r = post("/completion", {**base, **extra}, 3600)
                    n = (r.get("timings") or {}).get("prompt_n")
                    print(f"{name}: answered, prompt_n {n}, {len(r.get('content', ''))} chars", flush=True)
                except urllib.error.HTTPError as e:
                    errs.append(f"{name}: HTTP {e.code}")
                    print(f"{name}: HTTP {e.code}", flush=True)
                    break
        finally:
            # Windows: end the launcher and its llama-server together by the launcher's PID (a tree kill; never by name), so no server keeps the GPU memory
            try:
                if win:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
                else:
                    os.killpg(p.pid, signal.SIGINT)
                p.wait(timeout=60)
            except Exception:
                try:
                    p.kill() if win else os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
                try:
                    p.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    stuck.append(p.pid)
    ho = open(holog, errors="replace").read()
    srv = open(log, errors="replace").read()
    code, lines = verdict(ho, srv, errs, stuck, a.ctx, a.control, a.control_one)
    print(f"logs in {out}")
    for l in lines:
        print(l)
    return code


def verdict(ho, srv, errs, stuck, ctx, control=False, control_one=None):
    """The test's verdict from the two logs, as (exit code, lines to print); no GPU (the self-test feeds it canned logs).

    A gated growth is any scratch growth while the hand-over gate holds a submission: 0127 logs each one as "HO scratch retire" (any scratch:
    prealloc_x, split_k, ...), and flash attention's dequant-KV scratch also logs "HO scratch fa grow: gated 1". PC 12-29 (RX 9070 XT, Qwen4-35B-A3B
    UD-Q4_K_M, 64k, launcher default placement): 28 gated growths of prealloc_x and no flash-attention line, which the old check (fa line only) called
    "nothing was tested". 0128's presize applies only to the flash-attention scratch, so its line is required only after a flash-attention gated growth."""
    fa_gated = re.search(r"HO scratch fa grow: gated 1", ho) is not None
    retires = re.findall(r"HO scratch retire: x (\d+), (\d+) batches waiting", ho)
    reaps = len(re.findall(r"HO scratch reap: batch \d+ of \d+ freed", ho))
    gated = fa_gated or bool(retires)
    big = max((int(x) for x, _ in retires), default=0)
    held = max((int(w) for _, w in retires), default=0)
    pres = re.search(r"HO scratch presize: need \d+, rows \d+ of (\d+)", ho)
    oom = "ErrorOutOfDeviceMemory" in srv
    refused = "HO split refused: long batch" in srv
    out = [f"gated growths: {len(retires)} (flash-attention one: {fa_gated}); reaps: {reaps}; most batches waiting: {held}; largest x scratch: {big >> 20} MiB; "
           f"presize line: {bool(pres)}; out-of-memory line: {oom}; long-batch refusals: {refused}"]
    if stuck:
        return 1, out + [f"FAIL: the server (pid {stuck[0]}) did not end within 120 s after a tree kill by its PID; it may still hold GPU memory (end it by that PID)"]
    if refused and not gated:
        return 2, out + ["SETUP: the long-prompt GPU block ran (long batches were not gated), so the failing path was not reached"]
    if not gated:
        return 2, out + ["SETUP: no scratch growth while gated (is this the kit's patch set with 0127, a Vulkan card, the hand-over on?), nothing was tested"]
    if control:
        if errs or oom:
            return 0, out + ["PASS (control): the bug shows with GGML_VK_HANDOVER_PRESIZE=0 GGML_VK_HANDOVER_REAP=0: " + ("; ".join(errs) or "out-of-memory line")]
        return 3, out + [f"CONTROL DID NOT REPRODUCE: no failure with both fixes off ({len(retires)} gated growths, up to {held} retired batches held at once); "
                         "this card had room, or paged to shared memory (read the GPU telemetry)"]
    fail = []
    if errs:
        fail.append("; ".join(errs))
    if oom:
        fail.append("an out-of-memory line in the server log")
    if control_one != "reap" and len(retires) >= 2 and reaps == 0:
        fail.append(f"{len(retires)} gated growths and no reap line (0127 freed no retired batch before the graph's end)")
    if control_one == "presize":
        if fail:
            return 1, out + ["FAIL (presize off, reap on): " + "; ".join(fail)]
        return 0, out + ["PASS (presize off): 0127's reap alone kept every request answered"]
    if fa_gated:
        if not pres:
            fail.append("no presize line (0128 did not act on a gated flash-attention growth)")
        elif int(pres.group(1)) < ctx // 2:
            fail.append(f"the presize took {pres.group(1)} cache rows, under half of --ctx {ctx} (the cache length is read wrong)")
    if fail:
        return 1, out + ["FAIL: " + "; ".join(fail)]
    what = f"presize to {pres.group(1)} rows" if pres else "no flash-attention gated growth, so 0128 had nothing to presize"
    return 0, out + [f"PASS handover_scratch_gpu_test ({len(retires)} gated growths, {reaps} reaps, {what}, every request answered"
                     f"{', reap off: 0128 alone' if control_one == 'reap' else ''})"]


def selftest():
    """CPU-only cases for verdict(), run by tests/handover_patches_test.sh (the GPU half needs a Vulkan card)."""
    fa = "HO scratch fa grow: gated 1 kv_rows 1 dequant_cache 0 rows 256 nek1 256 neq3 1 size 0 need 524288\n"
    fa0 = "HO scratch fa grow: gated 0 kv_rows 1 dequant_cache 0 rows 256 nek1 256 neq3 1 size 0 need 524288\n"
    pres = "HO scratch presize: need 134217728, rows 65536 of 65536\n"
    ret = "".join(f"HO scratch retire: x {33554432 * (i + 1)}, {i % 2} batches waiting\n" for i in range(4))
    reap = "HO scratch reap: batch 0 of 1 freed (1 buffers)\n"
    oom = "ggml_vulkan: Device memory allocation of size 100663296 failed. ErrorOutOfDeviceMemory\n"
    cases = [  # (name, ho log, server log, errs, kwargs, expected exit code)
        ("no growth: setup", "", "", [], {}, 2),
        ("flash-attention growth not gated (PC 12-29 Qwen3.6): setup", fa0 * 8, "", [], {}, 2),
        ("long-prompt block ran: setup", "", "HO split refused: long batch\n", [], {}, 2),
        ("retire lines only (PC 12-29 Qwen4 S): pass without presize", ret + reap, "", [], {}, 0),
        ("retire lines, no reap: fail (0127 freed nothing)", ret, "", [], {}, 1),
        ("retire lines, no reap, reap turned off: pass", ret, "", [], {"control_one": "reap"}, 0),
        ("flash-attention gated growth with presize: pass", fa + pres + ret + reap, "", [], {}, 0),
        ("flash-attention gated growth without presize: fail", fa + ret + reap, "", [], {}, 1),
        ("presize rows under half the context: fail", fa + "HO scratch presize: need 1, rows 256 of 1024\n", "", [], {}, 1),
        ("out-of-memory line: fail", ret + reap, oom, [], {}, 1),
        ("HTTP 500: fail", ret + reap, "", ["long: HTTP 500"], {}, 1),
        ("server did not end: fail", ret + reap, "", [], {}, 1, [1234]),
        ("control, retire lines, no failure (PC 12-29 Qwen4 SC2): did not reproduce", ret, "", [], {"control": True}, 3),
        ("control with HTTP 500: pass", ret, oom, ["long: HTTP 500"], {"control": True}, 0),
    ]
    bad = 0
    for c in cases:
        name, ho, srv, errs, kw, want = c[:6]
        stuck = c[6] if len(c) > 6 else []
        got, lines = verdict(ho, srv, errs, stuck, 65536, **kw)
        if got != want:
            bad += 1
            print(f"selftest FAIL: {name}: exit {got}, want {want}: {lines[-1]}")
    if bad:
        return 1
    print(f"PASS handover_scratch_gpu_test --selftest ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
