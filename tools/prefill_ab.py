#!/usr/bin/env python3
"""PREFILL-1640: prompt reading and time to first token, plain llama.cpp (the launcher's --stock plan) against our default, drafting off in both arms.

  tools/prefill_ab.py MODEL --llama-server PATH --out DIR [--ctx 8192] [--prompts 130,2000] [--order ABBA] [--repeat 2] [--env-ours K=V] [--ours-extra FLAGS]
  order letters: A stock (--stock), B our default, C our default + --env-ours / --ours-extra (the idea)

Each arm is one server start through `moe_cache.py server` (stock: --stock; ours: the default) with --no-mtp --no-ngram. Before each start the model's
pages are dropped from the file cache (posix_fadvise, the same as bench-report's cold start), unless --warm. Each prompt is sent --repeat times
(cache_prompt false, n_predict 8, greedy): repeat 1 is the first touch, later repeats show the steady speed. Per request the record keeps prompt_n,
prompt_ms (= the server's time to the first token), prompt tok/s, and the answer text; the server log is saved beside it. One JSON per run.
"""
import argparse, json, os, subprocess, sys, threading, time, random

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(os.path.dirname(HERE), "bin")
sys.path.insert(0, BIN)
import moe_cache as mc            # noqa: E402

WORDS = ("river stone market winter engine garden letter window silver forest planet doctor bridge copper island violin harbor candle mountain "
         "meadow lantern pocket thunder orchard canvas marble feather compass ladder saddle quarry ribbon tunnel velvet walnut").split()


def prompt_text(n_tokens, seed):
    """Plain sentences of random common words, about n_tokens tokens (about 1.3 tokens per word here); each seed gives a different text."""
    r = random.Random(seed)
    words, out = int(n_tokens / 1.3), []
    while len(out) < words:
        s = [r.choice(WORDS) for _ in range(r.randint(6, 14))]
        out.extend(s[:-1] + [s[-1] + "."])
    return "Read the notes below and then say in one sentence what they are about.\n\n" + " ".join(out[:words]) + "\n\nAnswer:"


def flush(model):
    for p in mc.model_parts(model):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def run_arm(a, arm, idx):
    cmd = [sys.executable, os.path.join(BIN, "moe_cache.py"), "server", a.model, "--llama-server", a.llama_server, "--port", str(a.port), "--ctx", str(a.ctx),
           "--no-warm", "--no-mtp", "--no-ngram", "--no-vk-pipeline-cache"] + (["--stock"] if arm == "stock" else a.ours_extra.split() if arm == "idea" else [])
    if a.server_extra:
        cmd += ["--"] + a.server_extra.split()
    env = dict(os.environ, MOE_CACHE_NO_AUTOTUNE="1")
    for kv in (a.env_ours.split() if arm == "idea" else []):
        k, v = kv.split("=", 1)
        env[k] = v
    if not a.warm:
        flush(a.model)
    log_path = os.path.join(a.out, f"{idx:02d}-{arm}.server.log")
    lf = open(log_path, "wb")
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    lines = []

    def pump():
        for raw in iter(p.stdout.readline, b""):
            lf.write(raw); lf.flush()
            lines.append(raw.decode(errors="replace").rstrip())
    threading.Thread(target=pump, daemon=True).start()
    res = {"arm": arm, "idx": idx, "cmd": cmd, "env_ours": a.env_ours if arm == "idea" else "", "ours_extra": a.ours_extra if arm == "idea" else "", "ctx": a.ctx, "warm_file_cache": a.warm, "requests": []}
    try:
        while not mc.healthy(a.port):
            if p.poll() is not None or time.time() - t0 > a.load_timeout:
                res["error"] = "server did not come up: " + next((l for l in reversed(lines) if l.strip()), "")
                return res
            time.sleep(0.5)
        res["load_s"] = round(time.time() - t0, 1)
        url = f"http://127.0.0.1:{a.port}/completion"
        for rep in range(a.repeat):
            for n in [int(x) for x in a.prompts.split(",")]:
                body = {"prompt": prompt_text(n, seed=1000 * rep + n), "n_predict": 8, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False}
                tr = time.time()
                st, out = mc.http(url, body, timeout=7200)
                wall = time.time() - tr
                j = json.loads(out) if st == 200 else {}
                tm = j.get("timings", {})
                res["requests"].append({"rep": rep, "target_tokens": n, "status": st, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                                        "prompt_tps": tm.get("prompt_per_second"), "wall_s": round(wall, 2), "text": j.get("content", "")})
                print(f"  {arm} rep {rep} {n}: prompt_n {tm.get('prompt_n')} ttft {(tm.get('prompt_ms') or 0) / 1000:.2f} s  {tm.get('prompt_per_second') or 0:.1f} tok/s", flush=True)
        res["plan_lines"] = [l for l in lines if l.startswith("moe-cache:") and any(k in l for k in ("micro-batch", "experts of", "layers of experts", "context", "KV", "engine"))][:20]
        res["server_cmd"] = next((l for l in lines if "llama-server" in l and " -m " in l), "")
        res["plugin_lines"] = [l for l in lines if "long-prompt" in l or "CPU instead" in l][:40]
        return res
    finally:
        try:
            os.killpg(p.pid, 15)
            p.wait(timeout=60)
        except Exception:
            try:
                os.killpg(p.pid, 9)
            except Exception:
                pass
        lf.close()
        for _ in range(60):
            if not mc.port_busy(a.port):
                break
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--llama-server", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--prompts", default="130,2000"); ap.add_argument("--order", default="ABBA")
    ap.add_argument("--repeat", type=int, default=2); ap.add_argument("--port", type=int, default=8291); ap.add_argument("--warm", action="store_true")
    ap.add_argument("--ours-extra", default="", help="launcher flags for the idea arm C")
    ap.add_argument("--env-ours", default="", help="KEY=VALUE ... for the idea arm C only")
    ap.add_argument("--server-extra", default="", help="llama-server flags after -- for both arms")
    ap.add_argument("--load-timeout", type=int, default=900)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arms = {"A": "stock", "B": "ours", "C": "idea"}      # C = our default plus --ours-extra / --env-ours
    for i, ch in enumerate(a.order):
        arm = arms[ch]
        print(f"run {i + 1}/{len(a.order)}: {arm}", flush=True)
        r = run_arm(a, arm, i + 1)
        with open(os.path.join(a.out, f"{i + 1:02d}-{arm}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1)
        if r.get("error"):
            print("  ERROR", r["error"], flush=True)


if __name__ == "__main__":
    main()
