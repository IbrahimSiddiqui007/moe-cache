#!/usr/bin/env python3
"""PREFILL-093 laptop repro: is a conversation re-read after another slot's request, with and without an explicit slot restore?
Stock-style llama-server (any build with --slot-save-path), a hybrid/recurrent model, CPU or GPU.
Per arm: A (P on slot 0), save slot 0, B (another prompt on slot 1), C0 (P on slot 0, NO restore: the sequence of the original bug report),
restore slot 0, C (P again), D (P + ~20 tokens). Arms differ in --cache-ram (the llama-server prompt cache, which holds a slot's state when
another request needs the slot's cells).  Usage: slot_swap_repro.py OUT SERVER MODEL N CRAM [CRAM ...]   (CRAM in MiB; 'default' = no flag)
Writes OUT/cram_<c>/{cmd.txt,server.log,result.json} and OUT/results.jsonl.  Live check, not part of the CI suites.
SWAP_CASE=retry (critic F1 12-23, patch 0111's restore retry): a tight unified pool (-c SWAP_CTX, default N + N/6) and --cache-ram that holds a short
conversation Q (SWAP_Q tokens, default N/3) but not the long one P (N tokens). Q on slot 1, P on slot 0 (Q goes to the prompt cache, P is kept by 0111),
then Q again on slot 1: its restore needs the cells P holds. Pass: Q comes back from the prompt cache (cache_n about SWAP_Q, the log has "retrying prompt
restore"), not read again from token 0. Run it with LLAMA_IDLE_KEEP_UNCACHED=0 for the stock arm."""
import json, os, subprocess, sys, time, urllib.request

PORT = int(os.environ.get("SWAP_PORT", "8392"))
WORDS = ("river stone lamp orchard violet copper meadow signal harbor quiet amber window falcon ledger thunder pencil garden marble "
         "lantern canyon ribbon cedar velvet compass").split()


def text(n_words, seed):
    return " ".join(WORDS[(i * 7 + seed * 13 + i // 5) % len(WORDS)] for i in range(n_words))


def call(path, body=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ntok(s):
    return len(call("/tokenize", {"content": s})["tokens"])


def sized(n, seed):
    w = max(50, n)
    for _ in range(6):
        k = ntok(text(w, seed))
        if abs(k - n) <= n * 0.02:
            break
        w = int(w * n / k)
    return text(w, seed)


def complete(prompt, slot):
    t = time.monotonic()
    r = call("/completion", {"prompt": prompt, "n_predict": 8, "temperature": 0, "cache_prompt": True, "id_slot": slot})
    tm = r.get("timings", {})
    return {"prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"), "wall_s": round(time.monotonic() - t, 3)}


def run_arm(out, server, model, n, cram, extra):
    d = os.path.join(out, f"cram_{cram}")
    os.makedirs(os.path.join(d, "slots"), exist_ok=True)
    retry = os.environ.get("SWAP_CASE") == "retry"
    ctx = int(os.environ.get("SWAP_CTX", n + n // 6)) if retry else 2 * n + 8000
    cmd = [server, "-m", model, "-c", str(ctx), "-np", "2", "--slot-save-path", os.path.join(d, "slots"), "-fa", "on", "--no-warmup",
           "--port", str(PORT), "--host", "127.0.0.1"] + (["--cache-ram", cram] if cram != "default" else []) + extra
    open(os.path.join(d, "cmd.txt"), "w").write(" ".join(cmd) + "\n")
    log = open(os.path.join(d, "server.log"), "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    res = {"cram": cram, "n_target": n, "cmd": " ".join(cmd)}
    try:
        end = time.monotonic() + 300
        while time.monotonic() < end:
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode} before ready")
            try:
                if call("/health", timeout=2).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("server not ready in 300 s")
        if retry:
            P, Q = sized(n, 1), sized(int(os.environ.get("SWAP_Q", n // 3)), 4)
            res["case"], res["ctx"], res["n"], res["n_q"] = "retry", ctx, ntok(P), ntok(Q)
            res["Q1"] = complete(Q, 1)
            res["P"] = complete(P, 0)
            res["Q2_restore"] = complete(Q, 1)
            raise StopIteration
        P, other = sized(n, 1), sized(2000, 2)
        res["n"] = ntok(P)
        res["A"] = complete(P, 0)
        res["save"] = call("/slots/0?action=save", {"filename": "s0.bin"})
        res["B"] = complete(other, 1)
        res["C0_no_restore"] = complete(P, 0)
        res["restore"] = call("/slots/0?action=restore", {"filename": "s0.bin"})
        res["C_after_restore"] = complete(P, 0)
        call("/slots/0?action=restore", {"filename": "s0.bin"})
        res["D_edit"] = complete(P + " " + text(20, 3), 0)
    except StopIteration:
        pass
    except Exception as e:
        res["error"] = repr(e)
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
        log.close()
    lg = open(os.path.join(d, "server.log"), errors="replace").read()
    res["log_forcing_full"] = lg.count("forcing full prompt re-processing")
    res["log_retry_restore"] = lg.count("retrying prompt restore")
    res["log_failed_load"] = lg.count("failed to load prompt from cache")
    res["log_purging"] = lg.count("purging slot")
    res["log_prompt_cache_lines"] = [l.strip()[:200] for l in lg.splitlines() if "prompt cache" in l or "cache state" in l or "updating prompt cache" in l][:8]
    json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
    open(os.path.join(out, "results.jsonl"), "a").write(json.dumps(res) + "\n")
    keys = ("Q1", "P", "Q2_restore", "log_retry_restore", "log_failed_load", "log_purging", "error") if retry else ("C0_no_restore", "C_after_restore", "D_edit", "error")
    print(cram, {k: res.get(k) for k in keys}, flush=True)


if __name__ == "__main__":
    out, server, model, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    extra = os.environ.get("SWAP_EXTRA", "").split()
    for cram in sys.argv[5:]:
        run_arm(out, server, model, n, cram, extra)
