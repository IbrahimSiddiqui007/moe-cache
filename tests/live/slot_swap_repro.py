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
restore"), not read again from token 0. Run it with LLAMA_IDLE_KEEP_UNCACHED=0 for the stock arm.
SWAP_ASSERT=patched|stock (CI, PREFILL-093 critic FIX-5 12-23): exit 1 unless the arm behaves as that build must. patched: the long conversation is kept
(default case: C0 cache_n >= 90 % of N; retry case: Q2 restored, cache_n >= 90 % of Q, and the retry line in the log). stock: the control, the setup
really reaches the bug (default case: C0 re-read, cache_n under 10 % of N) and the restore (retry case: Q2 restored too); a stock arm that does not
reach the bug means the sizes are wrong, and the patched arm proves nothing.
SWAP_CHECK_PROCS=1: while the server runs, the launcher's own process reader (bin/moe_cache.py: win_llama_processes on Windows, /proc on Linux) must
find it with its RAM, and other_llama_servers() must leave it out (it is this script's child: MULTIMODEL-003 critic FIX-6)."""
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


def check_procs(pid):
    """MULTIMODEL-003: the launcher's reader finds this server (exact name, its own RAM, this script as its parent) and does not call it 'another' one."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bin"))
    import moe_cache as mc
    if mc.WINDOWS:
        raw = mc.win_llama_processes() or []
        mine = [r for r in raw if r[0] == pid]
        ok = bool(mine) and mine[0][1] > 0 and mine[0][2] == os.getpid()
    else:
        mine = [(pid, mc.linux_private_rss(open(f"/proc/{pid}/status").read()) or 0, mc.linux_ppid(pid))] if mc.linux_is_llama_server(pid) else []
        ok = bool(mine) and mine[0][1] > 0 and mine[0][2] == os.getpid()
    others = mc.other_llama_servers()
    return {"found": mine, "reader_ok": ok, "left_out": all(o[0] != pid for o in others), "others": others}


def verdict(res, want):
    """SWAP_ASSERT: [] when the arm behaved as `want` (patched | stock) must, else the reasons."""
    bad = []
    if res.get("error"):
        return [f"error {res['error']}"]
    if res.get("case") == "retry":
        q2, nq = res.get("Q2_restore") or {}, res.get("n_q") or 1
        if (q2.get("cache_n") or 0) < 0.9 * nq:
            bad.append(f"Q again was not restored from the prompt cache (cache_n {q2.get('cache_n')} of {nq})")
        if not res.get("log_retry_restore"):
            bad.append("the restore retry was not reached (no 'retrying prompt restore' line): the pool was not tight enough, the check proves nothing")
    else:
        c0, n = res.get("C0_no_restore") or {}, res.get("n") or 1
        kept = (c0.get("cache_n") or 0) >= 0.9 * n
        if want == "patched" and not kept:
            bad.append(f"the long conversation was read again after another slot's request (cache_n {c0.get('cache_n')} of {n})")
        if want == "stock" and (c0.get("cache_n") or 0) >= 0.1 * n:
            bad.append(f"control: stock kept the conversation (cache_n {c0.get('cache_n')} of {n}): --cache-ram is not below its state, the patched arm proves nothing")
    pr = res.get("procs")
    if pr is not None and not (pr["reader_ok"] and pr["left_out"]):
        bad.append(f"process reader: {pr}")
    return bad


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
        if os.environ.get("SWAP_CHECK_PROCS") == "1":
            res["procs"] = check_procs(p.pid)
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
    want = os.environ.get("SWAP_ASSERT")
    if want:
        bad = verdict(res, want)
        print(("PASS " if not bad else "FAIL ") + f"{want} {res.get('case', 'default')}: " + ("; ".join(bad) if bad else "as it must"), flush=True)
        return not bad
    return True


if __name__ == "__main__":
    out, server, model, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    extra = os.environ.get("SWAP_EXTRA", "").split()
    ok = True
    for cram in sys.argv[5:]:
        ok = run_arm(out, server, model, n, cram, extra) and ok
    sys.exit(0 if ok else 1)
