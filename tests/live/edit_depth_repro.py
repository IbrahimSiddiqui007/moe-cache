#!/usr/bin/env python3
"""PREFILL-875 / SERVER-1369 laptop check: how many tokens does a turn re-read when it (a) appends, (b) edits a message d messages from the end?
Hybrid/recurrent model, llama-server /v1/chat/completions. Two conversation shapes: "chat" (user/assistant alternating, a user start every 2 messages)
and "agent" (one user message, then assistant tool calls with tool results: no further user starts, as in a long agent run).
Per arm (shape x checkpoint flags): turn 1 = M messages; turn 2 = turn 1 + reply + one new message (append); then for each depth d the turn-2
conversation with one word of message (len - d) changed, each sent on a fresh copy of the same state (the server is restarted per arm, the
turns are sent in the same order for every arm).  Usage: edit_depth_repro.py OUT SERVER MODEL M_MESSAGES TOKENS_PER_MESSAGE ARM [ARM ...]
ARM = shape:ctxcp:minstep  (minstep 0 = server default).  Env SWAP_EXTRA = more server flags, SWAP_PORT.  Live check, not a CI suite."""
import copy, json, os, subprocess, sys, time, urllib.error, urllib.request

PORT = int(os.environ.get("SWAP_PORT", "8393"))
WORDS = ("river stone lamp orchard violet copper meadow signal harbor quiet amber window falcon ledger thunder pencil garden marble "
         "lantern canyon ribbon cedar velvet compass").split()


def text(n, seed):
    return " ".join(WORDS[(i * 7 + seed * 13 + i // 5) % len(WORDS)] for i in range(n))


def call(path, body=None, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:400]!r}")


def build(shape, m, words):
    msgs = []
    if shape == "chat":
        for i in range(m):
            msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": text(words, i)})
        return msgs
    msgs.append({"role": "user", "content": text(words, 0)})
    i = 1
    while len(msgs) < m:
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                     "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.txt"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": text(words, i)})
        i += 1
    return msgs[:m]


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def ask(msgs):
    t = time.monotonic()
    r = call("/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "max_tokens": 4, "temperature": 0, "cache_prompt": True})
    tm = r.get("timings", {})
    return {"prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": round(tm.get("prompt_ms", 0)), "wall_s": round(time.monotonic() - t, 2)}


def run_arm(out, server, model, m, words, arm):
    shape, cp, step = arm.split(":")
    if shape == "agent" and m % 2 == 0:
        m += 1                      # the last message must be a tool result (the server refuses a request that ends on an assistant tool call)
    d = os.path.join(out, arm.replace(":", "_"))
    os.makedirs(d, exist_ok=True)
    cmd = [server, "-m", model, "-c", str(m * words * 3 + 8000), "-np", "1", "-fa", "on", "--no-warmup", "--jinja", "--port", str(PORT), "--host", "127.0.0.1",
           "--cache-ram", "0", "--ctx-checkpoints", cp] + (["--checkpoint-min-step", step] if step != "0" else []) + os.environ.get("SWAP_EXTRA", "").split()
    open(os.path.join(d, "cmd.txt"), "w").write(" ".join(cmd) + "\n")
    log = open(os.path.join(d, "server.log"), "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    res = {"arm": arm, "shape": shape, "m": m, "words_per_msg": words, "cmd": " ".join(cmd), "edits": {}}
    try:
        end = time.monotonic() + 300
        while time.monotonic() < end:
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}")
            try:
                if call("/health", timeout=2).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        base = build(shape, m, words)
        res["turn1"] = ask(base)
        t2 = base + build(shape, m + 2, words)[m:m + 2]
        res["turn2_append"] = ask(t2)
        for depth in (1, 3, 6, 12, 24):
            if depth >= len(t2) - 2:
                continue
            # return the server to the turn-2 state, then send the edited turn; the edit is one word of a message `depth` from the end
            ask(t2)
            e = copy.deepcopy(t2)
            k = len(e) - depth
            tgt = e[k]
            tgt["content"] = ("EDIT " + tgt["content"]) if tgt.get("content") else "EDIT"
            res["edits"][depth] = ask(e)
    except Exception as ex:
        res["error"] = repr(ex)
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
        log.close()
    lg = open(os.path.join(d, "server.log"), errors="replace").read()
    res["log_ckpt_created"] = lg.count("created context checkpoint")
    res["log_ckpt_restored"] = lg.count("restored context checkpoint")
    res["log_forcing_full"] = lg.count("forcing full prompt re-processing")
    json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
    open(os.path.join(out, "results.jsonl"), "a").write(json.dumps(res) + "\n")
    print(arm, "t1", res.get("turn1"), "t2", res.get("turn2_append"), "edits(prompt_n/cache_n)",
          {k: (v["prompt_n"], v["cache_n"]) for k, v in res["edits"].items()}, res.get("error", ""), flush=True)


if __name__ == "__main__":
    out, server, model, m, words = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    os.makedirs(out, exist_ok=True)
    for arm in sys.argv[6:]:
        run_arm(out, server, model, m, words, arm)
