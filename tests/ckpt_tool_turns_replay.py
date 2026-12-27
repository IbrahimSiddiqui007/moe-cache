#!/usr/bin/env python3
"""SERVER-1743 patch 0116 check (laptop, CPU, small Qwen model; token counts only, no timing).

A whole agent history (system, one user message, then N assistant tool calls each followed by a tool result)
arrives in ONE request, as after a session resume or on a new server. Then the tool result D turns back is
edited and the history is sent again. The prompt tokens the server re-reads for the edit (timings.prompt_n)
say where the nearest checkpoint was.

  ckpt_tool_turns_replay.py LLAMA_SERVER MODEL [--depths 3,6,12] [--turns 24] [--port 18745]

Runs two arms: LLAMA_CKPT_TOOL_TURNS unset (0116 on) and =0 (off). Prints one JSON line per arm and depth.
Exit 0 when the on arm passes the bar written before the run: at each depth, re-read <= 1.3 x the tokens
from the edited message to the end (the ideal) + 600; exit 1 otherwise.
"""
import json, os, subprocess, sys, time, urllib.request, argparse


def post(port, path, body, timeout=1800):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def history(turns, edit_at=None):
    words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon " * 12).split()
    msgs: list = [{"role": "system", "content": "You are a coding agent. Use the tools."},
            {"role": "user", "content": "Read the files one by one and summarise each."}]
    for t in range(turns):
        cid = f"call_{t}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/file_{t}.txt"})}}]})
        body = " ".join(words[(t + i) % len(words)] for i in range(220))
        if edit_at is not None and t == edit_at:
            body = "EDITED " + body
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"file_{t}: {body}"})
    return msgs


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def ask(port, msgs):
    return post(port, "/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "max_tokens": 1, "temperature": 0, "id_slot": 0, "cache_prompt": True})


def tokens_of(port, msgs):
    # prompt tokens of the rendered history, from the server itself
    r = ask(port, msgs)
    return r["usage"]["prompt_tokens"]


def arm(server, model, port, env_on, turns, depths):
    out = []
    for d in depths:
        env = dict(os.environ)
        env.pop("LLAMA_CKPT_TOOL_TURNS", None)
        if not env_on:
            env["LLAMA_CKPT_TOOL_TURNS"] = "0"
        log = open(f"/tmp/ckpt1743_{'on' if env_on else 'off'}_{d}.log", "w")
        p = subprocess.Popen([server, "-m", model, "-c", "32768", "-ngl", "0", "--port", str(port), "-np", "1",
                              "--ctx-checkpoints", "32", "--checkpoint-min-step", "0", "--jinja"], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(300):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            full = history(turns)
            n_full = tokens_of(port, full)                     # the resumed history, in one request
            edit = turns - d
            edited = history(turns, edit_at=edit)
            r = ask(port, edited)
            reread = r["timings"]["prompt_n"]
            # ideal: tokens from the edited tool message to the end = full - tokens before it
            before = history(turns)[: 2 + 2 * edit]           # system, user, then the pairs before the edited turn (ends with a tool result)
            n_before = post(port, "/apply-template", {"messages": before, "tools": TOOLS})
            n_before = len(post(port, "/tokenize", {"content": n_before["prompt"]})["tokens"])
            ideal = n_full - n_before
            row = {"arm": "on" if env_on else "off", "depth": d, "turns": turns, "prompt_tokens": n_full, "reread": reread, "ideal": ideal}
            print(json.dumps(row), flush=True)
            out.append(row)
        finally:
            p.terminate()
            p.wait(30)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server"); ap.add_argument("model")
    ap.add_argument("--depths", default="3,6,12"); ap.add_argument("--turns", type=int, default=24); ap.add_argument("--port", type=int, default=18745)
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",")]
    on = arm(a.server, a.model, a.port, True, a.turns, depths)
    off = arm(a.server, a.model, a.port, False, a.turns, depths)
    ok = all(r["reread"] <= 1.3 * r["ideal"] + 600 for r in on)
    print(json.dumps({"bar": "on arm re-read <= 1.3 x ideal + 600 at every depth", "pass": ok,
                      "on": [r["reread"] for r in on], "off": [r["reread"] for r in off], "ideal": [r["ideal"] for r in on]}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
