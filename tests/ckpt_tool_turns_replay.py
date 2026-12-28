#!/usr/bin/env python3
"""SERVER-1743 patch 0119 check (laptop, CPU, small Qwen model; exact token counts, plus a cold-prefill time forecast).

A whole agent history (system, one user message, then N assistant tool calls each followed by a tool result)
arrives in ONE request, as after a session resume or on a new server. Then the tool result D turns back is
edited and the history is sent again. The prompt tokens the server re-reads for the edit (timings.prompt_n)
say where the nearest checkpoint was.

  ckpt_tool_turns_replay.py LLAMA_SERVER MODEL [--depths 3,6,12] [--turns 24] [--port 18745] [--ub 512]

Runs two arms: LLAMA_CKPT_TOOL_TURNS unset (0119 on) and =0 (off), a fresh server per arm and depth. Prints one
JSON line per arm and depth: the cold first request's prompt time (prompt_ms, a laptop forecast, not a measured
figure), the tokens re-read for the edit, the tokens from the edited turn (its assistant call) to the end, and
the greedy answer to the edited request.
Bar, written before the run (r2, after the critic of 2ff4abca: a tool turn breaks only max(min step, ub, 1024)
past the last checkpoint): at each depth the on arm re-reads <= from_edit_turn + max(ub, 1024) + 600 tokens and
<= 0.6 x the off arm; the greedy answers of the two arms are the same text (a difference is printed for a
same-meaning read and fails the bar). The cold prompt-time ratio on/off is printed, not judged here.
Exit 0 when the bar passes, 1 otherwise. Server logs go to a temporary folder.
"""
import json, os, subprocess, sys, tempfile, time, urllib.request, argparse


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


def ask(port, msgs, n=1):
    return post(port, "/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1, "id_slot": 0, "cache_prompt": True})


def tokens_of(port, msgs):
    # prompt tokens of the rendered history, from the server itself, and its cold prompt time
    r = ask(port, msgs)
    return r["usage"]["prompt_tokens"], r["timings"]["prompt_ms"]


def arm(server, model, port, env_on, turns, depths, ub, logdir):
    out = []
    for d in depths:
        env = dict(os.environ)
        env.pop("LLAMA_CKPT_TOOL_TURNS", None)
        if not env_on:
            env["LLAMA_CKPT_TOOL_TURNS"] = "0"
        log = open(os.path.join(logdir, f"ckpt1743_{'on' if env_on else 'off'}_{d}.log"), "w")
        p = subprocess.Popen([server, "-m", model, "-c", "32768", "-ngl", "0", "--port", str(port), "-np", "1",
                              "--ctx-checkpoints", "32", "--checkpoint-min-step", "0", "--jinja", "-ub", str(ub)], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(300):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            full = history(turns)
            n_full, cold_ms = tokens_of(port, full)            # the resumed history, in one request
            edit = turns - d
            edited = history(turns, edit_at=edit)
            r = ask(port, edited, 48)
            reread = r["timings"]["prompt_n"]
            msg = r["choices"][0]["message"]
            answer = json.dumps({"content": msg.get("content"), "tool_calls": [c["function"] for c in (msg.get("tool_calls") or [])]}, sort_keys=True)
            # from_edit_turn: tokens from the edited turn (the assistant call before the edited tool result) to the end
            before = history(turns)[: 2 + 2 * edit]           # system, user, then the pairs before the edited turn (ends with a tool result)
            n_before = post(port, "/apply-template", {"messages": before, "tools": TOOLS})
            n_before = len(post(port, "/tokenize", {"content": n_before["prompt"]})["tokens"])
            from_edit = n_full - n_before
            row = {"arm": "on" if env_on else "off", "depth": d, "turns": turns, "ub": ub, "prompt_tokens": n_full, "cold_prompt_ms": round(cold_ms, 1),
                   "reread": reread, "from_edit_turn": from_edit, "answer": answer}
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
    ap.add_argument("--ub", type=int, default=512)
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",")]
    logdir = tempfile.mkdtemp(prefix="ckpt1743_")
    on = arm(a.server, a.model, a.port, True, a.turns, depths, a.ub, logdir)
    off = arm(a.server, a.model, a.port, False, a.turns, depths, a.ub, logdir)
    gap = max(a.ub, 1024)
    reuse = all(r["reread"] <= r["from_edit_turn"] + gap + 600 and r["reread"] <= 0.6 * o["reread"] for r, o in zip(on, off))
    same = [r["answer"] == o["answer"] for r, o in zip(on, off)]
    for r, o, s_ in zip(on, off, same):
        if not s_:
            print(json.dumps({"depth": r["depth"], "answers_differ": True, "on": r["answer"], "off": o["answer"]}))
    ok = reuse and all(same)
    cold_on = sum(r["cold_prompt_ms"] for r in on) / len(on); cold_off = sum(r["cold_prompt_ms"] for r in off) / len(off)
    print(json.dumps({"bar": f"on re-read <= from_edit_turn + {gap} + 600 and <= 0.6 x off at every depth; same greedy answers", "pass": ok,
                      "reuse_pass": reuse, "same_answers": same, "on": [r["reread"] for r in on], "off": [r["reread"] for r in off],
                      "from_edit_turn": [r["from_edit_turn"] for r in on],
                      "cold_prompt_ms_on_off": [round(cold_on, 1), round(cold_off, 1)], "cold_ratio_on_off": round(cold_on / cold_off, 3), "logs": logdir}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
