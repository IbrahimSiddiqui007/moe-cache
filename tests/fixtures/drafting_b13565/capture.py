#!/usr/bin/env python3
"""TOOLS-1614 H1: capture the real /props, /slots (mid-run) and final responses of a llama-server with and without --spec-type ngram-simple. Output: <outdir>/<tag>/*.json + server.log."""
import http.client, json, os, subprocess, sys, threading, time

out, model, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
BIN = os.environ.get("LLAMA_SERVER", "llama-server")   # PATCH-1336: the b13565 capture used the patched port tree (work/llama-port-b13565/build-vk)
TEXT = "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n"
PROMPT = "Copy this code exactly, three times in a row, with no comments:\n" + TEXT + TEXT


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    b = r.read()
    c.close()
    return r.status, b.decode("utf-8", "replace")


def post(path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    b = r.read()
    c.close()
    return r.status, b.decode("utf-8", "replace")


def run(tag, extra):
    d = os.path.join(out, tag)
    os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, "server.log"), "w")
    cmd = [BIN, "-m", model, "-ngl", "0", "-c", "2048", "--port", str(port), "--host", "127.0.0.1", "-np", "1", "--no-warmup"] + extra
    open(os.path.join(d, "command.txt"), "w").write(" ".join(cmd) + "\n")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                if get("/health")[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            raise SystemExit("server did not start (%s)" % tag)
        open(os.path.join(d, "props.json"), "w").write(get("/props")[1])
        open(os.path.join(d, "slots_idle.json"), "w").write(get("/slots")[1])
        mid = {}

        def poll():
            for _ in range(200):
                try:
                    s, b = get("/slots")
                    j = json.loads(b)
                    if j and j[0].get("is_processing"):
                        mid["slots"] = b
                        return
                except Exception:
                    pass
                time.sleep(0.05)
        th = threading.Thread(target=poll)
        th.start()
        s, b = post("/v1/chat/completions", {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 300, "temperature": 0, "seed": 1, "stream": False})
        th.join()
        open(os.path.join(d, "chat_response.json"), "w").write(b)
        open(os.path.join(d, "slots_mid.json"), "w").write(mid.get("slots", "null"))
        s, b = post("/completion", {"prompt": PROMPT + "\n", "n_predict": 200, "temperature": 0, "seed": 1, "stream": False})
        open(os.path.join(d, "completion_response.json"), "w").write(b)
        time.sleep(0.5)
        open(os.path.join(d, "slots_after.json"), "w").write(get("/slots")[1])
    finally:
        p.terminate()
        try:
            p.wait(20)
        except Exception:
            p.kill()
        log.close()


run("plain", [])
run("ngram_simple", ["--spec-type", "ngram-simple"])
v = subprocess.run([BIN, "--version"], capture_output=True, text=True)
open(os.path.join(out, "version.txt"), "w").write((v.stdout + v.stderr))
