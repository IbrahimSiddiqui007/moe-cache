#!/usr/bin/env python3
"""ENGINE-1617 (issue 4, owner 2026-12-21: "ensure it doesn't happen again"): the start check.

After llama-server answers /health, ONE greedy 8-token request with the server's real settings. A server whose answer is empty, or one token repeated
for all 8, is producing garbage (issue 4: Swift-Qwen4-35B-A3B IQ2_S at -ub 4096 in the long-prompt mode answered "2+2" with noise). The launcher then
restarts once at -ub 2048 when the long-prompt mode was its own choice, otherwise it refuses with the fix to try. A pass is cached per (model file, server
build, plugin build, the settings that can change the numbers), so a repeated start adds one file read (no request). Pure functions here; the wiring is
in moe_cache.py (run_child_once's ready check and _run_child's retry). No model is needed to test it: tests/start_check_test.py."""
import hashlib, json, os, time

PROBE_TOKENS = 8
PROBE_PROMPT = "The capital of France is"
CACHE_MAX = 400
CACHE_NAME = "start-check.json"
# environment that changes where things run or how they are computed; sizes that vary with the free RAM (and so would defeat the cache) are left out
ENV_SKIP = {"MOE_CACHE_PROFILE", "MOE_CACHE_GGUF", "MOE_CACHE_RAM_GIB", "MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_AVAIL_KEEP_GIB", "MOE_CACHE_HOST_RESERVE_MIB",
            "MOE_CACHE_SIZE_GIB", "MOE_CACHE_EXEC_ECORES", "LLAMA_ARG_CORS_ORIGINS"}
ENV_PREFIX = ("MOE_CACHE_", "GGML_", "LLAMA_ARG_", "LD_PRELOAD", "LD_LIBRARY_PATH", "CUDA_", "HIP_", "ROCR_", "VK_")
CMD_SKIP_WITH_VALUE = {"--port", "--host", "--cache-ram", "-C", "--cpu-mask", "--cpu-strict", "--alias", "--api-key", "--slot-save-path", "-t", "--threads",
                       "--threads-http", "--cors-origins", "--timeout"}
NO_PROBE_FLAGS = {"--embedding", "--embeddings", "--rerank", "--reranking"}


def judge(body):
    """(ok, why) from the JSON text of a /completion answer. Bad = no answer, empty text, or all PROBE_TOKENS tokens the same (by id when the server sends
    them, else by word). Only garbage is judged, never the content: a model may know a different capital."""
    try:
        d = json.loads(body) if isinstance(body, (str, bytes)) else body
    except ValueError:
        return False, "an answer that is not JSON"
    if not isinstance(d, dict) or "content" not in d:
        return False, "no answer"
    text = d.get("content")
    if not isinstance(text, str) or not text.strip():
        return False, "an empty answer"
    toks = d.get("tokens")
    if isinstance(toks, list) and len(toks) >= PROBE_TOKENS and len({json.dumps(t) for t in toks}) == 1:
        return False, f"one token repeated {len(toks)} times"
    words = text.split()
    if len(words) >= PROBE_TOKENS and len(set(words)) == 1:
        return False, f"one word repeated {len(words)} times"
    return True, ""


def filler_notes(ub):
    """Enough numbered lines for more than `ub` tokens (about 24 tokens each, laptop count 12-21: 230 lines = 5.6k tokens) so the long-prompt chunk path runs."""
    n = (int(ub) + 240) // 24 + 1
    return " ".join(f"Note {i}: the harbor clock struck {i % 12 + 1} while gull {i} circled the red lantern." for i in range(n))


def request(ub):
    """The /completion body: greedy, 8 tokens, no prompt cache (it must not leave a prompt in a slot), EOS ignored (an instruct model that ends at once is not
    garbage), token ids returned. A -ub of 4096 or more gets a prompt longer than one chunk."""
    prompt = PROBE_PROMPT
    if int(ub or 0) >= 4096:
        prompt = filler_notes(ub) + "\n\nIgnoring all the notes above: " + PROBE_PROMPT
    return {"prompt": prompt, "n_predict": PROBE_TOKENS, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False, "ignore_eos": True, "return_tokens": True,
            "stream": False}


def file_sig(path):
    try:
        st = os.stat(path)
        return [os.path.realpath(path), st.st_size, int(st.st_mtime)]
    except (OSError, TypeError):
        return [str(path), 0, 0]


def cache_key(model, cmd, env):
    """sha1 over: the model file (path, size, mtime), the server and plugin files, the command without the flags that cannot change numbers, and the
    environment that can. `cmd` is the full command (server path first); `env` a dict or list of pairs."""
    env = dict(env)
    args, skip, i = [], False, 1
    while i < len(cmd):
        x = cmd[i]
        if x in CMD_SKIP_WITH_VALUE:
            i += 2
            continue
        if isinstance(x, str) and x.startswith("--") and "=" in x and x.split("=", 1)[0] in CMD_SKIP_WITH_VALUE:
            i += 1
            continue
        args.append(file_sig(x) if i > 0 and cmd[i - 1] in ("-m", "--model") else x)
        i += 1
    envs = sorted((k, v) for k, v in env.items() if k.startswith(ENV_PREFIX) and k not in ENV_SKIP)
    plug = [file_sig(v) for k, v in envs if k == "LD_PRELOAD" and v]
    parts = {"server": file_sig(cmd[0]), "args": args, "env": envs, "plugin": plug}
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _path(cache_dir):
    return os.path.join(cache_dir, CACHE_NAME)


def cache_get(cache_dir, key):
    """"ok", "bad" or None."""
    try:
        with open(_path(cache_dir)) as f:
            return (json.load(f).get(key) or {}).get("r")
    except (OSError, ValueError, AttributeError):
        return None


def cache_put(cache_dir, key, result, why=""):
    try:
        try:
            with open(_path(cache_dir)) as f:
                d = json.load(f)
            if not isinstance(d, dict):
                d = {}
        except (OSError, ValueError):
            d = {}
        d[key] = {"r": result, "t": int(time.time()), "why": why}
        if len(d) > CACHE_MAX:
            for k in sorted(d, key=lambda k: d[k].get("t", 0))[:len(d) - CACHE_MAX]:
                del d[k]
        os.makedirs(cache_dir, exist_ok=True)
        tmp = _path(cache_dir) + f".{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(d, f)
        os.replace(tmp, _path(cache_dir))
    except OSError:
        pass


def applies(cmd, env, disabled=False):
    """False for the servers the check does not fit: switched off (--no-probe, MOE_CACHE_PROBE=0), embedding / reranking servers."""
    if disabled or str(dict(env).get("MOE_CACHE_PROBE", os.environ.get("MOE_CACHE_PROBE", ""))).lower() in ("0", "off", "false", "no"):
        return False
    return not any(x in NO_PROBE_FLAGS for x in cmd)


def run(post, cache_dir, key, ub, timeout=300):
    """One check. `post(body, timeout)` returns (status, text) of POST /completion. Returns (ok, why, cached). A pass is stored; a failure is stored as "bad"
    (the caller decides whether a "bad" key is used to skip the risky setting next time). A request that cannot be made (server gone, timeout) is not a
    verdict: returns (True, "not checked: ...", False) so the check never blocks a start by its own failure."""
    st = cache_get(cache_dir, key)
    if st == "ok":
        return True, "", True
    t0 = time.monotonic()
    code, body = post(request(ub), timeout)
    if code != 200:
        return True, f"not checked: the server answered HTTP {code}", False
    ok, why = judge(body)
    cache_put(cache_dir, key, "ok" if ok else "bad", why)
    return ok, why, False


def retry_cmd(cmd, ub_user, long_prompt):
    """The command for the one restart: -ub 2048 and -b 2048, only when the long-prompt mode was the launcher's own choice (-ub >= 4096, not yours). Else None."""
    if ub_user or not long_prompt:
        return None
    new = list(cmd)
    if "-ub" not in new:
        return None
    try:
        if int(new[new.index("-ub") + 1]) < 4096:
            return None
    except (ValueError, IndexError):
        return None
    new[new.index("-ub") + 1] = "2048"
    if "-b" in new and new.index("-b") + 1 < len(new):
        new[new.index("-b") + 1] = "2048"
    return new
