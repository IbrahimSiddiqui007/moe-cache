#!/usr/bin/env python3
"""ENGINE-1617 (issue 4, owner 2026-12-21: "ensure it doesn't happen again"): the start check.

After llama-server answers /health, ONE greedy 8-token raw /completion request with the server's real settings: a count "1, 2, ... 40," (about 100 tokens, above the plugin's
block threshold) that must continue with 41. "garbage" = empty, or one token / word repeated 8 times; "wrong" = a normal-looking answer that is not the count. A wrong or
garbage answer is never acted on alone: when the long-prompt mode (-ub 4096) was the launcher's own choice the server restarts once at -ub 2048 and the answers are compared
(right at 2048 = the mode is broken on this file: stay at 2048, remembered; the same wrong answer at both = the model's own answer: pass; garbage at both = stop, exit 3).
With your own -ub or --exact there is nothing safe to compare with: garbage stops the start, a plain wrong answer is only a note. A pass is cached per (model file and all shards,
server and plugin build, the settings and environment that change numbers), so a repeated start sends no request. Pure functions here; the wiring is in moe_cache.py
(run_child_once's ready check, _run_child's restart, start_check_config). No model is needed to test it: tests/start_check_test.py."""
import hashlib, json, os, time

PROBE_TOKENS = 8
# a nearly forced continuation (review H1): garbage logits break it from the first token, whatever shape the garbage takes (repetition, or the short
# incoherent "log log log log.:" of issue 4). About 100+ tokens, so a batch of 64 or more reaches the plugin's long-prompt GPU block (review H2).
PROBE_PROMPT = "Continue the count.\n" + ", ".join(str(i) for i in range(1, 41)) + ","
PROBE_EXPECT = "41"
CACHE_MAX = 400
CACHE_NAME = "start-check.json"
# environment that changes where things run or how they are computed; sizes that vary with the free RAM (and so would defeat the cache) are left out
ENV_SKIP = {"MOE_CACHE_PROFILE", "MOE_CACHE_GGUF", "MOE_CACHE_RAM_GIB", "MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_AVAIL_KEEP_GIB", "MOE_CACHE_HOST_RESERVE_MIB",
            "MOE_CACHE_SIZE_GIB", "MOE_CACHE_EXEC_ECORES", "LLAMA_ARG_CORS_ORIGINS"}
ENV_PREFIX = ("MOE_CACHE_", "GGML_", "LLAMA_ARG_", "LD_PRELOAD", "LD_LIBRARY_PATH", "CUDA_", "HIP_", "ROCR_", "VK_")
CMD_SKIP_WITH_VALUE = {"--port", "--host", "--cache-ram", "-C", "--cpu-mask", "--cpu-strict", "--alias", "--api-key", "--slot-save-path", "-t", "--threads",
                       "--threads-http", "--cors-origins", "--timeout"}
NO_PROBE_FLAGS = {"--embedding", "--embeddings", "--rerank", "--reranking"}


def _periodic(seq, max_period):
    """True when the whole sequence is one short block repeated (period 1..max_period, at least 2 full blocks): a b a b, a b c a b c a."""
    n = len(seq)
    return any(n >= 2 * p and all(seq[i] == seq[i + p] for i in range(n - p)) for p in range(1, max_period + 1))


def looping(text, tokens=None):
    """ENGINE-1617 L3: a loop, not just one repeated word: PROBE_TOKENS or more words (or token ids) that use at most 2 distinct ones ("log log log log.:" shape,
    "41 41 41 41 41 41 41 41"). A real count ("41, 42, 43, 44,") never does."""
    words = (text or "").split()
    if len(words) >= PROBE_TOKENS and len(set(words)) <= 2:
        return True
    if isinstance(tokens, list) and len(tokens) >= PROBE_TOKENS:
        ids = [json.dumps(t) for t in tokens]
        if len(set(ids)) <= 2 or _periodic(ids, len(ids) // 2):      # review L-a: up to half the answer, so a digit-split " 41, 42, 41, 42," (period 8 in 16 ids) is caught
            return True      # ENGINE-1617c review L4: " 41, 42, 41, 42," is 3 distinct ids but the same 4 ids twice
    return len(words) >= 6 and _periodic(words, len(words) // 2)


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
    if looping(text, toks):
        return False, f"a loop of {len(words)} words ({text.strip()[:40]!r})"
    return True, ""


def analyze(body):
    """(kind, why, text): kind "ok" (the continuation holds 41), "garbage" (empty / one token repeated / no answer: certainly broken), or "wrong" (a normal-looking
    answer that is not the count: the model's own quirk, or garbage of a shape judge() cannot name; it is compared with the safe setting before anything is done)."""
    ok, why = judge(body)
    try:
        d = json.loads(body) if isinstance(body, (str, bytes)) else body
        text = d.get("content") if isinstance(d, dict) else None
    except ValueError:
        text = None
    text = text if isinstance(text, str) else ""
    if not ok:
        return "garbage", why, text
    if PROBE_EXPECT in text:
        return "ok", "", text
    return "wrong", f"an answer that does not continue the count ({text.strip()[:40]!r})", text


def filler_notes(ub):
    """Enough numbered lines for more than `ub` tokens (about 24 tokens each, laptop count 12-21: 230 lines = 5.6k tokens) so the long-prompt chunk path runs."""
    n = (int(ub) + 240) // 24 + 1
    return " ".join(f"Note {i}: the harbor clock struck {i % 12 + 1} while gull {i} circled the red lantern." for i in range(n))


def request(ub=None, long_chunk=False):
    """The /completion body: greedy, 8 tokens, no prompt cache (it must not leave a prompt in a slot), EOS ignored (an instruct model that ends at once is not
    garbage), token ids returned, raw prompt (no chat template, so no <think>). The probe prompt is about 155 tokens (above the plugin's 32 / 64 token block
    threshold); long_chunk=True (tools/long_prompt_ub_check.py only) makes it longer than one -ub chunk."""
    prompt = PROBE_PROMPT
    if long_chunk and int(ub or 0) >= 512:
        prompt = filler_notes(int(ub)) + "\n\nIgnoring all the notes above: " + PROBE_PROMPT
    return {"prompt": prompt, "n_predict": PROBE_TOKENS, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False, "ignore_eos": True, "return_tokens": True,
            "stream": False}


def file_sig(path):
    try:
        st = os.stat(path)
        return [os.path.realpath(path), st.st_size, int(st.st_mtime)]
    except (OSError, TypeError):
        return [str(path), 0, 0]


def shard_sigs(model):
    """(size, mtime) of every other shard of a split model (name-0000N-of-0000M.gguf), so a changed second shard changes the key."""
    import glob, re
    m = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", str(model))
    if not m:
        return []
    return [file_sig(f) for f in sorted(glob.glob(glob.escape(m.group(1)) + "-?????-of-" + m.group(2) + ".gguf"))]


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
    plug = [file_sig(p) for k, v in envs if k in ("LD_PRELOAD", "GGML_BACKEND_PATH", "MOE_CACHE_LIB") and v
            for p in (v.split(":") if k == "LD_PRELOAD" else [v]) if p]      # ENGINE-1863 round 3: LD_PRELOAD is a list (plugin:exit library); each file is signed
    parts = {"server": file_sig(cmd[0]), "args": args, "env": envs, "plugin": plug, "shards": shard_sigs(model)}
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _path(cache_dir):
    return os.path.join(cache_dir, CACHE_NAME)


def cache_get(cache_dir, key):
    """"ok", "bad", "indeterminate" (the check could not tell: a wrong answer with nothing safe to compare with, or wrong at both settings; NOT a pass) or None."""
    try:
        with open(_path(cache_dir), encoding="utf-8") as f:
            return (json.load(f).get(key) or {}).get("r")
    except (OSError, ValueError, AttributeError):
        return None


def cache_put(cache_dir, key, result, why=""):
    try:
        try:
            with open(_path(cache_dir), encoding="utf-8") as f:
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
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, _path(cache_dir))
    except OSError:
        pass


def applies(cmd, env, disabled=False):
    """False for the servers the check does not fit: switched off (--no-probe, MOE_CACHE_PROBE=0), embedding / reranking servers."""
    for name in ("MOE_CACHE_START_CHECK", "MOE_CACHE_PROBE"):
        if disabled or str(dict(env).get(name, os.environ.get(name, ""))).lower() in ("0", "off", "false", "no"):
            return False
    return not any(x in NO_PROBE_FLAGS for x in cmd)


def run_full(post, cache_dir, key, ub, timeout=300, long_chunk=False):
    """One check. `post(body, timeout)` returns (status, text) of POST /completion. Returns (kind, why, cached, text), kind "ok" / "garbage" / "wrong" (analyze) or
    "unchecked" (the request could not be made: server gone, HTTP error: never a verdict, the check never blocks a start by its own failure). "ok" is stored; the
    "garbage" is stored "bad"; "wrong" is NOT stored here (the caller decides after it has compared, so an interrupted restart leaves nothing behind). A stored
    "indeterminate" skips the request and is reported as "indeterminate" (a pass that claims nothing). long_chunk: the probe prompt is longer than one -ub chunk."""
    c = cache_get(cache_dir, key)
    if c == "ok":
        return "ok", "", True, ""
    if c == "indeterminate":
        return "indeterminate", "", True, ""
    code, body = post(request(ub, long_chunk), timeout)
    if code != 200:
        return "unchecked", f"not checked: the server answered HTTP {code}", False, ""
    kind, why, text = analyze(body)
    if kind in ("ok", "garbage"):
        cache_put(cache_dir, key, "ok" if kind == "ok" else "bad", why)
    return kind, why, False, text


def run(post, cache_dir, key, ub, timeout=300):
    """run_full as (ok, why, cached): ok False only for "garbage" and "wrong"; "unchecked" passes with its note."""
    kind, why, cached, _t = run_full(post, cache_dir, key, ub, timeout)
    return kind in ("ok", "unchecked", "indeterminate"), why if kind not in ("ok", "indeterminate") else "", cached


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
