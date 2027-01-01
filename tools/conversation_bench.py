#!/usr/bin/env python3
"""conversation_bench.py: a REAL multi-turn conversation against a running llama-server, filled up to a context limit such as 65,536 tokens.

Single prompts and 8k contexts do not show what a user sees in a long coding or agent session: there the model reads a growing history, turn after turn, and
most of the history is reused from the server's prompt cache while every new paste still has to be read. This tool plays such a session: a fixed,
seeded script of user turns (small follow-ups, code pastes, tool-output-like logs, a few big pastes), each sent with the whole history so far
(cache_prompt on, temperature 0, a fixed max_tokens), the model's answer appended, until the next turn would not fit into the context.

  run       one conversation against one server       python3 tools/conversation_bench.py run --url http://127.0.0.1:8080 --arm njae --ctx 65536 --out run1.json
  ab        stock and plugin servers that are both up   ... ab --stock-url U1 --plugin-url U2 --ctx 65536 --out-dir DIR      (order stock, plugin, plugin, stock)
  assemble  run files (in the order they were run) -> ONE bench record (docs/reference/bench-record.schema.json) and the readable tables
  table     print the tables of a run file or a record

Per turn: tokens added, depth before and after, prompt and decode tok/s (the server's own timings), tokens reused from the cache, time to first token, and
the plugin's hits_dec / misses_dec of that turn when --stats-pid and --stats-log are given (the plugin must run with NJAE_STATS_SIGNAL=1; its
stderr goes to the log). Per depth band (a quarter of the context each): the same, summed over the turns that start in that band.
A value the server did not give is null in the run file and "not recorded" in the record; nothing is guessed. Standard library only. Docs: docs/reference/conversation-bench.md."""
import argparse, datetime, hashlib, http.client, json, os, random, re, signal, statistics, subprocess, sys, time, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, HERE)
from drafting_probe import drafting_block, server_spec_types  # noqa: E402  (TOOLS-1614: shared with agent_bench)

CHARS_PER_TOKEN = 3.0       # deliberately low: a turn is judged too big a little early, never too late
MARGIN = 48                 # tokens of slack for the chat template around a turn
CPT_MARGIN = 1.03           # TEST-905: without /tokenize the sizes follow the characters per token seen so far, plus this 3 % margin
MIN_PROMPT_N = 64           # a turn that read fewer new tokens does not enter the prompt-speed mean (timer noise)
MIN_PREDICTED_N = 16        # the same for decode speed
# TEST-1184: decode tok/s of a run or band is sum(predicted_n - 1) / sum(predicted_ms) over its turns of >= MIN_PREDICTED_N tokens, the same basis as the
# server's own per-turn predicted_per_second (the first token comes out of the prompt pass, so predicted_ms holds n - 1 decode steps). Records before this
# change used sum(predicted_n) / sum(predicted_ms): about 1 % higher at 100-token answers, up to 3 % at 32; decode_tps_incl_first keeps that figure.
DECODE_BASIS = "(predicted_n - 1) / predicted_ms over turns of >= %d tokens (the server's per-turn basis)" % MIN_PREDICTED_N     # TEST-1184
SYSTEM = "You are a careful coding assistant working in the user's repository. Answer briefly."
# TEST-699 fix (2026-11-07): with the old settings (thinking on, 128 tokens) the thinking block used the answer length and, from about turn 11, the model copied its own
# earlier 1-2 token replies, so the deep turns decoded a handful of tokens. The command line now asks for a visible answer: thinking off, 256 tokens, and every user
# message ends with ANSWER_HINT. --legacy brings the old behaviour back (comparable with the v0.3.7 records).
ANSWER_HINT = "\n\n(Please answer in at least three full sentences.)"
NEUTRAL_SYSTEM = "You are a careful coding assistant working in the user's repository."
MIN_MEDIAN_ANSWER = 24          # median answer tokens below this: the run carries a warning (a conversation of one-word answers measures nothing about decode)
SHORT_ANSWER = 8                # an answer of fewer tokens than this counts as short

# ---------------------------------------------------------------- the fixed script

_WORDS = ["cache", "expert", "layer", "router", "buffer", "token", "slot", "queue", "worker", "index", "block", "shard", "frame", "probe", "ledger", "window"]
_VERBS = ["load", "merge", "split", "flush", "scan", "pack", "route", "score", "trim", "fetch", "match", "write", "parse", "check", "apply"]
_FOLLOW = ["Why does {a} return early here?", "Can you rename {a} to {b} and keep the behaviour?", "What breaks if {a} is called twice?",
           "Is there an off-by-one in {a}?", "Add a short docstring to {a}.", "Could {a} be made faster without changing the result?",
           "Explain the difference between {a} and {b} in two sentences.", "Write a test for {a}.", "Does {a} need a lock?", "Thanks. Now look at {b}."]


def _ident(rng):
    return rng.choice(_VERBS) + "_" + rng.choice(_WORDS) + (("_" + rng.choice(_WORDS)) if rng.random() < 0.4 else "")


def make_code(rng, lines):
    out, name = [], _ident(rng)
    out.append(f"def {name}(state, {rng.choice(_WORDS)}, limit={rng.randint(2, 512)}):")
    for _ in range(max(1, lines - 2)):
        a, b = rng.choice(_WORDS), rng.choice(_WORDS)
        t = rng.random()
        if t < 0.30:
            out.append(f"    {a}_{rng.randint(0, 99)} = state.{_ident(rng)}({b}, {rng.randint(0, 4096)})")
        elif t < 0.55:
            out.append(f"    if {a} > {rng.randint(1, 9999)} and not state.{b}:")
            out.append(f"        raise ValueError(\"{a} {b} out of range at step {rng.randint(0, 999)}\")")
        elif t < 0.80:
            out.append(f"    for i in range({rng.randint(2, 64)}):")
            out.append(f"        {a}[i] = ({a}[i] * {rng.randint(2, 31)} + {rng.randint(0, 255)}) % {rng.randint(97, 65521)}")
        else:
            out.append(f"    # {rng.choice(_VERBS)} the {a} before the {b} is {rng.choice(_VERBS)}ed")
    out.append(f"    return {rng.choice(_WORDS)}")
    return "\n".join(out)


def make_log(rng, lines):
    out = []
    for i in range(lines):
        lvl = rng.choice(["INFO", "INFO", "INFO", "WARN", "DEBUG", "ERROR"])
        out.append(f"2026-11-04 12:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}.{rng.randint(0, 999):03d} {lvl} {_ident(rng)}: "
                   f"{rng.choice(_WORDS)}={rng.randint(0, 99999)} {rng.choice(_WORDS)}={rng.random():.4f} took {rng.randint(1, 900)} ms")
    return "\n".join(out)


def make_turn(seed, index, attempt=0):
    """The user message number `index`: deterministic from (seed, index). attempt > 0 gives a small follow-up (used when the planned turn does not fit)."""
    rng = random.Random(seed * 1000003 + index * 101 + attempt * 7)
    r = 3.0 if attempt else rng.random()
    a, b = _ident(rng), _ident(rng)
    if r < 0.45 or attempt:
        kind, text = "followup", rng.choice(_FOLLOW).format(a=a, b=b)
        if attempt:
            text = text[:120]
    elif r < 0.75:
        kind = "code"
        text = f"Here is `{a}` from `{b}.py`. Please review it:\n\n```python\n{make_code(rng, rng.randint(30, 140))}\n```"
    elif r < 0.90:
        kind = "tool_output"
        text = f"Output of the last run of `{a}`:\n\n```\n{make_log(rng, rng.randint(15, 90))}\n```\nWhat stands out?"
    else:
        kind = "big_paste"
        text = f"I pasted three files, `{a}.py`, `{b}.py` and the log:\n\n```python\n{make_code(rng, rng.randint(150, 260))}\n```\n\n```python\n" \
               f"{make_code(rng, rng.randint(150, 260))}\n```\n\n```\n{make_log(rng, rng.randint(60, 150))}\n```\nSummarise the problem."
    return {"index": index, "kind": kind, "text": text}


def load_script(path):
    """--script FILE: a JSON list of user messages (strings) played in order instead of the seeded script."""
    data = json.load(open(path, encoding="utf-8-sig"))
    return [{"index": i, "kind": "script", "text": t if isinstance(t, str) else t.get("text", "")} for i, t in enumerate(data)]


# ---------------------------------------------------------------- the server side

def _conn(url, timeout):
    u = urllib.parse.urlparse(url)
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout), u.path.rstrip("/")


def template_effort_info(url, api_key, timeout=10):
    """INKLING-1250: (reads_effort, levels) from /props: reads_effort is True when the chat template text reads reasoning_effort and not enable_thinking (Inkling 2:
    enable_thinking is ignored and the effort defaults to 0.9, so "thinking off" never was off); levels = chat_template_caps.reasoning_effort_levels, the words the
    template accepts (llama-server fills it). Any failure -> (False, [])."""
    try:
        c, base = _conn(url, timeout)
        c.request("GET", base + "/props", headers={"Authorization": "Bearer " + api_key} if api_key else {})
        r = c.getresponse(); body = r.read(); c.close()
        j = json.loads(body)
        t = j.get("chat_template") or ""
        lv = (j.get("chat_template_caps") or {}).get("reasoning_effort_levels") or []
        # INKLING-THINK: the launcher's copy of Inkling's template reads enable_thinking too (its own block), and still reads reasoning_effort: send both
        return ("reasoning_effort" in t and ("enable_thinking" not in t or "moe-cache INKLING-THINK" in t)), [str(x) for x in lv]
    except Exception:
        return False, []


def template_known(url, api_key, timeout=10):
    """True when /props gives a chat template (thinking off can then be checked against it)."""
    try:
        c, base = _conn(url, timeout)
        c.request("GET", base + "/props", headers={"Authorization": "Bearer " + api_key} if api_key else {})
        r = c.getresponse(); body = r.read(); c.close()
        return bool(json.loads(body).get("chat_template"))
    except Exception:
        return False


def effort_value(v):
    """--reasoning-effort text -> what goes in chat_template_kwargs: a number if it is one ("0", "0.2"), else the word ("none", "low")."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"--reasoning-effort {v!r} is not a usable number")
    return f


def server_ctx(url, api_key, timeout=10):
    """n_ctx from /props, or None."""
    try:
        c, base = _conn(url, timeout)
        c.request("GET", base + "/props", headers={"Authorization": "Bearer " + api_key} if api_key else {})
        r = c.getresponse(); body = r.read(); c.close()
        j = json.loads(body)
        return int((j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx") or 0) or None
    except Exception:
        return None


def count_tokens(url, api_key, text, timeout=30):
    """The server's own token count of `text` (POST /tokenize); None when the server has no such endpoint or does not answer. The turn planning uses it instead of a
    characters-per-token guess: code and logs are much denser than 3 characters per token, and with 256-token answers the guess let a request run over the context."""
    try:
        c, base = _conn(url, timeout)
        hdr = {"Content-Type": "application/json"}
        if api_key:
            hdr["Authorization"] = "Bearer " + api_key
        c.request("POST", base + "/tokenize", body=json.dumps({"content": text, "add_special": False}).encode(), headers=hdr)
        r = c.getresponse()
        data = r.read()
        c.close()
        if r.status != 200:
            return None
        toks = json.loads(data).get("tokens")
        return len(toks) if isinstance(toks, list) else None
    except Exception:
        return None


def _error_text(e):
    """The message of a server error object ({"message": ...}) or the value itself, at most 300 characters."""
    return (str(e.get("message") or e) if isinstance(e, dict) else str(e))[:300]


def _event_error(raw):
    """CACHE-2039 (critic 97332965 1): the error of a JSON object line or body with an "error" key, else None."""
    if b"error" not in raw.lower():
        return None
    try:
        j = json.loads(raw)
    except ValueError:
        return None
    return _error_text(j["error"]) if isinstance(j, dict) and j.get("error") else None


def is_context_error(err):
    """True for the server's refusal (HTTP 400, or the same message streamed after HTTP 200: CACHE-2039) of a request that does not fit the context (llama.cpp: HTTP 400 'the request (N tokens) exceeds the available context size (M tokens)')."""
    e = str(err or "").lower()
    return ("400" in e or e.startswith("stream error")) and ("exceeds the available context" in e or "exceed_context_size" in e or "exceeds the context" in e or "context size" in e)


# INKLING-THINK (critic d061ace4): a server whose parser does not split the thinking off returns it inside content; these marks in the visible answer show it
REASONING_MARKS = ("<think>", "</think>", "<|content_thinking|>", "<|channel|>analysis", "[THINK]", "[/THINK]", "<|begin_of_thought|>", "<seed:think>")


def reasoning_in_text(text):
    """The first thinking mark found inside a visible answer, or None."""
    return next((m for m in REASONING_MARKS if m in (text or "")), None)


def chat(url, body, api_key, timeout):
    """One streamed chat request -> dict: text, reasoning (chars), ttft_s, wall_s, timings, usage, status, error."""
    res = {"text": "", "finish_reason": None, "reasoning_chars": 0, "ttft_s": None, "wall_s": None, "timings": None, "usage": None, "status": None, "error": None}
    c, base = _conn(url, timeout)
    hdr = {"Content-Type": "application/json"}
    if api_key:
        hdr["Authorization"] = "Bearer " + api_key
    t0 = time.perf_counter()
    try:
        c.request("POST", base + "/v1/chat/completions", body=json.dumps(body).encode(), headers=hdr)
        r = c.getresponse()
        res["status"] = r.status
        if r.status != 200:
            res["error"] = f"HTTP {r.status}: {r.read(400).decode('utf-8', 'replace')}"
        else:
            saw_data, other = False, []
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                if not line.startswith(b"data:"):
                    # CACHE-2039 (critic 97332965 1): a bare error line (no "data:"), or a 200 body that is not a stream at all, is an error, never an empty answer
                    if sum(len(x) for x in other) < 65536:
                        other.append(line)
                    e = _event_error(line)
                    if e:
                        res["error"] = "stream error: " + e
                        break
                    continue
                saw_data = True
                d = line[5:].strip()
                if d == b"[DONE]":
                    continue
                try:
                    j = json.loads(d)
                except ValueError:
                    if b"error" in d.lower():        # critic 97332965 2: a truncated or malformed error event
                        res["error"] = "stream error: unparsed event: " + d[:200].decode("utf-8", "replace")
                        break
                    continue
                if not isinstance(j, dict):
                    continue
                if j.get("error"):          # CACHE-2039 (rule 8, PC 01-01 c1834c arm G): llama-server streams a mid-request failure ("Compute error.", a GPU device lost)
                    res["error"] = "stream error: " + _error_text(j["error"])      # as an error event after HTTP 200; it was dropped, so failed turns read as empty answers
                    break
                for ch in j.get("choices") or []:
                    dl = ch.get("delta") or {}
                    if ch.get("finish_reason"):
                        res["finish_reason"] = ch["finish_reason"]
                    if dl.get("content"):
                        res["text"] += dl["content"]
                    if dl.get("reasoning_content"):
                        res["reasoning_chars"] += len(dl["reasoning_content"])
                    if res["ttft_s"] is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("tool_calls")):
                        res["ttft_s"] = time.perf_counter() - t0
                if j.get("timings"):
                    res["timings"] = j["timings"]
                if j.get("usage"):
                    res["usage"] = j["usage"]
            if not saw_data and not res["error"] and other:
                body = b"\n".join(other)
                e = _event_error(body)
                if e or b"error" in body.lower():
                    res["error"] = "stream error: " + (e or "not a stream: " + body[:200].decode("utf-8", "replace"))
    except Exception as ex:
        res["error"] = f"{type(ex).__name__}: {ex}"
    res["wall_s"] = time.perf_counter() - t0
    c.close()
    return res


class Stats:
    """The plugin's own counters (hits_dec / misses_dec ...). The plugin runs with NJAE_STATS_SIGNAL=1 and prints one `moe-cache-stats {json}` line on
    request: Linux SIGUSR1 to llama-server's pid, Windows the named event Local\\moe-cache-stats-<pid>; its stderr is the log file."""
    def __init__(self, pid, log):
        self.pid, self.log = int(pid), log

    def lines(self):
        try:
            with open(self.log, "rb") as f:
                f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 400000))
                data = f.read().decode("utf-8", "replace")
        except OSError:
            return []
        return [l for l in data.splitlines() if "moe-cache-stats " in l]

    def ask(self):
        try:
            if os.name == "nt":
                import ctypes
                k = ctypes.windll.kernel32
                h = k.OpenEventW(0x0002, False, f"Local\\moe-cache-stats-{self.pid}")
                if not h:
                    return False
                k.SetEvent(h); k.CloseHandle(h)
            else:
                os.kill(self.pid, signal.SIGUSR1)
            return True
        except Exception:
            return False

    def snapshot(self, wait=4.0):
        n = len(self.lines())
        if not self.ask():
            return None
        t0 = time.time()
        while time.time() - t0 < wait:
            ls = self.lines()
            if len(ls) > n:
                try:
                    return json.loads(ls[-1].split("moe-cache-stats ", 1)[1])
                except ValueError:
                    return None
            time.sleep(0.1)
        return None


def proc_read_bytes(pid):
    """Bytes the process read so far, or None. Linux: /proc/<pid>/io read_bytes (storage reads, mmap page-ins included). Windows: ReadTransferCount of
    GetProcessIoCounters (explicit ReadFile reads only: memory-mapped page-ins are NOT in it, so for a server started with --load-mode mmap it is a lower bound)."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            class IOC(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.OpenProcess.restype = wintypes.HANDLE
            h = k.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                c = IOC()
                return int(c.ReadTransferCount) if k.GetProcessIoCounters(h, ctypes.byref(c)) else None
            finally:
                k.CloseHandle(h)
        except Exception:
            return None
    try:
        with open(f"/proc/{int(pid)}/io", encoding="utf-8") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def parse_drive_raw(text):
    """The cumulative Disk Read Bytes of one drive from `Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk ... | Select -Expand DiskReadBytesPersec` text:
    the first whole number in it, or None."""
    m = re.search(r"^\s*(\d+)\s*$", text or "", re.M)
    return int(m.group(1)) if m else None


def drive_read_bytes(letter):
    """Windows only: bytes ever read from the physical disk that holds drive `letter` (the raw cumulative counter behind 'PhysicalDisk\\Disk Read Bytes/sec'; the
    whole drive, other programs included, memory-mapped page-ins included). None elsewhere or when the counter cannot be read."""
    if os.name != "nt" or not letter or not re.fullmatch(r"[A-Za-z]", letter):
        return None
    ps = ("(Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk | Where-Object { $_.Name -like '* %s:' } | Select-Object -First 1).DiskReadBytesPersec" % letter.upper())
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_drive_raw(out)


def model_drive(cmd):
    """Drive letter of the -m path in a Windows llama-server command line, or None."""
    m = re.search(r'(?:^|\s)(?:-m|--model)[\s=]+"?([A-Za-z]):[\\/]', cmd or "")
    return m.group(1).upper() if m else None


def disk_read_facts(plugin_gb, nt, io0, io1, dr0, dr1, drive):
    """Separate logical expert loads, process I/O and whole-device measurements."""
    out = {}
    if io0 is not None and io1 is not None and io1 >= io0:
        out["disk_read_process_gb"] = round((io1 - io0) / 1e9, 2)
        out["disk_read_process_source"] = ("/proc/<pid>/io read_bytes of llama-server over the run" if not nt else
                                           "Windows ReadTransferCount of llama-server over the run (explicit reads only; memory-mapped page-ins are not counted: a lower bound with --load-mode mmap)")
    if plugin_gb:
        out["logical_expert_gb"] = round(sum(plugin_gb), 2)
    if not nt and "disk_read_process_gb" in out:
        out["disk_read_gb"], out["disk_read_source"] = out["disk_read_process_gb"], out["disk_read_process_source"]
    elif dr0 is not None and dr1 is not None and dr1 >= dr0:
        out["disk_read_gb"] = round((dr1 - dr0) / 1e9, 2)
        out["disk_read_source"] = f"Windows PhysicalDisk raw Disk Read Bytes of the model's drive {drive}: over the run, whole drive (other programs and mapped page-ins included)"
    return out


def delta(s0, s1, key):
    if s0 is None or s1 is None or key not in s0 or key not in s1:
        return None
    return s1[key] - s0[key]

def delta_at(s0, s1, key, i):
    """delta of item i of a list counter (the plugin's "dgap"); None when either line lacks it"""
    try:
        return s1[key][i] - s0[key][i]
    except (TypeError, KeyError, IndexError):
        return None

def token_ids(url, api_key, text, timeout=60):
    """The server's own token ids of `text` (POST /tokenize); None when the server cannot give them."""
    try:
        c, base = _conn(url, timeout)
        hdr = {"Content-Type": "application/json"}
        if api_key:
            hdr["Authorization"] = "Bearer " + api_key
        c.request("POST", base + "/tokenize", body=json.dumps({"content": text, "add_special": False}).encode(), headers=hdr)
        r = c.getresponse()
        data = r.read()
        c.close()
        if r.status != 200:
            return None
        toks = json.loads(data).get("tokens")
        return toks if isinstance(toks, list) else None
    except Exception:
        return None


def answer_agreement(own_ids, ref_ids):
    """Same-history agreement of two answers as token id lists (KV27B-2): how many tokens agree before the first difference, and the share of the reference
    covered by matching blocks (difflib ratio). Both greedy at temperature 0 on the same prompt, so a difference is the cache type changing the pick."""
    import difflib
    k = 0
    for x, y in zip(own_ids, ref_ids):
        if x != y:
            break
        k += 1
    sm = difflib.SequenceMatcher(None, own_ids, ref_ids, autojunk=False)
    return {"own_tokens": len(own_ids), "ref_tokens": len(ref_ids), "common_prefix_tokens": k,
            "prefix_share": round(k / max(1, len(ref_ids)), 4), "match_ratio": round(sm.ratio(), 4), "identical": own_ids == ref_ids}


def template_sha(url, api_key=""):
    """sha256 of the server's chat template (/props chat_template), or None when the server does not give it."""
    try:
        c, base = _conn(url, 10)
        c.request("GET", base + "/props", headers={"Authorization": "Bearer " + api_key} if api_key else {})
        r = c.getresponse(); body = r.read(); c.close()
        tpl = json.loads(body).get("chat_template")
        return hashlib.sha256(tpl.encode("utf-8")).hexdigest() if isinstance(tpl, str) and tpl else None
    except Exception:
        return None


def cache_prompt_of(runs):
    """TEST-1184 N2: 'on', 'OFF (every turn re-reads the history)' or 'mixed (see runs[].cache_prompt)', from every run (a run file older than the option was made with it on)."""
    vs = {bool(r.get("cache_prompt", True)) for r in runs}
    return "mixed (see runs[].cache_prompt)" if len(vs) > 1 else ("on" if vs.pop() else "OFF (every turn re-reads the history)")


def decode_warnings(run):
    """TEST-1184 N1: the warnings that qualify the run's decode figure (a depth band with no decode turn, decode only from the shallow turns), for the record."""
    return [w for w in (run.get("answer_stats") or {}).get("warnings") or [] if w.startswith("band ") or w.startswith("decode tok/s comes from")]


def temp_of(runs):
    """The sampling temperature the runs had (critic b16e4ae9: it was written as 0 whatever --temperature said); 'mixed' when they differ."""
    if not runs or any(r.get("temperature") is None for r in runs):
        return "not recorded"           # an older run file: never invented as 0 (critic c355c01f low)
    ts = {float(r["temperature"]) for r in runs}
    return ts.pop() if len(ts) == 1 else "mixed"


def sampler_of(runs):
    t = temp_of(runs)
    if t == "not recorded":
        return "sampler not recorded (older run file)"
    return "greedy (temperature 0)" if t == 0.0 else ("MIXED temperatures across runs" if t == "mixed" else f"sampled at temperature {t:g}")


def load_answers(path):
    """--force-answers FILE: the JSON a --save-answers run wrote ({"answers": [text or null per turn], ...}); returns the list of answer texts."""
    return load_answers_file(path)["answers"]


# What a forced run must share with the reference run, or its prompts are not the reference's (critic 7d636f2a med 3)
FORCE_SAME = ("ctx", "max_tokens", "seed", "temperature", "no_think", "answer_hint", "system_sha256", "hint_sha256", "script_sha256", "ignore_eos",
              "ignore_eos_from_depth", "empty_marker", "model", "reasoning_effort_sent", "template_sha256", "cache_prompt")      # critic b16e4ae9: the request outside the messages too; TEST-1184 N2: cache_prompt
# the stop reasons of a run that ended normally; any other (an error) leaves the answers file marked incomplete, so it can never force a run (critic b16e4ae9 high 3)
CLEAN_STOPS = ("max turns reached", "context full", "script ended", "reference answers ended")


def load_answers_file(path):
    """The whole --save-answers file: answers, the reference's settings (FORCE_SAME), its turn picks (attempts), its depth after each turn, the sha256 of
    every request it sent, and whether the run ended (complete)."""
    with open(path, encoding="utf-8-sig") as f:
        j = json.load(f)
    a = j.get("answers") if isinstance(j, dict) else None
    if not isinstance(a, list) or not all(x is None or isinstance(x, str) for x in a):
        raise ValueError(f"{path}: not an answers file (needs a JSON object with an 'answers' list of strings)")
    return j


def check_reference(ref, mine, path):
    """Refuse a reference that cannot give this run the same prompts: written by an older bench (no picks or request hashes), not finished, or run with
    other settings."""
    if not ref.get("complete"):
        raise ValueError(f"{path}: the reference run did not finish (no 'complete' mark): its answers cannot force a whole run")
    if not all(isinstance(ref.get(k), list) and len(ref[k]) == len(ref["answers"]) for k in ("attempts", "prompt_sha256", "depth_after")):
        raise ValueError(f"{path}: written by an older --save-answers (no turn picks or request hashes): run the reference again")
    dflt = {"cache_prompt": True}           # TEST-1184 N2: an answers file older than --no-cache-prompt was made with the cache on
    diff = [k for k in FORCE_SAME if ref.get(k, dflt.get(k)) != mine.get(k, dflt.get(k))]
    if diff:
        raise ValueError(f"{path}: the reference was run with other settings, so the prompts would differ: "
                         + ", ".join(f"{k} {ref.get(k, dflt.get(k))!r} (this run {mine.get(k, dflt.get(k))!r})" for k in diff))


def save_answers_file(path, answers, meta):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(meta, answers=answers), f, ensure_ascii=False)
    os.replace(tmp, path)




# ---------------------------------------------------------------- one conversation

def run_conversation(url, arm, ctx, max_tokens=128, seed=42, api_key="", model="conversation-bench", timeout=1800, stats=None, max_turns=None,
                     script=None, no_think=False, ignore_eos=False, log=print, monitor_pid=None, drive=None, answer_hint=False, min_median=MIN_MEDIAN_ANSWER,
                     system=None, temperature=0.0, empty_marker="(no visible answer)", hint_text=None, keep_answers=True, ignore_eos_from_depth=None, reasoning_effort=None, save_answers=None, force_answers=None, sample_resources=True, full_answers=False, cache_prompt=True):
    """Play the conversation; returns the run dict (turns, bands, stop reason). monitor_pid: llama-server's pid, sampled during the whole run for VRAM, process
    RAM, free RAM and CPU peaks (the same Sampler as bench-report, bin/moe_cache_record.py). ignore_eos_from_depth: from this many tokens of depth on every
    answer is forced to max_tokens with ignore_eos, so the deep bands have decode turns (TEST-1184)."""
    # reasoning_effort None = auto: send "none" only when the server lists it among the template's levels (Hy3 and K2-Horizon raise on it, gpt-oss and Solar do not
    # mean it). A value given with --reasoning-effort is the operator's choice: sent whenever the template reads reasoning_effort.
    if reasoning_effort not in (None, ""):
        effort_value(reasoning_effort)          # critic dc839649: an explicit value is checked before anything else (nan / inf refused even when it would not be sent)
    reads_eff, eff_levels = template_effort_info(url, api_key) if (no_think and reasoning_effort != "") else (False, [])
    effort_note = None
    if reasoning_effort is None:
        reasoning_effort = "none"
        effort_on = bool(no_think and reads_eff and "none" in eff_levels)
        if no_think and reads_eff and not effort_on:
            effort_note = "template reads reasoning_effort but the server does not list 'none': nothing sent, thinking may stay on"
        elif no_think and not reads_eff:
            effort_note = None if template_known(url, api_key) else "no chat template in /props: thinking off could not be checked"
        if effort_note:
            log(f"WARNING: thinking off: {effort_note} (DeepSeek ab0493e3 item 3)")
    else:
        effort_on = bool(no_think and reasoning_effort != "" and reads_eff)
        if reasoning_effort != "" and not effort_on:
            log(f"WARNING: --reasoning-effort {reasoning_effort} is not sent: " + ("thinking is left on (--think)" if not no_think else
                "the server's chat template does not read reasoning_effort (or /props did not give the template)"))
    if effort_on:
        effort_value(reasoning_effort)          # a bad number fails here, before the first turn
    smp = None
    if monitor_pid and sample_resources:
        try:
            import moe_cache_record as rr
            smp = rr.Sampler(int(monitor_pid)); smp.start()
        except Exception as ex:
            log(f"no resource sampling: {type(ex).__name__}: {ex}")
    io0 = proc_read_bytes(monitor_pid) if monitor_pid else None
    dr0 = drive_read_bytes(drive) if drive else None
    hint = ANSWER_HINT if hint_text is None else hint_text
    turns, history = [], [{"role": "system", "content": SYSTEM if system is None else system}]
    prev_total, n, stop = 0, 0, "max turns reached"
    cpt = CHARS_PER_TOKEN       # TEST-905: lowered to the densest characters-per-token ratio the server's own prompt counts showed (never raised above the default)
    use_tokenize = True
    sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
    meta = {"arm": arm, "ctx": ctx, "max_tokens": max_tokens, "seed": seed, "temperature": temperature, "no_think": bool(no_think), "answer_hint": bool(answer_hint),
            "system_sha256": sha(SYSTEM if system is None else system), "hint_sha256": sha(hint if answer_hint else ""),
            "script_sha256": sha(json.dumps(script, sort_keys=True)) if script else None, "ignore_eos": bool(ignore_eos),
            "ignore_eos_from_depth": ignore_eos_from_depth, "empty_marker": empty_marker, "model": model, "cache_prompt": cache_prompt,
            "reasoning_effort_sent": effort_value(reasoning_effort) if effort_on else None, "template_sha256": template_sha(url, api_key)}
    refrun = None
    if force_answers:            # KV27B-2: teacher forcing: the history takes the reference run's answers, so the prompts equal the reference's
        refrun = load_answers_file(force_answers)
        check_reference(refrun, meta, force_answers)
    forced = refrun["answers"] if refrun else None
    saved, picks, req_sha, depths = [], [], [], []
    t_start = time.time()
    while max_turns is None or n < max_turns:
        pick = None
        if forced is not None:
            # the reference's own pick for this turn, and its depth: the turn choice never depends on this run's answers (critic 7d636f2a med 3)
            if n >= len(forced):
                stop = "reference answers ended"; break
            attempt = refrun["attempts"][n]
            pick = (script[n] if n < len(script) else None) if script else make_turn(seed, n, attempt)
            if pick is None:
                stop = "script ended"; break
        for attempt in (range(6) if pick is None else ()):
            cand = (script[n] if (script and attempt == 0 and n < len(script)) else None) if script else make_turn(seed, n, attempt)
            if script and cand is None:
                stop = "script ended"; break
            full = cand["text"] + (hint if answer_hint else "")
            real = count_tokens(url, api_key, full) if use_tokenize else None
            if real is None and use_tokenize:
                use_tokenize = False                       # no /tokenize: the guess below, and it is not asked again
                log("  (the server has no /tokenize: turns are sized by characters, with the safety net of a context-full answer)")
            est = (real + MARGIN) if real is not None else (len(full) / cpt * CPT_MARGIN + MARGIN)
            if prev_total + est + max_tokens <= ctx:
                pick = cand; break
            if script:
                stop = "context full"; break
        if pick is None:
            if stop == "max turns reached":
                stop = "context full"
            break
        if forced is None:
            picks.append(attempt)
        else:
            picks.append(refrun["attempts"][n])
        history.append({"role": "user", "content": pick["text"] + (hint if answer_hint else "")})
        body = {"model": model, "messages": history, "max_tokens": max_tokens, "temperature": temperature, "seed": 42, "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": cache_prompt}      # TEST-1184: --no-cache-prompt re-reads the whole history every turn (a cold check of a cached-state answer)
        if no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
            if effort_on:                       # INKLING-1250: this template ignores enable_thinking; it reads reasoning_effort instead
                body["chat_template_kwargs"]["reasoning_effort"] = effort_value(reasoning_effort)
        if ignore_eos:
            body["ignore_eos"] = True
        if ignore_eos_from_depth is not None and prev_total >= ignore_eos_from_depth:   # TEST-1184: deep turns get full-length answers even with the global ignore_eos off
            body["ignore_eos"] = True
        psha = sha(json.dumps(body["messages"], ensure_ascii=False, sort_keys=True))
        s0 = stats.snapshot() if stats else None
        r = chat(url, body, api_key, timeout)
        if is_context_error(r["error"]) and turns:         # safety net: the size estimate was a little low; this is the end of the context, not a failure of the run (a refusal of the very first turn stays an error: the context is too small)
            history.pop()
            stop = "context full"
            log(f"  [{arm}] turn {n:3d}: the server says the request does not fit the context ({str(r['error'])[:120]}): stopping as context full")
            break
        s1 = stats.snapshot() if stats else None
        tm, us = r["timings"] or {}, r["usage"] or {}
        prompt_len = (tm["prompt_n"] + tm.get("cache_n", 0)) if "prompt_n" in tm else us.get("prompt_tokens")
        if prompt_len and not use_tokenize:
            cpt = min(cpt, sum(len(m["content"]) for m in history) / prompt_len)     # chars of this request / the tokens the server counted for it
        pred_n = tm.get("predicted_n", us.get("completion_tokens"))
        row = {"turn": n, "kind": pick["kind"], "user_chars": len(pick["text"]), "error": r["error"],
               "tokens_added": (prompt_len - prev_total) if prompt_len is not None else None,
               "depth_before": prompt_len, "depth_after": (prompt_len + pred_n) if prompt_len is not None and pred_n is not None else None,
               "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"),
               "prompt_tps": round(tm["prompt_per_second"], 2) if tm.get("prompt_per_second") is not None else None,
               "predicted_n": pred_n, "predicted_ms": tm.get("predicted_ms"), "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
               "decode_tps": round(tm["predicted_per_second"], 2) if tm.get("predicted_per_second") is not None else None,
               "ttft_s": round(r["ttft_s"], 3) if r["ttft_s"] is not None else None, "wall_s": round(r["wall_s"], 2),
               "hits_dec": delta(s0, s1, "hits_dec"), "misses_dec": delta(s0, s1, "misses_dec"),
               "read_gb": (lambda d: round(d / 1e9, 3) if d is not None else None)(delta(s0, s1, "read_bytes")),
               "gpu_blocks": delta(s0, s1, "gpu_segments"),
               "gpu_up_saved_gb": (lambda d: round(d / 1e9, 3) if d is not None else None)(delta(s0, s1, "gpu_up_saved")),
               "ssd_wait_s": (lambda d: round(d / 1e9, 3) if d is not None else None)(delta(s0, s1, "ns_ssd_wait")),
               "evict_dec_s": (lambda d: round(d / 1e9, 4) if d is not None else None)(delta(s0, s1, "ns_evict_dec")),   # DECODE-123: seconds inside evict() during this turn's decode steps
               "evict_s": (lambda d: round(d / 1e9, 4) if d is not None else None)(delta(s0, s1, "ns_evict")),
               "evict_calls_dec": delta(s0, s1, "evict_calls_dec"),
               "release_dec_s": (lambda d: round(d / 1e9, 4) if d is not None else None)(delta(s0, s1, "ns_release_dec")),   # DECODE-123 step 2: reader time giving back pages evicted in decode (off the decode thread)
               "rel_wait_dec_s": (lambda d: round(d / 1e9, 4) if d is not None else None)(delta(s0, s1, "ns_rel_wait_dec")),  # decode time spent waiting for a running release (still on the critical path)
               "rel_cancelled": delta(s0, s1, "rel_cancelled"),
               # DECODE-1741: pauses of this turn between two short graphs (the wait before the next turn falls in the next turn only when that turn's prompt is short) (the plugin's always-on "dgap": >= 100 ms count and seconds, >= 1 s count)
               "pauses_n": delta_at(s0, s1, "dgap", 0), "pauses_s": (lambda d: round(d / 1e9, 3) if d is not None else None)(delta_at(s0, s1, "dgap", 1)),
               "pauses_1s_n": delta_at(s0, s1, "dgap", 2),
               "answer_chars": len(r["text"]), "answer_sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16],
               "finish_reason": r.get("finish_reason"), "reasoning_chars": r.get("reasoning_chars", 0), "ignore_eos": bool(body.get("ignore_eos")),
               "reasoning_in_answer": reasoning_in_text(r["text"])}
        row["prompt_sha256"] = psha[:16]
        if forced is not None:
            row["prompt_identical"] = psha == refrun["prompt_sha256"][n]
            if not row["prompt_identical"]:
                log(f"  [{arm}] turn {n:3d}: WARNING: the request differs from the reference's (forced run not comparable from here)")
        if keep_answers:
            row["answer_head"] = r["text"][:400]          # the first 400 characters of the visible answer: what the 1-2 token answers actually say
        if full_answers and keep_answers:      # --no-keep-answers wins: no answer text is saved at all (critic e7a093df F4)
            row["answer_text"] = r["text"]                # TOOLS-1562: the whole visible answer in the run json, so the same-meaning quality gate can read a speed arm's answers in full
        if forced is not None and not r["error"]:
            ref = forced[n] if n < len(forced) else None
            if ref is None:
                row["forced"] = False
            else:
                oi, ri = token_ids(url, api_key, r["text"]), token_ids(url, api_key, ref)
                row["forced"] = True
                row["agree"] = answer_agreement(oi, ri) if oi is not None and ri is not None else {"error": "no /tokenize", "identical": r["text"] == ref}
        turns.append(row)
        log(f"  [{arm}] turn {n:3d} {pick['kind']:<11} +{row['tokens_added']} tok  depth {row['depth_before']}->{row['depth_after']}  "
            f"prompt {row['prompt_tps']} tok/s ({row['prompt_n']} new, {row['cache_n']} cached)  decode {row['decode_tps']} tok/s  ttft {row['ttft_s']} s"
            + (f"  hits_dec {row['hits_dec']}/{row['misses_dec']}" if row["hits_dec"] is not None else ""))
        if not r["error"] and row["answer_chars"] == 0:      # INKLING-THINK: an empty answer is never silent, on its own turn line
            log(f"  [{arm}] turn {n:3d}: EMPTY ANSWER (finish {row['finish_reason']}, {row['predicted_n']} tokens, {row['reasoning_chars']} reasoning chars"
                + (": the token cap ran out inside the thinking" if row["reasoning_chars"] and row["finish_reason"] == "length" else "") + ")")
        if no_think and not r["error"] and (row["reasoning_chars"] or row["reasoning_in_answer"]):
            log(f"  [{arm}] turn {n:3d}: THINKING NOT OFF: thinking off was asked, the server returned "
                + (f"{row['reasoning_chars']} reasoning chars" if row["reasoning_chars"] else "") + (" and " if row["reasoning_chars"] and row["reasoning_in_answer"] else "")
                + (f"a thinking mark {row['reasoning_in_answer']} inside the answer" if row["reasoning_in_answer"] else ""))
        if r["error"]:
            stop = "error: " + str(r["error"])[:200]
            history.pop()
            break
        use_text = r["text"]
        if forced is not None and n < len(forced) and forced[n] is not None:
            use_text = forced[n]                    # the reference's answer goes into the history, not ours
        saved.append(r["text"])
        req_sha.append(psha)
        history.append({"role": "assistant", "content": use_text if use_text else empty_marker})
        prev_total = row["depth_after"] if row["depth_after"] is not None else prev_total + int(est if forced is None else 0)
        if forced is not None and refrun["depth_after"][n] is not None:
            prev_total = refrun["depth_after"][n]          # the reference's depth decides the next turn's settings (ignore_eos_from_depth), as it did there
        depths.append(prev_total)
        if save_answers:
            save_answers_file(save_answers, saved, dict(meta, attempts=picks[:len(saved)], prompt_sha256=req_sha, depth_after=depths, complete=False))
        n += 1
    run = {"arm": arm, "url": url, "ctx": ctx, "max_tokens": max_tokens, "seed": seed, "temperature": temperature, "turns": turns, "stop_reason": stop,
           "final_depth": next((t["depth_after"] for t in reversed(turns) if t.get("depth_after") is not None), None), "wall_s": round(time.time() - t_start, 1),
           "user_turns_sha256": hashlib.sha256("\n".join(m["content"] for m in history if m["role"] == "user").encode("utf-8")).hexdigest()[:16],
           "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")}
    if save_answers and saved:
        save_answers_file(save_answers, saved, dict(meta, attempts=picks[:len(saved)], prompt_sha256=req_sha, depth_after=depths, complete=stop in CLEAN_STOPS, stop_reason=stop))
    if forced is not None:
        # every reference turn was replayed and each request matched (a run cut short is not identical: critic b16e4ae9 med)
        # an unknown template (no /props template on either run) is no evidence of the same rendering (critic c355c01f)
        run["forced_template_known"] = bool(meta.get("template_sha256")) and bool(refrun.get("template_sha256"))
        run["forced_prompts_identical"] = (bool(turns) and len(turns) == len(forced) and all(t.get("prompt_identical") for t in turns)
                                           and run["forced_template_known"])
        if not run["forced_template_known"]:
            miss = [w for w, s in (("this run", meta.get("template_sha256")), ("the reference run", refrun.get("template_sha256"))) if not s]
            log("WARNING: --force-answers: the chat template of " + " and ".join(miss) + " is unknown (no chat_template from /props), so the same rendering cannot be shown: "
                "the run is not called identical")
        elif not run["forced_prompts_identical"]:
            log("WARNING: --force-answers: not every request equalled the reference's: the agreement figures do not compare like with like")
    run["drafting"] = drafting_block(server_spec_types(url, api_key), [t for t in turns if not t.get("error")])      # TOOLS-1614 (F10, critic-opus-25 H1): /slots after the run + the responses' draft_n (tools/drafting_probe.py)
    run["bands"] = bands(turns, ctx)
    run["thinking"] = not no_think
    run["reasoning_effort_sent"] = effort_value(reasoning_effort) if effort_on else None
    run["thinking_off_note"] = effort_note             # why "thinking off" may not hold (None = checked, or nothing to check)   # None = the template does not read it (or thinking was left on)
    run["answer_hint"] = bool(answer_hint)
    run["ignore_eos_from_depth"] = ignore_eos_from_depth
    run["cache_prompt"] = cache_prompt
    run["answer_stats"] = answer_stats(turns, min_median, no_think)
    run["answer_stats"]["warnings"] += empty_decode_band_warnings(run["bands"])    # TEST-1184: a band whose answers are all too short has no decode number
    run["answer_stats"]["warnings"] += shallow_decode_warnings({"turns": turns})                # TEST-1184: the whole-run decode figure comes only from the shallow turns
    for w in run["answer_stats"]["warnings"]:
        log("WARNING: " + w)
    if smp is not None:
        run["monitor"] = smp.stop()
    rb = [t["read_gb"] for t in turns if t["read_gb"] is not None]
    io1 = proc_read_bytes(monitor_pid) if monitor_pid else None
    dr1 = drive_read_bytes(drive) if drive else None
    # the plugin's own counters, run total = the sum over the turns (the same rule as the logical expert bytes: time between turns is not counted)
    for field in ("gpu_blocks", "gpu_up_saved_gb", "ssd_wait_s"):
        vals = [t[field] for t in turns if t.get(field) is not None]
        if vals:
            run[field] = round(sum(vals), 3) if field != "gpu_blocks" else int(sum(vals))
    run.update(disk_read_facts(rb, os.name == "nt", io0, io1, dr0, dr1, drive))
    return run


# ---------------------------------------------------------------- summaries

def answer_stats(turns, min_median=MIN_MEDIAN_ANSWER, no_think=False):
    """How long the answers were: median tokens, the turns with a short (< SHORT_ANSWER tokens) or empty visible answer, and warnings when the median is under
    min_median or any turn has no visible answer (INKLING-THINK; it was more than a quarter), and, with thinking off asked (no_think), the turns that still
    returned reasoning text (thinking_not_off_turns). Decode speed measured on one-word answers says little about decode."""
    errs = sum(1 for t in turns if t.get("error"))
    stream_errs = sum(1 for t in turns if str(t.get("error") or "").startswith("stream error"))      # CACHE-2039 (critic 97332965 5): streamed after HTTP 200, apart from HTTP errors
    http_errs = sum(1 for t in turns if str(t.get("error") or "").startswith("HTTP "))      # critic-2 N1 on 6f074289: the rest (a timeout, a dropped connection) is "other"
    turns = [t for t in turns if not t.get("error")]       # INKLING-THINK (critic d061ace4): a failed request is the stop reason, not an empty answer
    n = [t["predicted_n"] for t in turns if t.get("predicted_n") is not None]
    empty = sum(1 for t in turns if t.get("answer_chars") == 0)
    think_only = sum(1 for t in turns if t.get("answer_chars") == 0 and (t.get("reasoning_chars") or 0) > 0)   # INKLING-1250: reasoning text, no visible answer
    cap_in_think = sum(1 for t in turns if t.get("answer_chars") == 0 and (t.get("reasoning_chars") or 0) > 0 and t.get("finish_reason") == "length")
    # INKLING-THINK: turns that returned reasoning (the reasoning field, or a thinking mark inside the answer) although thinking off was asked
    not_off = sum(1 for t in turns if (t.get("reasoning_chars") or 0) > 0 or t.get("reasoning_in_answer")) if no_think else 0
    short = sum(1 for x in n if x < SHORT_ANSWER)
    med = statistics.median(n) if n else None
    warnings = []
    if med is not None and med < min_median:
        warnings.append(f"the median answer is {med:g} tokens (under {min_median}): {short} of {len(n)} answers are shorter than {SHORT_ANSWER} tokens; deep-turn decode numbers "
                        "rest on very short answers and the conversation cannot judge meaning (use the default settings, not --legacy, or give --script with longer questions)")
    if turns and empty:         # INKLING-THINK: any empty answer is a warning (it was only past a quarter of the turns)
        warnings.append(f"{empty} of {len(turns)} answered turns have no visible answer"
                        + (f"; {think_only} of them are thinking-only (reasoning text, no answer)" if think_only else "")
                        + (f", {cap_in_think} of those stopped at the token cap (finish_reason length: the thinking used the whole --max-tokens)" if cap_in_think else ""))
    if not_off:
        warnings.append(f"thinking off was asked but {not_off} of {len(turns)} answered turns returned reasoning (the reasoning field or a thinking mark in the answer): "
                        "the server or its chat template did not turn it off (Inkling 2's own template cannot; the launcher's template copy opens the answer as text, "
                        "and the model can still think after it): those turns decode thinking, not only answers")
    # for finding the cause: does a short answer make the next one short (the model copying its own history), where does it start, and which kinds of user turn get short answers
    ps = [(t.get("predicted_n"), t.get("kind")) for t in turns if t.get("predicted_n") is not None]
    after_short = [b[0] < SHORT_ANSWER for a, b in zip(ps, ps[1:]) if a[0] < SHORT_ANSWER]
    after_long = [b[0] < SHORT_ANSWER for a, b in zip(ps, ps[1:]) if a[0] >= SHORT_ANSWER]
    by_kind = {}
    for x, k in ps:
        by_kind.setdefault(k, []).append(x)
    first_short = next((t["turn"] for t in turns if t.get("predicted_n") is not None and t["predicted_n"] < SHORT_ANSWER), None)
    reasons = {}
    for t in turns:
        reasons[str(t.get("finish_reason"))] = reasons.get(str(t.get("finish_reason")), 0) + 1
    return {"median_tokens": med, "short_turns": short, "empty_turns": empty, "thinking_only_turns": think_only, "cap_in_thinking_turns": cap_in_think, "thinking_not_off_turns": not_off, "error_turns": errs, "stream_error_turns": stream_errs, "http_error_turns": http_errs, "other_error_turns": errs - stream_errs - http_errs, "turns": len(turns), "warnings": warnings, "first_short_turn": first_short,
            "p_short_after_short": round(sum(after_short) / len(after_short), 3) if after_short else None,
            "p_short_after_long": round(sum(after_long) / len(after_long), 3) if after_long else None,
            "median_by_kind": {k: statistics.median(v) for k, v in by_kind.items()}, "finish_reasons": reasons}

def cost_fit(turns, ub):
    """TEST-754: prompt time per turn = A x passes + B x (new tokens / 1k) + C x (new tokens / 1k) x (depth / 1k), least squares over the turns that read a prompt.
    passes = ceil(new tokens / ub) (every pass pays the fixed cost of going over the experts once); depth = tokens already cached + half the new ones.
    Returns {"a_s_per_pass", "b_s_per_1k", "c_s_per_1k_x_1k_depth", "turns", "ub", "rms_s"}, or None with fewer than 4 usable turns (or a flat system).
    With one -ub the passes column is nearly proportional to the tokens, so A and B only separate when -ub differs between runs: run the same chat at
    -ub 2048 and -ub 4096 and fit them together (pass several runs: cost_fit_runs)."""
    rows = []
    for t in turns:
        if t.get("error") or not t.get("prompt_n") or not t.get("prompt_ms") or not ub:
            continue
        n = t["prompt_n"]; d = (t.get("cache_n") or 0) + n / 2
        rows.append(([-(-n // ub), n / 1000, (n / 1000) * (d / 1000)], t["prompt_ms"] / 1000))
    return _lsq(rows, ub)


def cost_fit_runs(runs_with_ub):
    """The same fit over the turns of several runs, each (turns, ub): lets an -ub 4096 run separate A from B."""
    rows = []
    for turns, ub in runs_with_ub:
        for t in turns:
            if t.get("error") or not t.get("prompt_n") or not t.get("prompt_ms") or not ub:
                continue
            n = t["prompt_n"]; d = (t.get("cache_n") or 0) + n / 2
            rows.append(([-(-n // ub), n / 1000, (n / 1000) * (d / 1000)], t["prompt_ms"] / 1000))
    return _lsq(rows, "/".join(str(u) for _, u in runs_with_ub))


def _lsq(rows, ub):
    if len(rows) < 4:
        return None
    m = [[sum(r[0][i] * r[0][j] for r in rows) for j in range(3)] + [sum(r[0][i] * r[1] for r in rows)] for i in range(3)]
    for c in range(3):                                   # Gauss-Jordan with partial pivoting
        piv = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-9:
            return None
        m[c], m[piv] = m[piv], m[c]
        m[c] = [v / m[c][c] for v in m[c]]
        for r in range(3):
            if r != c:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c])]
    A, B, C = m[0][3], m[1][3], m[2][3]
    rms = (sum((y - (A * x[0] + B * x[1] + C * x[2])) ** 2 for x, y in rows) / len(rows)) ** 0.5
    return {"a_s_per_pass": round(A, 3), "b_s_per_1k": round(B, 3), "c_s_per_1k_x_1k_depth": round(C, 4), "turns": len(rows), "ub": ub, "rms_s": round(rms, 3)}


def band_edges(ctx, k=4):
    w = ctx / k
    return [(int(i * w), int((i + 1) * w)) for i in range(k)]


def decode_rate(dt, first_token_in_prompt=True):
    """TEST-1184: decode tok/s over turns dt (each with predicted_n >= MIN_PREDICTED_N and predicted_ms): sum(n - 1) / sum(ms), the server's own per-turn basis;
    first_token_in_prompt=False gives the old sum(n) / sum(ms) (decode_tps_incl_first, for comparing with records made before this change)."""
    n = sum(t["predicted_n"] - (1 if first_token_in_prompt else 0) for t in dt)
    return n / (sum(t["predicted_ms"] for t in dt) / 1000)


def bands(turns, ctx):
    """Per depth band (the turn's depth before its answer): turns, prompt tok/s (new tokens / prompt time, turns with >= 64 new tokens), decode tok/s
    (>= 16 generated), the share of the prompt that came from the cache, median time to first token, and the plugin's decode hit rate."""
    out = []
    for lo, hi in band_edges(ctx):
        ts = [t for t in turns if t["depth_before"] is not None and lo <= t["depth_before"] < hi and not t["error"]]
        d = {"band": f"{lo // 1024}k-{hi // 1024}k", "lo": lo, "hi": hi, "turns": len(ts)}
        pt = [t for t in ts if (t["prompt_n"] or 0) >= MIN_PROMPT_N and t["prompt_ms"]]
        dt = [t for t in ts if (t["predicted_n"] or 0) >= MIN_PREDICTED_N and t["predicted_ms"]]
        d["prompt_tps"] = round(sum(t["prompt_n"] for t in pt) / (sum(t["prompt_ms"] for t in pt) / 1000), 2) if pt else None
        d["prompt_turns"] = len(pt)
        d["decode_tps"] = round(decode_rate(dt), 2) if dt else None
        d["decode_turns"] = len(dt)
        tot = sum(t["depth_before"] for t in ts if t["cache_n"] is not None)
        d["cache_reuse_pct"] = round(100 * sum(t["cache_n"] for t in ts if t["cache_n"] is not None) / tot, 1) if tot else None
        tt = [t["ttft_s"] for t in ts if t["ttft_s"] is not None]
        d["ttft_median_s"] = round(statistics.median(tt), 2) if tt else None
        h = [t for t in ts if t["hits_dec"] is not None and t["misses_dec"] is not None]
        hs, ms = sum(t["hits_dec"] for t in h), sum(t["misses_dec"] for t in h)
        d["hit_rate_dec_pct"] = round(100 * hs / (hs + ms), 1) if h and hs + ms else None
        out.append(d)
    return out


def empty_decode_band_warnings(bands_list):
    """TEST-1184: one warning per depth band that has turns but no decode turns (none of its answers reached MIN_PREDICTED_N tokens, so its decode tok/s is empty)."""
    return [f"band {b['band']}: {b['turns']} turns but none generated >= {MIN_PREDICTED_N} tokens, so its decode tok/s is empty (answers too short; "
            f"use --ignore-eos-from-depth {b['lo']} to force full-length answers from that depth on, the same on every arm)"
            for b in bands_list if b["turns"] > 0 and b["decode_turns"] == 0]


def shallow_decode_warnings(run):
    """TEST-1184: the whole-run decode tok/s is a mean over the turns of >= MIN_PREDICTED_N tokens only. When those all lie in the first half of the depth the
    run reached (12-29 long46: Qwen3.6-35B-A3B up to 22k and Flash-Next up to 42k of a 64k run), the figure must not be quoted as the decode speed at that depth."""
    ts = [t for t in run.get("turns") or [] if not t.get("error") and t.get("depth_before") is not None]
    dt = [t for t in ts if (t.get("predicted_n") or 0) >= MIN_PREDICTED_N and t.get("predicted_ms")]
    if not ts:
        return []
    reach, deep = max(t["depth_before"] for t in ts), max((t["depth_before"] for t in dt), default=None)
    if deep is None or deep >= reach / 2:
        return []
    return [f"decode tok/s comes from {len(dt)} of {len(ts)} turns, the deepest at depth {deep} of the {reach} reached: it is not the decode speed at the run's depth "
            f"(answers too short past it; --ignore-eos-from-depth forces full-length answers, the same on every arm)"]


def answers_sha256(run):
    """TOOLS-1522: the record's answer-text hash is a hash of what the MODEL ANSWERED (every turn's answer_sha256, in order), never of the user turns: the user turns are the same
    for every model, so two different models got the same 'text_sha256' and the identical-answers check could not tell them apart. 'not recorded' when a turn has no answer hash."""
    import moe_cache_record as rr
    hs = [(t or {}).get("answer_sha256") for t in run.get("turns") or []]
    if not hs or not all(hs):
        return rr.NR
    return hashlib.sha256("|".join(hs).encode("utf-8")).hexdigest()[:16]


def overall(run):
    """Whole-run numbers for the record: weighted prompt and decode tok/s, median ttft, cache reuse."""
    ts = [t for t in run["turns"] if not t["error"]]
    pt = [t for t in ts if (t["prompt_n"] or 0) >= MIN_PROMPT_N and t["prompt_ms"]]
    dt = [t for t in ts if (t["predicted_n"] or 0) >= MIN_PREDICTED_N and t["predicted_ms"]]
    tot = sum(t["depth_before"] for t in ts if t["cache_n"] is not None and t["depth_before"] is not None)
    tt = [t["ttft_s"] for t in ts if t["ttft_s"] is not None]
    h = [t for t in ts if t["hits_dec"] is not None and t["misses_dec"] is not None]
    hs, ms = sum(t["hits_dec"] for t in h), sum(t["misses_dec"] for t in h)
    return {"hit_rate_dec_pct": 100 * hs / (hs + ms) if h and hs + ms else None,
            "prompt_tps": sum(t["prompt_n"] for t in pt) / (sum(t["prompt_ms"] for t in pt) / 1000) if pt else None,
            "decode_tps": decode_rate(dt) if dt else None,
            "decode_tps_incl_first": decode_rate(dt, False) if dt else None,     # TEST-1184: the old basis, only to compare with older records
            "decode_turns": len(dt), "deepest_decode_turn_depth": max((t["depth_before"] or 0) for t in dt) if dt else None,
            "ttft_s": statistics.median(tt) if tt else None,
            "cache_hit_pct": 100 * sum(t["cache_n"] for t in ts if t["cache_n"] is not None) / tot if tot else None}


def spread_table(runs):
    """Run by run: wall time, whole-run prompt and decode tok/s, then per arm the spread between its runs ((max - min) / mean, %) for the whole run and per
    depth band. Two runs per arm are a rough spread only: with A B B A, A's runs (1 and 4) bracket the drift and B's (2 and 3) are adjacent."""
    def sp(xs):
        xs = [x for x in xs if x is not None]
        return None if len(xs) < 2 or not sum(xs) else 100 * (max(xs) - min(xs)) / (sum(xs) / len(xs))
    ov = [overall(r) for r in runs]
    rows = ["| run | arm | wall s | turns | final depth | prompt tok/s | decode tok/s | first token s (median) | stopped |", "|---|---|---|---|---|---|---|---|---|"]
    for i, (r, o) in enumerate(zip(runs, ov), 1):
        rows.append(f"| {i} | {r['arm']} | {_f(r.get('wall_s'))} | {len(r['turns'])} | {_f(r.get('final_depth', r.get('prompt_tokens')))} | {_f(o['prompt_tps'])} | {_f(o['decode_tps'])} | "
                    f"{_f(o['ttft_s'], 2)} | {r.get('stop_reason', '-')} |")
    arms = []
    for r in runs:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    rows += ["", "Spread between the runs of one arm, (max - min) / mean in %:", "",
             "| arm | runs | wall s | prompt tok/s | decode tok/s | " + " | ".join(f"decode {b['band']}" for b in runs[0]["bands"]) + " |",
             "|---|---|---|---|---|" + "---|" * len(runs[0]["bands"])]
    for a in arms:
        idx = [i for i, r in enumerate(runs) if r["arm"] == a]
        bs = [sp([runs[i]["bands"][k]["decode_tps"] for i in idx]) for k in range(len(runs[0]["bands"]))]
        rows.append(f"| {a} | {len(idx)} | {_f(sp([runs[i].get('wall_s') for i in idx]))} | {_f(sp([ov[i]['prompt_tps'] for i in idx]))} | {_f(sp([ov[i]['decode_tps'] for i in idx]))} | "
                    + " | ".join(_f(b) for b in bs) + " |")
    if len(arms) == 2:
        ia, ib = [[i for i, r in enumerate(runs) if r["arm"] == a] for a in arms]
        mean = lambda xs: (sum(x for x in xs if x is not None) / len([x for x in xs if x is not None])) if [x for x in xs if x is not None] else None
        ratio = lambda k: (lambda a, b: None if not a or b is None else 100 * (b - a) / a)(mean([ov[i][k] for i in ia]), mean([ov[i][k] for i in ib]))
        rows += ["", f"{arms[1]} against {arms[0]}, mean of each arm's runs, in %: prompt {_f(ratio('prompt_tps'))}, decode {_f(ratio('decode_tps'))}. "
                 "Read it against the spread rows above: a difference inside the runs' own spread is not distinguishable from noise. This is a rough spread from two runs per arm (A's runs 1 and 4 bracket the drift, B's 2 and 3 are adjacent), "
                 "and it is the same plan only when both arms start from one stored plan (--prep); separate tuning walks add noise it does not contain."]
    return "\n".join(rows)


def _f(x, n=1):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


NO_CACHE = "n/a (no cache)"


def turn_table(run):
    rows = ["| turn | kind | tokens added | depth before | depth after | prompt tok/s | new / cached tokens | decode tok/s | first token s | hits_dec / misses_dec |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for t in run["turns"]:
        hm = (NO_CACHE if run["arm"] == "stock" else "-") if t["hits_dec"] is None else f"{t['hits_dec']} / {t['misses_dec']}"
        rows.append(f"| {t['turn']} | {t['kind']} | {_f(t['tokens_added'])} | {_f(t['depth_before'])} | {_f(t['depth_after'])} | {_f(t['prompt_tps'])} | "
                    f"{_f(t['prompt_n'])} / {_f(t['cache_n'])} | {_f(t['decode_tps'])} | {_f(t['ttft_s'], 2)} | {hm} |")
    return "\n".join(rows)


def band_table(runs):
    """Side-by-side per band: the mean over the runs of each arm (order of the runs kept in the header)."""
    arms = []
    for r in runs:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    def mean(arm, i, key):
        xs = [r["bands"][i][key] for r in runs if r["arm"] == arm and r["bands"][i][key] is not None]
        return sum(xs) / len(xs) if xs else None
    head = ["band", "turns"] + [f"{a} prompt tok/s" for a in arms] + [f"{a} decode tok/s" for a in arms] + [f"{a} cache reuse %" for a in arms] + \
           [f"{a} first token s" for a in arms] + [f"{a} hit rate %" for a in arms]
    if len(arms) == 2:
        head += [f"prompt {arms[1]} / {arms[0]}", f"decode {arms[1]} / {arms[0]}"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, b in enumerate(runs[0]["bands"]):
        cells = [b["band"], "/".join(str(r["bands"][i]["turns"]) for r in runs)]
        for key, n in (("prompt_tps", 1), ("decode_tps", 1), ("cache_reuse_pct", 1), ("ttft_median_s", 2), ("hit_rate_dec_pct", 1)):
            cells += [(NO_CACHE if key == "hit_rate_dec_pct" and a == "stock" else _f(mean(a, i, key), n)) for a in arms]
        if len(arms) == 2:
            for key in ("prompt_tps", "decode_tps"):
                x, y = mean(arms[0], i, key), mean(arms[1], i, key)
                cells.append(f"{y / x:.2f}x" if x and y else "-")
        rows.append("| " + " | ".join(cells) + " |")
    tonly = ", ".join(f"{r['arm']} {(r.get('answer_stats') or {}).get('thinking_only_turns', 0)} of {len(r['turns'])}" for r in runs)
    empt = ", ".join(f"{r['arm']} {(r.get('answer_stats') or {}).get('empty_turns', 0)} of {len(r['turns'])}" for r in runs)
    noff = ", ".join(f"{r['arm']} {(r.get('answer_stats') or {}).get('thinking_not_off_turns', 0)} of {len(r['turns'])}" for r in runs if r.get("thinking") is False)
    serr = ", ".join(f"{r['arm']} {(r.get('answer_stats') or {}).get('stream_error_turns', 0)} stream, {(r.get('answer_stats') or {}).get('http_error_turns', 0)} HTTP, {(r.get('answer_stats') or {}).get('other_error_turns', 0)} other" for r in runs)
    note = ("Empty-answer turns: " + empt + ". Error turns (the server failed the request; not answers): " + serr + ". Thinking-only turns (the token cap ran out inside the thinking, no visible answer): " + tonly + ". "
            + (("Turns with reasoning text although thinking off was asked: " + noff + ". ") if noff else "") +
            "Runs in this order: " + ", ".join(f"{r['arm']} ({r['final_depth']} tokens, {len(r['turns'])} turns, stopped: {r['stop_reason']})" for r in runs) +
            ". Prompt tok/s = new tokens read / prompt time over turns with at least 64 new tokens; decode tok/s = over turns with at least 16 generated tokens; "
            "a band is the depth of the prompt before the answer. '-' = not measured or not enough turns; the stock server has no expert cache, so its hit rate is n/a.")
    return "\n".join(rows) + "\n\n" + note


# ---------------------------------------------------------------- the record

def build_record(runs, a):
    import moe_cache_record as rr
    # the plugin this record names is the one the moe-cache server ran (MOE_CACHE_LIB of its own command line), never a file search next to the launcher
    lib = next((r["settings"]["environment"]["MOE_CACHE_LIB"] for r in runs if isinstance(r.get("settings"), dict)
                and isinstance(r["settings"].get("environment"), dict) and r["settings"]["environment"].get("MOE_CACHE_LIB")), None)
    # the GPU this record names is the one the run used (--device of its command line), not the first listed device (the integrated GPU on a desktop with one)
    dev = rr.device_from_command(getattr(a, "command_line", None) or getattr(a, "server_cmd", None)
                                 or next((r["settings"]["command_line"] for r in runs if isinstance(r.get("settings"), dict) and isinstance(r["settings"].get("command_line"), str)), ""))
    env = rr.collect_environment(a.model, a.llama_server, backend=a.backend, model_url=a.model_url, lib=lib if lib and os.path.isfile(lib) else None, device=dev) \
        if (a.model or a.llama_server) else rr.collect_environment(None, None, listing="", version_line="", backend=a.backend, lib=lib if lib and os.path.isfile(lib) else None, device=dev)
    if lib and not os.path.isfile(lib):
        env["software"].update(plugin_file=os.path.basename(lib.replace("\\", "/")), plugin_sha256_prefix=rr.NR)
    elif not lib:
        env["software"].update(plugin_file=rr.NR, plugin_sha256_prefix=rr.NR)
    entries, counts = [], {}
    for run in runs:
        counts[run["arm"]] = counts.get(run["arm"], 0) + 1
        o = overall(run)
        e = rr.run_entry(run["arm"], counts[run["arm"]], {"prompt_tps": o["prompt_tps"], "decode_tps": o["decode_tps"], "ttft_s": o["ttft_s"], "wall_s": run["wall_s"],
                                                           "prompt_tokens": run["final_depth"], "cache_hit_pct": o["cache_hit_pct"],
                                                           "load_s": run.get("load_s"), "disk_read_gb": run.get("disk_read_gb"), "gpu_blocks": run.get("gpu_blocks"),
                                                           "error": run["stop_reason"] if run["stop_reason"].startswith("error") else "",
                                                           "text_sha256": answers_sha256(run)}, run.get("monitor"))
        e["hit_rate_dec_pct"] = rr.rnd(o["hit_rate_dec_pct"], 1) if o["hit_rate_dec_pct"] is not None else ("n/a (no cache)" if run["arm"] == "stock" else rr.NR)
        e["decode_tps_incl_first"] = rr.rnd(o["decode_tps_incl_first"], 2) if o["decode_tps_incl_first"] is not None else rr.NR     # TEST-1184: the old basis (n / ms)
        e["cache_prompt"] = bool(run.get("cache_prompt", True))      # TEST-1184 N2: per run
        e["decode_basis"] = "n-1"                                     # TEST-1184 (critic-2 N3): written, never inferred (DECODE_BASIS)
        e["decode_warnings"] = decode_warnings(run)
        e["decode_turns"], e["deepest_decode_turn_depth"] = o["decode_turns"], o["deepest_decode_turn_depth"] if o["deepest_decode_turn_depth"] is not None else rr.NR
        e["disk_read_source"] = run.get("disk_read_source", rr.NR)
        for k in ("logical_expert_gb", "disk_read_process_gb", "disk_read_process_source", "gpu_up_saved_gb", "ssd_wait_s"):
            e[k] = run.get(k, rr.NR)
        e["settings"] = run.get("settings") or rr.NR
        e["server_log_facts"] = run.get("server_log_facts") or rr.NR
        e["turns"] = [{k: v for k, v in tn.items() if k != "answer_text"} for tn in run["turns"]]      # critic e7a093df F5: the whole answers stay in the run json; a record that can be published never carries them
        e["bands"] = run["bands"]
        e["stop_reason"] = run["stop_reason"]
        e["thinking_only_turns"] = (run.get("answer_stats") or {}).get("thinking_only_turns", rr.NR)     # INKLING-1250: turns whose token cap ran out inside the thinking
        e["empty_turns"] = (run.get("answer_stats") or {}).get("empty_turns", rr.NR)                      # INKLING-THINK: no visible answer
        e["thinking_not_off_turns"] = (run.get("answer_stats") or {}).get("thinking_not_off_turns", rr.NR)  # INKLING-THINK: reasoning text although thinking off was asked
        e["reasoning_effort_sent"] = run.get("reasoning_effort_sent")
        e["thinking_off_note"] = run.get("thinking_off_note")
        e["drafting"] = run.get("drafting") or rr.NR       # TOOLS-1614 (F10): what the server really ran (/props speculative.types + the responses' draft_n); chainkit voids an undeclared one
        entries.append(e)
    r0 = runs[0]
    seq = [r["arm"] for r in runs]
    order = "single" if len(seq) == 1 else "ABBA" if len(seq) == 4 and seq[0] == seq[3] and seq[1] == seq[2] and seq[0] != seq[1] else rr.NR
    depths = [r["final_depth"] for r in runs if r["final_depth"] is not None]
    proto = {"arms": sorted(counts), "order": order, "runs_per_arm": max(counts.values()), "prompt_set": f"conversation script, seed {r0['seed']}, filled to a {r0['ctx']}-token context",
             "prompt_sha256": r0["user_turns_sha256"], "prompt_tokens": max(depths) if depths else rr.NR,
             "n_predict": r0["max_tokens"], "temperature": temp_of(runs), "seed": 42, "sampler": sampler_of(runs) + ", cache_prompt " + cache_prompt_of(runs) + ", chat template of the model" + ("" if r0.get("thinking") is None else (", thinking " + ("on" if r0["thinking"] else "off") + (f", reasoning_effort {r0['reasoning_effort_sent']} sent" if r0.get("reasoning_effort_sent") is not None else (", reasoning_effort not sent (template reads it)" if "template reads" in str(r0.get("thinking_off_note") or "") else "")) + (", answer hint on" if r0.get("answer_hint") else ", answer hint off"))) + (f", ignore_eos from depth {r0['ignore_eos_from_depth']} tokens (forced full-length answers: deep decode is not comparable with runs without it)" if r0.get("ignore_eos_from_depth") is not None else "")}
    given = getattr(a, "command_line", None) or getattr(a, "server_cmd", None)
    if given:
        st = rr.settings_from(given, env={}, log_lines=None)
        src = "the command line given to assemble / ab"
    else:
        first = next((r for r in runs if r.get("settings") and r["settings"].get("command_line") not in (None, rr.NR)), None)
        st = dict(first["settings"]) if first else rr.settings_from("", env={}, log_lines=None)
        src = f"the {first['arm']} run" if first else "nothing (no command line was given)"
    st["ctx"] = r0["ctx"] if st.get("ctx") in (None, rr.NR) else st["ctx"]
    cond = rr.conditions_now(cold={"cold": True, "warm": False}.get(a.cache), baseline=a.baseline, other_programs=a.other_programs)
    rec = rr.assemble(env, st, cond, proto, entries, reproduce={"commands": ["python tools/conversation_bench.py run --ctx %d --max-tokens %d --seed %d ..." % (r0["ctx"], r0["max_tokens"], r0["seed"])],
                                                                "kit": rr.NR, "model_url": rr.nr(a.model_url)},
                      notes=["conversation benchmark: the same seeded multi-turn conversation per run, history re-sent every turn with the prompt cache " + cache_prompt_of(runs),
                             "decode tok/s (whole run and per band) = " + DECODE_BASIS + "; records made before 2026-12-31 counted the first token too (about 1 % higher)",
                             "runs in this order: " + ", ".join(seq),
                             f"settings in this record: {src}; each run carries its own settings, server-log facts, resource peaks, load time and disk reads (runs[]), "
                             "because the arms can start llama-server with different GPU layers",
                             "resource peaks come from the bench-report sampler on llama-server's process tree; VRAM is the server's own share when the OS reports it, else the whole "
                             "card (runs[].vram_source says which). Storage reads use OS counters where available. Logical expert loads include cache hits in mapped files.",
                             "Sampling window: " + (r0.get("monitor_window") or "conversation only when --monitor-pid is supplied"),
                             "per-turn and per-depth-band numbers are in runs[].turns and runs[].bands; the summary below is the mean over whole runs"]
                            + [f"run {i} ({r['arm']}): {w}" for i, r in enumerate(runs, 1) for w in decode_warnings(r)])      # TEST-1184 N1: the label travels with the number
    rec["outputs"]["identical_to_baseline"] = "not checked"
    return rec


# ---------------------------------------------------------------- command line

def _key(url, given):
    if given:
        return given
    try:
        import agent_bench                                    # tools/ is on sys.path since the top of this file
        return agent_bench._key_for(url)
    except Exception as ex:                                   # TOOLS-1779: never go on without a key silently (an --agent server then answers 401 to every request)
        raise SystemExit(f"the bench could not look up the API key: tools/agent_bench.py failed ({type(ex).__name__}: {ex}). Pass --api-key KEY (any text works when the server needs no key) and run it again")


def _run_args(p):
    p.add_argument("--ctx", type=int, default=65536, help="context limit to fill (default 65536; capped at the server's n_ctx when /props gives it)")
    p.add_argument("--max-tokens", type=int, default=None, help="answer length per turn (default 256; 128 with --legacy)")
    p.add_argument("--seed", type=int, default=42, help="seed of the conversation script")
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--script", help="JSON list of user messages to play instead of the seeded script")
    p.add_argument("--api-key", default="")
    p.add_argument("--model", default="conversation-bench", help="model name sent in the request (the server ignores it unless --alias is used)")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--no-think", action="store_true", help="thinking off (the default now; kept so old command lines still work)")
    p.add_argument("--reasoning-effort", default=None, help="with thinking off: the reasoning_effort sent when the chat template reads it (Inkling 2). Default: 'none', only when the server lists 'none' among the template's levels; any value given is sent as it is; '' = never send it")
    p.add_argument("--think", action="store_true", help="leave thinking to the server's default (the old behaviour; the thinking block uses the answer length)")
    p.add_argument("--no-answer-hint", action="store_true", help="do not end every user message with 'Please answer in at least three full sentences.'")
    p.add_argument("--legacy", action="store_true", help="the v0.3.7 settings: --think, --no-answer-hint and --max-tokens 128 (comparable with the old records)")
    p.add_argument("--system", help="the system message ('neutral' = the default without 'Answer briefly.'; any other text is used as it is; default: the original text)")
    p.add_argument("--hint", help="the sentence added to every user message instead of the default one")
    p.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0, greedy)")
    p.add_argument("--empty-marker", default="(no visible answer)", help="what goes into the history when an answer has no visible text (default '(no visible answer)'; '' stores an empty answer)")
    p.add_argument("--no-cache-prompt", action="store_true", help="send cache_prompt false, so the server re-reads the whole history every turn (slow; a check that a deep turn's answer is the same without the cached state, not a speed run)")
    p.add_argument("--full-answers", action="store_true", help="write the whole visible answer of every turn into the run json (answer_text), not only the first 400 characters (answer_head); assemble leaves it out of the record. Unlike --save-answers (one answers file of a reference run, to force later runs), this keeps EVERY run's own answers beside its result, so the same-meaning gate can read each A/B arm. --no-keep-answers wins")
    p.add_argument("--no-keep-answers", action="store_true", help="do not save the first 400 characters of every answer in the run")
    p.add_argument("--min-median-answer", type=int, default=MIN_MEDIAN_ANSWER, help="warn when the median answer is under this many tokens (default %d)" % MIN_MEDIAN_ANSWER)
    p.add_argument("--ignore-eos", action="store_true", help="make every answer exactly --max-tokens long (the model may ramble)")
    p.add_argument("--ignore-eos-from-depth", type=int, default=None, help="depth in tokens from which every answer is forced to --max-tokens long with ignore_eos, "
                   "so deep bands have decode turns; set it the same on every arm")
    p.add_argument("--save-answers", help="write every answer's full text to this JSON file (after each turn) for a later --force-answers run (KV27B-2)")
    p.add_argument("--force-answers", help="teacher forcing: put the answers of a --save-answers file into the history instead of this run's own, so every prompt equals the reference run's; "
                   "each turn then records agree (tokens before the first difference, match ratio) of this run's answer against the reference answer (KV27B-2)")
    p.add_argument("--stats-pid", type=int, help="llama-server's pid, to read the plugin's counters (needs --stats-log and NJAE_STATS_SIGNAL=1)")
    p.add_argument("--stats-log", help="the server's stderr log file")
    p.add_argument("--monitor-pid", type=int, help="llama-server's pid: VRAM, process RAM, free RAM and CPU peaks are sampled during the run (the bench-report sampler)")
    p.add_argument("--command-line", dest="server_cmd", help="the llama-server command line of this run (ctx, ub, GPU layers, flags go into the record); an 'env A=1 B=2 ' prefix "
                   "records environment variables; @FILE reads the text from a file")
    p.add_argument("--server-log", action="append", help="llama-server's log file (layer counts, threads and buffer sizes are read from it); repeat for stdout and stderr, the plugin prints to stdout")
    p.add_argument("--ub", type=int, default=2048, help="the server's -ub, used for the cost-model fit when the command line does not say (default 2048)")
    p.add_argument("--load-s", type=float, help="seconds from the server start to its first ready answer (measured by the driver)")


def default_args(**over):
    """The `run` options with their defaults (what the command line would give), overridden by keyword: for a driver in Python (bench-report --chat)."""
    p = argparse.ArgumentParser()
    _run_args(p)
    a = p.parse_args([])
    vars(a).update(over)
    return a


def _settings(a):
    """-> (max_tokens, no_think, answer_hint) from the command line: the new defaults, or the v0.3.7 ones under --legacy / --think / --no-answer-hint."""
    legacy = getattr(a, "legacy", False)
    think = legacy or getattr(a, "think", False)
    hint = not (legacy or getattr(a, "no_answer_hint", False))
    mt = a.max_tokens if a.max_tokens is not None else (128 if legacy else 256)
    return mt, not think, hint


def _one(a, url, arm, log=print):
    a.max_tokens, no_think, hint = _settings(a)
    key = _key(url, a.api_key)
    ctx = a.ctx
    sc = server_ctx(url, key)
    if sc and sc < ctx:
        log(f"the server's context is {sc}, below --ctx {ctx}: using {sc}")
        ctx = sc
    if getattr(a, "full_answers", False) and a.no_keep_answers:
        log("--full-answers ignored: --no-keep-answers wins, so no answer text is saved")      # critic cdb7198b L2: never silent
    stats = Stats(a.stats_pid, a.stats_log) if a.stats_pid and a.stats_log else None
    script = load_script(a.script) if a.script else None
    log(f"conversation: arm {arm}, {url}, context {ctx}, {a.max_tokens} tokens per answer, seed {a.seed}, temperature {a.temperature}, system {'neutral' if a.system == 'neutral' else ('custom' if a.system else 'original')}, thinking {'off' if no_think else 'server default'}, answer hint {'on' if hint else 'off'}")
    cmd = a.server_cmd or ""
    try:
        if cmd.startswith("@"):                  # --command-line @FILE: the text is in a file (quotes and spaces survive PowerShell's argument passing)
            with open(cmd[1:], encoding="utf-8-sig") as f:
                cmd = f.read().strip()
    except OSError as ex:
        log(f"command line file not read: {ex}")
        cmd = ""
    run = run_conversation(url, arm, ctx, a.max_tokens, a.seed, key, a.model, a.timeout, stats, a.max_turns, script, no_think, a.ignore_eos, log, a.monitor_pid,
                           model_drive(cmd) if os.name == "nt" else None, hint, a.min_median_answer,
                           NEUTRAL_SYSTEM if a.system == "neutral" else a.system, a.temperature, a.empty_marker, a.hint, not a.no_keep_answers, a.ignore_eos_from_depth, getattr(a, "reasoning_effort", None), a.save_answers, a.force_answers, sample_resources=getattr(a, "sample_resources", True), full_answers=getattr(a, "full_answers", False), cache_prompt=not getattr(a, "no_cache_prompt", False))
    try:
        import moe_cache_record as rr
        lines = []
        for lf in (a.server_log or []):
            if os.path.exists(lf):
                with open(lf, "rb") as f:
                    lines += f.read(40_000_000).decode("utf-8", "replace").splitlines()
        run["command_line"] = cmd
        run["settings"] = rr.settings_from(cmd, env={}, log_lines=lines)
        run["server_log_facts"] = rr.parse_llama_log(lines)
    except Exception as ex:
        log(f"settings not read: {type(ex).__name__}: {ex}")
    ub = (run.get("settings") or {}).get("ub") if isinstance(run.get("settings"), dict) else None
    try:
        ub = int(ub) if ub else a.ub
    except (TypeError, ValueError):
        ub = a.ub
    fit = cost_fit(run["turns"], ub)
    run["cost_fit"] = fit
    log("cost-model fit per turn (prompt time = A per pass + B per 1k tokens + C per 1k tokens x 1k depth): " + (json.dumps(fit) if fit else "not enough turns")
        + "; A and B separate only with a second -ub (the -ub 4096 arm)")
    if a.load_s is not None:
        run["load_s"] = round(a.load_s, 1)
    return run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--url", required=True); p.add_argument("--arm", required=True, help="stock or njae (a label)"); p.add_argument("--out"); _run_args(p)
    p = sub.add_parser("ab"); p.add_argument("--stock-url", required=True); p.add_argument("--plugin-url", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--order", default="stock,moe-cache,moe-cache,stock"); _run_args(p)
    for q in (p,):
        q.add_argument("--llama-server"); q.add_argument("--backend"); q.add_argument("--baseline"); q.add_argument("--other-programs")
        q.add_argument("--cache", choices=["cold", "warm"]); q.add_argument("--model-file"); q.add_argument("--model-url")
    p = sub.add_parser("assemble"); p.add_argument("runs", nargs="+"); p.add_argument("--out", required=True)
    p.add_argument("--model", help="the model .gguf (hashes and quant are read from it)"); p.add_argument("--llama-server"); p.add_argument("--backend"); p.add_argument("--model-url")
    p.add_argument("--command-line"); p.add_argument("--baseline"); p.add_argument("--other-programs"); p.add_argument("--cache", choices=["cold", "warm"])
    p = sub.add_parser("table"); p.add_argument("file"); p.add_argument("--turns", action="store_true", help="also the per-turn table of every run")
    p = sub.add_parser("spread"); p.add_argument("file", help="a bench record (assemble's output) or a run file")
    a = ap.parse_args(argv)

    if a.cmd == "spread":
        d = json.load(open(a.file, encoding="utf-8-sig"))
        print(spread_table(d["runs"] if "runs" in d else [d]))
        return 0
    if a.cmd == "run":
        run = _one(a, a.url, a.arm)
        text = json.dumps(run, indent=1)
        if a.out:
            open(a.out, "w", encoding="utf-8").write(text)
        print(band_table([run]))
        return 0 if not run["stop_reason"].startswith("error") else 1
    if a.cmd == "ab":
        os.makedirs(a.out_dir, exist_ok=True)
        kinds = [k.strip() for k in a.order.split(",") if k.strip()]
        runs = []
        for i, k in enumerate(kinds, 1):
            url = a.stock_url if k == "stock" else a.plugin_url
            run = _one(a, url, k)
            open(os.path.join(a.out_dir, f"{i}-{k}.json"), "w", encoding="utf-8").write(json.dumps(run, indent=1))
            runs.append(run)
        a.model = a.model_file
        rec = build_record(runs, a)
        open(os.path.join(a.out_dir, "record.json"), "w", encoding="utf-8").write(json.dumps(rec, indent=1, ensure_ascii=False))
        print(band_table(runs))
        return 0
    if a.cmd == "assemble":
        runs = [json.load(open(f, encoding="utf-8-sig")) for f in a.runs]
        rec = build_record(runs, a)
        import moe_cache_record as rr
        errs = rr.validate(rec, rr.load_schema()) if rr.load_schema() else []
        for e in errs:
            print("record: " + e, file=sys.stderr)
        open(a.out, "w", encoding="utf-8").write(json.dumps(rec, indent=1, ensure_ascii=False))
        print(band_table(runs))
        return 1 if errs else 0
    if a.cmd == "table":
        d = json.load(open(a.file, encoding="utf-8-sig"))
        runs = d["runs"] if "runs" in d and "record_schema" in d else [d]
        for r in runs:
            r.setdefault("final_depth", r.get("prompt_tokens"))
            r.setdefault("ctx", d.get("settings", {}).get("ctx", 65536) if "settings" in d else 65536)
            r.setdefault("stop_reason", "")
            r.setdefault("seed", "-")
        print(band_table(runs))
        if a.turns:
            for r in runs:
                print(f"\n{r['arm']}:\n" + turn_table(r))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
