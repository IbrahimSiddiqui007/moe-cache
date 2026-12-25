#!/usr/bin/env python3
"""LAUNCHER-1744: the launcher's wiring of the GPU spill watch and the stall heartbeat (bin/moe_cache.py watches_start / watches_end, the reader-thread feed, the off flags).
A fake child process, fake PDH readings and a fake /slots: no server, no GPU.   python3 tests/vram_watch_wiring_test.py"""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-vramwatch-wiring-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ.pop("MOE_CACHE_VRAM_WATCH", None); os.environ.pop("MOE_CACHE_STALL_WATCH", None)
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

said = []
mc.say = lambda m, err=False: said.append(m)

class FakeP:
    def __init__(self, polls):
        self.pid, self.n = 4242, polls
    def poll(self):
        self.n -= 1
        return None if self.n > 0 else 0

class FakeSampler:
    def __init__(self, rows):
        self.rows = list(rows)
    def sample(self):
        return self.rows.pop(0) if self.rows else (None, None)

HOST = [b"sched_reserve:  Vulkan_Host compute buffer size =   342.45 MiB\n", b"llama_context:  Vulkan_Host  output buffer size =     3.79 MiB\n"]
CMD = ["llama-server", "-m", "x.gguf", "-ub", "2048", "--n-cpu-moe", "7", "--port", "8080"]
SLOTS = json.dumps([{"id": 0, "is_processing": False, "id_task": 1, "n_prompt_tokens_processed": 0, "next_token": [{"n_decoded": 0}]}])

print("Windows: spill watch and heartbeat start at ready, the pinned lines are fed, a spill is said, the summary comes at the end")
said.clear(); mc.WATCH_OFF[:] = []
seen = {"ready": True, "host_buf": HOST, "any_buf": True}
rows = [(13100, 663.0)] * 4 + [(12900, 900.0)] * 3
mc.watches_start(CMD, {}, FakeP(30), seen, 8080, windows=True, thread=False, http_get=lambda: (200, SLOTS), others=lambda: 2400.0,
                 sampler=FakeSampler(rows), sleep=lambda s: None, clock=lambda: 0.0)
check(len(seen.get("watch_feed") or []) == 2, f"two line feeds: the pinned lines and the heartbeat ({len(seen.get('watch_feed') or [])})")
check(any(m.startswith("moe-cache: GPU spill watch: on") for m in said), "spill watch start line at ready")
check(not any("dedicated to shared" in m for m in said if m.startswith("moe-cache: GPU spill watch: on")), "pinned sizes known from the ready lines: the full mode")
said.clear()
seen = {"ready": True, "host_buf": HOST, "any_buf": True}
class FeedFirst(FakeSampler):
    """the plugin's pinned line reaches the reader feed before the first reading, as in a real start (it is printed at its allocation)"""
    def sample(self):
        if not getattr(self, "fed", False):
            self.fed = True
            for f in seen["watch_feed"]:
                f(b"moe-cache: pinned host buffer: +317.00 MiB for hand-over compute, plugin total 317.00 MiB\n")
        return FakeSampler.sample(self)
mc.watches_start(CMD, {}, FakeP(30), seen, None, windows=True, thread=False, others=lambda: 2400.0,
                 sampler=FeedFirst([(13100, 663.0)] * 4 + [(12900, 900.0)] * 3), sleep=lambda s: None, clock=lambda: 0.0)
check(sum(m.startswith("moe-cache: warning: GPU spill:") for m in said) == 1, f"one spill warning, with the plugin's pinned line fed through the reader feed ({[m[:60] for m in said]})")
check(any("--n-cpu-moe 8" in m and "other programs hold 2400 MiB" in m for m in said), "the warning names the others and the labelled hint from the command's --n-cpu-moe")
check(not any("stall heartbeat" in m for m in said), "no port: no heartbeat")
said.clear()
mc.watches_end(seen)
check(len(said) == 1 and said[0].startswith("moe-cache: GPU spill watch:") and "readings" in said[0], f"the summary line at the end ({said})")

print("Linux: no spill watch, the heartbeat only")
said.clear()
seen = {"ready": True}
mc.watches_start(CMD, {}, FakeP(4), seen, 8080, windows=False, thread=False, http_get=lambda: (200, SLOTS), sleep=lambda s: None, clock=lambda: 0.0)
check(not any("spill" in m for m in said) and "vram_state" not in seen, "no spill line, no state")
check(any(m.startswith("moe-cache: stall heartbeat: on") for m in said) and len(seen["watch_feed"]) == 1, "the heartbeat's start line and its line feed")
said.clear(); mc.watches_end(seen)
check(said == [], "no summary on Linux")

print("the off flags")
said.clear(); mc.WATCH_OFF[:] = ["--no-vram-watch", "--no-stall-watch"]
seen = {"ready": True}
mc.watches_start(CMD, {}, FakeP(4), seen, 8080, windows=True, thread=False, http_get=lambda: (200, SLOTS), sleep=lambda s: None, clock=lambda: 0.0)
check(any("GPU spill watch: off" in m for m in said) and any("stall heartbeat: off" in m for m in said) and len(seen["watch_feed"]) == 1 and seen.get("pinned") is not None, f"both off, one line each; only the pinned lines are still fed (the opt-in paging watch reads them) ({said})")
mc.WATCH_OFF[:] = []
os.environ["MOE_CACHE_STALL_WATCH"] = "0"
said.clear(); seen = {"ready": True}
mc.watches_start(CMD, {}, FakeP(4), seen, 8080, windows=False, thread=False, http_get=lambda: (200, SLOTS), sleep=lambda s: None, clock=lambda: 0.0)
check(said == ["moe-cache: stall heartbeat: off (--no-stall-watch or MOE_CACHE_STALL_WATCH=0)"], f"the env turns the heartbeat off ({said})")
os.environ.pop("MOE_CACHE_STALL_WATCH")
a, extra, _ = mc.parse_args(["x.gguf", "--no-vram-watch"]) if hasattr(mc, "parse_args") else (None, None, None)
if a is not None:
    check(mc.WATCH_OFF == ["--no-vram-watch"] and a.no_vram_watch, "the launcher flag is parsed into WATCH_OFF")
mc.WATCH_OFF[:] = []

print("--device none: no spill watch")
said.clear(); seen = {"ready": True}
mc.watches_start(CMD + ["--device", "none"], {}, FakeP(4), seen, None, windows=True, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
check(said == [] and "vram_state" not in seen, f"nothing ({said})")

print("the API key reaches the /slots poll")
got = {}
def fake_http(url, body=None, api_key=None, timeout=10):
    got.update(url=url, key=api_key, timeout=timeout)
    return 200, SLOTS
old = mc.http; mc.http = fake_http
said.clear()
mc.watches_start(CMD, {"LLAMA_API_KEY": "k123"}, FakeP(4), {"ready": True}, 8080, windows=False, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
mc.http = old
check(got.get("url") == "http://127.0.0.1:8080/slots" and got.get("key") == "k123", f"loopback /slots with the server's key ({got.get('url')})")

print("critic F1: --sleep-idle-seconds N: no /slots request (it would wake the server and keep it awake), the start line says log-only")
for sleep_arg in (["--sleep-idle-seconds", "300"], ["--sleep-idle-seconds=60"]):
    got.clear(); said.clear(); mc.http = fake_http
    mc.watches_start(CMD + sleep_arg, {}, FakeP(4), {"ready": True}, 8080, windows=False, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
    mc.http = old
    check("url" not in got, f"{sleep_arg}: no /slots request ({got.get('url')})")
    check(any("stall heartbeat: log-only (--sleep-idle-seconds" in m for m in said), f"{sleep_arg}: log-only start line ({said[:2]})")
got.clear(); said.clear(); mc.http = fake_http
mc.watches_start(CMD + ["--sleep-idle-seconds", "-1"], {}, FakeP(4), {"ready": True}, 8080, windows=False, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
mc.http = old
check(got.get("url") == "http://127.0.0.1:8080/slots", "--sleep-idle-seconds -1 (llama.cpp's 'disabled'): /slots is polled as usual")

print("the reader feed in run_child_once: every line reaches the watches (source check)")
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402  (the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
i = src.index("def run_child_once(")
body = src[i:i + 40000]
check('for f in seen.get("watch_feed") or ():' in body and "watches_start(cmd, env, p, seen, port)" in body and "watches_end(seen)" in body, "feed, start and end are wired in run_child_once")
check(body.index("watches_end(seen)") < body.index("say_exit(rc, seen"), "the summary comes before the exit verdict")

print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
