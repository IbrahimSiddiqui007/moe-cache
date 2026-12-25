#!/usr/bin/env python3
"""LAUNCHER-1744: the stall heartbeat (planner/stall_watch.py) on fake /slots JSON (the b13565 shape: server-context.cpp:884-903) and recorded log lines. No server.
   python3 tests/stall_watch_test.py"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import stall_watch as sw   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def slot(sid, task, proc, pp, dec, flat=False):
    """One slot as b13565's to_json gives it (the fields the watch reads, plus a few it does not); flat=True: an older build's top-level n_decoded."""
    s = {"id": sid, "n_ctx": 65536, "speculative": False, "is_processing": proc}
    if task is not None:
        s.update(id_task=task, n_prompt_tokens=pp + 10, n_prompt_tokens_processed=pp, n_prompt_tokens_cache=0, params={})
        if flat:
            s["n_decoded"] = dec
        else:
            s["next_token"] = [{"has_next_token": proc, "has_new_line": False, "n_remain": -1, "n_decoded": dec}]
    return s

def J(*slots):
    return json.dumps(list(slots))

def run_seq(w, seq):
    """seq: [(t, slots json or 'noanswer')] -> every event of the ticks, in order."""
    out = []
    for t, x in seq:
        if x == "noanswer":
            w.feed_noanswer(t)
        else:
            w.feed_slots(t, sw.parse_slots(x))
        out += w.tick(t)
    return out

print("parse /slots")
p = sw.parse_slots(J(slot(0, 7, True, 2048, 15), slot(1, None, False, 0, 0)))
check(p == [(0, 7, True, 2048, 15), (1, None, False, 0, 0)], f"next_token[0].n_decoded and n_prompt_tokens_processed are read ({p})")
check(sw.parse_slots(J(slot(0, 7, True, 5, 9, flat=True)))[0][4] == 9, "an older build's top-level n_decoded too")
check(sw.parse_slots("not json") is None and sw.parse_slots('{"error": 1}') is None, "a non-list answer is not a slot list")

print("healthy decode at 20 tok/s: no alarm")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 + 2 * i, J(slot(0, 1, True, 4096, 40 * (i + 1)))) for i in range(100)]
ev = run_seq(w, seq)
check(ev == [], f"no event ({ev[:1]})")
check(w.phase == "decode" and w.decode_s() == sw.DECODE_FLOOR_S, f"decode threshold is the 10 s floor at 2 s gaps... ({w.decode_s()})")

print("decode stalls: one warning at 10 s, one resumed line")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 + 2 * i, J(slot(0, 1, True, 4096, 40 * (i + 1)))) for i in range(10)]
seq += [(22 + 2 * i, J(slot(0, 1, True, 4096, 400))) for i in range(8)]              # flat from t=20
seq += [(40, J(slot(0, 1, True, 4096, 401)))]
ev = run_seq(w, seq)
kinds = [e["kind"] for e in ev]
check(kinds == ["stall", "resumed"], f"stall then resumed ({kinds})")
check(ev and ev[0]["phase"] == "decode" and ev[0]["answered"] is True and 10 <= ev[0]["for"] <= 12, f"decode stall, /slots answered, said at 10-12 s ({ev[0] if ev else None})")
check("at least" in sw.event_line(ev[0]) and "not stopped" in sw.event_line(ev[0]) and "not measured" in sw.event_line(ev[0]), "the stall line (N2 'at least', never stops the server, labelled)")

print("B2: a slow first prompt batch (-ub 4096 at 24 tok/s = 170 s) does not alarm; a really stuck one does")
w = sw.StallWatch(ub=4096)
check(abs(w.prompt_s() - 4096 / 20) < 0.01, f"first-batch limit -ub / 20 tok/s ({w.prompt_s():.0f} s)")
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 * i, J(slot(0, 1, True, 0, 0))) for i in range(1, 86)] + [(172, J(slot(0, 1, True, 4096, 0)))]
check(run_seq(w, seq) == [], "170 s first batch: no alarm")
check(abs(w.prompt_s() - 3 * 172) < 0.01, f"then the limit is 3 x the slowest batch ({w.prompt_s():.0f} s)")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 * i, J(slot(0, 1, True, 0, 0))) for i in range(1, 20)]
ev = run_seq(w, seq)
check([e["kind"] for e in ev] == ["stall"] and ev[0]["phase"] == "prompt" and 30 <= ev[0]["for"] <= 32, f"-ub 512 prompt flat for 30 s: one prompt stall ({ev[:1]})")

print("the first decode step after a long prompt takes the prompt limit")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 0, 0))), (2, J(slot(0, 1, True, 2048, 0))), (4, J(slot(0, 1, True, 4096, 0))), (6, J(slot(0, 1, True, 4096, 1)))]
seq += [(6 + 2 * i, J(slot(0, 1, True, 4096, 1))) for i in range(1, 9)]          # 16 s with one token: still under the prompt limit (>= 30 s)
check(run_seq(w, seq) == [], "16 s after the first token: no decode alarm yet")

print("V2-2: two slots: one decodes, the other's long prompt batch is the progress")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 100, 5), slot(1, 2, True, 0, 0)))]
for i in range(1, 15):          # slot 0 is flat while slot 1's prompt moves every 4 s (llama.cpp runs them in one batch loop)
    seq.append((2 * i, J(slot(0, 1, True, 100, 5), slot(1, 2, True, 2048 * (i // 2), 0))))
check(run_seq(w, seq) == [], "a flat slot during another slot's progress is not a stall (server-level progress)")

print("V2-4: back-to-back requests on one slot (n_prompt_tokens_processed resets)")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0))), (2, J(slot(0, 1, True, 512, 0))), (4, J(slot(0, 1, True, 512, 3))), (6, J(slot(0, 1, True, 512, 6))),
       (8, J(slot(0, 2, True, 0, 0))), (10, J(slot(0, 2, True, 512, 0))), (12, J(slot(0, 2, True, 512, 2)))]
ev = run_seq(w, seq)
check(ev == [] and w.last_move_t == 12, f"a new id_task counts as progress, the drop of its counters is not read as going back ({ev}, {w.last_move_t})")

print("idle: no alarm, a stall ends when the server goes idle")
w = sw.StallWatch()
check(run_seq(w, [(10 * i, J(slot(0, 1, False, 4096, 300))) for i in range(30)]) == [], "idle for 5 min: nothing")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 * i, J(slot(0, 1, True, 0, 0))) for i in range(1, 17)] + [(40, J(slot(0, 1, False, 0, 0)))]
ev = run_seq(w, seq)
check([e["kind"] for e in ev] == ["stall", "resumed"] and ev[1]["idle"] and "idle again" in sw.event_line(ev[1]), f"stalled, then the request ended ({[e['kind'] for e in ev]})")

print("V2-3: /slots not answering")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0))), (2, J(slot(0, 1, True, 512, 1)))] + [(2 + 2 * i, "noanswer") for i in range(1, 25)]
ev = run_seq(w, seq)
check(ev == [], f"50 s without an answer (a slot restore or a checkpoint can do that): no alarm ({ev[:1]})")
seq = [(52 + 2 * i, "noanswer") for i in range(1, 8)]
ev = run_seq(w, seq)
check([e["kind"] for e in ev] == ["stall"] and ev[0]["answered"] is False and "does not answer" in sw.event_line(ev[0]), f"over 60 s: one 'does not answer' stall ({ev[:1]})")
w = sw.StallWatch()
check(run_seq(w, [(0, J(slot(0, 1, False, 0, 0)))] + [(10 * i, "noanswer") for i in range(1, 20)]) == [], "no answer while idle: nothing (not busy)")

print("B5: log-only mode never alarms on decode")
w = sw.StallWatch(ub=512)
w.feed_unavailable(0, 401)
ev = w.tick(0)
check([e["kind"] for e in ev] == ["log_only"] and "HTTP 401" in sw.event_line(ev[0]) and "not seen" in sw.event_line(ev[0]), "one line: log-only, decode stalls not seen")
out = []
for t in range(0, 300, 2):
    out += w.tick(t)
check(out == [], "5 min with no log line at all (a healthy decode): nothing")
w.feed_log(300, "slot update_slots: id  0 | task 3 | prompt processing, n_tokens =   2048, progress = 0.25, t =   3.10 s / 660.32 tokens per second")
w.feed_log(304, b"slot update_slots: id  0 | task 3 | prompt processing, n_tokens =   4096, progress = 0.50, t =   7.10 s / 576.90 tokens per second")
out = []
for t in range(304, 304 + 40, 2):
    out += w.tick(t)
check([e["kind"] for e in out] == ["stall"] and out[0]["phase"] == "prompt" and out[0]["answered"] is None, f"prompt progress stopped at 50 %: one log-only prompt stall ({out[:1]})")
w.feed_log(350, "slot update_slots: id  0 | task 3 | prompt processing, n_tokens =   6144, progress = 0.75, t =  50 s / 120 tokens per second")
check([e["kind"] for e in w.tick(350)] == ["resumed"], "the next progress line: resumed")
w2 = sw.StallWatch()
w2.feed_unavailable(0, 404)
w2.tick(0)
w2.feed_log(1, "slot update_slots: prompt processing, n_tokens = 100, progress = 1.00, t = 3.0 s / 33 tokens per second")
check(all(w2.tick(t) == [] for t in range(1, 200, 2)), "a prompt that reached 100 % is not watched (decode follows: not visible)")

print("V2-1: device lost (Vulkan, b13565 texts)")
w = sw.StallWatch()
w.feed_log(5, "ggml_vulkan: device lost on Vulkan0, likely caused by previous submission (nodes 10 to 20):")
w.feed_log(5, "ggml_vulkan: device lost on Vulkan0")
ev = w.tick(5)
check([e["kind"] for e in ev] == ["device_lost"], f"said once ({[e['kind'] for e in ev]})")
ln = sw.event_line(ev[0])
check("still running" in ln and "every request" in ln and "stop it and start again" in ln and "exit" not in ln, "the line: still running, every request fails, stop and start (no 'exits')")
w = sw.StallWatch()
w.feed_log(1, "srv  update_slots: decode() failed: some other error")
check(w.tick(1) == [], "a decode() failure without a device-lost line is not called a device lost")

print("lines, flags")
check(sw.start_line(True).startswith("moe-cache: stall heartbeat: on") and "--no-stall-watch" in sw.start_line(True) and "never stops" in sw.start_line(True), "start line names the off flag and that it takes no action")
check("off" in sw.start_line(False) and sw.plan_line(True).startswith("stall heartbeat: on"), "off line, plan line")
check(sw.enabled([], {}) and not sw.enabled(["--no-stall-watch"], {}) and not sw.enabled([], {"MOE_CACHE_STALL_WATCH": "0"}) and sw.enabled(["--exact", "--stock"], {}), "off flag and env; --exact / --stock keep it")

print("the poller, fake /slots and clock")
answers = [(200, J(slot(0, 1, True, 0, 0)))] + [(200, J(slot(0, 1, True, 512, 1)))] * 20 + [(404, "")] + [(200, J(slot(0, 1, True, 512, 1)))] * 3
calls, said, slept, t = [], [], [], {"v": 0.0}
def get_slots():
    calls.append(1)
    return answers.pop(0)
def sleep(s):
    slept.append(s); t["v"] += s
w = sw.StallWatch(ub=512)
sw.run(w, get_slots, said.append, lambda: t["v"] < 200, lambda: True, sleep=sleep, clock=lambda: t["v"])
check(said and said[0].startswith("moe-cache: stall heartbeat: on"), "start line first")
check(any("no progress for at least" in m for m in said), f"the flat decode was said ({said[1:3]})")
check(any("not available here (HTTP 404)" in m for m in said), "404: log-only, said")
check(len(calls) == 22, f"no /slots poll after log-only ({len(calls)})")
check(slept[0] == sw.POLL_BUSY_S, "busy: polls every 2 s")
said = []
sw.run(sw.StallWatch(), lambda: (200, J(slot(0, None, False, 0, 0))), said.append, iter([True] * 4 + [False] * 5).__next__, lambda: True, sleep=slept.append, clock=lambda: 0.0)
check(slept[-1] == sw.POLL_IDLE_S, "idle: polls every 10 s")
said = []
sw.run(sw.StallWatch(), lambda: 1 / 0, said.append, lambda: True, lambda: True, sleep=lambda s: None, clock=lambda: 0.0)
check(len(said) == 2 and "stopped (ZeroDivisionError" in said[1], f"an error stops it with one line, no exception ({said})")
said = []
sw.run(sw.StallWatch(), get_slots, said.append, lambda: False, lambda: False, sleep=lambda s: None)
check(said == [], "the server ends before ready: nothing said")

print("critic N1: each error status 401 / 403 / 405 / 501 switches the poller to log-only, and it stops polling")
for st in (401, 403, 405, 501):
    calls = {"n": 0}; said = []; t = {"v": 0.0}
    def get_st(st=st):
        calls["n"] += 1
        return (st, "")
    def sl(x):
        t["v"] += x
    sw.run(sw.StallWatch(), get_st, said.append, lambda: t["v"] < 30, lambda: True, sleep=sl, clock=lambda: t["v"])
    check(calls["n"] == 1 and any(f"(HTTP {st})" in m for m in said), f"HTTP {st}: log-only after one request ({calls['n']} requests)")

print("critic N3: /slots never answers from the start: log-only, said once, no more requests")
calls = {"n": 0}; said = []; t = {"v": 0.0}
def get_none():
    calls["n"] += 1
    return (0, "")
def sl(x):
    t["v"] += x
sw.run(sw.StallWatch(), get_none, said.append, lambda: t["v"] < 400, lambda: True, sleep=sl, clock=lambda: t["v"])
lo = [m for m in said if "not available here" in m]
check(len(lo) == 1 and "no answer for" in lo[0] and "since the start" in lo[0], f"one log-only line naming the silence ({lo})")
n_at = calls["n"]
check(n_at <= 61 // 10 + 3, f"it stopped polling after the switch ({n_at} requests in 400 s)")
w3 = sw.StallWatch(); w3.feed_slots(0, [(0, 1, True, 10, 0)]); w3.feed_noanswer(1)
check(not w3.noanswer_from_start(500), "a server that answered once is not switched by a later silence (the busy-no-answer stall rule covers it)")

print("critic F1: log-only from the start (--sleep-idle-seconds): no /slots request at all, and the start line says why")
calls = {"n": 0}; said = []; t = {"v": 0.0}
def get_any():
    calls["n"] += 1
    return (200, J(slot(0, None, False, 0, 0)))
w4 = sw.StallWatch(); w4.start_log_only("--sleep-idle-seconds 300: a /slots request would wake the server")
sw.run(w4, get_any, said.append, lambda: t["v"] < 60, lambda: True, sleep=sl, clock=lambda: t["v"])
check(calls["n"] == 0, f"no /slots request ({calls['n']})")
check(said and "log-only (--sleep-idle-seconds 300" in said[0] and "no /slots requests" in said[0], f"start line ({said[:1]})")
w4.feed_log(1.0, "ggml_vulkan: device lost on Vulkan0")
check([e["kind"] for e in w4.tick(2.0)] == ["device_lost"], "device lost is still said in log-only mode")

print("critic N2: the event list is only touched under the lock (a threaded test could not hit the race in CPython; checked on the source instead)")
src = open(os.path.join(HERE, "planner", "stall_watch.py"), encoding="utf-8").read()
uses = [l.strip() for l in src.splitlines() if "self.pending" in l]
check(uses == ["self.pending = []", "self.pending.append(ev)", "out, self.pending = self.pending, []"], f"self.pending: set once, appended in _emit, swapped in tick ({uses})")
check("def _emit(self, ev):\n        with self.lock:\n            self.pending.append(ev)" in src and "with self.lock:\n            out, self.pending = self.pending, []" in src, "_emit and tick hold the lock")
import threading as _th
check(isinstance(sw.StallWatch().lock, type(_th.Lock())), "the lock is a real threading lock")

print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
