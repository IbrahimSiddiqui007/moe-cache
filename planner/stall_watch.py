"""LAUNCHER-1744 (owner E-390 Track B item 4): the stall heartbeat. Says, while llama-server runs, when it has made no progress on a request for too long, and when the
GPU driver reset the device (device lost). It never stops or restarts the server (a restart would be a default change: an owner decision, plan v2 B3).

Signal (llama.cpp b13565, checked at the source): /slots is answered while a decode or a prompt batch runs (server-context.cpp:5095 yield_to_queue, :3276 SLOT_GET allowed while
yielding), so a stuck GPU step shows as "answered, a slot processing, its counters flat". Counters per slot: next_token[0].n_decoded (decode) and n_prompt_tokens_processed
(prompt; reset per task, :4640, so compared only within one id_task). Progress is judged for the whole server (V2-2): any slot's counters moving is progress.
/slots unavailable (--no-slots, a key we do not have, an old build): log-only mode, the prompt alarm from llama.cpp's progress line only (printed per batch once a prompt
has run 3 s, :807), never a decode alarm (llama.cpp prints nothing per token).

A device lost does not end the server in b13565 (ggml-vulkan.cpp:294 sets a flag; the server logs "decode() failed" and aborts the slots, :3953): it keeps running and every
later request fails. The line says so.

Thresholds, rules of ours, NOT measured: decode max(10 s, 20 x the median time per decoded token), prompt max(30 s, 3 x the longest gap between prompt moves seen in this
server; before the first one: -ub / 20 tok/s), /slots not answering max(60 s, the prompt threshold) (V2-3). Pure StallWatch first (tests feed it fake /slots JSON and log
lines), the poller thread below it. Nothing here raises into the launcher."""
import json, os, re, statistics, threading, time

DECODE_FLOOR_S = 10.0          # owner's figure (E-390)
PREFILL_FLOOR_S = 30.0         # owner's figure (E-390)
DECODE_MULT = 20.0
PREFILL_MULT = 3.0
FIRST_BATCH_TOKS_S = 20.0      # a deliberately low prompt rate for the first batch (B2: a slow CPU-heavy machine runs ~24 tok/s)
NOANSWER_FLOOR_S = 60.0        # V2-3: slot restore, a checkpoint or a KV copy can hold /slots for seconds on a healthy server
POLL_BUSY_S = 2.0
POLL_IDLE_S = 10.0
SLOTS_TIMEOUT_S = 3.0

RULE_LABEL = "rules of ours, not measured"

PROGRESS_RE = re.compile(r"prompt processing, n_tokens = \s*(\d+), progress = ([\d.]+)")
DEVICE_LOST_RE = re.compile(r"ggml_vulkan: device lost\b|vk::DeviceLostError|ErrorDeviceLost")    # Vulkan only: the CUDA / HIP texts are not checked at the source (V2-1)


def enabled(argv=None, env=None):
    """False with --no-stall-watch or MOE_CACHE_STALL_WATCH=0. --exact and --stock keep it (it changes no token and takes no action)."""
    e = os.environ if env is None else env
    return "--no-stall-watch" not in (argv or []) and e.get("MOE_CACHE_STALL_WATCH", "") != "0"


def parse_slots(text):
    """/slots JSON -> [(id, id_task, processing, prompt_done, decoded)], or None when it is not a slot list."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(d, list):
        return None
    out = []
    for s in d:
        if not isinstance(s, dict):
            continue
        nt = s.get("next_token")
        dec = 0
        if isinstance(nt, list) and nt and isinstance(nt[0], dict):
            dec = int(nt[0].get("n_decoded") or 0)
        elif isinstance(nt, dict):
            dec = int(nt.get("n_decoded") or 0)
        elif "n_decoded" in s:                     # an older build's flat field
            dec = int(s.get("n_decoded") or 0)
        out.append((s.get("id"), s.get("id_task"), bool(s.get("is_processing")), int(s.get("n_prompt_tokens_processed") or 0), dec))
    return out


class StallWatch:
    """feed_slots / feed_noanswer / feed_unavailable / feed_log with a time, then tick(t) -> [events]. An event: {kind: 'stall' | 'resumed' | 'device_lost' | 'log_only', ...}."""
    def __init__(self, ub=512):
        self.ub = max(1, int(ub or 512))
        self.log_only = False
        self.busy = False
        self.phase = None                     # 'decode' or 'prompt' while busy
        self.state = {}                       # slot id -> (id_task, prompt_done, decoded)
        self.last_move_t = None
        self.dec_gaps, self.pp_gaps = [], []
        self.noanswer_since = None
        self.stalled = None                   # the event said for the current stall, or None
        self.lost_said = False
        self.pending = []
        self.lock = threading.Lock()         # critic N2: feed_log (reader thread) appends while tick (poller thread) takes the list
        self.answered = False                 # critic N3: /slots answered at least once
        self.log_only_why = None              # why the heartbeat is log-only from the start (critic F1: --sleep-idle-seconds)
        self.log_pp = None                    # log-only: (t, progress) of the last progress line

    # -- thresholds --
    def decode_s(self):
        if len(self.dec_gaps) >= 5:
            return max(DECODE_FLOOR_S, DECODE_MULT * statistics.median(self.dec_gaps[-64:]))
        return max(DECODE_FLOOR_S, self.prompt_s())      # too few steps seen: the first decode step after a prompt takes the prompt threshold
    def prompt_s(self):
        if self.pp_gaps:
            return max(PREFILL_FLOOR_S, PREFILL_MULT * max(self.pp_gaps[-64:]))
        return max(PREFILL_FLOOR_S, self.ub / FIRST_BATCH_TOKS_S)
    def noanswer_s(self):
        return max(NOANSWER_FLOOR_S, self.prompt_s())

    # -- inputs --
    def feed_slots(self, t, slots):
        self.noanswer_since = None
        self.answered = True
        busy = any(p for _, _, p, _, _ in slots)
        moved, kinds, ddec = False, set(), 0
        new = {}
        for sid, task, proc, pp, dec in slots:
            new[sid] = (task, pp, dec)
            old = self.state.get(sid)
            if not proc:
                continue
            if old is None or old[0] != task:
                moved = True; kinds.add("start")            # a new task on this slot: its counters start again (V2-4)
                continue
            if dec > old[2]:
                moved = True; kinds.add("decode"); ddec += dec - old[2]
            elif pp > old[1]:
                moved = True; kinds.add("prompt")
        self.state = new
        if not busy:
            self.busy, self.phase = False, None
            self._resume(t, idle=True)
            self.last_move_t = None
            return
        phase = "prompt" if any(p and dec == 0 for _, _, p, _, dec in slots) else "decode"      # any slot still on its prompt: the larger threshold
        if not self.busy or self.last_move_t is None:
            self.busy, self.phase, self.last_move_t = True, phase, t
            return
        if moved:
            gap = t - self.last_move_t
            if "decode" in kinds and "prompt" not in kinds and self.phase == "decode" and ddec:
                self.dec_gaps.append(gap / ddec)          # the time per token: the poll's 2 s gap divided by the tokens it saw (one gap counts many steps)
            elif "prompt" in kinds:
                self.pp_gaps.append(gap)
            self.last_move_t = t
            self._resume(t)
        self.busy, self.phase = True, phase

    def feed_noanswer(self, t):
        """/slots did not answer (timeout, connection refused while the process lives)."""
        if self.noanswer_since is None:
            self.noanswer_since = t

    def feed_unavailable(self, t, status):
        """/slots answered with an error we cannot get past (401 / 403 / 404 / 501): log-only from here on."""
        if not self.log_only:
            self.log_only = True
            self.busy, self.phase, self.last_move_t = False, None, None
            self._emit({"kind": "log_only", "status": status})

    def start_log_only(self, why):
        """Log-only from the start, no /slots request at all (critic F1: a server started with --sleep-idle-seconds; /slots would wake it and keep it awake)."""
        self.log_only, self.log_only_why = True, why

    def noanswer_from_start(self, t):
        """Critic N3: /slots has never answered and keeps not answering: nothing could fire while busy is unknown, so go log-only and say it."""
        return (not self.answered and not self.log_only and self.noanswer_since is not None and t - self.noanswer_since >= self.noanswer_s())

    def _emit(self, ev):
        with self.lock:
            self.pending.append(ev)

    def feed_log(self, t, line):
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        if not line:
            return
        if DEVICE_LOST_RE.search(line) and not self.lost_said:
            self.lost_said = True
            self._emit({"kind": "device_lost", "line": line.strip()[:200]})
        if self.log_only:
            m = PROGRESS_RE.search(line)
            if m:
                prog = float(m.group(2))
                if self.log_pp is not None and self.log_pp[1] < 1.0:
                    self.pp_gaps.append(t - self.log_pp[0])
                self.log_pp = (t, prog)
                self._resume(t)

    # -- output --
    def _resume(self, t, idle=False):
        if self.stalled is not None:
            ev = {"kind": "resumed", "after": t - self.stalled["since"], "idle": idle}
            self.stalled = None
            self._emit(ev)

    def tick(self, t):
        with self.lock:
            out, self.pending = self.pending, []
        if self.stalled is None:
            ev = None
            if self.log_only:
                if self.log_pp is not None and self.log_pp[1] < 1.0 and t - self.log_pp[0] >= self.prompt_s():
                    ev = {"kind": "stall", "phase": "prompt", "for": t - self.log_pp[0], "since": self.log_pp[0], "answered": None}
            elif self.busy and self.noanswer_since is not None and t - self.noanswer_since >= self.noanswer_s():
                ev = {"kind": "stall", "phase": self.phase, "for": t - min(self.noanswer_since, self.last_move_t or t), "since": self.last_move_t or self.noanswer_since, "answered": False}
            elif self.busy and self.noanswer_since is None and self.last_move_t is not None:
                lim = self.decode_s() if self.phase == "decode" else self.prompt_s()
                if t - self.last_move_t >= lim:
                    ev = {"kind": "stall", "phase": self.phase, "for": t - self.last_move_t, "since": self.last_move_t, "answered": True}
            if ev:
                ev["limit"] = self.decode_s() if ev["phase"] == "decode" else self.prompt_s()
                self.stalled = ev
                out.append(ev)
        return out


def event_line(ev):
    k = ev["kind"]
    if k == "stall":
        what = "decoding" if ev["phase"] == "decode" else "processing the prompt"
        how = {True: "/slots answers but no counter moves", False: "the server's main loop does not answer /slots", None: "no new prompt progress line (log-only)"}[ev["answered"]]
        return (f"moe-cache: warning: llama-server made no progress for at least {ev['for']:.0f} s while {what} ({how}; limit {ev['limit']:.0f} s, {RULE_LABEL}): "
                "the GPU or its driver may be stuck. It is not stopped; if it stays stuck, stop it and start again")
    if k == "resumed":
        return f"moe-cache: llama-server " + ("is idle again" if ev.get("idle") else "is making progress again") + f" after a stall of about {ev['after']:.0f} s"
    if k == "device_lost":
        return ("moe-cache: warning: the GPU driver reset the device (device lost) while llama-server ran. llama-server is still running, but every request "
                "will fail from now on: stop it and start again. Usual causes: a single GPU job longer than Windows' TDR limit (try a smaller -ub), "
                "an overclock or undervolt, or the driver itself")
    if k == "log_only":
        st = ev.get('status')
        why = f"HTTP {st}" if isinstance(st, int) else str(st)
        return (f"moe-cache: stall heartbeat: /slots is not available here ({why}): it now reads llama.cpp's prompt progress lines only, "
                "so a stall while decoding is not seen")
    return None


def start_line(on, log_only_why=None):
    if not on:
        return "moe-cache: stall heartbeat: off (--no-stall-watch or MOE_CACHE_STALL_WATCH=0)"
    if log_only_why:
        return (f"moe-cache: stall heartbeat: log-only ({log_only_why}): no /slots requests; it reads llama.cpp's prompt progress lines only, so a stall while "
                f"decoding is not seen, and a GPU device lost; never stops the server; --no-stall-watch turns it off")
    return (f"moe-cache: stall heartbeat: on (reads /slots every {POLL_BUSY_S:.0f} s during a request; says no progress after {DECODE_FLOOR_S:.0f} s decoding / "
            f"{PREFILL_FLOOR_S:.0f} s on the prompt or more on a slow machine, {RULE_LABEL}, and a GPU device lost; never stops the server; --no-stall-watch turns it off)")


def plan_line(on):
    return "stall heartbeat: " + ("on (warn only; --no-stall-watch)" if on else "off (--no-stall-watch or MOE_CACHE_STALL_WATCH=0)")


def run(watch, get_slots, say, alive, ready, sleep=None, clock=None):
    """The poller (its own thread). get_slots() -> (status, text); status 0 = no answer. Says the start line once ready, then polls every POLL_BUSY_S while a slot is
    processing (POLL_IDLE_S when idle) and says each event. Log lines reach watch.feed_log from the launcher's reader thread. Never raises."""
    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    try:
        while alive() and not ready():
            sleep(1)
        if not alive():
            return
        say(start_line(True, watch.log_only_why))
        while alive():
            t = clock()
            if not watch.log_only:
                st, body = get_slots()
                if st == 200:
                    sl = parse_slots(body)
                    if sl is None:
                        watch.feed_unavailable(t, "200, not a slot list")
                    else:
                        watch.feed_slots(t, sl)
                elif st in (401, 403, 404, 405, 501):
                    watch.feed_unavailable(t, st)
                elif alive():
                    watch.feed_noanswer(t)
                    if watch.noanswer_from_start(t):
                        watch.feed_unavailable(t, f"no answer for {t - watch.noanswer_since:.0f} s since the start")
            for ev in watch.tick(t):
                ln = event_line(ev)
                if ln:
                    say(ln)
            sleep(POLL_BUSY_S if (watch.busy or watch.log_only) else POLL_IDLE_S)
    except Exception as e:
        try:
            say(f"moe-cache: stall heartbeat: stopped ({type(e).__name__}: {e})")
        except Exception:
            pass


def start(watch, get_slots, say, alive, ready, thread=True, **kw):
    if not thread:
        return run(watch, get_slots, say, alive, ready, **kw)
    th = threading.Thread(target=run, args=(watch, get_slots, say, alive, ready), kwargs=kw, daemon=True)
    th.start()
    return th
