"""LAUNCHER-1744 (owner E-390 Track B item 4): the GPU spill watch. On Windows it notices when the driver moves llama-server's GPU memory into shared system memory
while the server runs (another program took the card, or the server's own memory grew), and says so.

What is read: llama-server's own PDH counters '\\GPU Process Memory(pid_<server>_*)\\Dedicated Usage' and 'Shared Usage' (LAUNCHER-1725's native reader). DXGI's
QueryVideoMemoryInfo is not used: it reports the calling process (the launcher), not the server. Shared Usage also counts pinned host buffers, by design (LAUNCHER-1716:
663 MiB on our PC with no paging), so the watch subtracts what llama.cpp and the plugin print about them and watches the rest (the residual).

Rules of ours, NOT measured (labelled in every line that uses them): readings every 2 s, a spill is the residual 128 MiB over its baseline in 2 readings in a row while
dedicated memory fell 128 MiB from its peak, or sits within 256 MiB of the plan's room, or dedicated + the other programs' use is within 256 MiB of the card's size (P2 12-26 on
our test PC: with room left the rise was host-visible memory, a false warning), or
128 MiB already at the first reading with dedicated within 256 MiB of the plan's room. When the pinned sizes are not known (no buffer lines at the user's log level), only the eviction
signature counts: dedicated down 128 MiB from its peak AND shared up 128 MiB from its baseline. Warn only: there is no VRAM hot-expert cache to shrink (row gate).

LAUNCHER-1839 part 1, the run-side half of the learned demand bracket: a warning of kind 'spill' also writes one demand record (planner/real_room.py demand_learn,
filled from the figures the load-time half stashed into the launcher's REAL_ROOM) when the learning is on and the other programs' use stayed near what the plan
measured -- their use having grown by more than OTHERS_MOVED_MIB means they took the card, not us, and nothing is learned. At most one record per start, and no line
of its own: the watch's warning is the line.

Pure parts first (SpillDetector, Pinned, parsers: tests feed them fake readings); the Windows sampler and the thread below them. Nothing here raises into the launcher."""
import os, re, sys, threading, time

EVERY_S = 2.0               # owner's figure (E-390), a rule of ours
SLOW_SAMPLE_S = 0.05        # a sample slower than this (median of the first 5) moves the interval to SLOW_EVERY_S
SLOW_EVERY_S = 10.0
SPILL_MIB = 128             # owner's figure (E-390), a rule of ours
AT_START_MIB = 512          # LAUNCHER-1937: the at-start check's own level, a rule of ours set 12-29 from PC readings (n=1 each, forecast): a clean dense 80k start sits
                            # 154-213 MiB beyond compute + output (not explained), the 09:22 bluescreen start about 2564 MiB; 128 would warn on every clean start
REARM_MIB = 64              # a new warning only after the residual fell back under baseline + this ...
REARM_S = 600               # ... and this long after the last warning
SETTLE_S = 5                # first reading this long after ready
BASE_N = 3                  # the baseline is the smallest residual of the first BASE_N readings
MISS_STOP = 3               # counters unreadable this many times in a row: the watch stops
NEAR_ROOM_MIB = 1024        # the same "near the room" as planner/real_room.py
OTHERS_EVERY_S = 30         # the other programs' use is read at most this often by the full test (the counter text is slow)
FULL_MIB = 256              # LAUNCHER-1744 P2 (PC 12-26): a residual rise counts as a spill only when Windows evicted (dedicated fell SPILL_MIB from its peak) or
                            # dedicated is within this of the plan's room; with room left the driver has no reason to page, and the rise is host-visible memory the
                            # logs do not name (LAUNCHER-1716 probe). A rule of ours, not measured.

RULE_LABEL = f"rules of ours, not measured: every {EVERY_S:.0f} s, +{SPILL_MIB} MiB in 2 readings with the card within {FULL_MIB} MiB of full or memory moved out of it"

PLUGIN_PIN_RE = re.compile(r"(?:moe-cache|njae): pinned host buffer: [+-]?[\d.]+ MiB for .*?, plugin total ([\d.]+) MiB")
# LAUNCHER-1744 (n1228p1869, PLUGIN-1869 patch 0131): the plugin says where its long-prompt GPU block buffer sits, once per block upload. device_local = DEVICE_LOCAL
# without HOST_VISIBLE, host_visible = both (a ReBAR buffer: Windows counts it as shared memory), host = no DEVICE_LOCAL, unknown = the plugin could not ask.
BLOCK_RE = re.compile(r"(?:moe-cache|njae): GPU block buffer: ([\d.]+) MiB in (device_local|host_visible|host|unknown) memory")
BLOCK_SHARE = 0.9           # a host_visible block counts as sitting in shared memory when the residual ROSE by at least this share of its size since the reading before
                            # its line (2 readings in a row). A rule of ours, not measured.
BLOCK_LEVEL_MIB = 900       # ... and when its line came before the watch's first reading (the block is placed at the server's warm-up: n1228p1869 arm P), there is no
                            # reading before it, so the residual's LEVEL must reach this AND BLOCK_SHARE of the block. A rule of ours, not measured: above the healthy
                            # residuals seen with no slow block (n1228p1869 arm H 516 MiB; P2 12-26 875 MiB), under arm P's ~990 MiB with the ~980 MiB block 7.85x
                            # slower (critic-2 F1 on fd48af3f: a residual alone that size can be healthy, so a small block placed at warm-up is not judged).


def enabled(argv=None, env=None):
    """False with --no-vram-watch or NJAE_VRAM_WATCH=0. --exact keeps it (it changes no token and takes no action)."""
    e = os.environ if env is None else env
    return "--no-vram-watch" not in (argv or []) and e.get("MOE_CACHE_VRAM_WATCH", "") != "0"


class Pinned:
    """What the server says about its pinned host memory: llama.cpp's <dev>_Host buffers (known at ready, or not known at this log level) plus the plugin's latest
    'plugin total' (0 until it prints one; a later allocation counts once its line is read)."""
    def __init__(self):
        self.llama_mib = None       # None = not known; the compute + output host buffers only (LAUNCHER-1937)
        self.llama_model_mib = 0.0  # the model host buffer, not in shared GPU memory: kept only to say it
        self.plugin_mib = 0.0
        self.block_mib = None       # LAUNCHER-1744: the plugin's GPU block buffer (its latest line); None = no line read
        self.block_place = None     # device_local | host_visible | host | unknown; None = no line read
        self.block_seq = 0          # bumped when a line changes the size or the placement (the same line again at the next upload is no news)
        self.block_new_mib = None   # the MiB the latest change added in this placement (the whole block when the placement changed)

    def set_llama(self, host_lines, any_buffer):
        """At ready: the sum of the _Host buffer lines; 0 when other buffer sizes were printed but none pinned; None (not known) when no buffer size was printed."""
        _p = os.path.dirname(os.path.abspath(__file__))
        sys.path[:] = [_p] + [_e for _e in sys.path if _e != _p]  # syspath-raw: planner/ cannot import bin's moe_cache_syspath before bin/ is on the path (LAUNCHER-1903/1906: first, no duplicate)
        import load_record as lr
        tot = 0.0; model = 0.0; got = False
        for ln in host_lines or []:
            if isinstance(ln, bytes):
                ln = ln.decode("utf-8", "replace")
            m = lr.HOST_BUF_RE.search(ln)
            if m:
                got = True
                if m.group(2) == "model":
                    model += float(m.group(3))
                else:
                    tot += float(m.group(3))
        # LAUNCHER-1937 (PC 12-29, the LAUNCHER-1932 screen): only the compute and output host buffers are in the process's shared GPU memory. The model host buffer
        # (the CPU layers' weights; 2270.97 of 2425.25 MiB there) is not: shared was 308 MiB. Counting it hid an at-start spill behind a negative residual.
        self.llama_mib = tot if got else (0.0 if any_buffer else None)
        self.llama_model_mib = model

    def feed(self, line):
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        m = PLUGIN_PIN_RE.search(line or "")
        if m:
            self.plugin_mib = float(m.group(1))
            return
        m = BLOCK_RE.search(line or "")
        if m:
            mib, place = float(m.group(1)), m.group(2)
            if (mib, place) != (self.block_mib, self.block_place):
                self.block_new_mib = mib - self.block_mib if place == self.block_place and self.block_mib is not None else mib
                self.block_mib, self.block_place = mib, place
                self.block_seq += 1

    @property
    def known(self):
        return self.llama_mib is not None

    def total(self):
        return (self.llama_mib or 0.0) + self.plugin_mib


class SpillDetector:
    """feed(t, ded, sha) with one reading (MiB) -> None or an event dict {kind: 'spill' | 'at_start', ...}. kind 'at_start': the first reading is already spilled.
    room_mib: the plan's room for this card (None: unknown, the at-start check then needs nothing more than the residual)."""
    def __init__(self, pinned, room_mib=None, total_mib=None, others=None, plan_over_mib=None):
        self.pinned, self.room_mib, self.total_mib, self.others_fn = pinned, room_mib, total_mib, others
        self.plan_over_mib = plan_over_mib      # LAUNCHER-1932: how far the launcher's own estimate put this plan over the room (its warn-only dense line); None: not over / not known
        self.others_t = None; self.others_v = None      # critic F1 on fa5e9f69: the other programs' use, read at most every OTHERS_EVERY_S
        self.n = 0; self.firsts = []; self.base = None; self.base_sha = None
        self.ded_peak = None; self.sha_peak = None
        self.res_min = self.res_max = None
        self.over = 0; self.last_warn_t = None; self.armed = True; self.warnings = 0
        self.grew = 0.0         # the largest residual rise that was NOT a spill (dedicated had room, nothing evicted): said in the summary
        self.block_warned = False; self.block_over = 0      # LAUNCHER-1744: the GPU block buffer's own warning, at most one per start
        self.prev_res = None; self.blk_seen = 0; self.blk_before = None     # the residual of the reading before the block's latest line (None: the line came first)

    def _others(self, t):
        if self.others_fn is None:
            return None
        if self.others_t is None or t is None or t - self.others_t >= OTHERS_EVERY_S:
            try:
                self.others_v = self.others_fn()
            except Exception:
                self.others_v = None
            self.others_t = t
        return self.others_v

    def _full(self, ded, t=None):
        """The card is full for this server: dedicated within FULL_MIB of the plan's room, or (critic F1 on fa5e9f69: the room is stale when other programs took the card
        after the plan) dedicated + the other programs' use within FULL_MIB of the card's size. Room unknown counts as full (the residual alone decides, as before)."""
        if self.room_mib is None or ded >= self.room_mib - FULL_MIB:
            return True
        o = self._others(t) if self.total_mib else None
        return o is not None and ded + o >= self.total_mib - FULL_MIB

    def residual(self, sha):
        return sha - self.pinned.total()

    def feed(self, t, ded, sha):
        if ded is None or sha is None:
            return None
        self.n += 1
        res = self.residual(sha)
        self.ded_peak = ded if self.ded_peak is None else max(self.ded_peak, ded)
        self.sha_peak = sha if self.sha_peak is None else max(self.sha_peak, sha)
        self.res_min = res if self.res_min is None else min(self.res_min, res)
        self.res_max = res if self.res_max is None else max(self.res_max, res)
        ev = self._block(t, ded, sha, res)
        self.prev_res = res
        if ev:
            return ev
        if self.base is None:
            self.firsts.append((res, sha))
            # LAUNCHER-1932 (PC 12-29, the 09:22 bluescreen run): llama-server held ~1000 MiB beyond its pinned buffers in shared memory from the start while its dedicated memory
            # sat ~800 MiB under the room (12731 of 13824 MiB), so _full said no and nothing was said. A plan the launcher itself estimated over the room is not "staging": warn
            if self.n == 1 and self.pinned.known and res >= AT_START_MIB and (self._full(ded, t) or (self.plan_over_mib or 0) >= SPILL_MIB):
                return self._warn(t, "at_start", ded, sha, res)
            if len(self.firsts) >= BASE_N:
                self.base = max(0.0, min(r for r, _ in self.firsts))      # LAUNCHER-1937 (PC 12-29): before the first request the lazily allocated compute host buffer is not there yet (shared 1.7 MiB against 154 pinned), so a negative baseline over-counted the rise by up to that buffer
                self.base_sha = min(s for _, s in self.firsts)
            return None
        if self.pinned.known:
            up = res - self.base
            hit = up >= SPILL_MIB and ((self.ded_peak - ded) >= SPILL_MIB or self._full(ded, t))      # P2 12-26: a rise with room left is not a spill
            if up >= SPILL_MIB and not hit:
                self.grew = max(self.grew, up)
        else:
            up = sha - self.base_sha
            hit = up >= SPILL_MIB and (self.ded_peak - ded) >= SPILL_MIB       # the eviction signature: pages moved from dedicated to shared
        if not self.armed:
            if up < REARM_MIB and (self.last_warn_t is None or t - self.last_warn_t >= REARM_S):
                self.armed = True
            self.over = 0
            return None
        self.over = self.over + 1 if hit else 0
        if self.over >= 2:
            return self._warn(t, "spill", ded, sha, up)
        return None

    def _block(self, t, ded, sha, res):
        """LAUNCHER-1744: the plugin's GPU block buffer in host memory (its own line says so), or in host-visible memory while the residual covers it (2 readings): one
        event per start, also during the baseline readings (the block is placed at warm-up). device_local, unknown or no line: the residual rules below decide alone."""
        p = self.pinned
        if self.block_warned or p.block_place not in ("host", "host_visible") or not p.block_mib:
            return None
        if p.block_seq != self.blk_seen:
            self.blk_seen, self.blk_before, self.block_over = p.block_seq, self.prev_res, 0
        if p.block_place == "host_visible":
            if not p.known:
                return None
            if self.blk_before is not None:
                covered = res - self.blk_before >= max(SPILL_MIB, BLOCK_SHARE * (p.block_new_mib or 0))
            else:
                covered = res >= max(BLOCK_LEVEL_MIB, BLOCK_SHARE * p.block_mib)
            self.block_over = self.block_over + 1 if covered else 0
            if self.block_over < 2:
                return None
        self.block_warned = True; self.warnings += 1
        self.armed = False; self.over = 0; self.last_warn_t = t           # critic-2 F2: the old rule does not warn a second time for the same rise
        return {"kind": "block_" + p.block_place, "ded": ded, "sha": sha, "moved": res if p.block_place == "host_visible" else p.block_mib, "ded_peak": self.ded_peak,
                "pinned": p.total() if p.known else None, "plugin_mib": p.plugin_mib, "weak": False, "block_mib": p.block_mib, "room_mib": self.room_mib}

    def _warn(self, t, kind, ded, sha, moved):
        self.armed = False; self.over = 0; self.last_warn_t = t; self.warnings += 1
        return {"kind": kind, "ded": ded, "sha": sha, "moved": moved, "ded_peak": self.ded_peak, "pinned": self.pinned.total() if self.pinned.known else None, "plugin_mib": self.pinned.plugin_mib,
                "weak": not self.pinned.known, "plan_over_mib": self.plan_over_mib if kind == "at_start" else None}

    def summary(self):
        if not self.n:
            return "njae: GPU spill watch: no reading of llama-server's GPU counters was taken"
        mode = "pinned sizes known" if self.pinned.known else "pinned sizes not known: dedicated-to-shared moves only"
        return (f"njae: GPU spill watch: {self.n} readings; residual (shared minus pinned) {self.res_min:.0f} to {self.res_max:.0f} MiB"
                + (f", baseline {self.base:.0f} MiB" if self.base is not None and self.pinned.known else "")
                + f"; dedicated peak {self.ded_peak:.0f} MiB, shared peak {self.sha_peak:.0f} MiB; {self.warnings} warning(s) ({mode})"
                + self._block_text()
                + (f"; shared memory beyond the named pinned buffers grew {self.grew:.0f} MiB while the card had room and nothing was evicted: "      # LAUNCHER-1716 probe
                   + ("host-visible memory, not the plugin's GPU block (seen on our test PC)" if self.pinned.block_place == "device_local" else
                      # LAUNCHER-1685 (PC 12-31, n1230night8h 020): the plugin DID report a host-visible block; the old text said it had not
                      f"most likely the plugin's GPU block buffer ({self.pinned.block_mib:.1f} MiB, reported in {self.pinned.block_place} memory) sitting in system memory"
                      if self.pinned.block_place in ("host", "host_visible") and self.pinned.block_mib else
                      "the plugin did not report where its GPU block sits, so this cannot be told from a slow block in system memory (n1228p1869)")
                   if self.grew else ""))

    def _block_text(self):
        p = self.pinned
        if p.block_place is None and not p.plugin_mib:
            return ""                   # critic-2 F3: no plugin line at all (stock llama-server or no plugin buffer yet): nothing to report
        if p.block_place in (None, "unknown"):
            return "; GPU block placement not reported" + (" (the plugin's line said unknown)" if p.block_place == "unknown" else "")
        return f"; GPU block buffer {p.block_mib:.1f} MiB in {p.block_place} memory"


def warning_line(ev, others_mib=None, ncmoe=None):
    """The user's line for one event (F-1: what was measured, both causes, no promise that it moves back)."""
    oth = f"; other programs hold {others_mib:.0f} MiB of this card" if others_mib is not None else ""
    plug = bool(ev.get("plugin_mib"))      # LAUNCHER-1937 note (critic-2 12-29): with the plugin on, its own pinned buffers are subtracted too, and the text says so
    bufs = "its compute and output host buffers and the plugin's pinned buffers" if plug else "its compute and output host buffers"
    pin = (f", pinned compute + output host buffers {ev['pinned'] - ev['plugin_mib']:.0f} MiB + the plugin's {ev['plugin_mib']:.0f} MiB" if plug else
           f", pinned compute + output host buffers {ev['pinned']:.0f} MiB") if ev.get("pinned") is not None else ""      # critic-2 N2 12-29: not the start line's total, which includes the model buffer
    hint = (f"; a suggestion, not measured: start again with one more CPU expert layer (--n-cpu-moe {int(ncmoe) + 1})" if ncmoe is not None and str(ncmoe).isdigit() else "")
    if ev["kind"] in ("block_host", "block_host_visible"):
        # LAUNCHER-1685 (rule 8, PC 12-31 n1230night8h 020: dedicated 12589 MiB of a 13972 MiB room, the card about 2.1 GiB free): with room left on the card one more
        # CPU expert layer does not move the block (its buffer type decides where it sits), so the hint names the buffer type; a full card keeps the layer hint
        room, blk = ev.get("room_mib"), ev.get("block_mib") or 0.0
        if room is not None and ev["ded"] + blk <= room:
            hint = (f"; the card had room for it (dedicated {ev['ded']:.0f} MiB + the block, under the {room:.0f} MiB room), so one more CPU expert layer would not move it. "
                    "A suggestion, not measured: NJAE_GPU_DEVICE_LOCAL=1 puts the block in VRAM only (it skips the fit check; on a full card Windows then moves other GPU memory instead)")
        where = ("in host memory, not on the card" if ev["kind"] == "block_host" else
                 f"in host-visible memory, and llama-server's shared system memory beyond {bufs} is {ev['moved']:.0f} MiB, so it most likely sits in "
                 f"system memory (a rule of ours, not measured: a rise of {BLOCK_SHARE:.0%} of the block's size in 2 readings, or {BLOCK_LEVEL_MIB} MiB when the block came before the first reading)")
        return (f"njae: warning: GPU spill: the plugin's GPU block buffer ({ev['block_mib']:.1f} MiB) is {where} (dedicated {ev['ded']:.0f} MiB, shared {ev['sha']:.0f} MiB{pin}{oth}). "
                "Long prompts may run much slower while it lasts. Causes: the card offered no VRAM-only buffer type for it, that buffer type was switched off (the plugin's gpu_block_buffer start line says which), or the card is full"
                f"{hint}")
    head = ("njae: warning: GPU spill at start: about {m:.0f} MiB of llama-server's GPU memory sit in shared system memory beyond " + bufs
            + (f" (the plan was estimated {ev['plan_over_mib'] / 1024:.1f} GiB over the GPU room)" if ev.get("plan_over_mib") else "")
            if ev["kind"] == "at_start" else
            "njae: warning: GPU spill: llama-server's shared GPU memory beyond " + bufs + " rose about {m:.0f} MiB since its first readings, with the card full or its dedicated memory falling"
            if not ev.get("weak") else
            "njae: warning: GPU spill: llama-server's shared GPU memory rose about {m:.0f} MiB while its dedicated memory fell").format(m=ev["moved"])
            # main 12-29 (LAUNCHER-1937): say the measured rise, not a cause; a move by Windows is not proven (screen run 1: 334 MiB, the card exactly full, dedicated 192 MiB under its peak)
    weak = " (pinned sizes not known at this log level: read from dedicated memory falling while shared rose)" if ev.get("weak") else ""
    return (f"{head} (dedicated {ev['ded']:.0f} MiB now, peak {ev['ded_peak']:.0f} MiB; shared {ev['sha']:.0f} MiB{pin}{oth}; {RULE_LABEL}){weak}. "
            f"Decode may stay slower while it lasts. Possible causes, not told apart here: another program took GPU memory (close it), or this server's own memory grew (a longer context or a draft model){hint}")


def start_line(windows, on, pinned_known=None, plugin=False):
    """Rule 6: one line at ready on Windows. None on Linux and macOS (the watch does not exist there; the --dry-run plan says so)."""
    if not windows:
        return None
    if not on:
        return "njae: GPU spill watch: off (--no-vram-watch or NJAE_VRAM_WATCH=0)"
    mode = "" if pinned_known in (None, True) else "; pinned sizes not known at this log level, so only moves from dedicated to shared memory count"
    bufs = "its compute and output host buffers and the plugin's pinned buffers" if plugin else "its compute and output host buffers"
    return (f"njae: GPU spill watch: on (llama-server's shared GPU memory beyond {bufs}, every {EVERY_S:.0f} s; warns at +{SPILL_MIB} MiB, a rule of ours{mode}; "
            "--no-vram-watch turns it off)")


def plan_line(windows, on):
    """The --dry-run / plan line, every platform."""
    if not windows:
        return "GPU spill watch: off (Windows only: it reads Windows' per-process GPU counters)"
    return "GPU spill watch: " + ("on (every 2 s, warn only; --no-vram-watch)" if on else "off (--no-vram-watch or NJAE_VRAM_WATCH=0)")


# ---- the Windows sampler (one kept PDH query for the server's pid) ----

def counter_paths(pid):
    return {"ded": rf"\GPU Process Memory(pid_{int(pid)}_*)\Dedicated Usage", "sha": rf"\GPU Process Memory(pid_{int(pid)}_*)\Shared Usage"}


def luid_text(luid):
    return f"luid_0x{int(luid[0]) & 0xFFFFFFFF:08x}_0x{int(luid[1]) & 0xFFFFFFFF:08x}" if luid else None


def _gpu_norm(t):
    """An adapter name without (R) / (TM) / (C), case or extra blanks (the same rule as bin/mcinc_sysinfo.py dedicated_for)."""
    t = re.sub(r"\((?:r|tm|c)\)|[\u00ae\u2122\u00a9]", "", t or "", flags=re.I)
    return re.sub(r"\s+", " ", t).strip().lower()


def counter_luids(text):
    """The adapter LUIDs ((high, low) ints) that '\\GPU Adapter Memory(...)' instances in a counter text ('path|value;...') name, in order, each once."""
    out = []
    for item in (text or "").replace("\n", ";").split(";"):
        path = item.rpartition("|")[0].lower()
        m = re.search(r"gpu adapter memory\(luid_(0x[0-9a-f]+)_(0x[0-9a-f]+)", path)
        if m:
            k = (int(m.group(1), 16), int(m.group(2), 16))
            if k not in out:
                out.append(k)
    return out


def resolve_luid(name, total_mib=None, adapters=None, counters=None):
    """ENGINE-1876 (review item 11): the LUID of the adapter llama-server was placed on, so every counter read (the server's own use, the other programs' use) is of that card
    only, never a sum over adapters or the busiest one compared with this card's room. name / total_mib: the card as --list-devices gives it; adapters: DXGI rows
    (bin/moe_cache_hw.py dxgi_adapters: name, luid, dedicated bytes, software); counters: a counter text, used when DXGI listed nothing.
    -> (luid or None, how, ambiguous). DXGI: the only hardware adapter, else the one whose name matches (one contains the other, at least 8 letters), several by the
    same name narrowed to the one within 512 MiB of total_mib, no name match = the only adapter within 512 MiB of total_mib. Without DXGI: the only adapter the counters name. ambiguous = no LUID while several adapters could be
    it: the caller says so and learns nothing for the card on this start."""
    hw = [a for a in (adapters or []) if a.get("luid") and not a.get("software")]
    if hw:
        if len(hw) == 1:
            return tuple(hw[0]["luid"]), f"the only adapter, {hw[0].get('name')}", False
        n = _gpu_norm(name)
        hits = [a for a in hw if len(n) >= 8 and len(_gpu_norm(a.get("name"))) >= 8 and (_gpu_norm(a.get("name")) in n or n in _gpu_norm(a.get("name")))]
        size_ok = lambda a: total_mib and abs(float(a.get("dedicated") or 0) / 1048576 - float(total_mib)) <= 512
        if len(hits) > 1 and total_mib:
            hits = [a for a in hits if size_ok(a)]
        if len(hits) == 1:
            return tuple(hits[0]["luid"]), f"the adapter named {hits[0].get('name')}", False
        if not hits and total_mib:
            # critic F1 (compact-1 on 0e566a21): DXGI and --list-devices may spell the card differently; then the only adapter of the card's size is it
            by_size = [a for a in hw if size_ok(a)]
            if len(by_size) == 1:
                return tuple(by_size[0]["luid"]), f"the only adapter of {float(total_mib):.0f} MiB, {by_size[0].get('name')}", False
        return None, (f"{len(hits)} of the {len(hw)} adapters match '{name}'" if hits else f"none of the {len(hw)} adapters matches '{name}'"), True
    seen = counter_luids(counters)
    if len(seen) == 1:
        return seen[0], "the only adapter the GPU counters name", False
    return None, (f"the GPU counters name {len(seen)} adapters and the adapter list could not be read" if seen else "neither the adapter list nor the GPU counters name an adapter"), len(seen) > 1


def sum_items(items, pid, luid=None):
    """[(instance, bytes)] of one per-process counter -> MiB for this pid (on the given LUID when known), None when no instance matched (F-8: tested on recorded names)."""
    key, lk, tot, got = f"pid_{int(pid)}_", (tuple(int(x) & 0xFFFFFFFF for x in luid) if luid else None), 0.0, False
    for inst, v in items or []:
        s = (inst or "").lower()
        m = re.search(r"luid_0x([0-9a-f]+)_0x([0-9a-f]+)", s)
        if key not in s or v is None or (lk and (not m or (int(m.group(1), 16), int(m.group(2), 16)) != lk)):      # the LUID compared as numbers (0x0 = 0x00000000)
            continue
        tot += float(v); got = True
    return tot / 1048576 if got else None


class PdhSampler:
    """sample() -> (dedicated MiB, shared MiB) of the server, or (None, None). counters: an object with collect() and read(key) (tests inject one)."""
    def __init__(self, pid, luid=None, counters=None):
        self.pid, self.luid = pid, luid
        if counters is None:
            b = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
            sys.path[:] = [b] + [_e for _e in sys.path if _e != b]  # syspath-raw: planner/ cannot import bin's moe_cache_syspath before bin/ is on the path (LAUNCHER-1903/1906: first, no duplicate)
            import moe_cache_hw
            counters = moe_cache_hw._WinCounters(counter_paths(pid))
        self.c = counters

    def sample(self):
        try:
            if not self.c.collect():
                return None, None
            return sum_items(self.c.read("ded"), self.pid, self.luid), sum_items(self.c.read("sha"), self.pid, self.luid)
        except Exception:
            return None, None

    def close(self):
        try:
            self.c.close()
        except Exception:
            pass


def demand_spill(ev, others_now, room, cache_dir):
    """LAUNCHER-1839 part 1, the record for a spill that began during the run (kind b): called where the watch says its warning line, with the reading that line was made
    from. A record only when the load itself was judged (its figures were stashed into `room`, the launcher's REAL_ROOM, by the load-time half in bin/mcinc_loadrec.py),
    the event is kind 'spill' (a start already spilled at its first reading is judged at the load instead), the learning is on, and the other programs' use now is not
    above what the plan measured by more than OTHERS_MOVED_MIB -- above it they took the card, not us: nothing is learned, and nothing is said beyond the watch's own
    line. The record keeps the demand the load asked for, not the whole moved figure as its ask. True when a record was written."""
    try:
        p = os.path.dirname(os.path.abspath(__file__))
        sys.path[:] = [p] + [_e for _e in sys.path if _e != p]  # syspath-raw: planner/ cannot import bin's moe_cache_syspath before bin/ is on the path (LAUNCHER-1903/1906: first, no duplicate)
        import real_room as rr
        if not rr.enabled() or not room or (ev or {}).get("kind") != "spill":
            return False
        dev, cfg = room.get("device"), room.get("demand_config")
        dem, lay = room.get("demand_mib"), room.get("demand_layer_mib")
        if not (dev and cfg and dem and lay):
            return False                # nothing was judged at the load (no buffer lines): no record from the run either
        plan_others = room.get("others_mib")
        if others_now is None or plan_others is None or float(others_now) > float(plan_others) + rr.OTHERS_MOVED_MIB:
            return False                # the other programs' use cannot be read now, or they took the card: not our record
        return rr.demand_learn(cache_dir, dev, (room.get("demand_room_mib") or room.get("room_mib")), float(dem), float(ev["moved"]), float(lay), plan_others, cfg)
    except Exception:
        return False


def run(pid, say, alive, ready, pinned, room_mib=None, total_mib=None, luid=None, ncmoe=None, others=None, sampler=None, sleep=None, clock=None, state=None, demand=None, plan_over_mib=None):
    """The watch loop (its own thread): waits for ready, settles, then reads every EVERY_S (SLOW_EVERY_S when one sample is slow) while alive(). others() -> the other
    programs' MiB on this card, read once per warning. state (a dict) gets 'det', the detector, so the launcher's exit path says its summary line (V2-5: also after a kill
    or a crash, when this thread may still be asleep). demand ({'room': the launcher's REAL_ROOM, 'cache_dir': the store} or None): a kind 'spill' warning also writes one
    demand record (LAUNCHER-1839 part 1, demand_spill), at most one per start. Returns the detector. Never raises."""
    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    det = None
    try:
        while alive() and not ready():
            sleep(1)
        if not alive():
            return None
        sleep(SETTLE_S)
        if state is not None:
            state["settled"] = True    # critic-2 N1 (rule 8): the settle is over, so an exit without a reading is no longer "within SETTLE_S of ready"
        smp = sampler or PdhSampler(pid, luid)
        det = SpillDetector(pinned, room_mib, total_mib, others, plan_over_mib=plan_over_mib)
        if state is not None:
            state["det"] = det
        every, costs, miss, ever = EVERY_S, [], 0, False
        learned = [False]          # LAUNCHER-1839 part 1: at most one demand record per start, however often the watch warns
        while alive():
            t0 = clock()
            ded, sha = smp.sample()
            cost = clock() - t0
            if len(costs) < 5:
                costs.append(cost)
                if len(costs) == 5 and sorted(costs)[2] > SLOW_SAMPLE_S:
                    every = SLOW_EVERY_S
                    say(f"njae: GPU spill watch: one reading takes {sorted(costs)[2] * 1000:.0f} ms here (over {SLOW_SAMPLE_S * 1000:.0f} ms, a rule of ours): reading every {SLOW_EVERY_S:.0f} s instead")
            if ded is None or sha is None:
                # ENGINE-1876 (review item 16): a reading needs both counters; the detector cannot judge a dedicated-only (or shared-only) one, so it is a miss like an
                # unreadable one, and the stop line names the counter that is missing -- never a watch that reads on and can no longer warn
                miss += 1
                lost = "Dedicated Usage and Shared Usage" if ded is None and sha is None else ("Shared Usage" if ded is not None else "Dedicated Usage")
                if miss >= MISS_STOP:
                    whole = ded is None and sha is None
                    say(("njae: GPU spill watch: stopped" if whole else "njae: warning: GPU spill watch: stopped, a spill can no longer be seen")
                        + f" (llama-server's per-process GPU counter{'s' if whole else ''} '{lost}' could not be read "
                        + (f"{MISS_STOP} times in a row)" if ever else "at all)"))
                    break
            else:
                miss = 0; ever = True
                ev = det.feed(t0, ded, sha)
                if ev:
                    o = None
                    try:
                        o = others() if others else None
                    except Exception:
                        o = None
                    say(warning_line(ev, o, ncmoe))
                    if demand is not None and not learned[0]:      # LAUNCHER-1839 part 1: the run-side demand record (kind b)
                        try:
                            learned[0] = demand_spill(ev, o, demand.get("room"), demand.get("cache_dir"))
                        except Exception:
                            pass
            sleep(every)
        if hasattr(smp, "close"):
            smp.close()
    except Exception as e:
        if state is not None:
            state["stopped"] = f"{type(e).__name__}: {e}"
        try:
            say(f"njae: GPU spill watch: stopped ({type(e).__name__}: {e})")
        except Exception:
            pass
    return det


def summary_line(state):
    """The exit line from a run()'s state, or None when the watch never started (the server ended before ready). main 12-31 (rule 8, a silent gap): a server that was
    ready but ended before the first reading (SETTLE_S after ready) says so, instead of printing nothing."""
    st = state or {}
    det = st.get("det")
    if det is not None:
        return det.summary()
    if st.get("said"):
        if st.get("stopped"):          # critic-2 N1: the watch itself stopped (its counters could not be built): say that, not a time
            return f"njae: GPU spill watch: no reading taken (the watch stopped before its first reading: {st['stopped']})"
        if st.get("settled"):
            return "njae: GPU spill watch: no reading taken (llama-server ended before the first reading)"
        return f"njae: GPU spill watch: no reading taken (llama-server ended within {SETTLE_S} s of ready, before the first reading)"
    return None


def start(pid, say, alive, ready, pinned, thread=True, **kw):
    """Start run() in a daemon thread (Windows callers only). Returns the thread, or the detector when thread=False (tests)."""
    if not thread:
        return run(pid, say, alive, ready, pinned, **kw)
    th = threading.Thread(target=run, args=(pid, say, alive, ready, pinned), kwargs=kw, daemon=True)
    th.start()
    return th
