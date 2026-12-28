"""LAUNCHER-1131 (audit 2026-11-12 ranks 4 and 5): the second half of the real-room planner and "every load is a measurement".

1. Paging detector + learned ceiling: after the load the launcher reads its own server's dedicated and shared GPU memory (Windows counters); shared use above GPU_PAGED_MIB while the
   dedicated memory sits near the card's room is paging. The dedicated figure is then this GPU's ceiling for 30 days, the next start plans against it (the KV ladder steps down) and one
   'moe-cache: warning:' line goes out (the Monitor lifts those).
2. Every load is a measurement: the buffer lines llama-server prints while loading (model, KV, recurrent state, compute per device) plus the counters are stored per machine + model + context
   + KV types; the dense fit prefers the stored values over its tables for that exact plan.
No model, no GPU needed to test: the readers take injected text. Nothing here raises into the launcher (callers wrap it; the functions return None / '' on bad input)."""
import hashlib, json, math, os, re, subprocess, sys, time

GPU_PAGED_MIB = 300         # shared use of our process above this, with dedicated memory near the room: paging
ROOM_KEEP_S = 30 * 86400    # a learned ceiling is trusted for 30 days
MEASURE_KEEP_S = 90 * 86400
NEAR_ROOM_MIB = 1024        # dedicated memory this close to the room (or closer) means the card is full
SERVER_DEFAULT_NP = 4        # llama-server's slots when -np is not given (or -1, auto)
MEASURE_VERSION = 3          # 2 (critic c355c01f): records carry swa_full; version-1 records (window mode unknown) are not read. 3 (LAUNCHER-1889): records carry head_cpu_mib
                             # (a load that kept the output head in host RAM measured less GPU memory than the all-on-GPU plan needs); version-2 records may hide such a load
OTHERS_MOVED_MIB = 1024     # LAUNCHER-1154: other programs' dedicated GPU use that differs this much from what it was when the ceiling was stored: the ceiling is dropped and the room measured again
DEMAND_FLOOR_MIB = 1024     # the learned demand room never cuts under today's room by more than two expert layers plus this; a rule of ours, not a measurement (so it is not in OUR_PC_CONSTANTS)
DEMAND_OVERHEAD_MIN_N = 3   # the overhead is used only once this many recent clean starts are known; a rule of ours, not a measurement
DEMAND_OVERHEAD_N = 5       # the driver overhead is the median of this many recent clean starts (one inflated start does not move it); a rule of ours, not a measurement
DEMAND_OVERHEAD_MIN_MIB = -128   # LAUNCHER-1839 part 1 (rules of ours, not measurements, so they are not in OUR_PC_CONSTANTS): a clean start's (held - buffers) is kept as this
DEMAND_OVERHEAD_MAX_MIB = 512    # card's driver overhead only inside this range: below it the reading is noise around a start that paged a little, above it something else had
                                 # allocated on the card by then (the plugin's per-prompt block, a draft): neither describes the driver

# LAUNCHER-1154 (R19): every constant above comes from our test PC (Windows, AMD RX 9070 XT, one machine), not from the user's machine; the plan and `moe_cache.py room` say so where they use one.
OUR_PC_CONSTANTS = {"GPU_PAGED_MIB": GPU_PAGED_MIB, "NEAR_ROOM_MIB": NEAR_ROOM_MIB, "ROOM_KEEP_S": ROOM_KEEP_S, "OTHERS_MOVED_MIB": OTHERS_MOVED_MIB}


def const_label(*names):
    """'our-PC constants: ROOM_KEEP_S 30 d, NEAR_ROOM_MIB 1024 MiB ...': the source of each figure a plan line used (R19)."""
    def one(n):
        v = OUR_PC_CONSTANTS[n]
        return f"{n} {v // 86400} d" if n.endswith("_S") else f"{n} {v} MiB"
    return "our-PC constants: " + ", ".join(one(n) for n in names)


def _win_ps():
    from gguf_plan import _win_ps as w
    return w()


def process_counters_text(pid, timeout=8):
    """LAUNCHER-1725: the native read first (planner/win_counters.py; every process's instances, parse_gpu_process_counters keeps this pid's), else _process_counters_text_ps."""
    import win_counters as wc
    return wc.read([wc.PROC_DEDICATED, wc.PROC_SHARED], lambda: _process_counters_text_ps(pid, timeout))


def _process_counters_text_ps(pid, timeout=8):
    """One PowerShell read of this process's '\\GPU Process Memory' Dedicated and Shared Usage ('path|value;...', what gguf_plan.parse_gpu_process_counters reads). '' when it fails."""
    pat = f"pid_{pid}_*"
    cmd = ("Get-Counter -Counter '\\GPU Process Memory(P)\\Dedicated Usage','\\GPU Process Memory(P)\\Shared Usage' -ErrorAction SilentlyContinue | "
           "ForEach-Object { ($_.CounterSamples | ForEach-Object { $_.Path + '|' + $_.CookedValue }) -join ';' }").replace("(P)", f"({pat})")
    try:
        return subprocess.run([_win_ps(), "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, errors="replace", timeout=timeout).stdout
    except Exception:
        return ""


def now_text(adapters=None, counters=None):
    """LAUNCHER-1725 (E-356 B.1, `moe_cache.py room`): this machine's GPU room right now, from both Windows sources, so they can be compared: per DXGI adapter (not software) its
    dedicated size and the QueryVideoMemoryInfo budget and usage of this process, and the room the planner computes from the counters (the card's size minus the other programs'
    dedicated use minus the reserve). adapters: [dict as bin/moe_cache_hw.dxgi_adapters], counters: the counter text (both read now when None). [] when not Windows and nothing given."""
    import gguf_plan as gp
    if adapters is None and counters is None and os.name != "nt":
        return []
    out = ["this machine now (Windows):"]
    if adapters is None:
        try:
            import win_counters as wc
            adapters = wc._hw().dxgi_adapters()
        except Exception:
            adapters = []
    if counters is None:
        counters = gp.counters_text()
    try:
        import win_counters as wc
        src = wc.LAST_SOURCE[0]
    except Exception:
        src = None
    def others_on(luid):
        """critic F4: the other programs' use on THIS adapter (its LUID's instances only); the busiest adapter's figure when the LUID is not known"""
        if not luid:
            return gp.others_dedicated_mib(counters or "")
        key = f"luid_0x{int(luid[0]) & 0xFFFFFFFF:08x}_0x{int(luid[1]) & 0xFFFFFFFF:08x}"
        return gp.others_dedicated_mib(";".join(x for x in (counters or "").replace("\n", ";").split(";") if key in x.lower()))
    hw_ = [x for x in adapters or [] if not x.get("software")]
    if not hw_:
        out.append("  DXGI: no hardware adapter read")
    mib = lambda b: f"{b / 1048576:.0f} MiB" if isinstance(b, (int, float)) else "not read"
    for x in hw_:
        others = others_on(x.get("luid"))
        room = gp.real_room_mib(x["dedicated"] / 1048576, others) if others is not None and x.get("dedicated") else None
        if room:
            rtxt = f", room {room:.0f} MiB (DXGI dedicated size - others - {gp.ROOM_RESERVE_MIB} MiB reserve; a start takes the card's size from llama-server's device list instead)"
        elif others is not None and x.get("dedicated"):
            rtxt = ", room under 1 GiB after the others and the reserve (a start does not plan with it)"
        else:
            rtxt = ""
        out.append(f"  {x.get('name')}: dedicated {mib(x.get('dedicated'))} (DXGI); DXGI budget {mib(x.get('budget'))}, used by this process {mib(x.get('usage'))}; "
                   f"counters: other programs on this card {f'{others:.0f} MiB' if others is not None else 'not read'}" + (f" ({src})" if src else "") + rtxt)
    return out


# ---- the learned ceiling ----

def _store_file(cache_dir):
    return os.path.join(cache_dir, "gpu_room.json")


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_json(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def room_ceiling(cache_dir, device, now=None):
    """The learned dedicated ceiling (MiB) of this GPU, or None (never paged, older than 30 days, unreadable)."""
    d = _read_json(_store_file(cache_dir)).get(device) or {}
    try:
        if d.get("ceiling_mib") and (now or time.time()) - float(d.get("t", 0)) <= ROOM_KEEP_S:
            return int(d["ceiling_mib"])
    except (TypeError, ValueError):
        pass
    return None


def enabled(env=None):
    """LAUNCHER-1131: OPT-IN (owner 2026-11-25, box main37): the learned ceiling, the paging watcher, the stored load measurements and the measured-need fit run only with MOE_CACHE_REAL_ROOM=1
    (and MOE_CACHE_LEARN_ROOM is not 0, which still turns it off). By default none of it is read, written or used and the plan's GPU room is the pre-load room of LAUNCHER-1133
    (a separate, stateless step that stays)."""
    e = os.environ if env is None else env
    return e.get("MOE_CACHE_REAL_ROOM", "") == "1" and e.get("MOE_CACHE_LEARN_ROOM", "") != "0"


def room_ceiling_info(cache_dir, device, now=None):
    """(ceiling MiB, age in seconds) of the learned ceiling of this GPU, or None (same rules as room_ceiling)."""
    c = room_ceiling(cache_dir, device, now)
    if not c:
        return None
    return c, max(0, int((now or time.time()) - float((_read_json(_store_file(cache_dir)).get(device) or {}).get("t", 0))))


def others_moved(cache_dir, device, others_mib, now=None):
    """LAUNCHER-1154: (stored, now) in MiB when other programs' dedicated GPU use has moved by more than OTHERS_MOVED_MIB since the ceiling was stored, else None. A ceiling stored before
    this was recorded (no figure), or no reading now, cannot be compared: None (the 30 days and the room checks still apply)."""
    d = _read_json(_store_file(cache_dir)).get(device) or {}
    try:
        old = d.get("others_mib")
        if others_mib is None or old is None or not room_ceiling(cache_dir, device, now):
            return None
        if abs(float(others_mib) - float(old)) > OTHERS_MOVED_MIB:
            return float(old), float(others_mib)
    except (TypeError, ValueError):
        pass
    return None


def room_forget(cache_dir, device):
    """Drop the learned ceiling of this GPU (the desktop gave the room back); True when something was dropped."""
    st = _read_json(_store_file(cache_dir)); d = st.get(device) or {}
    if "ceiling_mib" not in d:
        return False
    d.pop("ceiling_mib", None); d.pop("paged_mib", None); d.pop("others_mib", None)
    st[device] = d
    return _write_json(_store_file(cache_dir), st)


def _age_text(sec):
    return f"{sec // 86400} d" if sec >= 86400 else (f"{sec // 3600} h" if sec >= 3600 else f"{max(1, sec // 60)} min")


def learned_text(cache_dir, now=None):
    """Plain lines: what this PC has learned (ceilings per GPU, stored load measurements), for `moe_cache.py room`."""
    now = now or time.time(); out = []
    for dev, d in sorted(_read_json(_store_file(cache_dir)).items()):
        info = room_ceiling_info(cache_dir, dev, now) if isinstance(d, dict) else None
        if info:
            out.append(f"GPU {dev}: planning ceiling {info[0] / 1024:.2f} GiB of dedicated memory, learned {_age_text(info[1])} ago (the card paged; kept {ROOM_KEEP_S // 86400} days unless a later start sees the room back or the other programs' use moves by {OTHERS_MOVED_MIB} MiB; {const_label('ROOM_KEEP_S', 'OTHERS_MOVED_MIB')})")
    md = os.path.join(cache_dir, "measured")
    n = 0
    try:
        for f in os.listdir(md):
            m = _read_json(os.path.join(md, f))
            if f.endswith(".json") and m.get("version") == MEASURE_VERSION and now - float(m.get("t", 0) or 0) <= MEASURE_KEEP_S:
                n += 1
    except OSError:
        pass
    if n:
        out.append(f"{n} stored load measurement(s) (model, KV type, context, GPU, llama-server build; kept {MEASURE_KEEP_S // 86400} days)")
    return out or ["nothing learned yet"]


def reset_learned(cache_dir):
    """Delete the learned ceilings and the stored measurements; returns the number of files removed."""
    n = 0
    for f in [_store_file(cache_dir)] + [os.path.join(cache_dir, "measured", x) for x in (os.listdir(os.path.join(cache_dir, "measured")) if os.path.isdir(os.path.join(cache_dir, "measured")) else [])]:
        try:
            os.remove(f); n += 1
        except OSError:
            pass
    return n


def room_learn(cache_dir, device, ded, sha, now=None, room_mib=None, others_mib=None, pinned_mib=None):
    """Record one reading of our own process. Paging = shared above GPU_PAGED_MIB while dedicated memory is within NEAR_ROOM_MIB of room_mib (the pre-load room; unknown: any shared use counts):
    the dedicated figure becomes the ceiling. Shared use with dedicated far below the room is staging, not paging. No paging with more dedicated memory than a stored ceiling, or a pre-load
    room clearly above it: the desktop gave room back, the ceiling goes. Returns True when the process is paging."""
    if ded is None:
        return False
    if pinned_mib is not None and sha is not None:
        sha = max(0.0, sha - pinned_mib)     # LAUNCHER-1744 (plan F3): pinned host buffers count as Shared Usage on Windows (LAUNCHER-1716, 663 MiB on our PC with no paging): not paging
    paging = sha is not None and sha > GPU_PAGED_MIB
    if paging and room_mib and ded < room_mib - NEAR_ROOM_MIB:
        paging = False
    st = _read_json(_store_file(cache_dir))
    d = st.get(device) or {}
    before = json.dumps(d, sort_keys=True)
    if paging:
        d.update(ceiling_mib=int(ded), paged_mib=int(sha), t=now or time.time())
        if others_mib is not None:
            d["others_mib"] = int(others_mib)      # LAUNCHER-1154: what the other programs held when this ceiling was learned
        else:
            d.pop("others_mib", None)
    elif d.get("ceiling_mib") and (ded > d["ceiling_mib"] + 256 or (room_mib and room_mib > d["ceiling_mib"] + NEAR_ROOM_MIB)):
        d.pop("ceiling_mib", None); d.pop("paged_mib", None); d.pop("others_mib", None)
    if json.dumps(d, sort_keys=True) != before:
        st[device] = d
        _write_json(_store_file(cache_dir), st)
    return paging


# ---- the learned demand bracket (one entry per GPU in the same gpu_room.json, under "demand") ----


def demand_config(model, ctx, ctk, ctv, ub):
    """The key has no engine, MTP or -np (the engine is picked after the room stage, and both sides must build the key the same way); ub is the -ub the plan ASKS for.
    What a demand record belongs to: the model file's name, the context, the KV types and the -ub the plan asks for. The launcher's own later trims
    (the tuner moving -ub, a KV step-down forced by the room) are not part of it: the start that learns and the start that reuses must build this the
    same way, before the room is set, so a record is always found again. None on bad input."""
    try:
        return [os.path.basename(str(model)), int(ctx), str(ctk), str(ctv), int(ub)]
    except (TypeError, ValueError):
        return None


def demand_learn(cache_dir, device, room_mib, demand_mib, spilled_mib, layer_mib, others_mib, config, now=None):
    """Record one start of this plan shape against the card's real ceiling. room_mib = the pre-load room this start planned with; demand_mib = the device
    memory its buffers asked of the card (what llama.cpp logged at load plus the plugin's own GPU buffers; the part that went to shared system memory counts
    too); spilled_mib > 0 a paging start, 0 a clean one; layer_mib = one expert layer's size as the planner sizes it; config = demand_config(...) of this
    plan (the launcher stashes it in REAL_ROOM["demand_config"] at the room stage; the final command's own -ub can differ after the tuner trimmed, and both
    sides must use the same tuple, so take the stash, not the command line).
    A paging record keeps the LOWEST-demand one as "bad" (a higher-demand paging start does not loosen it) and drops an "ok" that is not under it; a clean
    record becomes "ok" only under bad.demand. One entry per GPU: another config replaces it whole. The paging record ages by its own time (30 days, ROOM_KEEP_S):
    then it is forgotten and the next start plans at the full room again, the only way the card's limit is re-tried (critic F1: a half-layer re-probe did
    not change the plan). The store is re-read right before the
    write (the caller may call twice in one start). True when the store changed."""
    if not enabled() or demand_mib is None or not config:
        return False
    try:
        room_mib, demand_mib, layer_mib = float(room_mib), float(demand_mib), float(layer_mib)
        spilled_mib = float(spilled_mib or 0.0)
        now = float(now or time.time())
        if not (room_mib > 0 and demand_mib > 0 and layer_mib > 0):
            return False
        st = _read_json(_store_file(cache_dir))       # re-read right before the write: a second call in the same start, or another process, may have written
        d = st.get(device) or {}
        old_dem = d.get("demand") or {}
        dem = dict(old_dem)
        if list(dem.get("config") or []) != list(config):
            dem = {"config": list(config)}             # another config does not reuse the bracket: it is replaced
            dem.update({k: old_dem[k] for k in ("overhead_mib", "overhead_t", "overhead_recent") if k in old_dem})     # the driver overhead (part 1, demand_overhead) is this card's, not this plan shape's: it stays
        bad = dem.get("bad") or {}
        try:
            if bad and now - float(bad.get("t", 0)) > ROOM_KEEP_S:
                bad = {}; dem.pop("bad", None); dem.pop("ok", None)      # critic N1: an expired paging record is absent here too, so the next spill is learned afresh
        except (TypeError, ValueError):
            bad = {}; dem.pop("bad", None); dem.pop("ok", None)
        if spilled_mib > 0:
            rec = {"room": round(room_mib), "demand": round(demand_mib), "layer": round(layer_mib), "spilled": round(spilled_mib), "t": now}
            if others_mib is not None:
                rec["others_mib"] = round(float(others_mib))     # what the other programs held when this record was learned (the moved check compares it)
            if not bad or demand_mib <= float(bad.get("demand", float("inf"))):      # equal or lower: the record (and its time) is refreshed
                dem["bad"] = rec                      # the lowest-demand paging record is the tightest one
                ok = dem.get("ok") or {}
                if ok and float(ok.get("demand", 0.0)) >= demand_mib:
                    dem.pop("ok", None)               # the clean bracket must stay under the bad record
        else:
            ok = dem.get("ok") or {}
            if demand_mib < float(bad.get("demand", float("inf"))) and demand_mib > float(ok.get("demand", -1.0)):
                dem["ok"] = {"room": round(room_mib), "demand": round(demand_mib), "t": now}      # the highest-demand clean record under bad.demand
        dem["t"] = now
        d["demand"] = dem
        st[device] = d
        return _write_json(_store_file(cache_dir), st)
    except (TypeError, ValueError):
        return False


def demand_overhead(cache_dir, device, now=None):
    """The driver overhead (MiB) learned for this GPU, or None (no clean start in the last ROOM_KEEP_S, unreadable). LAUNCHER-1839 part 1: a clean start holds a little more
    than its buffers (on our test PC +220 MiB, the driver's own memory), so the load-time judgment adds this to what a start asks before comparing it with what the server
    got. The median of the last DEMAND_OVERHEAD_N clean starts (critic F2: one start with extra GPU memory at load must not raise it and hide a later spill). Per GPU,
    not per plan shape: it lives in the device's demand entry beside the bracket and survives another config's records."""
    try:
        now = float(now or time.time())
        dem = (_read_json(_store_file(cache_dir)).get(device) or {}).get("demand") or {}
        gaps = sorted(float(g) for g, t in (dem.get("overhead_recent") or []) if 0 <= now - float(t) <= ROOM_KEEP_S)
        if len(gaps) < DEMAND_OVERHEAD_MIN_N:
            return None      # critic N2: under 3 clean starts the figure is not trusted (one inflated first start would hide a spill); none learned = 0
        n = len(gaps)
        return gaps[n // 2] if n % 2 else (gaps[n // 2 - 1] + gaps[n // 2]) / 2.0
    except (TypeError, ValueError):
        return None


def demand_overhead_learn(cache_dir, device, gap_mib, now=None):
    """One clean start's (held - buffers): kept only inside [DEMAND_OVERHEAD_MIN_MIB, DEMAND_OVERHEAD_MAX_MIB] (rules of ours), appended to the device's last
    DEMAND_OVERHEAD_N clean gaps (each with its time, so it ages out after ROOM_KEEP_S). Re-read right before the write, like demand_learn (both are called for the same
    reading). True when the store changed."""
    if not enabled():
        return False
    try:
        gap_mib, now = float(gap_mib), float(now or time.time())
        if not (DEMAND_OVERHEAD_MIN_MIB <= gap_mib <= DEMAND_OVERHEAD_MAX_MIB):
            return False
        st = _read_json(_store_file(cache_dir))       # re-read right before the write: the bracket's own demand_learn may have written a moment ago
        d = st.get(device) or {}
        dem = dict(d.get("demand") or {})
        recent = [[float(g), float(t)] for g, t in (dem.get("overhead_recent") or []) if 0 <= now - float(t) <= ROOM_KEEP_S]
        dem["overhead_recent"] = (recent + [[round(gap_mib, 1), now]])[-DEMAND_OVERHEAD_N:]
        dem.pop("overhead_mib", None); dem.pop("overhead_t", None)
        d["demand"] = dem
        st[device] = d
        return _write_json(_store_file(cache_dir), st)
    except (TypeError, ValueError):
        return False

def demand_room(cache_dir, device, room_mib, others_mib, config, now=None):
    """(room MiB, the start line) a start of this plan shape should plan with, or None. Used only when enabled() is on, the record is under ROOM_KEEP_S old,
    the other programs' use has not moved by more than OTHERS_MOVED_MIB and the config matches. The target: no clean record known -> one expert layer under
    the bad record's demand; with one, the middle of the bracket, or the clean record's own demand once the two are within a layer (the stop rule). The room
    is the bad record's room minus what its demand had above the target, capped at today's room (a record never raises the room; a cap is silent). It never
    goes under today's room minus two expert layers minus DEMAND_FLOOR_MIB: there it is not trusted, today's room is kept and the line says so."""
    if not enabled() or room_mib is None or not config:
        return None
    dem = ((_read_json(_store_file(cache_dir)).get(device) or {}).get("demand") or {})
    if list(dem.get("config") or []) != list(config):
        return None
    bad = dem.get("bad") or {}
    try:
        now = float(now or time.time())
        if not bad or now - float(bad.get("t", 0)) > ROOM_KEEP_S:      # the paging record ages by its own time: clean starts do not keep it alive
            return None
        bd, bl, br = float(bad["demand"]), float(bad["layer"]), float(bad["room"])
        if not (bd > 0 and bl > 0 and br > 0):
            return None
        if others_mib is not None and bad.get("others_mib") is not None and abs(float(others_mib) - float(bad["others_mib"])) > OTHERS_MOVED_MIB:
            return None                                # the desktop moved: measure again, do not wait for the 30 days
        ok = dem.get("ok") or {}
        okd = float(ok["demand"]) if ok.get("demand") is not None and float(ok["demand"]) < bd else None
        target = bd - bl if okd is None else (okd if bd - okd <= bl else (okd + bd) / 2.0)
        new_room = br - (bd - target)
        if new_room >= float(room_mib):
            return None                                # today's room is already at or under it: nothing changes, nothing is said
        z = int(bad.get("spilled") or 0)
        age = _age_text(max(0, int(now - float(bad.get("t") or 0))))
        where = "between what ran clean and what did not" if okd is not None else "one layer under it"
        if new_room < float(room_mib) - 2.0 * bl - DEMAND_FLOOR_MIB:
            return float(room_mib), (f"moe-cache: GPU room: an earlier start on this card (same model, context and KV) moved {z} MiB of llama-server's memory "
                                      f"into shared system memory, which slows it, but the room it points to ({new_room / 1024:.2f} GiB) is under this start's "
                                      f"guard floor (today's room minus two expert layers minus {DEMAND_FLOOR_MIB} MiB, a rule of ours, so one record never cuts "
                                      f"the room that deep): planning with today's {float(room_mib) / 1024:.2f} GiB (MOE_CACHE_LEARN_ROOM=0 turns the learning off)")
        return int(new_room), (f"moe-cache: GPU room: planning with {new_room / 1024:.2f} GiB, not {float(room_mib) / 1024:.2f} GiB: an earlier start on this card "
                               f"(same model, context and KV) moved {z} MiB of llama-server's memory into shared system memory, which slows it; planning for "
                               f"{target:.0f} MiB of GPU memory, {where} (learned {age} ago; our rule: a layer under it, forgotten 30 days after that "
                               f"start, which then runs once at the full room again; MOE_CACHE_LEARN_ROOM=0 turns the learning off)")
    except (TypeError, ValueError):
        return None


DENSE_K_MAX = 128          # LAUNCHER-1839 part 3 r2: no model has more layers; a learned k is capped at the model's own layer count by the caller


def dense_learn(cache_dir, device, config, k_ran, spilled_mib, ffn_mib, now=None):
    """LAUNCHER-1839 part 3 r2: record one start of a DENSE plan shape (config = demand_config(...)) by how many of its last layers had their FFN weights in RAM
    (k_ran; 0 = our default, llama.cpp's own placement) and whether it spilled (spilled_mib > 0: about that many MiB sat in shared GPU memory at load).
    ffn_mib = one layer's FFN weights as the header sizes them (the step). A spilling start keeps the HIGHEST-k one as "bad" (the most offload that still
    spilled); a clean start becomes "ok" only above bad.k and keeps the LOWEST such k. Another config replaces the entry; a bad record ages by its own time
    (ROOM_KEEP_S, 30 days) and is then forgotten with its ok. Measured on our test PC (n1228abba1839 item 040, Qwen3.8-27B UD-IQ4_XS at 64k, n=1, forecast):
    the FFN weights of the last 24 layers in RAM ran nearly clean and faster than llama.cpp's layer split. True when the store changed."""
    if not enabled() or not config:
        return False
    try:
        k_ran, spilled_mib, ffn_mib = int(k_ran or 0), float(spilled_mib or 0.0), float(ffn_mib)
        now = float(now or time.time())
        if k_ran < 0 or ffn_mib <= 0:
            return False
        st = _read_json(_store_file(cache_dir))
        d = st.get(device) or {}
        den = dict(d.get("dense") or {})
        if list(den.get("config") or []) != list(config):
            den = {"config": list(config)}
        bad = den.get("bad") or {}
        try:
            if bad and now - float(bad.get("t", 0)) > ROOM_KEEP_S:
                bad = {}; den.pop("bad", None); den.pop("ok", None)
        except (TypeError, ValueError):
            bad = {}; den.pop("bad", None); den.pop("ok", None)
        if spilled_mib > 0:
            if bad and k_ran < int(bad.get("k", -1)):
                return False                              # a spill with less offload than the known bad says nothing new
            den["bad"] = {"k": k_ran, "spilled": round(spilled_mib), "ffn": round(ffn_mib, 1), "t": now}
            ok = den.get("ok") or {}
            if ok and int(ok.get("k", 0)) <= k_ran:
                den.pop("ok", None)                       # the clean record must stay above the bad one
        else:
            if not bad or k_ran <= int(bad.get("k", -1)):
                return False                              # clean without a known spill (or at a k the bad record contradicts): nothing to learn
            ok = den.get("ok") or {}
            if ok and int(ok.get("k", 0)) <= k_ran:
                return False                              # a lower clean k is already known
            den["ok"] = {"k": k_ran, "t": now}
        d["dense"] = den
        st[device] = d
        _write_json(_store_file(cache_dir), st)
        return True
    except Exception:
        return False


def dense_k(cache_dir, device, config, n_layers=None, now=None, layers_mib=None):
    """(k, the start line) for a dense start of this plan shape: how many of the last layers get their FFN weights in RAM; None when nothing is learned
    (or learning is off). layers_mib: the FFN MiB of each main layer, the LAST layer first (gguf_plan.ffn_layers); without it every layer counts the
    recorded mean (bad.ffn). No clean record: k = bad.k + the fewest next layers whose FFN adds up to the shortfall plus one layer (critic a56dc14c F3: the
    real bytes, the last layers of a 27B are bigger than the mean). A clean record above it: bisect between lo and ok.k, where lo = bad.k + the layers whose
    FFN stays under the shortfall (no count below can be clean, critic F2); ok.k when ok.k - lo <= 1 (the stop rule). Capped at n_layers (or DENSE_K_MAX)."""
    if not enabled() or not config:
        return None
    try:
        now = float(now or time.time())
        den = ((_read_json(_store_file(cache_dir)).get(device) or {}).get("dense") or {})
        if list(den.get("config") or []) != list(config):
            return None
        bad = den.get("bad") or {}
        if not bad or now - float(bad.get("t", 0)) > ROOM_KEEP_S:
            return None
        kb, sp, ffn = int(bad["k"]), float(bad["spilled"]), float(bad["ffn"])
        cap = int(n_layers) if n_layers else (len(layers_mib) if layers_mib else DENSE_K_MAX)
        def size(i):          # the FFN MiB of the i-th layer from the end (0 = the last main layer)
            return float(layers_mib[i]) if layers_mib and i < len(layers_mib) else ffn
        def cover(need):      # the fewest layers after bad.k whose FFN adds up to need
            n, got = 0, 0.0
            while got < need and kb + n < cap:
                got += size(kb + n); n += 1
            return n
        lo = kb + max(0, cover(sp) - 1)           # the layers whose FFN stays under the shortfall: no count at or below lo can be clean
        ok = den.get("ok") or {}
        if ok:
            ko = int(ok["k"])
            k = ko if ko - lo <= 1 else (lo + ko + 1) // 2
            why = f"between {lo} layers (too few for the {sp:.0f} MiB an earlier start held in shared GPU memory) and {ko} that ran clean"
        else:
            k = kb + max(1, cover(sp + size(kb + cover(sp))))
            why = (f"an earlier start of this model, context and KV with {kb} such layers held about {sp:.0f} MiB in shared GPU memory, so the FFN weights that cover it "
                   f"plus one layer (it usually settles in about two starts)")
        k = max(1, min(k, cap))
        line = (f"moe-cache: dense model: the FFN weights of the last {k} layers go to RAM (attention and KV stay on the GPU): {why}, learned {_age_text(now - float(bad['t']))} ago; "
                f"MOE_CACHE_REAL_ROOM=0 turns the learning off, --no-ffn-ram this placement")
        return k, line
    except Exception:
        return None


def watch_room(pid, device, cache_dir, say, alive, ready, sampler=None, sleep=None, delays=(5, 25, 60), every=300, room_mib=None, on_reading=None, others_mib=None, pinned=None,
               luid=None):
    """After the load (ready() true) read our own process's dedicated and shared GPU memory at `delays`, then every `every` seconds while alive(): learn the ceiling and say one
    'moe-cache: warning:' line when paging starts. on_reading(ded, sha) gets every reading (the measurement store uses the first). Stops after 3 readings in a row without a counter.
    sampler(pid) -> text and sleep(s) are injectable for tests. luid: the card's adapter (vram_watch.resolve_luid), so only its instances are read (ENGINE-1876, review item 11)."""
    from gguf_plan import parse_gpu_process_counters
    sampler = sampler or process_counters_text
    sleep = sleep or time.sleep
    while alive() and not ready():
        sleep(1)
    warned = False; miss = 0; i = 0; ever_read = False
    while alive():
        d = delays[i] if i < len(delays) else every
        i += 1
        sleep(d)
        if not alive():
            return
        ded, sha = parse_gpu_process_counters(sampler(pid), pid, luid)
        if ded is None:
            miss += 1
            if miss >= 3:
                if not ever_read:
                    say("moe-cache: GPU paging watch: the GPU's per-process memory counter could not be read three times in a row, so the watch stops (the learned GPU room is not updated by this start)")
                return
            continue
        miss = 0; ever_read = True
        if on_reading:
            try:
                on_reading(ded, sha)
            except Exception:
                pass
        try:
            pin = pinned() if pinned else None        # LAUNCHER-1744: the server's pinned host buffers (MiB) or None when not known
        except Exception:
            pin = None
        if room_learn(cache_dir, device, ded, sha, room_mib=room_mib, others_mib=others_mib, pinned_mib=pin) and not warned:
            sha = max(0.0, sha - pin) if pin is not None and sha is not None else sha
            warned = True
            say(f"moe-cache: warning: GPU memory is paging: {sha:.0f} MiB of this server sit in shared system memory (the card keeps {ded / 1024:.1f} GiB of dedicated memory for it, "
                f"the desktop and other programs hold the rest; paging means more than {GPU_PAGED_MIB} MiB shared with dedicated memory within {NEAR_ROOM_MIB} MiB of the room: " + const_label("GPU_PAGED_MIB", "NEAR_ROOM_MIB") + "), so decode is slower. A dense model's next start plans with that room and takes a smaller KV cache type first "
                "(q8_0, then K q8_0 / V q4_0, then q4_0); closing programs that use the card gives the room back")


# ---- every load is a measurement ----

BUF_RE = re.compile(r"(\S+?)\s+(model|KV|compute|output|RS|Compute)\s+buffer size\s*=\s*([\d.]+)\s*MiB")
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers")


def parse_load_buffers(lines):
    """The buffer lines llama-server prints while loading -> {"gpu": {kind: MiB summed over the GPU devices}, "cpu": {kind: MiB}, "offloaded": (n, total) or None}. A device whose name starts with
    CPU or HOST, or holds 'host' (CPU_Mapped, CUDA_Host, Vulkan_Host), counts as CPU. The LAST line of a device and kind wins: a recent llama.cpp first sizes the plan without allocating (its
    buffer lines read 0.00 MiB or a projection) and prints the real ones after. None when no buffer line was seen.
    LAUNCHER-1889: a mmap load prints one "model buffer" line per mapped RANGE (src/llama-model.cpp get_mapping_ranges: the token embedding and an output head kept in host RAM
    are two CPU_Mapped ranges with GPU tensors between them), so the model lines of one load pass are SUMMED per device; a pass starts at its "offloaded N/M layers" line (llama.cpp
    prints it right before that pass's model buffer lines), which resets the model sums. The other kinds keep the last line."""
    last, off, model_pass = {}, None, set()
    for l in lines:
        m = BUF_RE.search(l)
        if m:
            key = (m.group(1).strip(":"), m.group(2).lower())
            if key[1] == "model" and key in model_pass:
                last[key] += float(m.group(3))          # another mapped range of the same device in this pass
            else:
                last[key] = float(m.group(3))
                if key[1] == "model":
                    model_pass.add(key)
            continue
        m = OFFLOAD_RE.search(l)
        if m:
            off = (int(m.group(1)), int(m.group(2)))
            model_pass = set()          # a new load pass: its model lines replace the earlier pass's
    if not last:
        return None
    gpu, cpu, by_dev = {}, {}, {}
    for (dev, kind), mib in last.items():
        host = re.match(r"(CPU|HOST)", dev, re.I) or "host" in dev.lower()
        tgt = cpu if host else gpu
        tgt[kind] = tgt.get(kind, 0.0) + mib
        if not host:
            by_dev.setdefault(dev, {})[kind] = by_dev.get(dev, {}).get(kind, 0.0) + mib     # per GPU device (an iGPU may be listed beside the card: Vulkan0 = iGPU on our test PC)
    return {"gpu": gpu, "cpu": cpu, "offloaded": off, "gpu_by_dev": by_dev}


def _flag(cmd, *names):
    for i, x in enumerate(cmd):
        for n in names:
            if x == n and i + 1 < len(cmd):
                return cmd[i + 1]
            if x.startswith(n + "="):
                return x.split("=", 1)[1]
    return None


def cmd_facts(cmd):
    """(model path, ctx, ctk, ctv, ub, np) of a llama-server command line (list of strings); None for a missing model. KV types default to f16, ub to 512; np is the slots the server
    ran: -np / --parallel, else LLAMA_ARG_N_PARALLEL, else 4 (llama-server's own default when none is given, also for -1 = auto; main 12-19 N1: recording 1 here made a default-path
    measurement never match the 4-slot plan)."""
    model = _flag(cmd, "-m", "--model")
    if not model:
        return None
    # the types llama-server runs with: the flag, else LLAMA_ARG_CACHE_TYPE_K / _V from the environment it inherits (an empty value is unset), else f16 - for V as for K
    # (DeepSeek e4692071 note 1: a q4_0 load set by the environment was stored and found again under the f16 key; -ctk q4_0 alone counted V as q4_0)
    ctk = _flag(cmd, "-ctk", "--cache-type-k") or os.environ.get("LLAMA_ARG_CACHE_TYPE_K") or None
    ctv = _flag(cmd, "-ctv", "--cache-type-v") or os.environ.get("LLAMA_ARG_CACHE_TYPE_V") or None
    def num(x, d):
        try:
            return int(x)
        except (TypeError, ValueError):
            return d
    np_ = num(_flag(cmd, "-np", "--parallel") or os.environ.get("LLAMA_ARG_N_PARALLEL") or None, SERVER_DEFAULT_NP)
    return (model, num(_flag(cmd, "-c", "--ctx-size"), 0), ctk or "f16", ctv or "f16", num(_flag(cmd, "-ub", "--ubatch-size"), 512),
            np_ if np_ > 0 else SERVER_DEFAULT_NP)


def exe_ident(path):
    """(size, modification second) of the llama-server binary: another build or driver-matched update prints other buffer sizes, so a measurement belongs to one binary. (0, 0) when unknown."""
    try:
        import shutil
        p = shutil.which(path) or path
        st = os.stat(p)
        return st.st_size, int(st.st_mtime)
    except (OSError, TypeError):
        return 0, 0


def measure_key(model, ctx, ctk, ctv, device, exe=None, version=None):
    """The key of one measurement: the model file (name, size, modification second), the context, the KV types, the GPU and the llama-server binary. ub / np are stored inside, not in the key."""
    try:
        st = os.stat(model)
        ident = (os.path.basename(model), st.st_size, int(st.st_mtime))
    except OSError:
        ident = (os.path.basename(model), 0, 0)
    return hashlib.sha256(json.dumps([ident, ctx, ctk, ctv, device, list(exe_ident(exe)) if exe else [0, 0], MEASURE_VERSION if version is None else version]).encode()).hexdigest()[:20]


def _measure_file(cache_dir, key):
    return os.path.join(cache_dir, "measured", key + ".json")


def head_cpu_mib(cmd, model):
    """LAUNCHER-1889: MiB of the output head a load kept in host RAM with the launcher's anchored -ot rule (^output\\.weight$=CPU, or a tied model's ^token_embd\\.weight$=CPU),
    read from the model's header; 0 when the command has no such rule or the header cannot be read."""
    rules = []
    for i, x in enumerate(cmd or []):
        x = str(x)
        if x in ("-ot", "--override-tensor") and i + 1 < len(cmd):
            rules += str(cmd[i + 1]).split(",")
        elif x.startswith("--override-tensor="):
            rules += x.split("=", 1)[1].split(",")
    cpu_pats = [r.rsplit("=", 1)[0].strip() for r in rules if "=" in r and r.rsplit("=", 1)[1].strip().upper().startswith("CPU")]
    if not cpu_pats:
        return 0.0
    try:
        from gguf_plan import output_head, read_tensors, shards
        h = output_head([(n, s) for pth in shards(model) for n, s in read_tensors(pth)])
        # critic a42560d4 N1: any rule that sends the head tensor to the CPU counts, yours after -- too (llama.cpp matches -ot patterns with std::regex_search, as re.search here)
        return h["bytes"] / 2**20 if h["bytes"] and any(_re_search(p_, h["tensor"]) for p_ in cpu_pats) else 0.0
    except Exception:
        return 0.0


def _re_search(pat, name):
    try:
        return re.search(pat, name) is not None
    except re.error:
        return False


def measure_save(cache_dir, cmd, device, buffers, ded=None, sha=None, now=None):
    """Store one load. Only a load that put every layer on the GPU is kept (a partial offload says nothing about the all-on-GPU need). Returns the key or None."""
    f = cmd_facts(cmd)
    if not f or not buffers or not buffers.get("gpu") or not buffers["gpu"].get("model") or not f[1]:
        return None
    off = buffers.get("offloaded")
    if not off or off[0] < off[1]:
        return None
    model, ctx, ctk, ctv, ub, npar = f
    key = measure_key(model, ctx, ctk, ctv, device, cmd[0] if cmd else None)
    g = buffers["gpu"]
    swa_full = "--swa-full" in (cmd or []) or os.environ.get("LLAMA_ARG_SWA_FULL", "").strip().lower() in ("1", "true", "on", "yes", "enabled")
    rec = {"version": MEASURE_VERSION, "t": now or time.time(), "device": device, "ctx": ctx, "ctk": ctk, "ctv": ctv, "ub": ub, "np": npar, "swa_full": swa_full,
           "model_mib": g.get("model", 0.0), "kv_mib": g.get("kv", 0.0), "rs_mib": g.get("rs", 0.0), "compute_mib": g.get("compute", 0.0) + g.get("output", 0.0),
           "cpu_mib": sum((buffers.get("cpu") or {}).values()),
           "spec": "ngram" in str(_flag(cmd or [], "--spec-type") or os.environ.get("LLAMA_ARG_SPEC_TYPE") or ""),          # DECODE-1612 (critic H1): did this load run with n-gram drafting (its output buffers are in compute_mib)?
           "head_cpu_mib": head_cpu_mib(cmd, model)}          # LAUNCHER-1889: the output head this load kept in host RAM (-ot), added back by measured_need_gib
    if ded is not None:
        rec["dedicated_mib"] = round(ded)
    if sha is not None:
        rec["shared_mib"] = round(sha)
    return key if _write_json(_measure_file(cache_dir, key), rec) else None


_OLD_NOTE_SAID = []


def old_version_note(cache_dir, model, ctx, ctk, ctv, device, exe=None):
    """main 12-19 N4: a measurement kept by an older version (no window mode, wrong slot count) is not used; say so once per run, so the next load measuring again is no surprise."""
    if _OLD_NOTE_SAID:
        return False
    for v in range(1, MEASURE_VERSION):
        if os.path.exists(_measure_file(cache_dir, measure_key(model, ctx, ctk, ctv, device, exe, version=v))):
            _OLD_NOTE_SAID.append(v)
            sys.stderr.write(f"moe-cache: a GPU memory measurement kept by an older moe-cache (version {v}) is not used: it did not record the window mode and slots; "
                             "this load is measured again and kept\n")
            return True
    return False


def measure_load(cache_dir, model, ctx, ctk, ctv, device, now=None, exe=None):
    """The stored measurement of this exact plan (model file, context, KV types, GPU), or None (missing, older than 90 days, other version)."""
    d = _read_json(_measure_file(cache_dir, measure_key(model, ctx, ctk, ctv, device, exe)))
    if not d:
        old_version_note(cache_dir, model, ctx, ctk, ctv, device, exe)
    try:
        if d.get("version") == MEASURE_VERSION and (now or time.time()) - float(d.get("t", 0)) <= MEASURE_KEEP_S and d.get("model_mib"):
            return d
    except (TypeError, ValueError):
        pass
    return None


def measured_need_gib(m, ub=None, table_fixed_gib=0.2):
    """GiB the stored load needed on the GPU: model + KV + recurrent state + compute buffer. The compute buffer follows the ubatch size (the plan's -ub is not known when the KV type is chosen):
    the larger of the measured one and the table's fixed figure counts, so a later -ub 4096 is not planned as smaller than the table says; with another ub than the measured one the table figure
    stands. -> (need GiB without margin, compute taken from the measurement?)"""
    same_ub = ub is None or int(ub) == int(m.get("ub", 0))
    meas = m.get("compute_mib", 0.0) / 1024
    comp = max(meas, table_fixed_gib) if same_ub else table_fixed_gib
    return (m["model_mib"] + m.get("head_cpu_mib", 0.0) + m.get("kv_mib", 0.0) + m.get("rs_mib", 0.0)) / 1024 + comp, same_ub and meas >= table_fixed_gib      # LAUNCHER-1889: the head it kept in RAM counts as on the GPU
