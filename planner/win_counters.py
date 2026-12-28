"""LAUNCHER-1725 (E-356 B.1): the planner's Windows GPU memory counters read natively (PDH through ctypes, bin/moe_cache_hw.py's reader) instead of one PowerShell start per read.
The text is the same 'counter path|value;...' the PowerShell reads gave (gguf_plan.parse_gpu_process_counters and others_dedicated_mib read it), so the parsers do not change.
'' when nothing was read (not Windows, no GPU counters on the machine, any error): the callers then try PowerShell as before. Never raises."""
import os, sys

PROC_DEDICATED = r"\GPU Process Memory(*)\Dedicated Usage"
PROC_SHARED = r"\GPU Process Memory(*)\Shared Usage"
ADAPTER_DEDICATED = r"\GPU Adapter Memory(*)\Dedicated Usage"

LAST_SOURCE: list = [None]        # "native" or "PowerShell": which reader gave the callers' last text (the plan line names it, R19)


def _hw():
    b = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
    sys.path[:] = [b] + [_e for _e in sys.path if _e != b]  # syspath-raw: planner/ cannot import bin's moe_cache_syspath before bin/ is on the path (LAUNCHER-1903/1906: first, no duplicate)
    import moe_cache_hw
    return moe_cache_hw


def pdh_read(paths):
    """[(path, [(instance, value)])] for each wildcard counter path, one PDH query (GPU memory counters are instant values: one collection is enough). Raises on any error."""
    c = _hw()._WinCounters({i: p for i, p in enumerate(paths)})
    try:
        return [(p, c.read(i)) for i, p in enumerate(paths)]
    finally:
        c.close()


def as_text(results):
    """[(path, [(instance, value)])] -> '\\GPU Process Memory(pid_1_luid_..)\\Dedicated Usage|123.0;...' (the wildcard replaced by each instance name)."""
    out = []
    for path, items in results or []:
        head, _, tail = path.rpartition(")")
        obj = head.split("(", 1)[0]
        for inst, v in items or []:
            if inst is None or v is None:
                continue
            out.append(f"{obj}({inst}){tail}|{float(v)}")
    return ";".join(out)


def native_text(paths, reader=None):
    """The counter text read natively; '' when not on Windows (no reader given), when no instance was read, or on any error."""
    if reader is None and os.name != "nt":
        return ""
    try:
        return as_text((reader or pdh_read)(list(paths)))
    except Exception:
        return ""


def read(paths, powershell, reader=None):
    """native_text, else powershell() (the old read, a function returning text); LAST_SOURCE says which answered. A native text without any process counter (a driver that
    has only some of the counters) falls back too, so the old path keeps every case it had."""
    t = native_text(paths, reader)
    if t and "gpu process memory" in t.lower():
        LAST_SOURCE[0] = "native"
        return t
    try:
        t = powershell() or ""
    except Exception:
        t = ""
    LAST_SOURCE[0] = "PowerShell" if t else None
    return t
