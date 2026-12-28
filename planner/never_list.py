"""The never-list (LAUNCHER-1225 step 2): settings measured as a loss, read from never_list.json next to this file.

A row is (title, kind flag|env, name, value or "*" or a minimum, scope, loss, source); the title is what the launcher prints, the source (our row code) stays in the file. Scope keys (all optional, all must hold): "backend" (cuda / vulkan / rocm / sycl / metal / cpu,
from the server's device listing), "model" (dense / moe), "ctx_min" (context at or above). An unknown scope fact (backend None) does NOT match: a row only vetoes where its
evidence applies.

Two uses: veto(edits, facts) for the auto-tune's candidates (a listed candidate is never built), and user_notes(cmd, env, facts) for what the user set (a note, never a refusal)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "never_list.json")
_CACHE = {}


def rows(path=None):
    """The rows of the list (cached by path, mtime_ns, and size); [] when missing or unreadable (nothing is vetoed then)."""
    p = path or PATH
    try:
        st = os.stat(p)
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        _CACHE.pop(p, None)
        return []
    hit = _CACHE.get(p)
    if hit is not None and hit[0] == sig:
        return hit[1]
    try:
        with open(p, encoding="utf-8") as f:
            r = [x for x in (json.load(f).get("rows") or []) if isinstance(x, dict) and x.get("id") and x.get("kind") in ("flag", "env") and x.get("name")]
    except (OSError, ValueError, AttributeError):
        r = []
    _CACHE[p] = (sig, r)
    return r


def backend_of(listing):
    """cuda / vulkan / rocm / sycl / metal from the first device of llama-server's --list-devices text; None when unknown."""
    import re
    m = re.search(r"^\s+(CUDA|Vulkan|ROCm|HIP|SYCL|Metal|MTL)\d*:", listing or "", re.M)
    if not m:
        return None
    return {"CUDA": "cuda", "Vulkan": "vulkan", "ROCm": "rocm", "HIP": "rocm", "SYCL": "sycl", "Metal": "metal", "MTL": "metal"}[m.group(1)]


def in_scope(row, facts):
    sc = row.get("scope") or {}
    if "backend" in sc and facts.get("backend") != sc["backend"]:
        return False
    if "model" in sc and facts.get("model") != sc["model"]:
        return False
    if "ctx_min" in sc and int(facts.get("ctx") or 0) < int(sc["ctx_min"]):
        return False
    return True


def value_hits(row, value):
    if value is None:
        return False
    if "min" in row:
        try:
            return int(value) >= int(row["min"])
        except (TypeError, ValueError):
            return False
    want = row.get("value", "*")
    return want == "*" or str(value) == str(want)


FLAG_SPELLINGS = {"-ub": ("--ubatch-size",), "--spec-type": ()}


def hit(kind, name, value, facts, names=()):
    """The row that lists this setting in this scope, else None. names: other spellings of the flag (-ub / --ubatch-size)."""
    for r in rows():
        spell = {r["name"], *FLAG_SPELLINGS.get(r["name"], ())}
        if r["kind"] == kind and (name in spell or spell & set(names)) and value_hits(r, value) and in_scope(r, facts):
            return r
    return None


def veto(edits, facts):
    """The row that forbids a candidate (a list of auto-tune edits {"flag"|"env", "value"}), else None. Delta edits (--n-cpu-moe) are placements, never listed."""
    for e in edits or []:
        if "env" in e:
            r = hit("env", e["env"], e.get("value"), facts)
        elif "value" in e:
            r = hit("flag", e.get("flag"), e.get("value"), facts, tuple(e.get("also", ())))
        else:
            r = None
        if r:
            return r
    return None


def title(r):
    """The words printed for a row: its plain "title". Its "source" (our row code) is never printed (TOOLS-1783); a row without a title says so plainly."""
    return (r.get("title") or "").strip() or "a setting measured as a loss"


def user_notes(cmd, env, facts, environ=None):
    """One line per listed setting found in the command or the environment (the plan's and the user's own), said once: what was measured; the setting stays."""
    out, seen = [], set()
    def flag_val(names):
        v = None
        for i, t in enumerate(cmd):
            if t in names and i + 1 < len(cmd):
                v = cmd[i + 1]
            elif any(t.startswith(n + "=") for n in names):
                v = t.split("=", 1)[1]
        return v
    envd = dict(environ if environ is not None else os.environ)
    envd.update(dict(env or []))
    for r in rows():
        if r["id"] in seen or not in_scope(r, facts):
            continue
        v = flag_val((r["name"],) + FLAG_SPELLINGS.get(r["name"], ())) if r["kind"] == "flag" else envd.get(r["name"])
        if value_hits(r, v):
            seen.add(r["id"])
            what = f"{r['name']} {v}" if r["kind"] == "flag" else f"{r['name']}={v}"
            out.append(f"moe-cache: note: {what} ({title(r)}) was measured as a loss ({r['loss']}); the launcher never picks it on its own; yours is kept")
    return out


# ---- answer classes (LAUNCHER-1225 step 2) ----
INPUT_SETTINGS = ("free_gpu_gib", "ram_for_server_gib")      # plan-file rows that are measured inputs, not settings


# the same table as never_list.json "answer_classes", for when that file cannot be read (critic of 59abd70: a missing file made every candidate "quality" and vetoed them all)
BUILTIN_CLASSES = {
    "ncmoe": ("placement", None), "n_cpu_moe": ("placement", None), "gpu_cache": ("placement", None),
    "ub": ("placement", None), "b": ("placement", None), "np": ("placement", None), "slots": ("placement", None), "fit_target_mib": ("placement", None), "handover": ("placement", None), "handover_cap": ("placement", None), "ckpt_reserve_mib": ("exact", None), "deep_ckpt": ("placement", None), "threads": ("placement", None),
    "offload_min_batch": ("placement", None),
    "ramlock": ("exact", None), "ram_lock": ("exact", None), "engine": ("exact", None), "load_mode": ("exact", None), "cache_ram_mib": ("exact", None),
    "context": ("exact", None), "load_record": ("exact", None),
    "kv": ("quality", "kv8"), "kv_type": ("quality", "kv8"), "mtp": ("quality", "mtp"), "fast": ("quality", "fast1"), "approx": ("quality", "approx-tiers"),
}


def answer_class(name, path=None):
    """(class, gate) of an auto-tune dimension or plan-file setting: class exact / placement / quality / input; gate = the TOKEN_MODES row of a quality setting.
    A name missing from the table is ("quality", None): never picked on its own (fail closed). Plan-file inputs (gpu_* sizes, free memory) are ("input", None)."""
    if name in INPUT_SETTINGS or str(name).startswith(("gpu_", "walk_floor")):
        return "input", None
    try:
        with open(path or PATH, encoding="utf-8") as f:
            t = json.load(f).get("answer_classes")
        if not isinstance(t, dict):
            t = None
    except (OSError, ValueError, AttributeError):
        t = None
    if t is None:                                   # the file is missing or broken: the built-in table (the known dimensions keep their class)
        return BUILTIN_CLASSES.get(name, ("quality", None))
    r = t.get(name)
    if not isinstance(r, dict) or r.get("class") not in ("exact", "placement", "quality"):
        return "quality", None
    return r["class"], r.get("gate")


def gate_passed(gate):
    """True when the quality-gate row `gate` of TOKEN_MODES (bin/moe_cache_approx.py) has status 'won'; False when unknown."""
    if not gate:
        return False
    try:
        import sys
        b = os.path.join(os.path.dirname(HERE), "bin")
        sys.path[:] = [b] + [_e for _e in sys.path if _e != b]  # syspath-raw: planner/ cannot import bin's moe_cache_syspath before bin/ is on the path (LAUNCHER-1903/1906: first, no duplicate)
        import moe_cache_approx as ax
        return ax.default_on(gate)
    except Exception:
        return False


def tuner_may_pick(edits):
    """(True, None) when the auto-tune may try and pick a candidate with these edits on its own: every dimension is exact or placement, or quality with a passed gate.
    Else (False, "dim (why)")."""
    for e in edits or []:
        dim = e.get("dim")
        cls, gate = answer_class(dim)
        if cls == "quality" and not gate_passed(gate):
            return False, f"{dim} ({'its quality gate ' + gate + ' has not passed' if gate else 'no answer class: counts as changing answers'})"
    return True, None
