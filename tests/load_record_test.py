#!/usr/bin/env python3
"""planner-fixes-3 (LAUNCHER-1182 known limits): Vulkan / HIP out-of-memory lines are seen as failed edges, and two launcher PROCESSES writing loads.json at
the same time do not lose each other's entries. Model-free.
   python3 tests/load_record_test.py"""
import json, multiprocessing, os, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "planner"))
import load_record as lr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# L2a1 (critic-2 N2 on 9614d94c, N2 on fb5a52b0): the Rust port of the store's json rules (mc-plan/src/pyjson.rs) is checked against CPython's
# answers kept in PYJSON_CORPUS (written by CPython 3.14 / Unicode 16.0). The printable table marks as "varies" every character whose
# str.isprintable() differs between this Python's Unicode and the 3.2 database every Python ships (unicodedata.ucd_3_2_0), or that is not yet
# assigned here: a character assigned or changed since, or one a newer Python may assign, whose answer depends on the Python the launcher
# runs on (3.8 is Unicode 12.1, 3.12 is 15.0, 3.15 is 17.0). The port refuses those. Every
# Python that runs this file checks the table's claims for every other character and FAILS on any difference (no skip); quick-rust runs
# --check-pyjson-table on 3.8 and 3.15 too. `--write-pyjson-corpus` writes the corpus and mc-plan/src/pyjson_printable.rs again.
PYJSON_CORPUS = os.path.join(ROOT, "rust", "moe-cache-cli", "crates", "mc-plan", "tests", "pyjson_corpus.json")
PYJSON_TABLE = os.path.join(ROOT, "rust", "moe-cache-cli", "crates", "mc-plan", "src", "pyjson_printable.rs")
PYJSON_TEXTS = ["1" * 39, "170141183460469231731687303715884105727", "170141183460469231731687303715884105728", "-170141183460469231731687303715884105728",
                "-170141183460469231731687303715884105729", "-" + "1" * 4300, "-" + "1" * 4301, "1" * 4300, "1" * 4301, "1e999999999999999999", "1" * 400 + ".5",
                "0." + "0" * 400 + "1", "1.5e-400", "123456789012345678901234567890.0", "[1e16, 1e-5, 0.0001, 5e-324, 1.7976931348623157e308, -0.0, 1E5, 0.0e0]",
                '"a b"', '"\x7f"', '"\\u0000"', '"\\ud83dA"', '"\\ude00\\ud83d"', '"\\ud83d\\ude00"', '"\\ud800"', '"\\ud800\\udc00"',
                '"\\u00a0"', '"\\u00ad"', '"\\u200b"', '"\\u2028"', '"\\u2029"', '"\\ufeff"', '"\\ue000"', '"\\u0378"', '"\\u00e9"', '"e\\u0301"', '"\\u0085"',
                '"\\u3000"', '"\\u00ff\\u0100"', '"it\'s"', '"a\'b\\"c"', '"\\\\"', '"\\t\\n\\r\\b\\f"', '"GPU \\u00e9 \\u00a0x"',
                "[NaN]", '{"a": NaN}', "[[NaN], 1]", "NaN", "[Infinity, -Infinity]", "[1.0, 1, true]", '{"b": 1, "a": [true, null, -0.0]}', '{"k": 1, "k": 2}',
                "[]", "{}", '{"1": 2, "true": 3}', "[1,]", '{"a":1,}', "01", "[" * 300 + "]" * 300, "[" * 200 + "]" * 200, "﻿[]", "  ", "[1] x",
                "Infinityx", "-Infinit", "nul", "1e", "1e+", "-", '"\\x"', '"a\tb"', '[1, "\\ud800", 01]', '[01, "\\ud800"]']
PYJSON_CHARS = list(range(0, 0x300)) + list(range(0x2000, 0x2070)) + [0x3000, 0xfeff, 0xe000, 0x378, 0xfff9, 0xfffd, 0xffff, 0x10000, 0x1f600,
                                                                      0xe0001, 0xf0000, 0x10fffd]

def _no_surrogate(t):
    return t if isinstance(t, str) and not any(0xd800 <= ord(c) < 0xe000 for c in t) else None

def _ranges(flags):
    out, st = [], None
    for c in range(0x110001):
        f = c < 0x110000 and flags(c)
        if f and st is None:
            st = c
        elif not f and st is not None:
            out.append([st, c - 1])
            st = None
    return out

def _printable_old(c):
    import unicodedata
    return c == 0x20 or unicodedata.ucd_3_2_0.category(chr(c)) not in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Zs")

def pyjson_table_ranges():
    import unicodedata                     # unassigned here (Cn) varies too: a newer Python may assign it (3.15 is Unicode 17.0)
    return (_ranges(lambda c: not chr(c).isprintable()),
            _ranges(lambda c: chr(c).isprintable() != _printable_old(c) or unicodedata.category(chr(c)) == "Cn"))

def pyjson_corpus():
    import unicodedata
    cases = []
    for t in PYJSON_TEXTS:
        try:
            v = json.loads(t)
        except ValueError:
            cases.append({"text": t, "class": "ValueError"})
            continue
        cases.append({"text": t, "class": "ok", "dumps": _no_surrogate(json.dumps(v)), "repr": _no_surrogate(repr(v)), "str": _no_surrogate(str(v)),
                      "eq_self": json.loads(t) == json.loads(t)})
    nonprintable, varies = pyjson_table_ranges()
    return {"python": sys.version.split()[0], "unidata": unicodedata.unidata_version, "cases": cases,
            "chars": [[c, repr(chr(c))] for c in PYJSON_CHARS], "nonprintable": nonprintable, "varies": varies}

def pyjson_table(corpus):
    rows = lambda rs: "".join(f"    ({a:#x}, {b:#x}),\n" for a, b in rs)
    return (f"// Written by tests/load_record_test.py --write-pyjson-corpus from CPython {corpus['python']} (Unicode {corpus['unidata']}).\n"
            "// NONPRINTABLE: the code point ranges str.isprintable() rejects. VARIES: the ranges whose answer differs from the Unicode 3.2 database\n"
            "// (assigned or changed since: the answer depends on the Python version), which pyjson refuses. pyjson classifies a character only\n"
            "// where this table and Rust's own Unicode tables agree.\n"
            f"pub(crate) const UNIDATA: &str = \"{corpus['unidata']}\";\n"
            f"pub(crate) const NONPRINTABLE: &[(u32, u32)] = &[\n{rows(corpus['nonprintable'])}];\n"
            f"pub(crate) const VARIES: &[(u32, u32)] = &[\n{rows(corpus['varies'])}];\n")

def pyjson_check_table(corpus):
    """This Python's isprintable() for every character outside VARIES is the table's: a difference fails, whatever the Unicode version."""
    def flags(rs):
        out = bytearray(0x110000)
        for a, b in rs:
            out[a:b + 1] = b"\x01" * (b + 1 - a)
        return out
    vs, np = flags(corpus["varies"]), flags(corpus["nonprintable"])
    bad = [c for c in range(0x110000) if not vs[c] and chr(c).isprintable() == bool(np[c])]
    check(not bad, f"pyjson table: this Python ({sys.version.split()[0]}, Unicode {__import__('unicodedata').unidata_version}) agrees with the "
                   f"table on every character outside VARIES ({len(bad)} differ{': ' + ', '.join('U+%04X' % c for c in bad[:40]) if bad else ''})")

if __name__ == "__main__" and "--write-pyjson-corpus" in sys.argv:
    _pc = pyjson_corpus()
    with open(PYJSON_CORPUS, "w") as f:
        json.dump(_pc, f, indent=0)
        f.write("\n")
    with open(PYJSON_TABLE, "w") as f:
        f.write(pyjson_table(_pc))
    print("wrote", PYJSON_CORPUS, "and", PYJSON_TABLE)
    sys.exit(0)
if __name__ == "__main__":                     # not in the worker processes (they import this file)
    _pc_old = json.load(open(PYJSON_CORPUS))
    _pc_new = pyjson_corpus()
    check(_pc_old["cases"] == _pc_new["cases"] and _pc_old["chars"] == _pc_new["chars"],
          "pyjson corpus: CPython's answers for every text and character are the committed ones (else --write-pyjson-corpus)")
    pyjson_check_table(_pc_old)
    check(open(PYJSON_TABLE).read() == pyjson_table(_pc_old), "pyjson corpus: mc-plan/src/pyjson_printable.rs is the corpus's table")
    if "--check-pyjson-table" in sys.argv:
        print("FAIL: %d" % len(fails) if fails else "all ok")
        sys.exit(1 if fails else 0)

# 1. out-of-memory lines of other backends set "oom" in the parsed load, and Recorder.feed keeps them (it filters lines by text)
OOM_LINES = ["ggml_vulkan: Device memory allocation of size 940714752 failed.", "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
             "llama_model_load: error loading model: unable to allocate Vulkan0 buffer", "hipMalloc failed: out of memory", "CUDA error: out of memory",
             "llama_init_from_model: failed to allocate Vulkan0 compute buffer"]
NOT_OOM = ["llama_model_load: error loading model: unable to allocate CPU buffer", "srv  log: model loaded", "ggml_vulkan: Found 1 Vulkan devices:"]
for line in OOM_LINES:
    check(bool(lr.parse_log([line]).get("oom")), "parse_log: oom from: " + line[:60])
for line in NOT_OOM:
    check(not lr.parse_log([line]).get("oom"), "parse_log: not oom: " + line[:60])
CT = tempfile.mkdtemp(prefix="loadrec-ent-")
ctx = {"cache_dir": CT, "machine": "m", "build": "b", "model": "mod", "ctx": 65536, "ub": 512, "kv": True, "engine": "stock", "mtp": False, "gpu_expert_mib": 3000, "free_plan_mib": 7000, "free_source": "nvidia-smi", "n_cpu_moe": 27, "free_now_mib": 6900}
for line in OOM_LINES:
    r = lr.Recorder(dict(ctx))
    r.feed("load_tensors:   Vulkan0 model buffer size =  5000.00 MiB")
    r.feed(line)
    ent = r.finish()
    check(ent.get("edges", {}).get("fail_ncmoe") == 27, "Recorder: a failed edge at --n-cpu-moe 27 is recorded from: " + line[:60])
r = lr.Recorder(dict(ctx))                                  # the running server's failure after "model loaded" is not a failed load
r.feed("srv  load_model: model loaded"); r.feed(OOM_LINES[0])
check("edges" not in r.finish(), "Recorder: an out-of-memory line after 'model loaded' records no edge")

# 1a2. LAUNCHER-1182 (a): the real PC log of a Vulkan out-of-memory load (AMD 9070, Qwen3.8-27B Q3_K_XL, 2026-11-09, log lines 24-32 of a file kept outside this repository, verbatim)
REAL_OOM = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "load_logs", "pc_vulkan_oom_20261109.txt"), encoding="utf-8").read().splitlines()
check(lr.parse_log(REAL_OOM).get("oom") is True, "parse_log (real PC log): out of memory recognised")
rr_ = lr.Recorder(dict(ctx))
for line in REAL_OOM:
    rr_.feed(line)
check(rr_.finish().get("edges", {}).get("fail_ncmoe") == 27, "Recorder (real PC log, no 'model loaded' line): a failed edge at --n-cpu-moe 27 is recorded")

# 1b. LAUNCHER-1433: the MTP draft's own micro-batch is recorded with its buffers, and a draft recorded at a smaller micro-batch is not used for a larger one
MTP_LOG = ["llama_context: n_ctx         = 32768", "llama_context: n_ubatch      = 2048",
           "llama_kv_cache:    Vulkan1 KV buffer size =   640.00 MiB", "sched_reserve:    Vulkan1 compute buffer size =   811.70 MiB",
           "common_speculative_init_result: creating MTP draft context against the target model 'x.gguf'",
           "llama_context: n_ubatch              = 512",
           "llama_kv_cache:    Vulkan1 KV buffer size =    64.00 MiB", "sched_reserve:    Vulkan1 compute buffer size =   226.41 MiB",
           "srv    load_model: initializing, n_slots = 4, n_ctx_slot = 32768, kv_unified = 'true'"]
rec = lr.parse_log(MTP_LOG)
check(rec.get("draft_n_ubatch") == 512 and rec.get("n_ubatch") == 2048, f"parse_log: draft micro-batch 512 told apart from the target's 2048 [{rec.get('draft_n_ubatch')} {rec.get('n_ubatch')}]")
ent = lr.entries(rec, 32768, 2048, False, "plugin", True, 0, 7000, "nvidia-smi")
check(ent.get("drafts", {}).get("draft_ub") == 512 and abs(ent["drafts"]["draft_mib"] - 290.4) < 0.5, f"entries: drafts carry draft_ub 512 and 64+226 MiB [{ent.get('drafts')}]")
CD = tempfile.mkdtemp(prefix="loadrec-draft-")
lr.save(CD, "m", "b", "mod", 32768, 2048, False, "plugin", True, ent)
look = lambda dub: lr.lookup(CD, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=dub).get("draft_mib")
check(look(512) and abs(look(512) - 290.4) < 0.5 and look(None) is None, "lookup: a 512 draft record serves a 512 plan, not a plan that names none (its draft runs at the target's 2048: the record would undercount; LAUNCHER-1480)")
check(look(1024) is None, "lookup: a 512 draft record is not used for a 1024 draft plan (it would undercount)")
ent1k = lr.entries(rec, 32768, 2048, False, "plugin", True, 0, 7000, "nvidia-smi"); ent1k["drafts"] = dict(ent1k["drafts"], draft_ub=1024)
CK = tempfile.mkdtemp(prefix="loadrec-draft-1k-")
lr.save(CK, "m", "b", "mod", 32768, 2048, False, "plugin", True, ent1k)
check(lr.lookup(CK, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=512).get("draft_mib") is not None and lr.lookup(CK, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=1024).get("draft_mib") is not None
      and lr.lookup(CK, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=2048).get("draft_mib") is None, "lookup (critic 58d40489 Low): a larger-draft record serves a smaller plan (>=, not ==) and not a larger one")
old = {"drafts": {"draft_mib": 940.0, "at": "2026-12-09 12:00"}}      # an older record: no draft_ub, the draft then took the target's -ub
CO = tempfile.mkdtemp(prefix="loadrec-draft-old-")
lr.save(CO, "m", "b", "mod", 32768, 2048, False, "plugin", True, old)
check(lr.lookup(CO, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=512).get("draft_mib") is None, "lookup: a record parsed before DRAFT_PARSE (inflated by the target's compute) is skipped")
old2 = {"drafts": {"draft_mib": 891.7, "draft_ub": 512, "at": "2026-12-09 12:00"}}       # the old parse at a 512 draft: has draft_ub, no parse mark
CO2 = tempfile.mkdtemp(prefix="loadrec-draft-old2-")
lr.save(CO2, "m", "b", "mod", 32768, 2048, False, "plugin", True, old2)
check(lr.lookup(CO2, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=512).get("draft_mib") is None, "lookup: an old-parse 512 record (891.7) is skipped too")

# LAUNCHER-2049 (rule 8): a broken stored entry made save() fail with nothing printed, and that load was never recorded again. Now only what the merge reads is
# repaired (critic-2 9d093b3a F1): the broken part is dropped with one line naming the key and the part, the rest is kept, and the load is recorded
import contextlib as _cl, io as _io
_bkey = lr._key("m", "b", "mod", 32768, 2048, "f16/f16")
_okey = lr._key("m", "b", "plugin", True, "nvidia-smi")
_ekey = lr._key("m", "b", "mod", 32768, 2048, "f16/f16", "plugin", True)
_good = {"compute_mib": 700.0, "at": "2026-12-31 10:00", "compute_mib_at": "2026-12-31 10:00", "compute_mib_recent": [[700.0, "2026-12-31 10:00"]], "loads": 1}
_badw = {"compute_mib": 950.0, "at": "2026-12-31 11:00", "compute_mib_recent": 7}
_newb = {"buffers": {"compute_mib": 900.0, "context_mib": 100.0, "at": "2027-01-01 10:00"}}
_newo = {"overhead": {"gap_mib": 250.0, "free_source": "nvidia-smi", "at": "2027-01-01 10:00"}}
_plug = lambda g: ((g or {}).get("by_engine") or {}).get("plugin") or {}
_stock = lambda g: ((g or {}).get("by_engine") or {}).get("stock")
for _kind, _key0, _bad, _new, _said, _then in (
        # (kind, key, stored entry, new load, the part the line names or None for no line, what must hold of the stored entry after)
        ("buffers", _bkey, [1, 2], _newb, "of type list, not a dict: dropped", lambda g: _plug(g).get("compute_mib") == 900.0 and _plug(g).get("context_mib") == 100.0),
        ("buffers", _bkey, "x", _newb, "of type str, not a dict: dropped", lambda g: _plug(g).get("compute_mib") == 900.0),
        ("buffers", _bkey, {"by_engine": [1], "compute_mib": 800.0, "engine": "plugin"}, _newb, "its by_engine (of type list) dropped",
         lambda g: _plug(g).get("compute_mib") == 900.0 and _plug(g).get("loads") == 2),          # the top level counted as one plugin load (an older store's rule)
        ("buffers", _bkey, {"by_engine": "stock"}, _newb, "its by_engine (of type str) dropped", lambda g: _plug(g).get("compute_mib") == 900.0),
        ("buffers", _bkey, {"by_engine": 5}, _newb, "its by_engine (of type int) dropped", lambda g: _plug(g).get("compute_mib") == 900.0),
        ("buffers", _bkey, {"by_engine": {"plugin": 5, "stock": dict(_good)}}, _newb, "its 'plugin' window (of type int) dropped, the other windows kept",
         lambda g: _plug(g).get("compute_mib") == 900.0 and _stock(g) == _good),
        ("buffers", _bkey, {"by_engine": {"plugin": {"compute_mib": 800.0, "compute_mib_recent": 7}, "stock": dict(_good)}}, _newb,
         "its 'plugin' window's compute_mib_recent (of type int) dropped", lambda g: _plug(g).get("compute_mib") == 900.0 and _stock(g) == _good),
        ("buffers", _bkey, {"compute_mib": 800.0, "compute_mib_recent": 7, "engine": "plugin"}, _newb, "its compute_mib_recent (of type int) dropped",
         lambda g: _plug(g).get("compute_mib") == 900.0 and _plug(g).get("loads") == 2),
        # what the merge never reads stays as it is, with no line (critic-2 F1): another engine's window, the top level beside windows, an empty stored window
        ("buffers", _bkey, {"by_engine": {"plugin": dict(_good), "stock": dict(_badw)}}, _newb, None,
         lambda g: _plug(g).get("compute_mib") == 900.0 and _plug(g).get("loads") == 2 and _stock(g) == _badw),
        ("buffers", _bkey, {"compute_mib_recent": 7, "by_engine": {"plugin": dict(_good), "stock": dict(_good)}}, _newb, None,
         lambda g: _plug(g).get("compute_mib") == 900.0 and _plug(g).get("compute_mib_recent") == [[700.0, "2026-12-31 10:00"], [900.0, "2027-01-01 10:00"]] and _stock(g) == _good),
        ("overhead", _okey, {"gap_mib": 300, "recent": 5}, _newo, "its recent (of type int) dropped", lambda g: g.get("gap_mib") == 300 and len(g.get("recent")) == 2),
        ("overhead", _okey, [3], _newo, "of type list, not a dict: dropped", lambda g: g.get("gap_mib") == 250.0),
        ("overhead", _okey, {"gap_mib": 300, "at": "2026-12-31 10:00", "how": "exit", "recent": [[300, "2026-12-31 10:00", "exit"]]}, _newo, None,
         lambda g: g.get("gap_mib") == 300 and len(g.get("recent")) == 2)):
    _cd = tempfile.mkdtemp(prefix="loadrec-broken-")
    with open(lr.store_path(_cd), "w", encoding="utf-8") as _f:
        json.dump({"schema": 1, _kind: {_key0: _bad}}, _f)
    _err = _io.StringIO()
    with _cl.redirect_stderr(_err):
        _ok = lr.save(_cd, "m", "b", "mod", 32768, 2048, False, "plugin", True, json.loads(json.dumps(_new)), free_source="nvidia-smi")
    _got = lr._read(_cd)[_kind].get(_key0)
    _line = _err.getvalue()
    _line_ok = (_line == "") if _said is None else (_line.count("\n") == 1 and _key0 in _line and _said in _line and "this load is recorded" in _line)
    check(_ok and isinstance(_got, dict) and _then(_got) and _line_ok,
          f"save: stored {_kind} entry {_bad!r}: the load is recorded, " + ("nothing printed" if _said is None else f"one line says {_said!r}") + f" [{_ok} {_got} {_line!r}]")
_cd = tempfile.mkdtemp(prefix="loadrec-broken-edge-")
with open(lr.store_path(_cd), "w", encoding="utf-8") as _f:
    json.dump({"schema": 1, "edges": {_ekey: [1]}}, _f)
check(lr.save(_cd, "m", "b", "mod", 32768, 2048, False, "plugin", True, {"edge_ok": 3}), "save: an edges entry that is not a dict no longer raises out of save (it says it never raises)")
_cd = tempfile.mkdtemp(prefix="loadrec-good-")
_err = _io.StringIO()
with _cl.redirect_stderr(_err):
    lr.save(_cd, "m", "b", "mod", 32768, 2048, False, "plugin", True, {"buffers": {"compute_mib": 900.0, "at": "2027-01-01 10:00"}})
    lr.save(_cd, "m", "b", "mod", 32768, 2048, False, "stock", True, {"buffers": {"compute_mib": 950.0, "at": "2027-01-01 10:05"}})
check(_err.getvalue() == "", f"save: entries the writers made merge with nothing printed [{_err.getvalue()!r}]")

# 1e. LAUNCHER-1433: real llama-server lines (b12969 Vulkan, our laptop, Qwen4-35B-A3B Q4_K_M, 32k; drafting-1 files/prof p1 p_mtp and p2 n1): the draft
# section ends at the slot set-up, the h_nextn rows count as draft memory, and the target's later compute reserve is not the draft's
def real_log(draft_ub, draft_comp):
    return ["I llama_context: n_ctx                 = 32768", "I llama_context: n_ubatch              = 2048",
            "I llama_kv_cache:    Vulkan1 KV buffer size =   640.00 MiB", "I llama_memory_recurrent:    Vulkan1 RS buffer size =   265.81 MiB",
            "I llama_kv_cache:    Vulkan1 KV buffer size =   160.00 MiB", "I sched_reserve:    Vulkan1 compute buffer size =   811.70 MiB",
            "I sched_reserve:  MOE_CACHE compute buffer size =   242.06 MiB", "I sched_reserve: Vulkan_Host compute buffer size =   210.41 MiB",
            "I common_speculative_init_result: creating MTP draft context against the target model '/m/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'",
            "I llama_context: n_ctx                 = 32768", f"I llama_context: n_ubatch              = {draft_ub}",
            "I llama_kv_cache:    Vulkan1 KV buffer size =    64.00 MiB", "I llama_kv_cache:    Vulkan1 KV buffer size =    16.00 MiB",
            f"I sched_reserve:    Vulkan1 compute buffer size =   {draft_comp:.2f} MiB", "I sched_reserve: Vulkan_Host compute buffer size =    53.98 MiB",
            "I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 32768, kv_unified = 'true'",
            "I spec common_specu: adding speculative implementation 'draft-mtp'",
            "I h_nextn_dev_alloc:    Vulkan1 h_nextn buffer size =    64.12 MiB",
            f"I sched_reserve:    Vulkan1 compute buffer size =   {draft_comp:.2f} MiB",
            "I srv  server_run_i: model loaded",
            "I sched_reserve:    Vulkan1 compute buffer size =   811.70 MiB"]
for dub, dcomp, want in ((512, 226.41, 370.53), (2048, 659.82, 803.94)):
    rec = lr.parse_log(real_log(dub, dcomp))
    check(abs((rec.get("draft_mib") or 0) - want) < 0.1 and rec.get("draft_n_ubatch") == dub, f"parse_log (real lines, draft ub {dub}): draft {want} MiB [{rec.get('draft_mib')}]")
    r = lr.Recorder({"cache_dir": tempfile.mkdtemp(prefix="loadrec-real-"), "machine": "m", "build": "b", "model": "mod", "ctx": 32768, "ub": 2048, "kv": False,
                     "engine": "plugin", "mtp": True, "gpu_expert_mib": 3000, "free_plan_mib": 7000, "free_source": "nvidia-smi", "n_cpu_moe": 38, "free_now_mib": 6900})
    for line in real_log(dub, dcomp):
        r.feed(line)
    ent = r.finish()
    dr = ent.get("drafts") or {}
    check(abs((dr.get("draft_mib") or 0) - want) < 0.1 and dr.get("parse") == lr.DRAFT_PARSE and dr.get("draft_ub") == dub,
          f"Recorder (real lines, draft ub {dub}): drafts entry {want} MiB with the parse mark [{dr}]")

# 1e2. LAUNCHER-1635: real llama-server lines of b13565 (our laptop, Qwen4-35B-A3B UD-IQ3_XXS, 8k, plugin, 2026-12-22, p5b/draft_parts_plugin_server.log): the draft shares the
# target's compute buffers ("sharing the compute buffers of the parent context") and prints the target's compute size; the draft adds only KV 16 + 4 and h_nextn 64.12
SHARED_LOG = ["I llama_context: n_ctx                 = 8192", "I llama_context: n_ubatch              = 2048",
              "I llama_kv_cache:    Vulkan1 KV buffer size =   160.00 MiB", "I llama_memory_recurrent:    Vulkan1 RS buffer size =   272.53 MiB",
              "I llama_kv_cache:    Vulkan1 KV buffer size =    40.00 MiB", "I sched_reserve:    Vulkan1 compute buffer size =   427.06 MiB",
              "I sched_reserve:  MOE_CACHE compute buffer size =   242.06 MiB", "I sched_reserve: Vulkan_Host compute buffer size =   104.65 MiB",
              "I common_speculative_init_result: creating MTP draft context against the target model '/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'",
              "I llama_context: n_ctx                 = 8192", "I llama_context: n_ubatch              = 512",
              "I llama_kv_cache:    Vulkan1 KV buffer size =    16.00 MiB", "I llama_kv_cache:    Vulkan1 KV buffer size =     4.00 MiB",
              "I sched_new: sharing the compute buffers of the parent context",
              "I sched_reserve:    Vulkan1 compute buffer size =   427.06 MiB", "I sched_reserve:  MOE_CACHE compute buffer size =   242.06 MiB",
              "I sched_reserve: Vulkan_Host compute buffer size =   104.65 MiB",
              "I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 8192, kv_unified = 'true'",
              "I spec common_specu: adding speculative implementation 'draft-mtp'",
              "I h_nextn_dev_alloc:    Vulkan1 h_nextn buffer size =    64.12 MiB",
              "I sched_reserve:    Vulkan1 compute buffer size =   427.06 MiB",
              "I srv  server_run_i: model loaded"]
srec = lr.parse_log(SHARED_LOG)
check(srec.get("draft_compute_shared") and abs((srec.get("draft_mib") or 0) - 84.12) < 0.1 and abs((srec.get("draft_shared_compute_mib") or 0) - 427.06) < 0.1,
      f"parse_log (b13565, shared compute): draft 84.12 MiB, the target's 427.06 kept apart [{srec.get('draft_mib')}, {srec.get('draft_shared_compute_mib')}] (the old parse gave 511.2)")
CSH = tempfile.mkdtemp(prefix="loadrec-shared-")
r = lr.Recorder({"cache_dir": CSH, "machine": "m", "build": "b", "model": "mod", "ctx": 8192, "ub": 2048, "kv": False,
                 "engine": "plugin", "mtp": True, "gpu_expert_mib": 3000, "free_plan_mib": 7000, "free_source": "nvidia-smi", "n_cpu_moe": 32, "free_now_mib": 6900})
for line in SHARED_LOG:
    r.feed(line)
sent = r.finish()
sdr = sent.get("drafts") or {}
check(abs((sdr.get("draft_mib") or 0) - 84.1) < 0.1 and sdr.get("shared_compute_mib") == 427.1 and sdr.get("parse") == lr.DRAFT_PARSE == 3,
      f"Recorder (b13565 lines through feed's filter): drafts entry 84.1 MiB, shared compute 427.1, parse 3 [{sdr}]")
lr.save(CSH, "m", "b", "mod", 8192, 2048, False, "plugin", True, sent)
lk = lr.lookup(CSH, "m", "b", "mod", 8192, 2048, False, "plugin", True, draft_ub=512)
check(abs((lk.get("draft_mib") or 0) - 84.1) < 0.1 and lk.get("draft_shared_compute_mib") == 427.1, f"lookup: the shared draft and its shared compute come back [{lk.get('draft_mib')}, {lk.get('draft_shared_compute_mib')}]")
C2 = tempfile.mkdtemp(prefix="loadrec-parse2-")
lr.save(C2, "m", "b", "mod", 8192, 2048, False, "plugin", True, {"drafts": {"draft_mib": 511.2, "draft_ub": 512, "at": "2026-12-22 08:36", "parse": 2}})
check(lr.lookup(C2, "m", "b", "mod", 8192, 2048, False, "plugin", True, draft_ub=512).get("draft_mib") is None, "lookup: a parse-2 record (it counted a shared compute buffer, 511.2 MiB) is skipped")
check(lr.parse_log(real_log(512, 226.41)).get("draft_compute_shared") is None and abs(lr.parse_log(real_log(512, 226.41)).get("draft_mib") - 370.53) < 0.1,
      "parse_log: an older build without the sharing line keeps counting the draft's own compute (370.53 MiB)")

nd = lr.parse_log(MTP_LOG[:-1])          # critic 47a21bb3: no end line (another build's order, or a failed load): the draft section may hold target lines
check(nd.get("mtp_draft") and "draft_mib" not in nd and "drafts" not in lr.entries(nd, 32768, 2048, False, "plugin", True, 0, 7000, "nvidia-smi"),
      "parse_log: a draft section with no end line gives no draft figure (and no drafts entry)")

# 1c. LAUNCHER-1433: an MTP server that ran out of GPU memory while serving is stored apart from the load edges; a load that comes up at the same value does not clear it
CS = tempfile.mkdtemp(prefix="loadrec-served-")
sctx = dict(ctx, cache_dir=CS, mtp=True, n_cpu_moe=40, ub=2048, ctx=32768, engine="plugin")
r = lr.Recorder(dict(sctx)); r.feed("srv  load_model: model loaded")
check(r.served_oom() is True, "served_oom: stored for an MTP server")
edge = lambda: lr.lookup_edge(CS, "m", "b", "mod", 32768, 2048, True, "plugin", True)
check(edge() == 40, f"lookup_edge: the served failure at 40 counts as an edge (next plan >= 41) [{edge()}]")
lr.save(CS, "m", "b", "mod", 32768, 2048, True, "plugin", True, {"edge_ok": 40})
check(edge() == 40, "lookup_edge: a later load that came up at 40 (edge_ok) does not clear the served failure")
lr.save_served_oom(CS, "m", "b", "mod", 32768, 2048, True, "plugin", True, 38)
check(edge() == 40, "save_served_oom keeps the highest failing value")
check(lr.lookup_edge(CS, "m", "b", "mod", 32768, 2048, True, "plugin", False) is None, "the served failure of an MTP plan does not touch the plan without MTP")
check(lr.Recorder(dict(sctx, mtp=False)).served_oom() is False, "served_oom: nothing stored without MTP")

# 1d. critic 832d5aa3: a served failure still counts when the load edge is not trusted (free memory drift), and one recorded with a larger draft micro-batch
# than the plan's says nothing about it (an older entry without draft_ub took the target's -ub)
CE = tempfile.mkdtemp(prefix="loadrec-served2-")
lr.save(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, {"edges": {"fail_ncmoe": 30, "free_mib": 5000, "at": time.strftime("%Y-%m-%d %H:%M")}})
lr.save_served_oom(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, 40, draft_ub=512)
check(lr.lookup_edge(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, free_now_mib=7000, draft_ub=512) == 40, "served failure counts when the load edge drifted")
lr.save_served_oom(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, 40, draft_ub=2048)
check(lr.lookup_edge(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, draft_ub=512) == 30, "served failure at a 2048 draft is not used for a 512-draft plan (the load edge 30 remains)")
check(lr.lookup_edge(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, draft_ub=2048) == 40, "... and is used for a 2048-draft plan")
CF = tempfile.mkdtemp(prefix="loadrec-served3-")
lr.save_served_oom(CF, "m", "b", "mod", 32768, 2048, True, "plugin", True, 40)       # an entry without draft_ub (the draft took the target's 2048)
check(lr.lookup_edge(CF, "m", "b", "mod", 32768, 2048, True, "plugin", True, draft_ub=512) is None, "an entry without draft_ub (target -ub 2048) is not used for a 512-draft plan")

# 2. two processes saving different entries at the same time: nothing is lost
def worker(args):
    cache, i = args
    for j in range(15):
        ok = lr.save(cache, "m", "b", f"model{i}", 4096 + j, 512, True, "stock", False, {"buffers": {"compute_mib": float(i * 100 + j), "at": "2026-11-25 12:00"}})
        if not ok:
            sys.exit(3)
    sys.exit(0)

def run_workers(cache, n=6):
    ps = [multiprocessing.Process(target=worker, args=((cache, i),)) for i in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
    return all(p.exitcode == 0 for p in ps)

# LAUNCHER-2033: the other-KV-type scan reads each entry through this engine's own window. The plugin loaded at q8_0 first, then plain llama-server:
# the entry's top level is stock's, and a plugin plan at f16 still finds the plugin's own q8_0 load (raw 700 + max(10 %, 128) MiB)
KD = tempfile.mkdtemp(prefix="loadrec-kv-")
_e = None
for eng, c in (("plugin", 700.0), ("stock", 900.0)):
    _e = lr.keep_largest_buffers_by_engine(_e, {"compute_mib": c, "context_mib": 50.0, "at": "2027-01-01 10:00", "engine": eng, "mtp": False, "fa": "on"}, eng)
with open(lr.store_path(KD), "w", encoding="utf-8") as f:
    json.dump({"schema": lr.SCHEMA, "buffers": {lr._key("m", "b", "mod", 65536, 512, "q8_0/q8_0"): _e}}, f)
check(_e["engine"] == "stock", "kv scan: the entry's top level is the engine loaded last (stock)")
for eng, raw in (("plugin", 700.0), ("stock", 900.0)):
    got = lr.lookup(KD, "m", "b", "mod", 65536, 512, False, eng, False, fa="on")
    check((got.get("compute_from_kv") or {}).get("raw_mib") == raw and got.get("compute_mib") == raw + max(0.1 * raw, 128.0),
          f"kv scan: a {eng} plan at f16 takes its own q8_0 load ({raw:.0f} MiB): {got.get('compute_from_kv')}")
got = lr.lookup(KD, "m", "b", "mod", 65536, 512, False, "plugin", True, fa="on")
check("compute_from_kv" not in got, "kv scan: an MTP-on plan does not take an MTP-off load")
got = lr.lookup(KD, "m", "b", "mod", 65536, 512, False, "plugin", False, fa="off")
check("compute_from_kv" not in got, "kv scan: a plan with flash attention off does not take a load that ran with it on")

# LAUNCHER-2033 follow-up: the fit figure belongs to the engine whose load it was probed for. The plugin loads (flash attention on) and its probe is
# stored; then plain llama-server loads with flash attention off. Stock never reads the plugin's figure as its own; the plugin still finds its own.
FD = tempfile.mkdtemp(prefix="loadrec-fit-")
_args = ("m", "b", "mod", 65536, 512, "f16/f16")
def _fit_save(eng, fa):
    d = lr._read(FD)
    d["buffers"][lr._key(*_args)] = lr.keep_largest_buffers_by_engine(d["buffers"].get(lr._key(*_args)), {"compute_mib": 600.0, "at": "2027-01-01 10:00",
                                                                      "base": "b100", "engine": eng, "mtp": False, "fa": fa}, eng)
    with open(lr.store_path(FD), "w", encoding="utf-8") as f:
        json.dump(d, f)
_fit_save("plugin", "on")
check(lr.store_fit(FD, *_args, (812.0, "r1"), engine="plugin") is True, "fit: the plugin's probe is stored")
_fit_save("stock", "off")
_ent = lr._read(FD)["buffers"][lr._key(*_args)]
check(_ent["by_engine"]["plugin"].get("fit_mib") == 812.0 and "fit_mib" not in _ent["by_engine"]["stock"], f"fit: stored in the plugin's own window only: {_ent['by_engine']}")
check(lr.stored_fit(FD, *_args, "on", "r1", engine="plugin") == (812.0, "r1"), "fit: the plugin finds its own figure after a stock load")
check(lr.stored_fit(FD, *_args, "off", "r1", engine="stock") is None and lr.stored_fit(FD, *_args, "on", "r1", engine="stock") is None,
      "fit: stock never takes the plugin's figure")
check("fit_mib" not in lr._engine_view(_ent, "stock") and lr._engine_view(_ent, "plugin").get("fit_mib") == 812.0, "fit: each engine's view carries only its own figure")
# an older store's figure written on the top level counts only for the engine that top level is
_old = {"compute_mib": 600.0, "engine": "plugin", "fa": "on", "fit_mib": 700.0, "fit_recipe": "r1", "by_engine": {"plugin": {"compute_mib": 600.0, "engine": "plugin", "fa": "on"},
        "stock": {"compute_mib": 650.0, "engine": "stock", "fa": "off"}}}
check(lr._engine_view(_old, "plugin").get("fit_mib") == 700.0 and "fit_mib" not in lr._engine_view(_old, "stock"), "fit: a top-level figure counts for its own engine only")
# LAUNCHER-2033 N1 / N2: save()'s carry of the fit figure (an auto-tune save keeps this build's figure) takes this engine's own, never the other's. The
# plugin's load is saved with its probe's figure, then plain llama-server's with the same base and flash-attention setting and no figure of its own.
SD = tempfile.mkdtemp(prefix="loadrec-carry-")
_sv = lambda eng, fit=None: lr.save(SD, "m", "b", "mod", 65536, 512, False, eng, False, {"buffers": {"compute_mib": 600.0, "at": "2027-01-01 10:00"}},
                                    base="b100", fa="on", fit=fit)
check(_sv("plugin", (812.0, "r1")) and _sv("stock"), "carry: the plugin's load with a figure, then stock's without one, are saved")
_by = lr._read(SD)["buffers"][lr._key("m", "b", "mod", 65536, 512, "f16/f16")]["by_engine"]
check(_by["plugin"].get("fit_mib") == 812.0 and "fit_mib" not in _by["stock"], f"carry: stock's window never takes the plugin's figure ({_by['stock'].get('fit_mib')})")
check(_sv("plugin") and lr._read(SD)["buffers"][lr._key("m", "b", "mod", 65536, 512, "f16/f16")]["by_engine"]["plugin"].get("fit_mib") == 812.0,
      "carry: the plugin's next load without a probe keeps its own figure")
check(lr.stored_fit(SD, "m", "b", "mod", 65536, 512, "f16/f16", "on", "r1", engine="stock") is None, "carry: stock's stored_fit finds no figure")
try:
    lr.store_fit(SD, "m", "b", "mod", 65536, 512, "f16/f16", (1.0, "r1"))
    check(False, "N3: store_fit without an engine is refused")
except TypeError:
    check(True, "N3: store_fit without an engine is refused (the engine is a required argument)")


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="loadrec-")
    check(run_workers(tmp), "6 processes x 15 saves all returned True")
    d = json.load(open(lr.store_path(tmp)))
    check(len(d["buffers"]) == 6 * 15, f"no entry lost across processes ({len(d['buffers'])} of 90)")
    check(not [f for f in os.listdir(tmp) if f.endswith(".tmp")], "no temp file left behind")
    # a lock file that cannot be created (the cache dir is a file path inside a read-only spot) never raises and still saves or returns False
    bad = os.path.join(tmp, "loads.json.lock")
    os.remove(bad)
    os.mkdir(bad)                                            # opening a directory as the lock file fails: save goes on without the file lock
    ok = lr.save(tmp, "m", "b", "modelX", 1, 512, True, "stock", False, {"buffers": {"compute_mib": 1.0, "at": "2026-11-25 12:00"}})
    check(ok is True, "an unusable lock file does not stop a save")
    print("FAIL: %d" % len(fails) if fails else "all ok")
    sys.exit(1 if fails else 0)
