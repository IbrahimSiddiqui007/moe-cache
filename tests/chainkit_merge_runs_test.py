#!/usr/bin/env python3
"""TOOLS-1547: tools/chainkit_merge_runs.py merges single-run records into one record that validates, keeps every number, names the arms,
lists each run's own -ub, and refuses a mix that is not one comparison (machine, model, settings, prompt, temperature, sampling unless declared,
an order that is not what ran), and names no user folder. The booked claim v0310-inkling-mini-64k reads back the figures the
README shows. Model-free.
   python3 tests/chainkit_merge_runs_test.py"""
import copy, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import chainkit_merge_runs as cm  # noqa: E402
import moe_cache_claims as cl  # noqa: E402
import moe_cache_record as rr  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


# a single-run record taken from the booked run, so the fixture has every required field
runs = cl.load_runs()
src = runs["2026-12-11_pc_31e48e"]
one = copy.deepcopy(src)
one["runs"] = [copy.deepcopy(src["runs"][0])]
one["runs"][0]["arm"] = "moe-cache"


def single(prompt, decode, ub, commit, created):
    r = copy.deepcopy(one)
    r["runs"][0].update(prompt_tps=prompt, decode_tps=decode)
    r["settings"]["ubatch"], r["software"]["moe_cache_commit"], r["created_utc"] = ub, commit, created
    if isinstance(r["runs"][0].get("settings"), dict):
        r["runs"][0]["settings"] = copy.deepcopy(r["settings"])          # a run's own settings are its record's
    return r


items = [(single(300.0, 30.0, 128, "aaa", "2026-12-11 15:30"), "old", "a1"), (single(700.0, 31.0, 512, "bbb", "2026-12-11 15:34"), "new", "b1"),
         (single(702.0, 31.2, 512, "bbb", "2026-12-11 15:38"), "new", "b2"), (single(301.0, 30.2, 256, "aaa", "2026-12-11 15:44"), "old", "a2")]
check(all(isinstance(it[0]["runs"][0].get("settings"), dict) for it in items), "the fixture runs carry their own settings block (as chainkit writes them)")
m = cm.merge(items, "ABBA", ["a note"])
check(not rr.validate(m, rr.load_schema()), "the merged record validates against the schema")
check([(r["arm"], r["index"], r["prompt_tps"], r["decode_tps"]) for r in m["runs"]] == [("old", 1, 300.0, 30.0), ("new", 2, 700.0, 31.0), ("new", 3, 702.0, 31.2), ("old", 4, 301.0, 30.2)],
      "every run kept in order with its numbers unchanged; arm and index set")
check(m["protocol"]["arms"] == ["old", "new"] and m["protocol"]["runs_per_arm"] == 2 and m["protocol"]["order"] == "ABBA", "arms, runs per arm and order")
check(m["outputs"]["baseline_arm"] == "old" and set(m["outputs"]["text_sha256_by_arm"]) == {"old", "new"}, "outputs name the baseline and both arms")
check("summary" not in m, "no stale single-run summary")
check(any("run 4 (old)" in n and "-ub 256" in n for n in m["notes"]) and "a note" in m["notes"], "each run's own -ub is in the notes, with the given note")
check(cl.arm_stats(m, "new", "prompt_tps")[0] == 701.0 and cl.arm_stats(m, "old", "decode_tps")[0] == 30.1, "arm means come from the runs")

for field, bad, what in ((("model", "file"), "other.gguf", "another model"), (("settings", "ctx"), 131072, "another context"),
                         (("hardware", "gpu_model"), "other GPU", "another GPU"), (("protocol", "prompt_sha256"), "ffff", "another prompt")):
    x = copy.deepcopy(items)
    x[2][0][field[0]][field[1]] = bad
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
for field, bad, what in ((("model", "sha256_head16MiB"), "0000", "another file under the same name"), (("settings", "kv_type_k"), "q8_0", "another KV type"),
                         (("protocol", "seed"), 7, "another seed"), (("protocol", "n_predict"), 10, "another answer cap"), (("hardware", "ram_gib"), 64, "another RAM size"),
                         (("settings", "flash_attn"), "off", "flash attention off")):
    x = copy.deepcopy(items)
    x[1][0][field[0]][field[1]] = bad
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
x = copy.deepcopy(items)
del x[3][0]["protocol"]
try:
    cm.merge(x, "ABBA")
    check(False, "a record without a protocol section is refused, not a crash")
except ValueError:
    check(True, "a record without a protocol section is refused, not a crash")
# H1: no user folder name reaches the output, whatever field it was in
x = copy.deepcopy(items)
x[1][0]["settings"]["command_line"] = x[1][0]["runs"][0]["settings"]["command_line"] = "llama-server --chat-template-file C:/Users/Bob/.cache/t.jinja -m D:\\m.gguf"
x[1][0]["runs"][0]["error"] = "C:\\Users\\Bob\\x failed"
x[2][0]["settings"]["environment"] = x[2][0]["runs"][0]["settings"]["environment"] = {"HOME": "/home/bob/.cache"}
mu = json.dumps(cm.merge(x, "ABBA"))
check("Bob" not in mu and "/home/bob" not in mu and "C:/Users/<user>/.cache" in mu and "D:\\\\m.gguf" in mu, "user folder names become <user> in notes, run fields and settings; other paths stay")
x = copy.deepcopy(items)
x[2][0]["settings"]["command_line"] = x[2][0]["runs"][0]["settings"]["command_line"] = "llama-server --chat-template-file C:/Users/Jane Smith/t.jinja --alias C:\\Users\\Ann Lee\\x -m /Users/bob/m.gguf"
mu = json.dumps(cm.merge(x, "ABBA"))
check(not any(w in mu for w in ("Jane", "Smith", "Ann", "Lee", "bob")) and "C:/Users/<user>/t.jinja" in mu and "/Users/<user>/m.gguf" in mu,
      "names with spaces and macOS /Users/NAME become <user> as a whole")
import re as _re
_g = {"re": _re}
exec(next(l for l in open(os.path.join(HERE, "tests", "public_names_test.py"), encoding="utf-8") if l.startswith("USER_PATH = ")), _g)     # the public-names guard, as it is
for raw, want in (("/home/O'Neil/a", "/home/<user>/a"), ("x /home/Jane Smith", "x /home/<user>"), ("/home//bob/test", "/home//<user>/test"),
                  ("'/home/bob' -m x", "'/home/<user>' -m x"), ("C:\\Users\\bob\\a.dll -m D:\\x", "C:\\Users\\<user>\\a.dll -m D:\\x"),
                  ("'/home/Jane Smith'", "'/home/<user>'"), ("C:/Users/Jane  Smith/cache", "C:/Users/<user>/cache"), ("/home/Jane -Smith/test", "/home/<user>/test"),
                  ('"/Users/Ann Lee"', '"/Users/<user>"'), ("/home/<user>/x", "/home/<user>/x")):
    got = cm.scrub(raw)
    check(got == want and not _g["USER_PATH"].search(got) and (raw == want or _g["USER_PATH"].search(raw)),
          f"scrub {raw!r} -> {got!r} (want {want!r}); the public-names guard flags the raw text and passes the result")
# Codex 2d40ec48 H2/H3: every recorded full hash against the first recorded one; model size and every hardware field
for what, edit in (("full hashes absent, A, B, absent", lambda x: (x[1][0]["model"].__setitem__("sha256_full", "a" * 64), x[2][0]["model"].__setitem__("sha256_full", "b" * 64))),
                   ("another model size", lambda x: x[2][0]["model"].__setitem__("size_gb", 99)),
                   ("another RAM speed", lambda x: x[2][0]["hardware"].__setitem__("ram_speed_mts", 3000)),
                   ("another GPU driver", lambda x: x[3][0]["hardware"].__setitem__("gpu_driver", "1.0")),
                   ("a hardware field only one record has", lambda x: x[1][0]["hardware"].__setitem__("extra", 1))):
    x = copy.deepcopy(items)
    edit(x)
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
x = copy.deepcopy(items)
x[1][0]["model"]["sha256_full"] = x[3][0]["model"]["sha256_full"] = "c" * 64
check(cm.merge(x, "ABBA")["runs"][1]["arm"] == "new", "the same full hash on two runs, absent on the others: accepted")
# Codex 7144d059 H2: temperature, full hash, sampler and order
for what, edit in (("another temperature", lambda x: x[2][0]["protocol"].__setitem__("temperature", 0.7)),
                   ("another prompt set", lambda x: x[2][0]["protocol"].__setitem__("prompt_set", "other")),
                   ("conflicting full model hashes", lambda x: (x[0][0]["model"].__setitem__("sha256_full", "a" * 64), x[2][0]["model"].__setitem__("sha256_full", "b" * 64))),
                   ("a sampler that differs between arms, not declared", lambda x: [r["protocol"].__setitem__("sampler", "greedy, X") for r, arm, _ in x if arm == "new"]),
                   ("a sampler that differs within an arm", lambda x: x[2][0]["protocol"].__setitem__("sampler", "greedy, Y"))):
    x = copy.deepcopy(items)
    edit(x)
    try:
        cm.merge(x, "ABBA", allow_diff=("protocol.sampler",) if "within" in what else ())
        check(False, f"refuses {what}")
    except ValueError:
        check(True, f"refuses {what}")
x = copy.deepcopy(items)
x[0][0]["model"]["sha256_full"] = "a" * 64            # recorded on one side only: not a conflict
check(cm.merge(x, "ABBA")["runs"][0]["arm"] == "old", "a full hash recorded on one run only is not a conflict")
x = copy.deepcopy(items)
for r, arm, _ in x:
    if arm == "new":
        r["protocol"]["sampler"] = "greedy, reasoning_effort none sent"
        r["protocol"]["prompt_tokens"] = r["runs"][0]["prompt_tokens"] = 58476
mx = cm.merge(x, "ABBA", allow_diff=("protocol.sampler", "protocol.prompt_tokens"))
check(mx["protocol"]["sampler"].startswith("by arm: old: ") and "new: greedy, reasoning_effort none sent" in mx["protocol"]["sampler"]
      and mx["protocol"]["prompt_tokens"] == "not recorded" and any(n.startswith("protocol differs by arm (declared): prompt_tokens") for n in mx["notes"])
      and not rr.validate(mx, rr.load_schema()), "a declared difference is said per arm in the protocol and the notes, and validates")
# a replay (conversation script): the model's own answers feed the next turn, so the prompt count may differ a little inside one arm, only when a tolerance is declared
def _replay(x, a, b, kind="conversation script, seed 42"):
    for r, arm, _ in x:
        r["protocol"]["prompt_set"] = kind
        n = b if r is x[2][0] else a          # one run of arm "new" differs, every other run has a
        r["protocol"]["prompt_tokens"] = r["runs"][0]["prompt_tokens"] = n
    return x
# an int count and "not recorded" inside one arm is a ValueError (not a TypeError), at tolerance 0 and at 1 %
for tol in (0.0, 1.0):
    y = _replay(copy.deepcopy(items), 61314, 61314)
    y[2][0]["protocol"]["prompt_tokens"] = "not recorded"
    y[2][0]["runs"][0].pop("prompt_tokens", None)
    try:
        cm.merge(y, "ABBA", replay_tol_pct=tol)
        check(False, f"an int count and 'not recorded' in one arm is refused at {tol} %")
    except ValueError:
        check(True, f"an int count and 'not recorded' in one arm is refused with a ValueError at {tol} %")
for tol in (-1.0, 2.5):
    try:
        cm.merge(_replay(copy.deepcopy(items), 61314, 61226), "ABBA", replay_tol_pct=tol)
        check(False, f"a replay tolerance of {tol} % is refused (allowed: 0 to 2)")
    except ValueError:
        check(True, f"a replay tolerance of {tol} % is refused (allowed: 0 to 2)")
# three runs of one arm: each is judged against the running spread, not against the first run only (+1 % and -1 % of the first make a 2 % spread)
y = copy.deepcopy(items)
y.insert(3, (copy.deepcopy(y[2][0]), "new", "b3"))
y[3][0]["created_utc"] = "2026-12-11 15:41"
for r, _, _ in y:
    r["protocol"]["prompt_set"] = "conversation script, seed 42"
for tol, ok in ((1.0, False), (2.0, True)):
    z = copy.deepcopy(y)
    for r, arm, src in z:
        n = {"b1": 100000, "b2": 101000, "b3": 99000}.get(src, 100000)
        r["protocol"]["prompt_tokens"] = r["runs"][0]["prompt_tokens"] = n
    try:
        mz = cm.merge(z, "not recorded", replay_tol_pct=tol)
        check(ok and any("99000 to 101000" in n for n in mz["notes"]), f"3 runs of an arm at {tol} % tolerance: accepted, spread 99000 to 101000 in the notes")
    except ValueError:
        check(not ok, f"3 runs of an arm at {tol} % tolerance: the 2 % spread is refused at 1 %")
for tol, kind, ok in ((0.0, "conversation script, seed 42", False), (0.1, "conversation script, seed 42", False), (1.0, "conversation script, seed 42", True),
                      (1.0, "fixed prompt file", False)):
    y = _replay(copy.deepcopy(items), 61314, 61226, kind)
    try:
        my = cm.merge(y, "ABBA", replay_tol_pct=tol)
        good = ok and my["protocol"]["prompt_tokens"] == "not recorded" and [r["prompt_tokens"] for r in my["runs"] if r["arm"] == "new"] == [61314, 61226] \
            and any("61226 to 61314 (0.14 %" in n and "replay tolerance of 1 %" in n for n in my["notes"]) and not rr.validate(my, rr.load_schema())
        check(good if ok else False, f"replay tolerance {tol} % on {kind!r}: 0.14 % inside an arm {'accepted, said in the notes, each run keeps its count' if ok else 'accepted'}")
    except ValueError as e:
        check(not ok, f"replay tolerance {tol} % on {kind!r}: 0.14 % inside an arm refused ({str(e)[:60]})")
y = _replay(copy.deepcopy(items), 61314, 60000)           # 2.1 % is over a 1 % tolerance
try:
    cm.merge(y, "ABBA", replay_tol_pct=1.0)
    check(False, "a 2.1 % difference inside an arm is refused at 1 % tolerance")
except ValueError:
    check(True, "a 2.1 % difference inside an arm is refused at 1 % tolerance")
for order, seq, ok in (("ABBA", (0, 3, 1, 2), False), ("single", (0, 1, 2, 3), False), ("not recorded", (0, 3, 1, 2), True), ("ABBA", (0, 1, 2, 3), True)):
    x = [copy.deepcopy(items[i]) for i in seq]
    try:
        cm.merge(x, order)
        check(ok, f"order {order} with arms {' '.join(a for _, a, _ in x)}: {'accepted' if ok else 'refused'}")
    except ValueError:
        check(not ok, f"order {order} with arms {' '.join(a for _, a, _ in x)}: {'accepted' if ok else 'refused'}")
# Codex 11c56798 H2: a run's own settings and prompt count against its record, and every non-plan setting across arms
def _set_both(x, i, k, v):
    x[i][0]["settings"][k] = v
    x[i][0]["runs"][0]["settings"][k] = v
for what, edit in (("MTP on in one run (record and run)", lambda x: _set_both(x, 2, "mtp", "yes")),
                   ("a run's own context 8192 inside a 64k record", lambda x: x[2][0]["runs"][0]["settings"].__setitem__("ctx", 8192)),
                   ("a run's own prompt count 77", lambda x: (x[1][0]["protocol"].__setitem__("prompt_tokens", 58476), x[1][0]["runs"][0].__setitem__("prompt_tokens", 77))),
                   ("another batch size", lambda x: _set_both(x, 1, "batch", 512)),
                   ("another thread count", lambda x: _set_both(x, 3, "threads", 8)),
                   ("the same B record given twice", lambda x: x.__setitem__(2, (copy.deepcopy(x[1][0]), "new", "b1-again"))),
                   ("the runs given in reverse (ABBA labels, wrong time order)", lambda x: x.reverse()),
                   ("two runs with the same start minute", lambda x: x[2][0].__setitem__("created_utc", x[1][0]["created_utc"])),
                   ("a record without created_utc under ABBA", lambda x: x[0][0].pop("created_utc"))):
    x = copy.deepcopy(items)
    edit(x)
    try:
        cm.merge(x, "ABBA")
        check(False, f"refuses {what}")
    except ValueError as e:
        check(True, f"refuses {what} ({str(e)[:70]})")
x = copy.deepcopy(items)
_set_both(x, 1, "ubatch", 1024); _set_both(x, 2, "n_cpu_moe", 3)
check(cm.merge(x, "ABBA")["runs"][2]["arm"] == "new", "plan fields (-ub, CPU expert layers) may differ between runs")
x = copy.deepcopy(items)
x.reverse()
check(cm.merge(x, "not recorded")["protocol"]["order"] == "not recorded", "--order 'not recorded' does not check time order")
# M2: a text hash that is the prompt's hash is not an answer hash
check(all(r["text_sha256"] == "not recorded" for r in m["runs"]) and m["outputs"]["text_sha256_by_arm"]["old"] == ["not recorded", "not recorded"], "the prompt's hash in text_sha256 becomes 'not recorded'")
y = copy.deepcopy(items)
y[0][0]["runs"][0]["text_sha256"] = "abcdef0123456789"
check(cm.merge(y, "ABBA")["runs"][0]["text_sha256"] == "abcdef0123456789", "a real answer hash is kept")
two = copy.deepcopy(items)
two[1][0]["runs"].append(copy.deepcopy(two[1][0]["runs"][0]))
try:
    cm.merge(two, "ABBA")
    check(False, "refuses a record with two runs")
except ValueError:
    check(True, "refuses a record with two runs")

with tempfile.TemporaryDirectory() as t:     # the command line end to end
    paths = []
    for i, (rec, arm, _) in enumerate(items):
        p = os.path.join(t, f"r{i}.json")
        json.dump(rec, open(p, "w"))
        paths += ["--run", f"{p}:{arm}"]
    out = os.path.join(t, "m.json")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "ABBA", "--out", out] + paths, capture_output=True, text=True)
    mo = json.load(open(out))
    check(r.returncode == 0 and mo["protocol"]["arms"] == ["old", "new"], "the command writes the merged record")
    check(not any(t in n for n in mo["notes"]) and any(os.path.basename(t) + "/r0.json" in n for n in mo["notes"]), "notes name a run by its last path parts, not the full folder")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "sideways", "--out", out] + paths, capture_output=True, text=True)
    check(r.returncode == 2 and "invalid choice" in r.stderr, "an order the schema does not know is refused")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "not paired", "--out", out] + paths, capture_output=True, text=True)
    check(r.returncode == 2, "'not paired' is refused (not a schema value)")
    hd = os.path.join(t, "home", "jane doe")       # a record right under a user folder: the label names no one
    os.makedirs(hd)
    p0 = os.path.join(hd, "r0.json")
    json.dump(items[0][0], open(p0, "w"))
    lp = [a.replace(os.path.join(t, "r0.json"), p0) for a in paths]
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "chainkit_merge_runs.py"), "--order", "ABBA", "--out", out] + lp, capture_output=True, text=True)
    mo = json.dumps(json.load(open(out)))
    check(r.returncode == 0 and "jane" not in mo and "home/<user>/r0.json" in mo, f"a source under /home/NAME is labelled home/<user>/... ({r.stderr.strip()[:120]})")

# the booked claim gives the README's figures
claims = cl.load_claims()
st, _ = cl.compute_status(claims, runs)
c = claims["v0310-inkling-mini-64k"]
check(st["v0310-inkling-mini-64k"][0] in ("current", "stale"), "claim v0310-inkling-mini-64k loads (current now; stale after a version bump, as it should)")
vals = {(x["arm"], x["metric"]): cl.fmt(x["metric"], cl.arm_stats(runs[x["run"]], x["arm"], x["metric"])[0]) for x in c["cells"]}
check(vals == {("v0.3.9.2", "prompt_tps"): "305.1", ("v0.3.9.2", "decode_tps"): "35.53", ("v0.3.10-rc-2ba11ca9", "prompt_tps"): "775.1", ("v0.3.10-rc-2ba11ca9", "decode_tps"): "36.01"},
      f"the claim's means are the figures shown (305 -> 775, 35.5 -> 36.0): {vals}")
rd = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
check("685 tok/s" in rd and "43.0 tok/s" in rd and rd.count("claim:2026-12-29_pc_4e2592") >= 2 and "claim:v0310-inkling-mini-64k" not in rd, "README rows carry the v0.4.0 Inkling figures and the new claim id (and not the stale one)")
print("chainkit_merge_runs_test: " + ("all passed" if not fails else f"{fails} failed"))
sys.exit(1 if fails else 0)
