#!/usr/bin/env python3
"""Merge single-run benchmark records (record_schema 1, one per run, as chainkit writes them: <item>_<n>_<arm>/record.json) into ONE record with
named arms, so `bench-record ingest` and `bench-record claim add` can book a claim on them (TOOLS-1547).

    python3 tools/chainkit_merge_runs.py --run PATH:ARM [--run PATH:ARM ...] --order ABBA --out merged.json [--replay-tolerance-pct 1] [--note TEXT ...]

Each --run is one record.json and the arm name it gets (e.g. v0.3.9.2, v0.3.10). The numbers of every run are copied unchanged; only `arm`
and `index` are set. Refused (they would not be one comparison):
- records whose machine (every hardware field), model (file, quant, size, head hash; full sha256 and source when recorded), context, KV,
  prompt, temperature or sampling differ; a sampler line or prompt token count may differ between the arms only when declared with
  --allow-diff (then it must be the same within each arm, and the merged protocol says it per arm);
- settings other than the kit's plan (-ub, CPU expert layers, command, environment) that differ between the runs, and a run whose own
  settings or prompt count differ from its record's;
- a record given twice, and records that do not hold exactly one run;
- an --order that does not match the arm sequence (ABBA = A B B A, repeated; single = one arm) or the records' created_utc order.
A run is named in the notes by its last three path parts only (item folder, run folder, file), after user folder names are replaced. Each
run's own kit commit, -ub and server command go into the notes, because the merged record has one settings block (the first run's). Standard library only; the merged record is checked against docs/reference/bench-record.schema.json."""
import argparse, copy, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache_record as rr  # noqa: E402

SECTIONS = ("hardware",)        # every field of these must be equal (CPU, cores, RAM size, type and speed, storage, power plan, OS build, GPU, VRAM, driver)
SAME = (("model", "file"), ("model", "quant"), ("model", "size_gb"),
        ("model", "sha256_head16MiB"), ("settings", "ctx"), ("settings", "kv_type_k"), ("settings", "kv_type_v"), ("settings", "flash_attn"),
        ("protocol", "prompt_sha256"), ("protocol", "prompt_set"), ("protocol", "n_predict"), ("protocol", "seed"),
        ("protocol", "temperature"))    # arms may differ only in the kit and its plan
PLAN_FIELDS = ("ubatch", "n_cpu_moe", "gpu_expert_layers", "command_line", "environment", "fact_sources")     # the kit's own plan: may differ between arms
WHEN_RECORDED = (("model", "sha256_full"), ("model", "source_url"))       # every recorded value must equal the first recorded one
BY_ARM = ("protocol.sampler", "protocol.prompt_tokens")     # may differ between arms only when declared (--allow-diff), never within an arm
MAX_REPLAY_TOL_PCT = 2.0     # the most --replay-tolerance-pct accepts
ORDERS = ("ABBA", "single", "not recorded")         # the schema's protocol.order values
NR = "not recorded"
_NAME = r"(?:[^\\/\"'<>\r\n]|(?<=\w)'(?=\w))+"     # the WHOLE folder segment up to the next separator or quote (spaces, hyphens, O'Neil included)
USER_PATH = re.compile(r"(?i)([A-Z]:[\\/]+Users[\\/]+|/+home/+|/+Users/+)" + _NAME)


def scrub(v):
    """Every string in v with a user folder name replaced by <user> (C:\\Users\\NAME, C:/Users/NAME, /home/NAME, /Users/NAME): a public record names no person."""
    if isinstance(v, str):
        return USER_PATH.sub(lambda m: m.group(1) + "<user>", v)
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, dict):
        return {scrub(k): scrub(x) for k, x in v.items()}
    return v


def _within_replay_tol(rec, a, b, tol_pct):
    """True when two prompt token counts differ by at most tol_pct percent of the larger one and the record is a replay (a conversation script)."""
    if not tol_pct or not str((rec.get("protocol") or {}).get("prompt_set", "")).startswith("conversation script"):
        return False
    return isinstance(a, int) and isinstance(b, int) and abs(a - b) <= tol_pct / 100.0 * max(a, b)


def _get(rec, dotted):
    a, b = dotted.split(".")
    return (rec.get(a) or {}).get(b)


def check_order(order, seq):
    """seq: the arm of each run in run order. Raises ValueError when the declared order is not what ran."""
    if order not in ORDERS:
        raise ValueError(f"--order {order!r}: one of {', '.join(ORDERS)}")
    arms = list(dict.fromkeys(seq))
    if order == "single" and len(arms) != 1:
        raise ValueError(f"--order single but the runs have {len(arms)} arms ({', '.join(arms)})")
    if order == "ABBA":
        want = [arms[0], arms[-1], arms[-1], arms[0]] * (len(seq) // 4)
        if len(arms) != 2 or len(seq) % 4 or seq != want:
            raise ValueError(f"--order ABBA but the runs ran {' '.join(seq)} (ABBA = A B B A, repeated, two arms)")


def merge(items, order, notes=(), allow_diff=(), replay_tol_pct=0.0):
    """items: [(record dict, arm name, source label)] in run order -> the merged record. Raises ValueError on a mix that is not one comparison.
    allow_diff: fields of BY_ARM that may differ between arms (declared by the caller; each must be the same within an arm).
    replay_tol_pct: on a replay (protocol.prompt_set starts with "conversation script") the model's own answers feed the next turn, so the prompt token
    count may differ a little inside one arm; up to this many percent of the larger count is allowed (default 0 = none), and it is printed in the notes."""
    if len(items) < 2:
        raise ValueError("give at least two runs")
    bad = [f for f in allow_diff if f not in BY_ARM]
    if bad:
        raise ValueError(f"--allow-diff {', '.join(bad)}: only {', '.join(BY_ARM)} may differ between arms")
    if not 0 <= replay_tol_pct <= MAX_REPLAY_TOL_PCT:
        raise ValueError(f"--replay-tolerance-pct {replay_tol_pct:g}: between 0 and {MAX_REPLAY_TOL_PCT:g} (it is an allowance for the model's own answers feeding the next turn, not for different conversations)")
    check_order(order, [arm for _, arm, _ in items])
    seen = {}
    for rec, arm, src in items:          # each source once: a record given twice would count as two runs
        key = json.dumps(rec, sort_keys=True)
        if key in seen:
            raise ValueError(f"{src}: the same record as {seen[key]} (each run may be given once)")
        seen[key] = src
    if order != NR:                      # the declared order must be the order the records were made in (created_utc, minute resolution)
        times = [str(rec.get("created_utc") or NR) for rec, _, _ in items]
        if NR in times:
            raise ValueError(f"--order {order}: a record has no created_utc, so the run order cannot be checked (use --order 'not recorded')")
        for (a_, b_), (_, _, src) in zip(zip(times, times[1:]), items[1:]):
            if b_ <= a_:
                raise ValueError(f"{src}: created {b_}, not after the run before it ({a_}): give the runs in the order they ran")
    base = items[0][0]
    for rec, arm, src in items:
        if rec.get("record_schema") != 1:
            raise ValueError(f"{src}: not a record_schema 1 record")
        if len(rec.get("runs") or []) != 1:
            raise ValueError(f"{src}: holds {len(rec.get('runs') or [])} runs, expected exactly one")
        for a in SECTIONS:
            if not isinstance(rec.get(a), dict) or not isinstance(base.get(a), dict):
                raise ValueError(f"{src}: no {a} section")
            for b in sorted(set(rec[a]) | set(base[a])):
                if rec[a].get(b) != base[a].get(b):
                    raise ValueError(f"{src}: {a}.{b} is {rec[a].get(b)!r}, the first run has {base[a].get(b)!r}")
        for a, b in SAME:
            if not isinstance(rec.get(a), dict) or not isinstance(base.get(a), dict):
                raise ValueError(f"{src}: no {a} section")
            if rec[a].get(b) != base[a].get(b):
                raise ValueError(f"{src}: {a}.{b} is {rec[a].get(b)!r}, the first run has {base[a].get(b)!r}")
    for a, b in WHEN_RECORDED:
        first = None
        for rec, arm, src in items:
            x = rec[a].get(b)
            if x in (None, NR):
                continue
            if first is None:
                first = (x, src)
            elif x != first[0]:
                raise ValueError(f"{src}: {a}.{b} is {x!r}, {first[1]} has {first[0]!r} (not the same file)")
    for rec, arm, src in items:          # a run's own settings and prompt count are the record's (a run that differs inside is not this record's run)
        r0, st = rec["runs"][0], rec.get("settings") or {}
        if isinstance(r0.get("settings"), dict):
            for k in sorted(set(r0["settings"]) | set(st)):
                if r0["settings"].get(k) != st.get(k):
                    raise ValueError(f"{src}: the run's settings.{k} is {r0['settings'].get(k)!r}, its record says {st.get(k)!r}")
        if "prompt_tokens" in r0 and rec["protocol"].get("prompt_tokens", NR) != NR and r0["prompt_tokens"] != rec["protocol"]["prompt_tokens"]:
            raise ValueError(f"{src}: the run's prompt_tokens is {r0['prompt_tokens']!r}, its record says {rec['protocol'].get('prompt_tokens')!r}")
        for k in sorted(set(st) | set(base.get("settings") or {})):      # across arms only the kit's plan may differ
            if k not in PLAN_FIELDS and st.get(k) != (base.get("settings") or {}).get(k):
                raise ValueError(f"{src}: settings.{k} is {st.get(k)!r}, the first run has {(base.get('settings') or {}).get(k)!r} (only {', '.join(PLAN_FIELDS)} may differ)")
    by_arm, tol_seen = {}, {}
    for f in BY_ARM:
        vals = {}
        for rec, arm, src in items:
            v = _get(rec, f)
            if vals.setdefault(arm, v) != v:
                spread = tol_seen.get(arm, [vals[arm], vals[arm]])      # the running min and max of the arm, not only its first run
                if f == "protocol.prompt_tokens" and all(type(n) is int for n in (v, *spread)) \
                        and _within_replay_tol(rec, min(spread[0], v), max(spread[1], v), replay_tol_pct):
                    tol_seen[arm] = [min(spread[0], v), max(spread[1], v)]
                    continue
                raise ValueError(f"{src}: {f} is {v!r}, an earlier {arm} run has {vals[arm]!r} (must be the same within an arm"
                                 + (f"; --replay-tolerance-pct {replay_tol_pct:g} allows {replay_tol_pct:g} % on a replay record" if f == "protocol.prompt_tokens" else "") + ")")
        if len(set(map(repr, vals.values()))) > 1:
            if f not in allow_diff:
                raise ValueError(f"{f} differs between arms ({'; '.join(f'{k}: {v!r}' for k, v in vals.items())}): declare it with --allow-diff {f} if that is part of the comparison")
            by_arm[f] = vals
    out = copy.deepcopy(base)
    out.pop("summary", None)           # per-arm summaries of the single runs would be wrong for the merged arms; arm_stats reads the runs
    runs, arms, texts, per_run = [], [], {}, []
    for i, (rec, arm, src) in enumerate(items, 1):
        r = copy.deepcopy(rec["runs"][0])
        r["arm"], r["index"] = arm, i
        if r.get("text_sha256") == rec["protocol"].get("prompt_sha256"):
            r["text_sha256"] = "not recorded"      # chainkit stores the prompt's hash in this field: it says nothing about the answers
        runs.append(r)
        if arm not in arms:
            arms.append(arm)
        texts.setdefault(arm, []).append(r.get("text_sha256", "not recorded"))
        s, sw = rec["settings"], rec["software"]
        per_run.append(f"run {i} ({arm}): {src}; moe-cache {sw.get('moe_cache_version')} {sw.get('moe_cache_commit')}, llama.cpp b{sw.get('llama_build')}, "
                       f"-ub {s.get('ubatch')} in its record (the server log says which -ub ran), file_cache {(rec.get('conditions') or {}).get('file_cache', NR)} in its record, created {rec.get('created_utc')}; server command: {s.get('command_line')}")
    counts = {a: sum(1 for r in runs if r["arm"] == a) for a in arms}
    out["runs"] = runs
    out["created_utc"] = min(str(rec.get("created_utc")) for rec, _, _ in items)
    out["protocol"]["arms"] = arms
    out["protocol"]["order"] = order
    out["protocol"]["runs_per_arm"] = min(counts.values())
    diff_notes = []
    for arm, (lo, hi) in tol_seen.items():       # inside one arm: each run keeps its own count, the merged protocol cannot say one
        out["protocol"]["prompt_tokens"] = NR
        diff_notes.append(f"protocol.prompt_tokens differs inside arm {arm}: {lo} to {hi} ({(hi - lo) / hi * 100:.2f} % of the larger), within the declared replay tolerance "
                          f"of {replay_tol_pct:g} %: on a replay the model's own answers feed the next turn; each run keeps its own count")
    for f, vals in by_arm.items():
        b = f.split(".")[1]
        each = "; ".join(f"{k}: {v}" for k, v in vals.items())
        out["protocol"][b] = f"by arm: {each}" if b == "sampler" else NR      # a number field cannot hold two values: each run keeps its own
        diff_notes.append(f"protocol differs by arm (declared): {b}: {each}")
    out["outputs"] = {"text_sha256_by_arm": texts, "identical_to_baseline": "not checked", "baseline_arm": arms[0]}
    out["notes"] = [f"merged by tools/chainkit_merge_runs.py from {len(items)} single-run records; every number copied unchanged, only arm and index set; "
                    "settings, software and conditions are the first run's (each run's own kit, -ub and command are listed below); "
                    "text_sha256 is 'not recorded' where the source held the prompt's hash; user folder names are replaced by <user>; "
                    "protocol is the same for every run except the fields listed as differing by arm"] + diff_notes + list(notes) + per_run
    return scrub(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="PATH:ARM (PATH = a record.json; ARM = the arm name in the merged record)")
    ap.add_argument("--order", required=True, choices=ORDERS, help="the order the runs ran in: ABBA (A B B A, repeated), single (one arm) or 'not recorded'. "
                    "Checked: the arm labels follow it, the records' created_utc times rise in that order (minute resolution) and no record is given twice. "
                    "Not checkable from the records: that the runs were back to back, or that heat and background work were the same for both arms")
    ap.add_argument("--allow-diff", action="append", default=[], choices=BY_ARM, help="a protocol field that differs between the arms on purpose (said per arm)")
    ap.add_argument("--replay-tolerance-pct", type=float, default=0.0, help="on a replay record (conversation script) let the prompt token count differ inside one arm by up to this "
                    "percent of the larger count (the model's own answers feed the next turn); default 0 = none; printed in the merged notes")
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = []
    for spec in a.run:
        path, sep, arm = spec.rpartition(":")
        if not sep or not path or not arm:
            ap.error(f"--run {spec!r}: give PATH:ARM")
        label = "/".join(scrub(os.path.abspath(path).replace("\\", "/")).split("/")[-3:])    # user folder names replaced first, then item folder, run folder, file
        items.append((json.load(open(path, encoding="utf-8-sig")), arm, label))
    try:
        rec = merge(items, a.order, a.note, a.allow_diff, a.replay_tolerance_pct)
    except ValueError as e:
        print(f"chainkit_merge_runs: {e}", file=sys.stderr)
        return 1
    sch = rr.load_schema()
    errs = rr.validate(rec, sch) if sch else []
    if errs:
        print("chainkit_merge_runs: the merged record does not validate: " + "; ".join(errs[:5]), file=sys.stderr)
        return 1
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"{a.out}: {len(rec['runs'])} runs, arms {', '.join(rec['protocol']['arms'])}")
    for n in rec["notes"]:
        if "replay tolerance" in n:
            print("chainkit_merge_runs: " + n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
