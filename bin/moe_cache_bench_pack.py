#!/usr/bin/env python3
"""njae bench-pack SPEC.json --model MODEL.gguf [--out DIR] [--check] (LAUNCHER-1941): a benchmark runner for outside testers. One whitelisted JSON spec in, one zip out.

The spec holds only known keys with values in a fixed range: no command-line text, no path. The only paths are the model you give and the one output folder.
Every arm starts through the normal launch path (`njae server`, the same code as bench-report) with drafting off; "exact" adds the launcher's --exact --no-long-prompt plan,
and the arms that ran it are checked for byte identity. Each arm runs twice per pair (A B B A; more arms mirror: A B C C B A); two runs of one arm more than 5 % apart in
decode or prompt speed make that arm VOID. The result is one zip: results.json, report.md, machine.json, spec.json and every server log (names scrubbed).

No port is opened for anyone else: the servers listen on 127.0.0.1 only (a plan or an environment that says otherwise is refused), this module opens no socket itself, and
nothing is uploaded: the tester sends the zip. The pack writes only its zip, into --out; the launcher it starts keeps its usual files (caches, the stored key) where it always does.
Names are scrubbed as bench-report scrubs them: a user, host or domain name shorter than three characters (and the domain name, USERDOMAIN) is not removed, so look through the zip before sending it.
The numbers are the tester's own data, not a published claim. Standard library only; the same code on Linux and Windows."""
import argparse, datetime, json, math, os, platform, re, shutil, sys, tempfile, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_cache_bench as mb  # noqa: E402  (the bench-report code: runs, plans, scrubber, summaries; reused, not copied)

mc = mb.mc
SCHEMA = 1
SPEC_MAX_BYTES = 16384
VOID_SPREAD_PCT = 5.0          # two runs of one arm further apart than this (decode or prompt speed) void that arm (owner rule: A vs A2 spread over 5 %)
LOG_MAX_CHARS = 5_000_000      # one server log in the zip: its last part when longer
LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,15}")
LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,39}")
# key -> (type, low, high) for numbers; a tuple of words for an enum; "name" / "label" / "bool" for the rest. Nothing else is accepted anywhere.
TOP_KEYS = {"schema": ("int", 1, 1), "label": "label", "scenario": ("answer", "agent", "chat"), "ctx": ("int", 2048, 262144), "tokens": ("int", 16, 512),
            "prompt_tokens": ("int", 256, 32768), "ram_gb": ("num", 1, 1024), "pairs": ("int", 1, 3), "max_turns": ("int", 0, 200)}
ARM_KEYS = {"name": "name", "engine": ("default", "stock"), "exact": "bool", "ctx": ("int", 2048, 262144), "ram_gb": ("num", 1, 1024)}
MAX_ARMS = 6


def _value(path, rule, v, errs):
    """v checked against one rule of TOP_KEYS / ARM_KEYS; the value, or None with a line in errs. A bool is never a number."""
    if rule == "bool":
        if type(v) is not bool:
            errs.append(f"{path}: must be true or false")
            return None
        return v
    if rule in ("name", "label"):
        if not isinstance(v, str) or not (NAME_RE if rule == "name" else LABEL_RE).fullmatch(v):
            errs.append(f"{path}: must be " + ("1-16 letters, digits, - or _ (starting with a letter or digit)" if rule == "name" else "1-40 letters, digits, space, . - or _"))
            return None
        return v
    if rule and rule[0] in ("int", "num"):
        kind, lo, hi = rule
        ok = type(v) is int or (kind == "num" and type(v) is float and math.isfinite(v))
        if not ok or not lo <= v <= hi:
            errs.append(f"{path}: must be {'a whole number' if kind == 'int' else 'a number'} from {lo} to {hi}")
            return None
        return v
    if not isinstance(v, str) or v not in rule:
        errs.append(f"{path}: must be one of " + ", ".join(rule))
        return None
    return v


def _object(path, x, keys, errs):
    """The known keys of the object x, checked; an unknown key is an error naming it (never ignored)."""
    out = {}
    if not isinstance(x, dict):
        errs.append(f"{path or 'the spec'}: must be a JSON object")
        return out
    for k, v in x.items():
        where = f"{path}.{k}" if path else k
        if k not in keys:
            errs.append(f"{where}: unknown key (allowed here: {', '.join(sorted(keys))})")
            continue
        val = _value(where, keys[k], v, errs)
        if val is not None:
            out[k] = val
    return out


def _no_constant(name):
    raise ValueError(f"{name} is not allowed")


def _no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"the key {k!r} appears twice")
        d[k] = v
    return d


def parse_spec(text):
    """(normalized spec, errors). The spec: top keys with defaults filled, and 'arms': [{'name', 'engine', 'exact', 'ctx', 'ram_gb'}]. Errors is empty when it is usable."""
    errs = []
    try:
        raw = json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_no_constant)
    except ValueError as e:
        return None, [f"the spec is not valid JSON: {e}"]
    if not isinstance(raw, dict):
        return None, ["the spec must be one JSON object"]
    arms_raw = raw.pop("arms", None)
    spec = _object("", raw, TOP_KEYS, errs)
    arms = []
    if not isinstance(arms_raw, list) or not 1 <= len(arms_raw) <= MAX_ARMS:
        errs.append(f"arms: a list of 1 to {MAX_ARMS} arms")
    else:
        for i, ar in enumerate(arms_raw):
            arm = _object(f"arms[{i}]", ar, ARM_KEYS, errs)
            if isinstance(ar, dict) and "name" not in ar:
                errs.append(f"arms[{i}].name: required")
            arms.append(arm)
        names = [x.get("name") for x in arms if x.get("name")]
        if len(set(names)) != len(names):
            errs.append("arms: the names must differ")
    if errs:
        return None, errs
    spec.setdefault("schema", 1)
    spec.setdefault("scenario", "answer")
    spec.setdefault("tokens", 128)
    spec.setdefault("prompt_tokens", 2000)
    spec.setdefault("pairs", 1)
    spec.setdefault("max_turns", 0)
    for arm in arms:
        arm.setdefault("engine", "default")
        arm.setdefault("exact", False)
    spec["arms"] = arms
    return spec, []


def load_spec(path):
    """parse_spec of the file at path (at most 16 KiB, UTF-8)."""
    try:
        size = os.path.getsize(path)
        if size > SPEC_MAX_BYTES:
            return None, [f"the spec is {size} bytes; the limit is {SPEC_MAX_BYTES}"]
        with open(path, "rb") as f:
            return parse_spec(f.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        return None, [f"the spec could not be read: {e}"]


def run_order(arms, pairs):
    """Arm names in run order: each pair runs the arms in order and then mirrored (A B B A; A B C C B A), so every arm sees the same drift."""
    names = [x["name"] for x in arms]
    return [n for _ in range(pairs) for n in names + names[::-1]]


def arm_args(spec, arm, llama_server, ram_total):
    """The namespace run_one / run_chat_arm read for one arm; extra holds only constants of ours (the exact flags), never text from the spec."""
    ram = arm.get("ram_gb") or spec.get("ram_gb")
    ctx = arm.get("ctx") or spec.get("ctx") or (mb.chat_ctx(ram_total) if spec["scenario"] == "chat" else 8192)
    return argparse.Namespace(llama_server=llama_server, ram=f"{ram:g}" if ram else None, ctx=ctx, tokens=spec["tokens"], prompt_tokens=spec["prompt_tokens"],
                              load_timeout=1800, limit_gb=None, scenario="agent" if spec["scenario"] == "agent" else "chat", gap=5.0, max_turns=spec["max_turns"],
                              extra=list(mb.BENCH_EXACT_ARGS) if arm["exact"] else [])


def listen_problem(plan_line):
    """Why the plan line would open a port to the network (a --host other than loopback), else ''. The environment is checked too: llama.cpp reads LLAMA_ARG_HOST."""
    m = re.search(r"--host[\s=]+(\S+)", plan_line or "")
    if m and m.group(1).strip("'\"") not in LOOPBACK:
        return f"the plan listens on {m.group(1)}, not on this computer only"
    env = os.environ.get("LLAMA_ARG_HOST", "")
    if env and env not in LOOPBACK:
        return f"LLAMA_ARG_HOST={env} in the environment would open the server to the network: unset it for this run"
    return ""


def summarize_arms(spec, runs):
    """Per arm: ok runs, means, A vs A2 spread, VOID with its reason; and the byte-identity verdict of the exact arms, per context size.
    runs: [{'arm', 'mode', 'ctx', 'exact', 'decode', 'prefill', 'text', 'error', ...}] in run order."""
    out = {"arms": {}, "identity": {}}
    for arm in spec["arms"]:
        rs = [r for r in runs if r["arm"] == arm["name"]]
        ok = [r for r in rs if not r.get("error")]
        d = {"runs": len(rs), "ok_runs": len(ok), "engine": arm["engine"], "exact": arm["exact"], "ctx": rs[0]["ctx"] if rs else None}
        for k, field in (("decode", "decode"), ("prefill", "prefill"), ("ttft_s", "ttft_s")):
            d[k] = mb.mean([r.get(field) for r in ok])
        d["decode_runs"] = [round(r["decode"], 2) for r in ok if isinstance(r.get("decode"), (int, float))]
        d["prefill_runs"] = [round(r["prefill"], 1) for r in ok if isinstance(r.get("prefill"), (int, float))]
        d["decode_spread_pct"], d["prefill_spread_pct"] = mb.spread_pct(d["decode_runs"]), mb.spread_pct(d["prefill_runs"])
        d["plugin_active"] = any(r.get("plugin_active") for r in ok)
        why = []
        if len(ok) < 2 or len(ok) != len(rs):
            why.append("fewer than two good runs" if len(ok) < 2 else "a run failed")
        for k in ("decode", "prefill"):
            sp = d[k + "_spread_pct"]
            if sp is not None and sp > VOID_SPREAD_PCT:
                why.append(f"{k} runs {sp:g} % apart (limit {VOID_SPREAD_PCT:g} %)")
        d["void"] = "; ".join(why)
        out["arms"][arm["name"]] = d
    groups = {}
    for r in runs:
        if r["exact"]:
            groups.setdefault(r["ctx"], []).append(r)
    for ctx, rs in sorted(groups.items()):
        ok = [r for r in rs if not r.get("error") and r.get("text")]
        texts = {r["text"] for r in ok}
        if len(ok) < 2:
            out["identity"][str(ctx)] = "not checked (fewer than two good exact runs)"
        elif len(texts) == 1:
            out["identity"][str(ctx)] = f"IDENTICAL ({len(ok)} runs, {len({r['arm'] for r in ok})} arm(s))"
        else:
            out["identity"][str(ctx)] = f"DIFFERENT ({len(texts)} different texts in {len(ok)} runs)"
    return out


def report_md(d):
    """report.md: what ran, per arm, the identity verdict, notes. No prompts, answers, names or folders."""
    s, f = d["summary"], d["machine"]
    v = lambda x: "-" if x is None else x
    lines = ["## njae bench-pack", "", f"label: {d['spec'].get('label', '-')} | njae {d['version']} | {d['date']} | {d['backend']} | {d['llama']}", "",
             f"scenario {d['spec']['scenario']}, {d['spec']['pairs']} pair(s), run order {' '.join(d['order'])}; drafting off on every arm; file cache not flushed (WARM)", "",
             "| arm | engine | exact | ctx | ok runs | decode tok/s | prompt tok/s | ttft s | decode spread % | prompt spread % | plugin | result |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in s["arms"].items():
        lines.append(f"| {n} | {a['engine']} | {'yes' if a['exact'] else 'no'} | {v(a['ctx'])} | {a['ok_runs']}/{a['runs']} | {v(a['decode'])} | {v(a['prefill'])} | {v(a['ttft_s'])} | "
                     f"{v(a['decode_spread_pct'])} | {v(a['prefill_spread_pct'])} | {'active' if a['plugin_active'] else 'not used'} | {'VOID: ' + a['void'] if a['void'] else 'ok'} |")
    lines += ["", "exact identity (byte for byte, per context size): " + ("; ".join(f"{k}: {x}" for k, x in s["identity"].items()) or "no exact arm in the spec"), "",
              f"machine: {f.get('os', '-')}, RAM {v(f.get('ram_gb'))} GB, model {d['model'].get('file', '-')} ({d['model'].get('size_gb', '-')} GB, {d['model'].get('quant', '-')})", ""]
    lines += (["notes:"] + [f"- {n}" for n in d["notes"]]) if d["notes"] else []
    lines += ["", "This is the tester's own measurement on one machine: not a published claim. Nothing was uploaded; send the zip yourself."]
    return "\n".join(lines) + "\n"


def log_text(path, scrub):
    """A server log read back, scrubbed, at most LOG_MAX_CHARS (its end)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            t = f.read()
    except OSError:
        return ""
    if len(t) > LOG_MAX_CHARS:
        t = "[the start of this log was cut: only the last part is kept]\n" + t[-LOG_MAX_CHARS:]
    return scrub(t)


def bench_pack(argv):
    ap = argparse.ArgumentParser(prog="njae bench-pack", description="run the arms of a benchmark spec on this machine and write one zip with the results, the machine facts and "
                                 "the server logs. Opens no network port, uploads nothing (docs/guides/share-your-numbers.md)")
    ap.add_argument("spec", help="the JSON spec (whitelisted keys only; see the guide)")
    ap.add_argument("--model", required=True, help="the .gguf file to measure")
    ap.add_argument("--out", default=".", help="the folder for the zip (the pack writes nothing else; the launcher it starts keeps its usual files)")
    ap.add_argument("--check", action="store_true", help="only check the spec and print what would run")
    a = ap.parse_args(argv)
    spec, errs = load_spec(a.spec)
    if errs:
        mc.say("bench-pack: the spec is not accepted:", err=True)
        for e in errs:
            mc.say("  " + e, err=True)
        return 2
    assert spec is not None
    order = run_order(spec["arms"], spec["pairs"])
    mc.say(f"bench-pack: {len(spec['arms'])} arm(s), {len(order)} runs: " + " ".join(order))
    if a.check:
        return 0
    if not os.path.isfile(a.model) or not a.model.lower().endswith(".gguf"):
        mc.say(f"bench-pack: the model must be an existing .gguf file: {a.model}", err=True)
        return 2
    ls = mc.default_llama_server()
    failed, facts, fixes = mb.doctor_facts(a.model, ls, None)
    if failed:
        mc.say("bench-pack: the doctor found a problem; fix it first:", err=True)
        for l in fixes:
            if l.startswith("[FAIL]"):
                mc.say("  " + l, err=True)
        return 2
    others = mb.other_servers_note()
    if others:
        mc.say(f"bench-pack: {others}: the arms would be timed beside it. Stop it and run again", err=True)
        return 2
    ram_total = mc.win_memory()[0] / 1e9 if mc.WINDOWS and mc.win_memory()[0] else mc.meminfo_total_gb()
    notes, plans, args = [], {}, {}
    for arm in spec["arms"]:
        args[arm["name"]] = ar = arm_args(spec, arm, ls, ram_total)
        mode = "stock" if arm["engine"] == "stock" else "default"
        engine, line = mb.launcher_plan(a.model, ls, ar.ram, ar.ctx, (["--stock"] if mode == "stock" else []) + list(ar.extra) + (["--agent"] if spec["scenario"] == "chat" else []))
        bad = "" if engine else line
        bad = bad or listen_problem(line)
        if bad:
            mc.say(f"bench-pack: arm {arm['name']}: {bad}", err=True)
            return 2
        plans[arm["name"]] = {"engine": engine, "plan": mb.plan_summary(line)}
        if engine == "stock" and mode == "default":
            notes.append(f"arm {arm['name']}: the launcher runs plain llama.cpp for this model and context (it fits in RAM): the plugin is not used")
    port = mc.pick_free_port(8099)
    logdir = tempfile.mkdtemp(prefix="njae-bench-pack-")
    runs, logs = [], {}
    try:
        for i, name in enumerate(order):
            arm = next(x for x in spec["arms"] if x["name"] == name)
            ar = args[name]
            mode = "stock" if arm["engine"] == "stock" else "default"
            mc.say(f"bench-pack: run {i + 1}/{len(order)}: arm {name} ...")
            if mc.port_busy(port):
                r = {"mode": mode, "error": f"port {port} still in use by the previous server"}
            elif spec["scenario"] == "chat":
                sub = os.path.join(logdir, f"{i + 1:02d}-{name}")
                os.makedirs(sub)
                key = mc.stored_key(create=True)
                r = mb.run_chat_arm(a.model, mode, ar, port, sub, key, plans[name]["plan"])
                logs[f"{i + 1:02d}-{name}.log"] = [os.path.join(sub, x) for x in sorted(os.listdir(sub)) if x.endswith(".log")]
            else:
                lp = os.path.join(logdir, f"{i + 1:02d}-{name}.log")
                r = mb.run_one(a.model, mode, ar, port, tee=lp)
                logs[f"{i + 1:02d}-{name}.log"] = [lp]
            r.update(arm=name, ctx=ar.ctx, exact=arm["exact"])
            if r.get("error"):
                notes.append(f"run {i + 1} (arm {name}): {r['error']}")
                mc.say(f"bench-pack: run {i + 1} failed: {r['error']}", err=True)
            else:
                mc.say(f"bench-pack: run {i + 1}: decode {r.get('decode') or 0:.2f} tok/s, prompt {r.get('prefill') or 0:.1f} tok/s")
            runs.append(r)
        devices, llama = mb.server_info(ls)
        size = sum(os.path.getsize(p) for p in mc.model_parts(a.model)) / 1e9
        summary = summarize_arms(spec, runs)
        for n, x in summary["arms"].items():
            if x["void"]:
                notes.append(f"arm {n} is VOID: {x['void']}")
        for k, x in summary["identity"].items():
            if x.startswith("DIFFERENT"):
                notes.append(f"exact arms at context {k} wrote different tokens: please send the zip anyway")
        scrub = mb.scrubber()
        d = {"schema": SCHEMA, "version": mc.VERSION, "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"), "spec": spec, "order": order,
             "backend": mb.backend_of(devices), "llama": llama, "model": mb.model_section(a.model, size, ram_total), "plans": plans, "summary": summary, "notes": notes,
             "machine": {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "python": platform.python_version(), "ram_gb": round(ram_total, 1) if ram_total else None,
                         "doctor": facts, "listen": "127.0.0.1 only (checked on every plan and in the environment)", "file_cache": "warm (not flushed)"},
             "runs": [{k: v for k, v in r.items() if k not in ("text", "log_facts", "chat")} for r in runs]}
        d = dict(mb.scrub_all(d, scrub))
        os.makedirs(a.out, exist_ok=True)
        zpath = os.path.join(a.out, "njae-bench-pack-" + datetime.datetime.now().strftime("%Y%m%d-%H%M") + ".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("results.json", json.dumps(d, indent=1, ensure_ascii=False))
            z.writestr("report.md", report_md(d))
            z.writestr("machine.json", json.dumps(d["machine"], indent=1, ensure_ascii=False))
            z.writestr("spec.json", json.dumps(d["spec"], indent=1))
            for zname, paths in logs.items():
                for j, p in enumerate(paths):
                    z.writestr("logs/" + (zname if j == 0 else f"{zname[:-4]}-{j}.log"), log_text(p, scrub))
        mc.say("")
        mc.say(report_md(d))
        mc.say(f"bench-pack: written {zpath}. Nothing was uploaded and no port was opened to the network; send the zip yourself.")
        return 0 if any(not r.get("error") for r in runs) else 3
    finally:
        shutil.rmtree(logdir, True)
