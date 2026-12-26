#!/usr/bin/env python3
"""DENSE-DEPTHQ: a scored quality test at depth for KV-cache types (planted facts in a long document, near-duplicate distractors, later corrections).
The 27B 128k 4-bit KV step (LAUNCHER-1067 / LAUNCHER-1063) is blocked on quality at depth: the KL gate fits only 16k windows in RAM and the 128k
teacher-forced proxy was mixed (kvt1213 / kvu1213). This test asks exact questions whose answers sit anywhere in a 32k-128k prompt, so the attention
over the quantized KV cache must find the right line among look-alikes.

  depth_facts.py run     --url URL --out OUT.json --label L [--tokens 65536] [--seeds 1,2,3] [--questions 24] [--timeout 7200]
  depth_facts.py compare REF.json ARM.json [ARM2.json ...]     correct per seed, agreement with REF per question, verdict by the bar below
  depth_facts.py show    --seed 1 --tokens 4096 [--url URL]     print one generated prompt (without a server: about 4 characters per token)

Request: /apply-template (thinking off: chat_template_kwargs enable_thinking false) + /completion, temperature 0, top_k 1, seed 1, cache_prompt false,
n_predict 800; one request per document (all questions at the end): no prefix reuse between questions, which a hybrid recurrent model cannot roll back cheaply.

BAR (written before any run, R16): an arm PASSES when, on every seed, its correct count is at least the q8_0/q8_0 arm's minus 1 (per 24 questions) and it shows
no loop and no missing answer lines beyond the reference's. The f16 arm is the floor of the method: if f16 itself scores far below 24, the depth is too hard for the
model and the comparison is weak (the report says so). All figures are forecasts (one prompt per seed; laptop CUDA, not the PC's Vulkan; say so).
compare refuses (verdict MISMATCH) two runs that differ in generator version, target tokens, question count, model, build or context size, or a seed whose rendered prompt
differs (prompt_sha256) or whose prompt sizes differ by more than 2 %; a field missing or empty in either run is MISMATCH (not recorded); a seed where the reference answers under half the questions right makes the verdict WEAK (never PASS); an arm with no answer line
at all on a seed fails; two missing answers never count as agreement (critic 7d636f2a high 3).
Questions sit across the whole document (critic 7d636f2a med 4: GEN 1 put them all in the first third, about 60 % deep with the corrections); GEN 2 documents and
questions differ from GEN 1 ones, so GEN 1 records are not compared with GEN 2 ones."""
GEN = 2
import argparse, hashlib, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

SYL = ["ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "be", "da", "fe", "go", "hu", "ji", "ko", "pa", "ze", "wo", "ti", "ra", "mo", "lu", "ce", "no"]
NOUNS = ["river", "archive", "harbor", "orchard", "lantern", "valley", "ledger", "market", "bridge", "garden", "tower", "meadow", "furnace", "quarry", "mill", "chapel"]
VERBS = ["inspected", "repaired", "described", "visited", "measured", "painted", "recorded", "cleaned", "sold", "guarded", "mapped", "rebuilt"]
ADJ = ["old", "quiet", "northern", "narrow", "busy", "flooded", "wooden", "stone", "remote", "crowded", "empty", "famous"]
CITIES = ["Arlen", "Bostrava", "Cindell", "Doravik", "Elmsworth", "Farrow", "Galloway", "Hestmoor", "Ilvane", "Jorvik", "Kestrel", "Lindmark"]


def name_of(rng):
    return (rng.choice(SYL) + rng.choice(SYL) + rng.choice(SYL)).capitalize() + " " + (rng.choice(SYL) + rng.choice(SYL)).capitalize()


def near(rng, name):
    """A look-alike of `name`: one syllable of the surname changed (the distractor the attention must not pick)."""
    first, last = name.split(" ")
    while True:
        cut = rng.randrange(0, len(last) - 1, 2)
        alt = (last[:cut] + rng.choice(SYL) + last[cut + 2:]).capitalize()
        if alt != last:
            return first + " " + alt


def filler(rng):
    return (f"The {rng.choice(ADJ)} {rng.choice(NOUNS)} near {rng.choice(CITIES)} was {rng.choice(VERBS)} by the {rng.choice(ADJ)} "
            f"{rng.choice(NOUNS)} crew in year {rng.randint(1700, 1990)}, and the notes about the {rng.choice(NOUNS)} were {rng.choice(VERBS)} again later.")


def make(seed, target_tokens, n_q=24, count_tokens=None):
    """-> (prompt text, questions [{q, answer, kind, depth}]) for one seed, sized to about target_tokens (count_tokens(text) -> int; default len/4)."""
    count = count_tokens or (lambda t: len(t) // 4)
    n_direct, n_corr = n_q // 2, n_q // 4
    n_rev = n_q - n_direct - n_corr
    rng = random.Random(seed)
    people, seen = [], set()
    while len(people) < n_q * 3:
        n = name_of(rng)
        if n not in seen:
            seen.add(n); people.append(n)
    codes = rng.sample(range(100000, 999999), len(people) * 3)
    facts = []      # (position 0..1, text)
    qs = []
    ci = iter(codes)
    # the asked people are spread evenly over the whole document, and each kind of question over all of it (kinds interleaved by their own spacing)
    asked = {int((k + 0.5) * len(people) / n_q): k for k in range(n_q)}
    kinds = ["direct"] * n_direct + ["corrected"] * n_corr + ["reverse"] * n_rev
    rank = sorted(range(n_q), key=lambda j: ((j - kinds.index(kinds[j]) + 0.5) / kinds.count(kinds[j]), j))
    kind_at = {k: kinds[rank[k]] for k in range(n_q)}
    for i, p in enumerate(people):
        code = next(ci)
        pos = (i + 0.5) / len(people)
        facts.append((pos, f"Registry entry: the vault code assigned to {p} is {code}."))
        look = near(rng, p)
        lcode = next(ci)
        facts.append((min(0.999, max(0.0, pos + rng.uniform(-0.05, 0.05))), f"Registry entry: the vault code assigned to {look} is {lcode}."))
        if i not in asked:
            continue
        kind = kind_at[asked[i]]
        if kind == "direct":
            qs.append({"q": f"What is the vault code assigned to {p}?", "answer": str(code), "kind": "direct", "depth": round(pos, 3)})
        elif kind == "corrected":
            new = next(ci)
            later = min(0.999, pos + rng.uniform(0.25, 0.75) * (1.0 - pos))      # after the entry, within the rest of the document
            facts.append((later, f"Registry update: the vault code of {p} was changed to {new}; the earlier code is void."))
            qs.append({"q": f"What is the current vault code of {p}?", "answer": str(new), "kind": "corrected", "depth": round(later, 3)})
        else:
            qs.append({"q": f"Which person is assigned vault code {code}? Give the full name.", "answer": p, "kind": "reverse", "depth": round(pos, 3)})
    facts.sort(key=lambda f: f[0])
    head = ("Below is a long registry document. It mixes unrelated notes with registry entries and updates. Read it, then answer the questions at the end "
            "using only the document. Names that look alike are different people.\n\n<document>\n")
    qtext = "\n</document>\n\nQuestions:\n" + "\n".join(f"Q{i + 1}: {q['q']}" for i, q in enumerate(qs)) + \
            "\n\nAnswer every question on its own line, exactly in the form 'Q<number>: <answer>' (the code digits or the full name only), and nothing else."

    def build(n_fill):
        frng = random.Random(seed * 7919 + 1)
        fills = [filler(frng) for _ in range(n_fill)]
        out, fi = [], 0
        for pos, text in facts:
            upto = int(pos * n_fill)
            while fi < upto:
                out.append(fills[fi]); fi += 1
            out.append(text)
        out.extend(fills[fi:])
        return head + "\n".join(out) + qtext

    n_fill = max(10, target_tokens // 40)
    for _ in range(4):                     # scale the filler until the prompt is within 2 % of the target
        text = build(n_fill)
        got = count(text)
        if abs(got - target_tokens) <= target_tokens * 0.02:
            break
        n_fill = max(10, int(n_fill * target_tokens / max(got, 1)))
    return text, qs


def parse(text, n_q):
    """'Q<n>: answer' lines -> {n: answer} (the last line for a number wins). An answer never runs onto the next line, and one that is empty or only punctuation
    is no answer (critic b16e4ae9: 'Q1:' followed by 'Q2: 123' read Q1 as 'Q2: 123', and 'Q3: ...' as an empty answer that could agree with another empty one)."""
    out = {}
    for m in re.finditer(r"(?mi)^[ \t]*\**Q(\d+)\**[ \t]*[:.)-][ \t]*(.*?)[ \t]*$", text):
        n = int(m.group(1))
        v = m.group(2).strip().strip("`*. ")
        if 1 <= n <= n_q:
            if re.search(r"[A-Za-z0-9]", v):
                out[n] = v
            else:
                out.pop(n, None)          # the last line for a number wins, an empty one too (critic c355c01f low)
    return out


def score(qs, answers):
    """Per question: True / False (None = no answer line)."""
    res = []
    for i, q in enumerate(qs):
        a = answers.get(i + 1)
        if a is None:
            res.append(None)
        elif q["kind"] == "reverse":
            res.append(re.sub(r"\s+", " ", a).lower() == q["answer"].lower())
        else:
            res.append(re.sub(r"[^\d]", "", a) == q["answer"])
    return res


def cmd_run(a):
    import quality_yardstick as Y
    tok = lambda t: len(Y.post(a.url, "/tokenize", {"content": t, "add_special": False}, 600)["tokens"])
    props = Y.get(a.url, "/props")
    out = {"gen": GEN, "label": a.label, "url": a.url, "tokens": a.tokens, "questions": a.questions, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "model": props.get("model_path", ""), "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx", ""), "build": props.get("build_info", ""), "seeds": []}
    for seed in [int(x) for x in a.seeds.split(",")]:
        text, qs = make(seed, a.tokens, a.questions, tok)
        body = {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"enable_thinking": False}}
        prompt = Y.post(a.url, "/apply-template", body)["prompt"]
        psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()          # the rendered prompt: two compared runs must have sent the same one
        t0 = time.time()
        r = Y.post(a.url, "/completion", {"prompt": prompt, "n_predict": 800, "temperature": 0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
                                          "seed": 1, "cache_prompt": False, "return_tokens": True}, a.timeout)
        ans = parse(r.get("content", ""), len(qs))
        sc = score(qs, ans)
        toks = r.get("tokens") or []
        rec = {"seed": seed, "prompt_sha256": psha, "prompt_tokens": (r.get("timings") or {}).get("prompt_n") or r.get("tokens_evaluated"), "wall_s": round(time.time() - t0, 1),
               "timings": r.get("timings"), "content": r.get("content", ""), "answers": {str(k): v for k, v in ans.items()}, "score": sc,
               "correct": sum(1 for x in sc if x), "missing": sum(1 for x in sc if x is None), "loop": bool(toks) and Y.has_loop(toks),
               "questions": qs}
        out["seeds"].append(rec)
        print(f"{a.label} seed {seed}: {rec['correct']}/{len(qs)} correct, {rec['missing']} missing, prompt {rec['prompt_tokens']} tokens, {rec['wall_s']} s", flush=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0


SAME_KEYS = ("gen", "tokens", "questions", "model", "build", "n_ctx")      # what two compared runs must share; missing or empty in either = MISMATCH (critic b16e4ae9)


def compare(ref, arms):
    """-> (lines, verdicts {label: 'PASS' | 'FAIL' | 'WEAK' | 'MISMATCH'}) by the BAR in the module docstring; ref is the q8_0/q8_0 run."""
    labels = [arm["label"] for arm in arms]
    dup = sorted({x for x in labels if labels.count(x) > 1})
    if dup:              # critic c355c01f: verdicts are per label, so a second arm of the same name hid the first one's FAIL
        raise ValueError("two arms have the same label: " + ", ".join(map(str, dup)) + "; give each run its own --label")
    lines, verdicts = [], {}
    rs = {s["seed"]: s for s in ref["seeds"]}
    lines.append(f"reference {ref['label']}: " + ", ".join(f"seed {s['seed']} {s['correct']}/{len(s['score'])}" for s in ref["seeds"]))
    weak_ref = [s["seed"] for s in ref["seeds"] if s["correct"] * 2 < len(s["score"])]
    if weak_ref:
        lines.append(f"WEAK REFERENCE: under half right on seed(s) {weak_ref}: the depth is too hard for the model there, no arm can PASS on it")
    for arm in arms:
        ok, weak, parts = True, False, []
        diff = [k for k in SAME_KEYS if ref.get(k) in (None, "") or arm.get(k) in (None, "") or ref.get(k) != arm.get(k)]
        if diff:
            verdicts[arm["label"]] = "MISMATCH"
            lines.append(f"{arm['label']}: MISMATCH: not the same test as the reference (" + ", ".join(
                f"{k} {ref.get(k) if ref.get(k) not in (None, '') else 'not recorded'!r} vs {arm.get(k) if arm.get(k) not in (None, '') else 'not recorded'!r}" for k in diff) + ")")
            continue
        mism = []
        for s in arm["seeds"]:
            r = rs.get(s["seed"])
            if r is None or r["questions"] != s["questions"]:
                parts.append(f"seed {s['seed']}: no matching reference (different questions)"); ok = False; continue
            if not r.get("prompt_sha256") or r.get("prompt_sha256") != s.get("prompt_sha256"):
                mism.append(f"seed {s['seed']}: the rendered prompt differs from the reference's (or was not recorded)"); continue
            pr, ps = r.get("prompt_tokens"), s.get("prompt_tokens")
            if pr and ps and abs(pr - ps) > 0.02 * max(pr, ps):
                mism.append(f"seed {s['seed']}: prompt sizes differ ({ps} vs ref {pr} tokens)"); continue
            n = len(s["score"])
            agree = sum(1 for i in range(n) if s["answers"].get(str(i + 1)) and s["answers"].get(str(i + 1)) == r["answers"].get(str(i + 1)))
            parts.append(f"seed {s['seed']} {s['correct']}/{n} (ref {r['correct']}), same answer as ref {agree}/{n}"
                         + (", LOOP" if s["loop"] else "") + (f", {s['missing']} missing" if s["missing"] else ""))
            if s["correct"] < r["correct"] - 1 or s["loop"] or s["missing"] > r["missing"] or s["missing"] >= n:
                ok = False
            if r["correct"] * 2 < len(r["score"]):
                weak = True
        missing_seeds = set(rs) - {s["seed"] for s in arm["seeds"]}
        if missing_seeds:
            parts.append(f"seeds not run: {sorted(missing_seeds)}"); ok = False
        if mism:              # the docstring's MISMATCH: not the same test (critic b16e4ae9: a prompt-size difference gave FAIL)
            verdicts[arm["label"]] = "MISMATCH"
            lines.append(f"{arm['label']}: MISMATCH: " + "; ".join(mism + parts)); continue
        verdicts[arm["label"]] = "FAIL" if not ok else "WEAK" if weak else "PASS"
        lines.append(f"{arm['label']}: {verdicts[arm['label']]}: " + "; ".join(parts))
    return lines, verdicts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--url", required=True); r.add_argument("--out", required=True); r.add_argument("--label", required=True)
    r.add_argument("--tokens", type=int, default=65536); r.add_argument("--seeds", default="1,2,3"); r.add_argument("--questions", type=int, default=24); r.add_argument("--timeout", type=int, default=7200)
    c = sp.add_parser("compare"); c.add_argument("ref"); c.add_argument("arms", nargs="+")
    s = sp.add_parser("show"); s.add_argument("--seed", type=int, default=1); s.add_argument("--tokens", type=int, default=4096); s.add_argument("--questions", type=int, default=24)
    a = p.parse_args()
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "compare":
        load = lambda f: json.load(open(f, encoding="utf-8-sig"))
        arms = [load(x) for x in a.arms]
        try:
            lines, verdicts = compare(load(a.ref), arms)
        except ValueError as ex:
            print(f"depth_facts compare: {ex}"); return 2
        print("\n".join(lines))
        per_arm = [verdicts.get(arm["label"]) for arm in arms]            # one verdict per arm given, in order
        return 0 if per_arm and all(v == "PASS" for v in per_arm) else 1   # a script can act on the exit code: 0 only when every arm passed
    text, qs = make(a.seed, a.tokens, a.questions)
    print(text); print(json.dumps(qs, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
