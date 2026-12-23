#!/usr/bin/env python3
"""LAUNCHER-1646 (owner 12-23 E-293), the never-slower floor: every golden launch plan (tests/launch_plan_test.py, both fake machines, the synthetic MoE header) is planned
twice, as our default and as its stock twin (the same options plus --stock, the way bench-report plans its stock arm), and the two commands are compared HERE, not by
the launcher's own verdict:
  - never more expert layers on the CPU (--n-cpu-moe) than the stock twin;
  - never a bigger -ub than the stock twin, unless the plan names a measured win (FLOOR_UB_WINS);
  - never a smaller KV type than the stock twin, unless the plan says why (you asked for it, or the context only fits that way);
  - the plan prints its "floor:" line, and the default never answers with plain llama.cpp where the old rule did (no engine switch to stock by the floor).
Cases where the floor does not apply by design are listed (your own layers / -ub / KV flags count per setting; --stock, --exact, --no-floor, no GPU, --multi-gpu, and
the modes with their own placement: --fast, --hybrid, --gpu-cache).
The same check on the old rule (--no-floor) must find plans below the floor: shown by the test (it fails there, as the row asks).
Then the Qwen3.6-35B-A3B UD-IQ3_XXS header twin (tests/twin35b.py) on a 16 GB card at 64k: never more CPU expert layers than its stock twin, and at most 4 where the card has the room (LAUNCHER-1236 / 1323 records: about 3 ran fastest).
CPU only, no model weights, no GPU, no llama-server.   python3 tests/floor_test.py [-v]"""
import json, os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "bin"), os.path.join(HERE, "planner")]
import launch_plan_test as lpt   # noqa: E402  (fakes every outside fact of the launcher)
from twin35b import make_twin    # noqa: E402

VERBOSE = "-v" in sys.argv
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def num(cmd, *flags):
    for i, x in enumerate(cmd):
        if x in flags and i + 1 < len(cmd) and re.fullmatch(r"[0-9]+", cmd[i + 1]):
            return int(cmd[i + 1])
    return None


def kv(cmd):
    def one(*f):
        for i, x in enumerate(cmd):
            if x in f and i + 1 < len(cmd):
                return cmd[i + 1]
        return "f16"
    return one("-ctk", "--cache-type-k"), one("-ctv", "--cache-type-v")


KV_BITS = {"f32": 32, "f16": 16, "bf16": 16, "q8_0": 8, "q5_1": 5, "q5_0": 5, "q4_1": 4, "q4_0": 4, "iq4_nl": 4}
USER_N = ("--n-cpu-moe", "-ncmoe", "-ot", "--override-tensor", "--cpu-moe", "-cmoe")
NOT_APPLIED = ("--stock", "--exact", "--no-floor", "--multi-gpu", "--fast", "--hybrid", "--gpu-cache", "--cpu-only")


def plan_json(machine, opts, extra, model, tmp):
    r = lpt.run_case(machine, opts, extra, model, tmp, flag="--plan-json")
    if r["rc"] not in (0, None):
        return None, r
    try:
        return json.loads(r["stdout"]), r
    except ValueError:
        return None, r


def twin_opts(opts):
    out = []
    for o in opts:
        if o in ("--always-plugin", "--no-floor"):
            continue
        out.append(o)
    return out + ["--stock"]


def floor_violations(p, s, opts, extra):
    """Independent of the launcher's floor code: the rules of the row, applied to the two finished commands."""
    c, cs = [str(x) for x in p["argv"]], [str(x) for x in s["argv"]]
    text = "\n".join(t for t, _ in p["notes"])
    bad = []
    user_n = any(o in ("--n-cpu-moe",) for o in opts) or any(x in USER_N for x in extra)
    user_ub = "--ub" in opts or any(x in ("-ub", "--ubatch-size") for x in extra)
    user_kv = any(x in ("-ctk", "-ctv", "--cache-type-k", "--cache-type-v") for x in extra)
    n, ns = num(c, "--n-cpu-moe", "-ncmoe"), num(cs, "--n-cpu-moe", "-ncmoe")
    if not user_n and n is not None and ns is not None and n > ns and "inside its measured win" not in text:
        bad.append(f"--n-cpu-moe {n} > stock {ns}")
    ub, ubs = num(c, "-ub", "--ubatch-size") or 512, num(cs, "-ub", "--ubatch-size") or 512
    if not user_ub and ub > ubs and "by a measured win" not in text:
        bad.append(f"-ub {ub} > stock {ubs} with no measured win named")
    k, ks = kv(c), kv(cs)
    if not user_kv and (KV_BITS.get(k[0], 16) < KV_BITS.get(ks[0], 16) or KV_BITS.get(k[1], 16) < KV_BITS.get(ks[1], 16)) \
            and not re.search(r"only fits|you asked|does not fit the GPU at all|the smaller spill", text):
        bad.append(f"KV {k} smaller than stock {ks} with no reason said")
    return bad, (n, ub, k[0]), (ns, ubs, ks[0])


def golden_sweep(model, tmp, no_floor):
    """-> (checked, violations {case: [..]}, missing floor lines, table rows)."""
    checked, viol, missing, rows = 0, {}, [], []
    for mname in ("linux", "win"):
        for cname, opts, extra in lpt.CASES:
            opts = [o for o in opts if o != "@oldplugin"]
            if any(o in NOT_APPLIED or o.startswith("--fast") for o in opts) or ("--vram" in opts and opts[opts.index("--vram") + 1] == "0"):
                continue
            o2 = opts + (["--no-floor"] if no_floor else [])
            p, r = plan_json(mname, o2, extra, model, tmp)
            s, rs = plan_json(mname, twin_opts(opts), extra, model, tmp)
            if p is None or s is None:
                rows.append((f"{mname}/{cname}", "refused", "", ""))
                continue
            checked += 1
            bad, mine, theirs = floor_violations(p, s, opts, extra)
            if bad:
                viol[f"{mname}/{cname}"] = bad
            if not no_floor and not any(t.startswith("moe-cache: floor:") for t, _ in p["notes"]):
                missing.append(f"{mname}/{cname}")
            rows.append((f"{mname}/{cname}", mine, theirs, "; ".join(bad) or "ok"))
    return checked, viol, missing, rows


def make_looped_model(path, n_layers=24, n_expert=128, ne0=2048, ne1=1536):
    """An Inkling-2-Mini-like looped MoE header (arch inkling2_loop, layers 6..18 looped x3), sparse, no data: lpt.make_synthetic_model's writer with the loop keys."""
    import struct
    def string(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off))
        off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [ne0, 32000], 1, ne0 * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_norm.weight", [ne0], 0, ne0 * 4)
        add(f"blk.{l}.attn_q.weight", [ne0, ne0], 12, ne0 // 256 * 144 * ne0)
        add(f"blk.{l}.ffn_gate_inp.weight", [ne0, n_expert], 0, ne0 * n_expert * 4)
        for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            add(f"blk.{l}.{nm}.weight", [ne0, ne1, n_expert], 12, ne0 // 256 * 144 * ne1 * n_expert)
    A = "inkling2_loop"
    u32 = lambda v: struct.pack("<I", v)
    kv = [("general.architecture", 8, string(A)), ("general.name", 8, string("synthetic-looped")), (f"{A}.block_count", 4, u32(n_layers)),
          (f"{A}.expert_count", 4, u32(n_expert)), (f"{A}.expert_used_count", 4, u32(8)), (f"{A}.context_length", 4, u32(131072)),
          (f"{A}.embedding_length", 4, u32(ne0)), (f"{A}.attention.head_count", 4, u32(24)), (f"{A}.attention.head_count_kv", 4, u32(4)),
          (f"{A}.loop.start", 4, u32(6)), (f"{A}.loop.end", 4, u32(18)), (f"{A}.loop.count", 4, u32(3))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    import sparsefile
    with open(path, "wb") as f:
        f.write(head)
        sparsefile.truncate(f, len(head) + off)


def engine_margin_test(tmpd):
    """ENGINE-1644: the fits-in-RAM answer (stock or plugin) does not flip when the free memory swings by less than the margin around the line."""
    mc = lpt.mc
    saved, saved_cap = mc.CACHE_DIR, mc.mem_cap
    mc.CACHE_DIR = os.path.join(tmpd, "engine-cache")
    mc.mem_cap = lambda: None          # the band logic on the live figure; the cap case below
    cap_case = True
    try:
        size, line = 10e9, 10e9 + mc.STOCK_HEADROOM
        far_fit = mc.fits_ram_stable("/m/x.gguf", size, line + 3e9)
        swings = [mc.fits_ram_stable("/m/x.gguf", size, line + d) for d in (-0.4e9, 0.3e9, -0.1e9, 0.9e9, -1.2e9, 1.2e9)]
        check(far_fit and all(swings), f"ENGINE-1644: after a clear fit, free-memory swings of up to 1.2 GB around the line keep 'fits' (answers {swings})")
        far_no = mc.fits_ram_stable("/m/x.gguf", size, line - 3e9)
        swings = [mc.fits_ram_stable("/m/x.gguf", size, line + d) for d in (0.4e9, -0.3e9, 1.2e9)]
        check(not far_no and not any(swings), f"ENGINE-1644: after a clear no-fit, the same swings keep 'does not fit' (answers {swings})")
        fresh = [mc.fits_ram_stable("/m/y.gguf", size, line + d) for d in (0.5e9, -0.5e9, 0.2e9)]
        check(not any(fresh), "ENGINE-1644: nothing stored and inside the band: always 'does not fit' (one answer, never a flip)")
        check(mc.fits_ram_stable("/m/y.gguf", size, line + 0.5e9, ram_gb="12") is True, "ENGINE-1644: your --ram is a fixed figure: the plain test")
        mc.mem_cap = lambda: 28 * 2**30
        swings = [mc.fits_ram_stable("/m/z.gguf", size, line + d) for d in (-9e9, -0.4e9, 3e9)]
        check(len(set(swings)) == 1 and swings[0] is True, f"ENGINE-1644: with a known memory cap the live free figure (flushed file cache, open apps) does not move the answer ({swings})")
    finally:
        mc.CACHE_DIR, mc.mem_cap = saved, saved_cap


def main():
    tmpd = tempfile.mkdtemp(prefix="floor-test-")
    model = os.path.join(tmpd, "synthetic-moe.gguf")
    lpt.make_synthetic_model(model)
    with tempfile.TemporaryDirectory() as tmp:
        print("old rule (--no-floor): the same check must find plans below plain llama.cpp's")
        n_old, v_old, _, rows_old = golden_sweep(model, tmp, no_floor=True)
        for k, b in sorted(v_old.items()):
            print(f"       below the floor on the old rule: {k}: {'; '.join(b)}")
        check(n_old > 20 and len(v_old) > 0, f"old rule: {len(v_old)} of {n_old} golden plans are below the floor (the test fails there)")
        print("new rule (default): every golden plan at or above its stock twin")
        n_new, v_new, missing, rows = golden_sweep(model, tmp, no_floor=False)
        for k, b in sorted(v_new.items()):
            print(f"       below the floor: {k}: {'; '.join(b)}")
        check(n_new == n_old and not v_new, f"new rule: {n_new - len(v_new)} of {n_new} golden plans pass the floor")
        check(not missing, "every checked plan prints its floor line" + (f" (missing: {', '.join(missing)})" if missing else ""))
        if VERBOSE:
            old = {r[0]: r for r in rows_old}
            for r in rows:
                print(f"       {r[0]:34} old {old.get(r[0], ('', '-'))[1]}  new {r[1]}  stock {r[2]}  {r[3]}")
        # --no-floor and --exact print / change nothing of the floor
        p, _ = plan_json("linux", ["--ram", "12", "--exact"], [], model, tmp)
        check(p is not None and not any("floor" in t for t, _ in p["notes"]), "--exact: no floor line, plan unchanged by the floor")
        p, _ = plan_json("linux", ["--ram", "12", "--no-floor"], [], model, tmp)
        check(p is not None and any(t.startswith("moe-cache: floor: off (--no-floor)") for t, _ in p["notes"]), "--no-floor: the plan says the floor is off")
        # no default falls back to stock as the answer: the plugin keeps running where the floor took llama.cpp's placement
        p, _ = plan_json("linux", ["--ram", "12"], [], model, tmp)
        check(p is not None and p["engine"] == "plugin" and (p.get("floor") or {}).get("adopted"), "a plan below the floor takes llama.cpp's placement and keeps the plugin (engine plugin)")

        # Qwen3.6-35B-A3B UD-IQ3_XXS on a 16 GB card at 64k: about 3 CPU expert layers (LAUNCHER-1236: ncmoe 2 104.3 vs 6 92.5 decode, PC 11-20, forecast;
        # bw_levers.md: 100.8 at ncmoe 3); the rule tested is the general one: never more CPU layers than the stock twin
        twin = os.path.join(tmpd, "Qwen3.6-35B-A3B-twin.gguf")
        make_twin(twin)
        lpt.MACHINES["linux16"] = dict(lpt.MACHINES["linux"], listing="Available devices:\n  CUDA0: NVIDIA GeForce RTX 5080 (16303 MiB, 15400 MiB free)\n",
                                       free_vram=15400 * 2**20, total_vram=16303 * 2**20)
        lpt.MACHINES["pc16"] = dict(lpt.MACHINES["win"], others_mib=1000)          # the 16 GB RX 9070 XT with the desktop holding about 1 GiB
        def build(tmp=tmp):
            lpt.mc._LS_BUILD[os.path.join(tmp, "llama-server")] = 13565          # the release's llama.cpp build: the shape's measured stock row applies (LAUNCHER-1323)
        for mname, ram, target in (("pc16", "12", True), ("pc16", "28", True), ("linux16", "12", True), ("linux16", "28", True), ("win", "12", False)):
            got = {}
            for arm, more in (("ours", []), ("stock", ["--stock"]), ("old", ["--no-floor"])):
                p, _ = plan_json(mname, ["--ram", ram, "--ctx", "65536"] + more, [], twin, tmp) if mname == "linux16" else \
                    (lambda r: (json.loads(r["stdout"]) if r["rc"] in (0, None) else None, r))(lpt.run_case(mname, ["--ram", ram, "--ctx", "65536"] + more, [], twin, tmp, flag="--plan-json", call=build))
                lpt.mc._LS_BUILD.clear()
                got[arm] = (num([str(x) for x in p["argv"]], "--n-cpu-moe"), p["engine"]) if p else (None, None)
            n, ns, no = got["ours"][0], got["stock"][0], got["old"][0]
            ok = n is not None and ns is not None and n <= ns and got["ours"][1] == "plugin" and (not target or n <= 4)
            check(ok, f"Qwen3.6-35B-A3B twin, 16 GB card ({mname}), 64k, --ram {ram}: {n} CPU expert layers (stock twin {ns}, old rule {no}, engine {got['ours'][1]}"
                  + ("; target about 3)" if target else "; desktop holds 1.3 GiB: the floor holds, the room itself is smaller)"))
        # Inkling 2 Mini-like looped model, 64k, 16 GB PC (main 12-23 from the PC records, one run each, forecast: stock with 9 CPU expert layers 242-261 prompt / 36.5-38.7 decode,
        # all 24 on the CPU 84.7-85.4 / 17.9-18.4): the default runs the plugin (not plain llama-server) and never puts more expert layers on the CPU than the stock twin
        loopm = os.path.join(tmpd, "Inkling-2-Mini-twin.gguf")
        make_looped_model(loopm)
        for ram in ("12", "28"):
            got = {}
            for arm, more in (("ours", []), ("stock", ["--stock"]), ("old", ["--no-floor"])):
                r = lpt.run_case("pc16", ["--ram", ram, "--ctx", "65536"] + more, [], loopm, tmp, flag="--plan-json", call=build)
                lpt.mc._LS_BUILD.clear()
                p = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
                got[arm] = (lpt.mc.floor_facts(type("P", (), {"cmd": [str(x) for x in p["argv"]]})())[0], p["engine"]) if p else (None, None)
            n, ns = got["ours"][0], got["stock"][0]
            check(n is not None and ns is not None and n <= ns and got["ours"][1] == "plugin",
                  f"Inkling-like looped model, 16 GB PC, 64k, --ram {ram}: engine {got['ours'][1]}, {n} CPU expert layers (stock twin {ns}; old rule {got['old'][0]}, engine {got['old'][1]})")
        lpt.MACHINES.pop("pc16", None)
        lpt.MACHINES.pop("linux16", None)
    engine_margin_test(tmpd)
    print(("floor_test: all passed" if not fails else f"floor_test: {len(fails)} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        import shutil
        for d in lpt._OWN_TMP:
            shutil.rmtree(d, ignore_errors=True)
    sys.exit(rc)
