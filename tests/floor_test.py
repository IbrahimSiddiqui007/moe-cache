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
def headroom_min_mib():
    """mchead::MIN in src/mc_headroom.h (the plugin's smallest block headroom), in MiB: the planner's BLOCK_HEADROOM_MIN_MIB must be the same number."""
    m = re.search(r"constexpr size_t MIN = \(size_t\) (\d+) << 20;", open(os.path.join(HERE, "src", "mc_headroom.h")).read())
    return int(m.group(1)) if m else None


HEADROOM_MIN = headroom_min_mib() or 128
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


def block_room(p):
    """LAUNCHER-1728 fix 1: the CPU layers the plan kept above llama.cpp's for its long-prompt block's room, from its floor line ("the long-prompt block's room (N layers");
    0 when the line does not say so (the floor took llama.cpp's placement, the block is off, the old rule). Not a plan key: the launch-plan contract stays v1."""
    m = re.search(r"the long-prompt block's room \((\d+) layers", "\n".join(t for t, _ in (p or {}).get("notes") or []))
    return int(m.group(1)) if m else 0


def floor_violations(p, s, opts, extra):
    """Independent of the launcher's floor code: the rules of the row, applied to the two finished commands."""
    c, cs = [str(x) for x in p["argv"]], [str(x) for x in s["argv"]]
    text = "\n".join(t for t, _ in p["notes"])
    bad = []
    user_n = any(o in ("--n-cpu-moe",) for o in opts) or any(x in USER_N for x in extra)
    user_ub = "--ub" in opts or any(x in ("-ub", "--ubatch-size") for x in extra)
    user_kv = any(x in ("-ctk", "-ctv", "--cache-type-k", "--cache-type-v") for x in extra)
    n, ns = num(c, "--n-cpu-moe", "-ncmoe"), num(cs, "--n-cpu-moe", "-ncmoe")
    # LAUNCHER-1728 fix 1: a plugin plan whose long-prompt block runs keeps the layers its reserve costs (block_room: the floor line's count, from tune), no more; the stock engine,
    # a block the floor turned off and every other plan keep the old rule (critic plan review F9)
    fl = p.get("floor") or {}
    tol = block_room(p) if p.get("engine") == "plugin" and not fl.get("block_off") else 0
    if not user_n and n is not None and ns is not None and n > ns + tol:
        bad.append(f"--n-cpu-moe {n} > stock {ns}" + (f" + the block's {tol} layers" if tol else ""))
    if tol and n is not None and ns is not None and n > ns and "the long-prompt block's room" not in text:
        bad.append("kept CPU layers for the block's room but the floor line does not say so")
    ub, ubs = num(c, "-ub", "--ubatch-size") or 512, num(cs, "-ub", "--ubatch-size") or 512
    if not user_ub and ub > ubs:          # critic d76e9601 B4: no measured win exempts a bigger -ub until a run against the twin's placement backs it
        bad.append(f"-ub {ub} > stock {ubs}")
    # critic d76e9601 B1: a block cap under the plugin's headroom is a block that never runs on the GPU; a block the floor switched off is said in the floor line
    env = dict((k, v) for k, v in p.get("env") or [])
    cap = env.get("MOE_CACHE_GPU_BLOCK_CAP_MIB")
    if cap is not None and int(cap) < HEADROOM_MIN:
        bad.append(f"block cap {cap} MiB under the plugin's {HEADROOM_MIN} MiB headroom")
    # LAUNCHER-1728: under the floor a block cap is at least the share of the block's full room where it pays, else the block is off
    blk = next((r.get("value") for r in (p.get("inputs") or []) if isinstance(r, dict) and r.get("setting") == "long_prompt_block_mib"), None)
    if cap is not None and blk and (p.get("floor") or {}) and not (p.get("floor") or {}).get("block_off") and int(cap) < int(gguf_plan.floor_block_pays_share() * float(blk)):
        bad.append(f"block cap {cap} MiB under {gguf_plan.floor_block_pays_share():.0%} of the block's {blk} MiB room (LAUNCHER-1728)")
    if (p.get("floor") or {}).get("block_off") and not (env.get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and "long-prompt GPU block off" in text):
        bad.append("the floor switched the block off but the env or the floor line does not show it")
    k, ks = kv(c), kv(cs)
    if not user_kv and (KV_BITS.get(k[0], 16) < KV_BITS.get(ks[0], 16) or KV_BITS.get(k[1], 16) < KV_BITS.get(ks[1], 16)) \
            and not re.search(r"only fits|you asked|does not fit the GPU at all|the smaller spill", text):
        bad.append(f"KV {k} smaller than stock {ks} with no reason said")
    return bad, (n, ub, k[0]), (ns, ubs, ks[0])


def golden_sweep(model, tmp, no_floor):
    """-> (checked, violations {case: [..]}, missing floor lines, table rows)."""
    checked, viol, missing, rows = 0, {}, [], []
    golden_sweep.not_met = []
    for mname in ("linux", "win"):
        for cname, opts, extra in lpt.CASES:
            if any(o in NOT_APPLIED or o.startswith("--fast") for o in opts) or ("--preset" in opts and opts[opts.index("--preset") + 1] == "exact") or ("--vram" in opts and opts[opts.index("--vram") + 1] == "0"):
                continue
            o2 = opts + (["--no-floor"] if no_floor else [])
            p, r = plan_json(mname, o2, extra, model, tmp)
            s, rs = plan_json(mname, twin_opts([o for o in opts if o != "@oldplugin"]), extra, model, tmp)
            if p is None or s is None:
                rows.append((f"{mname}/{cname}", "refused", "", ""))
                continue
            checked += 1
            bad, mine, theirs = floor_violations(p, s, opts, extra)
            said = [t for t, _ in p["notes"] if t.startswith("njae: floor: NOT MET") and "could not be taken:" in t]
            if bad and said and not no_floor and not any("block" in b for b in bad):
                golden_sweep.not_met.append(f"{mname}/{cname}")           # below the twin, and the plan says so with the reason (NOT MET is a case, not a pass)
            elif bad:
                viol[f"{mname}/{cname}"] = bad
            if not no_floor and not any(t.startswith("njae: floor:") for t, _ in p["notes"]):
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


def kv_rule_test():
    """critic d76e9601 N3: a KV type at least as big as the twin's on K and V is not 'smaller'; a smaller one needs a reason."""
    mc = lpt.mc
    class A:
        pass
    check(mc._floor_kv_why(A(), ("f16", "f16"), ("q8_0", "q8_0"), []) == "same", "N3: ours f16 against a twin on q8_0 is not called smaller")
    check(mc._floor_kv_why(A(), ("q8_0", "f16"), ("q8_0", "q8_0"), []) == "same", "N3: q8_0/f16 against q8_0/q8_0: as big on both, not smaller")
    check(mc._floor_kv_why(A(), ("q8_0", "q8_0"), ("f16", "f16"), []) is None, "N3: ours q8_0 against a twin on f16 with no reason: smaller, flagged")


def ub_win_scope_test():
    """LAUNCHER-1792, critic d1ffd762 F2: the lp_kv win backs -ub 4096 on a long-prompt plan of a model bigger than its RAM budget (Qwen4-35B-A3B,
    Flash-Next), never on the Qwen3.6-35B-A3B shape (lp_shape35, which also sets lp_kv): that shape failed the short-turn bar of 12-26."""
    mc = lpt.mc
    class A:
        pass
    q4 = A(); q4.lp_kv = True; q4.lp_shape35 = False
    q36 = A(); q36.lp_kv = True; q36.lp_shape35 = True
    none = A()
    e = mc.floor_ub_win(q4, 4096)
    check(e is not None and e[0] == "lp_kv", "F2: a long-prompt plan with lp_kv only (the Qwen4-35B-A3B shape) takes the lp_kv win at -ub 4096")
    check(mc.floor_ub_win(q4, 2048) is None, "F2: the win backs -ub 4096 only")
    check(mc.floor_ub_win(q36, 4096) is None, "F2: the Qwen3.6-35B-A3B shape (lp_shape35 + lp_kv) does not take the lp_kv win")
    check(mc.floor_ub_win(none, 4096) is None, "F2: a plan without a win flag takes no win")


def layer_offset_test():
    """LAUNCHER-1792 follow-up (n1227fnmid): on the Flash-Next shape, a floor-met plan at -ub 4096 under the lp_kv win is made again at llama.cpp's CPU layers + 3
    (45 where the twin keeps 42), the way the measured run was planned; not with your own layers, not past the win's margin, not on another shape, and the first
    plan stays when the re-plan does not hold the -ub or the floor."""
    mc = lpt.mc
    FN = mc.FLOOR_UB_LAYER_OFFSET[0][0]
    class P:
        def __init__(self, n, ub, a=None): self.cmd = ["llama-server", "--n-cpu-moe", str(n), "-ub", str(ub)]; self.a = a
    class A:
        pass
    saved = (mc.floor_model_shape, mc._loop_switch_plan)
    # LAUNCHER-2050 (critic 66e13f10 N1): a give-back plan can keep fewer GPU expert layers than the stock twin (the plugin's room is smaller even without the block);
    # then ours = twin + that deficit + the given-back layers, more than the block's own layers, so the floor refuses it and pins llama.cpp's count, as before;
    # a give-back within the block's layers passes
    class PG(P):
        def __init__(self, n, ub, a=None, back=1):
            super().__init__(n, ub, a); self.engine = "plugin"; self.tuned = {"floor_give_back": back}
    ag = A(); ag.lp_kv = False; ag.lp_shape35 = False; ag.model = "m"; ag.n_cpu_moe = None; ag.exact = False; ag.ub = "auto"
    vd = mc._floor_compare(ag, [], PG(23, 2048, ag), P(20, 2048))
    check(not vd["ok"] and vd["pin"].get("ncmoe") == 20, f"LAUNCHER-2050 N1: a give-back of 1 on top of a 2-layer deficit (23 CPU layers, twin 20) is pinned to the twin's 20 ({vd['pin']})")
    vg = mc._floor_compare(ag, [], PG(21, 2048, ag), P(20, 2048))
    check("ncmoe" not in vg["pin"], f"LAUNCHER-2050 N1: a give-back of 1 alone (21 CPU layers, twin 20) passes the floor ({vg['pin']})")
    calls = []
    def switch(a, extra, argv, machine, notes, quiet, ub=4096):
        calls.append(a.n_cpu_moe)
        assert isinstance(a.n_cpu_moe, str), "a.n_cpu_moe must be a string, as argparse gives it"
        return P(a.n_cpu_moe, switch.ub, a)
    switch.ub = 4096
    try:
        def run(shape, n_o=44, n_s=42, user=None, extra=None, ub_t=4096):
            mc.floor_model_shape = lambda pa: shape
            switch.ub = ub_t
            a = A(); a.lp_kv = True; a.lp_shape35 = False; a.model = "m"; a.n_cpu_moe = user; a.exact = False; a.ub = "auto"
            a0 = A(); a0.__dict__.update(a.__dict__)
            x0 = list(extra or [])
            plan, twin = P(n_o, 4096, a), P(n_s, 2048)
            v = mc._floor_compare(a0, x0, plan, twin)
            return mc._floor_offset_plan(a, a0, x0, list(x0), [], None, plan, v, twin), a
        mc._loop_switch_plan = switch
        got, a = run(FN)
        check(got is not None and got[1]["ours"][0] == 45 and got[1]["ours"][1] == 4096 and got[1]["ok"], "Flash-Next shape: 44 -> 45 CPU layers at -ub 4096 (twin 42 + 3)")
        check(got is not None and any("measured win at -ub 4096 for this model shape" in n for n in got[1]["notes"]), "the floor line says the measured layer offset")
        got, a = run(("qwen4exp", 41, 2048, 256, 8))
        check(got is None, "another shape (Qwen4-35B-A3B): no offset")
        got, a = run(FN, n_o=45)
        check(got is None, "already at 45: no re-plan")
        got, a = run(FN, n_o=46, n_s=42)
        check(got is None, "more layers than the target: no re-plan (the floor's own rules hold)")
        got, a = run(FN, user=44)
        check(isinstance(got, str) and "are set" in got, "your own --n-cpu-moe: no offset, said")
        got, a = run(FN, extra=["--n-cpu-moe", "44"])
        check(isinstance(got, str) and "are set" in got, "your --n-cpu-moe after --: no offset, said")
        for x in (["-ot", "blk.0.ffn_up_exps=CPU"], ["-ncmoe", "44"], ["--cpu-moe"]):
            got, a = run(FN, extra=x)
            check(isinstance(got, str) and "are set" in got, f"your {x[0]} after --: no offset, said")
        got, a = run(FN, ub_t=2048)
        check(isinstance(got, str) and "-ub 2048" in got and a.n_cpu_moe is None, "a re-plan that loses -ub 4096 is dropped, said, and the options are restored")
    finally:
        mc.floor_model_shape, mc._loop_switch_plan = saved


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
        # critic d76e9601 B3: the memory the server may use (a cgroup limit, or the RAM available now) bounds the answer, whatever the cap of the machine says
        big, allowed = 18.4e9, 8e9
        check(mc.fits_ram_stable("/m/big.gguf", big, allowed, cap=56 * 2**30) is False,
              "B3: an 18.4 GB model with 8 GB allowed (cgroup limit or available RAM) and a 56 GiB machine cap: does not fit (the cap never raises the figure)")
        bigf = os.path.join(tmpd, "big-18g.gguf")
        with open(bigf, "wb") as f:
            f.truncate(int(big))                    # sparse: the size is all decide() reads
        class M8:
            def mem_for_server(self, ram_gb): return allowed
            def mem_cap(self): return 56 * 2**30
        st, sz, av = mc.decide(bigf, machine=M8())
        check(st is False and av == allowed, f"B3: decide(), 18.4 GB model, 8 GB the server may use, 56 GiB cap: the plugin, not stock (stock {st}, {av / 1e9:.1f} GB read)")
        swings = [mc.fits_ram_stable("/m/z.gguf", size, line + d, cap=28 * 2**30) for d in (3e9, -0.4e9, 1.2e9, -1.2e9)]
        check(all(swings), f"ENGINE-1644: with a cap, a flush-sized swing (up to 1.2 GB) around the line keeps the stored 'fits' ({swings})")
        check(mc.fits_ram_stable("/m/z.gguf", size, line - 3e9, cap=28 * 2**30) is False, "ENGINE-1644: RAM held by other programs (3 GB under the line) says 'does not fit', cap or not")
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
        nm = golden_sweep.not_met
        check(n_new == n_old and not v_new, f"new rule: {n_new - len(v_new) - len(nm)} of {n_new} golden plans pass the floor, {len(nm)} say NOT MET with the reason ({', '.join(nm)})")
        check(set(nm) == {f"{m}/old_plugin_{c}" for m in ("linux", "win") for c in ("8k", "64k")},
              f"the NOT MET plans are the old plugin builds (no block cap), and the sweep sees them ({nm})")
        import gguf_plan
        # LAUNCHER-1920 B: the floor turns the long-prompt block off only where this machine measured its compute buffer (no measured gpu_compute_mib row: the block
        # stays on, capped; the tune-level cases after the pinned block below). The launcher-level cases here exercise the block-off path, so the launcher's tune calls
        # (it reaches gguf_plan.tune, as the lost_cap wrapper below does) get a measured row carrying the table's own figures: every plan number stays as it was, only
        # the row's source becomes "measured".
        real_tune_1920 = gguf_plan.tune
        def measured_row():
            def tune_measured(path, ctx=8192, **kw):
                m = dict(kw.pop("measured", None) or {})
                bufs = {}
                for u in (512, 1024, 2048, 4096):
                    v = gguf_plan.compute_buffer_guess_mib(ctx, u)
                    if v is not None:
                        bufs[u] = {"compute_mib": v}
                m["buffers"] = bufs
                return real_tune_1920(path, ctx=ctx, **dict(kw, measured=m))
            gguf_plan.tune = tune_measured
        def with_measured_row(run):
            measured_row()
            try:
                return run()
            finally:
                gguf_plan.tune = real_tune_1920
        # critic b29399c1 R2: your MOE_CACHE_GPU_MIN_TOKENS stands under the headroom, with the cap and a WARNING (synthetic header, 8 GB Linux card, --ram 12, 4k)
        # these exercise the floor's trim path (a gap above the block's own layers): run with LAUNCHER-1728 fix 1 off, which keeps the trim for any gap
        def user_min(tmp=tmp):
            os.environ["MOE_CACHE_GPU_MIN_TOKENS"] = "32"
            os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
        r = with_measured_row(lambda: lpt.run_case("linux", ["--ram", "12", "--ctx", "4096"], [], model, tmp, flag="--plan-json", call=user_min))
        p2 = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
        env2 = dict((k, v) for k, v in (p2 or {}).get("env") or [])
        warned = any("WARNING: your NJAE_GPU_MIN_TOKENS=32 keeps the long-prompt GPU block on" in t for t, _ in (p2 or {}).get("notes") or [])
        check(p2 is not None and env2.get("MOE_CACHE_GPU_MIN_TOKENS") != "0" and warned and "MOE_CACHE_GPU_BLOCK_CAP_MIB" in env2,
              f"R2: your NJAE_GPU_MIN_TOKENS stays, the block gets the cap and a WARNING (cap {env2.get('MOE_CACHE_GPU_BLOCK_CAP_MIB')}, warned {warned})")
        # critic b55c0972 small items: your own MOE_CACHE_GPU_BLOCK_CAP_MIB stands and the warning says so; a blank MIN_TOKENS is unset (the floor may switch the block off, no warning)
        for extra_env, want in ((("MOE_CACHE_GPU_MIN_TOKENS", "32"), ("MOE_CACHE_GPU_BLOCK_CAP_MIB", "900")), "stands"), ((("MOE_CACHE_GPU_MIN_TOKENS", " "),), "blank"):
            def setenv(e=extra_env):
                os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
                for k, v in e:
                    os.environ[k] = v
            r = with_measured_row(lambda: lpt.run_case("linux", ["--ram", "12", "--ctx", "4096"], [], model, tmp, flag="--plan-json", call=setenv))
            p3 = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
            e3 = dict((k, v) for k, v in (p3 or {}).get("env") or [])
            warn = [t for t, _ in (p3 or {}).get("notes") or [] if "WARNING: your NJAE_GPU_MIN_TOKENS" in t]
            if want == "stands":
                check(p3 is not None and warn and "your njae_gpu_block_cap_mib=900 stands" in warn[0].lower() and "capped at 64" not in warn[0] and "MOE_CACHE_GPU_BLOCK_CAP_MIB" not in e3,
                      f"R2 text: your own block cap stands and the warning says so ({warn[0][-120:] if warn else 'no warning'})")
            else:
                check(p3 is not None and not warn and e3.get("MOE_CACHE_GPU_MIN_TOKENS") == "0",
                      f"a blank NJAE_GPU_MIN_TOKENS is unset: no warning, the floor switches the block off (MIN_TOKENS {e3.get('MOE_CACHE_GPU_MIN_TOKENS')!r}, warnings {len(warn)})")
        # critic b55c0972 S1: an -ot of yours (not an expert one, or an expert one) keeps the planner's block cap, at the stage's own inputs (the critic's probe: --n-cpu-moe 15 =
        # the planner's 15, cap 783 MiB); a looped plan's own -ot still counts, and yours on top of it does not change the answer
        bcs = lpt.mc.block_cap_stage
        t15 = {"n_cpu_moe": 15, "block_cap_mib": 783}
        for user in ([], ["-ot", "token_embd.weight=CPU"], ["--override-tensor", "token_embd.weight=CPU"], ["-ot", "blk\\.(0|1)\\.ffn_(gate|up|down)_exps\\.weight=CPU"]):
            out = dict(bcs([], t15, False, None, "15", False, list(user), list(user)))
            check(out.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") == "783", f"S1: --n-cpu-moe 15 with {' '.join(user)[:44] or 'no -ot'}: the planner's cap stays ({out.get('MOE_CACHE_GPU_BLOCK_CAP_MIB')})")
        own = ["-ot", "blk\\.(" + "|".join(str(i) for i in range(15)) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"]
        for user in ([], ["-ot", "token_embd.weight=CPU"]):
            out = dict(bcs([], t15, False, None, "0", False, list(user) + own, list(user)))
            check(out.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") == "783", f"S1: looped plan, its own -ot of 15 layers{' + yours' if user else ''}: the cap reaches the plugin ({out.get('MOE_CACHE_GPU_BLOCK_CAP_MIB')})")
        out = dict(bcs([], t15, False, None, "14", False, [], []))
        check("MOE_CACHE_GPU_BLOCK_CAP_MIB" not in out, "a stage that moved --n-cpu-moe off the planner's count still drops the cap (as before)")
        check(lpt.mc.BLOCK_HEADROOM_MIN_MIB_LAUNCHER == HEADROOM_MIN, "the launcher's copy of the block headroom is mchead::MIN too")
        for v, want in (("", gguf_plan.FLOOR_BLOCK_PAYS_SHARE), ("0", 0.0), ("0.25", 0.25), ("7", 1.0), ("-1", 0.0), ("nan", gguf_plan.FLOOR_BLOCK_PAYS_SHARE), ("x", gguf_plan.FLOOR_BLOCK_PAYS_SHARE)):
            os.environ["MOE_CACHE_FLOOR_BLOCK_SHARE"] = v
            check(gguf_plan.floor_block_pays_share() == want, f"LAUNCHER-1728: NJAE_FLOOR_BLOCK_SHARE={v!r} gives {want} ({gguf_plan.floor_block_pays_share()})")
        os.environ.pop("MOE_CACHE_FLOOR_BLOCK_SHARE", None)
        check(HEADROOM_MIN == gguf_plan.BLOCK_HEADROOM_MIN_MIB == 128, f"B1: the planner's block headroom ({gguf_plan.BLOCK_HEADROOM_MIN_MIB} MiB) is the plugin's mchead::MIN ({HEADROOM_MIN} MiB)")
        offs = [r for r in rows if r[3] == "ok"]
        def keeps_off():                  # B1 is the trim path too (fix 1 off; run_case clears MOE_CACHE_* before the call and restores after)
            os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
        r = with_measured_row(lambda: lpt.run_case("win", ["--ram", "12"], [], model, tmp, flag="--plan-json", call=keeps_off))
        p = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
        env = dict((k, v) for k, v in (p or {}).get("env") or [])
        check(p is not None and (p.get("floor") or {}).get("block_off") and env.get("MOE_CACHE_GPU_MIN_TOKENS") == "0" and "MOE_CACHE_GPU_BLOCK_CAP_MIB" not in env
              and any("long-prompt GPU block off" in t and "under the plugin's 128 MiB block headroom" in t for t, _ in p["notes"]),
              f"B1: a floor trim that leaves under 128 MiB (win, --ram 12) turns the block off and says so; no cap under the headroom (NJAE_GPU_MIN_TOKENS={env.get('MOE_CACHE_GPU_MIN_TOKENS')})")
        # LAUNCHER-1892 (rule 8, found by mtp-fit-1): a --n-cpu-moe of yours gets the same room check: pinned to the floor's own count, pinned to fewer CPU layers (less room),
        # pinned to many more (the full room: nothing changes), and your MOE_CACHE_GPU_MIN_TOKENS with a pin (the warning and the cap)
        n_floor = num(p["argv"], "--n-cpu-moe") if p else None
        def pinned(n, env_set=()):
            def call():
                os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
                for k_, v_ in env_set:
                    os.environ[k_] = v_
            rp = lpt.run_case("win", ["--ram", "12", "--n-cpu-moe", str(n)], [], model, tmp, flag="--plan-json", call=call)
            pp = json.loads(rp["stdout"]) if rp["rc"] in (0, None) else None
            return pp, dict((k_, v_) for k_, v_ in (pp or {}).get("env") or []), [t for t, _ in (pp or {}).get("notes") or []]
        check(n_floor is not None, f"LAUNCHER-1892: the floor plan's --n-cpu-moe is read ({n_floor})")
        if n_floor is not None:
            for n, what in ((int(n_floor), "pinned to the floor's own count"), (max(int(n_floor) - 2, 0), "pinned to 2 CPU layers fewer")):
                pp, ee, nn = pinned(n)
                check(pp is not None and num(pp["argv"], "--n-cpu-moe") == n and ee.get("MOE_CACHE_GPU_MIN_TOKENS") == "0"
                      and any(t.startswith("njae: long-prompt GPU block off:") and f"your --n-cpu-moe {n}" in t for t in nn),
                      f"LAUNCHER-1892: {what} (--n-cpu-moe {n}): your count stands, the block is off and one line says why (MIN_TOKENS {ee.get('MOE_CACHE_GPU_MIN_TOKENS')!r})")
            pp, ee, nn = pinned(int(n_floor), (("MOE_CACHE_GPU_MIN_TOKENS", "32"),))
            check(pp is not None and ee.get("MOE_CACHE_GPU_MIN_TOKENS") != "0" and "MOE_CACHE_GPU_BLOCK_CAP_MIB" in ee
                  and any("WARNING: your NJAE_GPU_MIN_TOKENS=32 keeps the long-prompt GPU block on" in t and f"your --n-cpu-moe {n_floor}" in t for t in nn),
                  f"LAUNCHER-1892: your NJAE_GPU_MIN_TOKENS with a pin stands, with the cap and the warning (cap {ee.get('MOE_CACHE_GPU_BLOCK_CAP_MIB')})")
            capped, off_rooms, caps = None, [], []
            for n in range(int(n_floor) - 1, int(n_floor) + 16):
                pp, ee, nn = pinned(n)
                for t in nn:
                    m_ = re.search(r"long-prompt GPU block off: .*? (\d+) MiB is left", t)
                    if m_:
                        off_rooms.append(int(m_.group(1)))
                line = next((t for t in nn if t.startswith("njae: long-prompt GPU block capped at ")), None)
                if line:
                    caps.append(int(ee.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") or 0))
                    capped = capped or (n, ee.get("MOE_CACHE_GPU_BLOCK_CAP_MIB"), ee.get("MOE_CACHE_GPU_MIN_TOKENS"), line)
            check(all(r < 128 for r in off_rooms) and all(c >= 128 for c in caps),
                  f"critic bcfaa275 F2: a pin's block goes off only under the 128 MiB headroom (not the floor's split share), else it is capped (off rooms {off_rooms}, caps {caps})")
            check(capped is not None and capped[1] and f"capped at {capped[1]} MiB" in capped[3] and capped[2] != "0",
                  f"LAUNCHER-1892: a pin with room between the off size and the block's full room caps the block there, with one line (--n-cpu-moe {capped and capped[0]}, cap {capped and capped[1]})")
            pp, ee, nn = pinned(0)
            check(pp is not None and ee.get("MOE_CACHE_GPU_MIN_TOKENS") == "0"
                  and "njae: long-prompt GPU block off: no CPU expert layers (your --n-cpu-moe 0), so it has nothing to work on" in nn,
                  "LAUNCHER-1892 (main 12-28): --n-cpu-moe 0: the block is off with a plain line (no CPU expert layers), not a warning")
            pp, ee, nn = pinned(999)
            check(pp is not None and "MOE_CACHE_GPU_BLOCK_CAP_MIB" not in ee and not any("long-prompt GPU block off:" in t or "long-prompt GPU block capped" in t for t in nn),
                  f"LAUNCHER-1892: every expert layer on the CPU (--n-cpu-moe 999) leaves the block its full room: no cap, no block line")
        # LAUNCHER-1920 B (rule 8, the first start), at the planner itself: with no measured gpu_compute_mib row the floor's re-plan keeps the long-prompt GPU block ON,
        # capped at its planned room (the table's buffer errs high, so the slack it leaves is understated; the plugin checks the free GPU memory before each block and runs
        # it on the CPU when there is not enough); with a measured row the old rule holds (the block is off under the headroom / the pays share). tune() the way the launcher
        # calls it on the synthetic header (plugin, no cache, the block-room cut at 8k): 8 GiB free plans 12 GPU layers, the floor's 14 leave 61 MiB of slack.
        fl = gguf_plan.tune(model, 8192, free=8 * 2**30, want_cache=False, floor_ncmoe=26)
        _blk = next(r for r in fl["inputs"] if r["setting"] == "long_prompt_block_mib")
        check(fl["ub"] == 2048 and fl["n_cpu_moe"] == 26 and not fl["floor_block_off"] and fl["floor_block_mib"] == 61
              and fl["block_cap_mib"] == _blk["value"],
              f"fresh machine (no recorded load): the floor keeps llama.cpp's 26 CPU expert layers (14 GPU), the block stays ON, capped at its planned room "
              f"(cap {fl['block_cap_mib']} = the block's {_blk['value']} MiB room, slack {fl['floor_block_mib']} MiB, block off {fl['floor_block_off']})")
        check(any(w.startswith("never-slower floor: kept 14 GPU expert layers as plain llama.cpp's own plan does; the compute buffer here is our table's, not measured on this machine "
                              "(for this model's shape it errs high in our records), "
                              f"so the long-prompt GPU block stays on, capped at {fl['block_cap_mib']} MiB: the plugin checks the free GPU memory before each block and runs it on the CPU when there is not enough")
                  for w in fl["why"]),
              "fresh machine: one why line says the compute buffer is the table's, not measured on this machine, and the block stays on capped")
        # LAUNCHER-2050 (rule 8): with a measured row the block is no longer switched off under the headroom: tune gives back the fewest GPU expert layers that leave it
        # its headroom (here 1: 27 CPU layers, stock 26) and keeps it capped at that slack; NJAE_FLOOR_KEEPS_BLOCK=0 keeps the old rule (llama.cpp's 26, the block off)
        fm = gguf_plan.tune(model, 8192, free=8 * 2**30, want_cache=False, floor_ncmoe=26, measured={"buffers": {2048: {"compute_mib": 990}}})
        check(fm["n_cpu_moe"] == 27 and not fm["floor_block_off"] and fm["floor_give_back"] == 1 and fm["block_cap_mib"] == fm["floor_block_mib"] >= gguf_plan.BLOCK_HEADROOM_MIN_MIB
              and any("GPU expert layers, 1 fewer than plain llama.cpp's own plan, so the long-prompt GPU block keeps" in w for w in fm["why"]),
              f"LAUNCHER-2050: the same inputs with a measured gpu_compute_mib row: 1 GPU expert layer given back, the block stays on ({fm['n_cpu_moe']} CPU layers, "
              f"block off {fm['floor_block_off']}, cap {fm['block_cap_mib']}, slack {fm['floor_block_mib']} MiB)")
        os.environ["MOE_CACHE_FLOOR_KEEPS_BLOCK"] = "0"
        try:
            fm0 = gguf_plan.tune(model, 8192, free=8 * 2**30, want_cache=False, floor_ncmoe=26, measured={"buffers": {2048: {"compute_mib": 990}}})
        finally:
            os.environ.pop("MOE_CACHE_FLOOR_KEEPS_BLOCK", None)
        check(fm0["n_cpu_moe"] == 26 and fm0["floor_block_off"] and fm0["block_cap_mib"] == 0 and fm0["floor_block_mib"] == 61 and fm0["floor_give_back"] == 0
              and any(f"the {fm0['floor_block_mib']} MiB left is under the plugin's {gguf_plan.BLOCK_HEADROOM_MIN_MIB} MiB block headroom, so the long-prompt GPU block is off" in w for w in fm0["why"]),
              f"LAUNCHER-2050 off (NJAE_FLOOR_KEEPS_BLOCK=0), measured row: the old behaviour, the block off ({fm0['n_cpu_moe']} CPU layers, block off {fm0['floor_block_off']}, "
              f"cap {fm0['block_cap_mib']}, slack {fm0['floor_block_mib']} MiB)")
        # no layer to give back (the block's reserve is a single layer: the floor must still trim it): the block stays off, as before
        fm1 = gguf_plan.tune(model, 8192, free=8 * 2**30, want_cache=False, floor_ncmoe=27, measured={"buffers": {2048: {"compute_mib": 990}}})
        check(fm1["floor_give_back"] == 0 and (fm1["floor_block_off"] or fm1["floor_block_mib"] >= gguf_plan.BLOCK_HEADROOM_MIN_MIB),
              f"LAUNCHER-2050: a twin at 27 (the slack already over the headroom) gives nothing back (give back {fm1['floor_give_back']}, block off {fm1['floor_block_off']}, slack {fm1['floor_block_mib']} MiB)")
        # critic eda63ce8 F1: B only where the table errs high in our records (SCALABLE_SHAPES); a model of another shape keeps the old block-off on a first start too
        _ms = gguf_plan.model_shape
        gguf_plan.model_shape = lambda p: ("qwen35moe", 40, 4096, 256, 8)
        try:
            fo = gguf_plan.tune(model, 8192, free=8 * 2**30, want_cache=False, floor_ncmoe=26)
        finally:
            gguf_plan.model_shape = _ms
        check(not fo["floor_block_off"] and fo["floor_give_back"] == 1 and fo["block_cap_mib"] >= gguf_plan.BLOCK_HEADROOM_MIN_MIB and not fo.get("floor_block_forecast"),
              f"fresh machine, a shape whose table is not known to err high: LAUNCHER-2050 gives back 1 GPU expert layer and keeps the block (block off {fo['floor_block_off']}, "
              f"give back {fo['floor_give_back']}, cap {fo['block_cap_mib']})")
        # LAUNCHER-1728 fix 1 (owner 12-25 E-376): the plugin keeps the block's layers; its off flag and your MOE_CACHE_GPU_MIN_TOKENS=0 give the old rule (critic plan review F7)
        def fix1(env):
            def c(e=env):
                for k, v in e:
                    os.environ[k] = v
            r = lpt.run_case("linux", ["--ram", "12", "--ctx", "65536"], [], model, tmp, flag="--plan-json", call=c)
            q = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
            return (num([str(x) for x in q["argv"]], "--n-cpu-moe"), block_room(q), q["notes"]) if q else (None, None, [])
        rs = lpt.run_case("linux", ["--ram", "12", "--ctx", "65536", "--stock"], [], model, tmp, flag="--plan-json")
        ns64 = num([str(x) for x in json.loads(rs["stdout"])["argv"]], "--n-cpu-moe") if rs["rc"] in (0, None) else None
        n1, bl1, notes1 = fix1(())
        check(n1 is not None and ns64 is not None and ns64 < n1 <= ns64 + (bl1 or 0) and any("the long-prompt block's room" in t for t, _ in notes1),
              f"fix 1: linux 8 GB, 64k: the plugin keeps {n1} CPU layers, stock {ns64}, the block's {bl1} layers, and the floor line says so")
        n2, bl2, _ = fix1((("MOE_CACHE_FLOOR_KEEPS_BLOCK", "0"),))
        check(n2 is not None and n2 <= ns64 and not bl2, f"fix 1 off (NJAE_FLOOR_KEEPS_BLOCK=0): the old rule, {n2} CPU layers <= stock {ns64}")
        n3, bl3, _ = fix1((("MOE_CACHE_GPU_MIN_TOKENS", "0"),))
        check(n3 is not None and n3 <= ns64 and not bl3, f"F7: your NJAE_GPU_MIN_TOKENS=0 (block off): the old rule, {n3} CPU layers <= stock {ns64}")
        check(not missing, "every checked plan prints its floor line" + (f" (missing: {', '.join(missing)})" if missing else ""))
        if VERBOSE:
            old = {r[0]: r for r in rows_old}
            for r in rows:
                print(f"       {r[0]:34} old {old.get(r[0], ('', '-'))[1]}  new {r[1]}  stock {r[2]}  {r[3]}")
        # --no-floor and --exact print / change nothing of the floor
        p, _ = plan_json("linux", ["--ram", "12", "--exact"], [], model, tmp)
        check(p is not None and not any("floor" in t for t, _ in p["notes"]), "--exact: no floor line, plan unchanged by the floor")
        p, _ = plan_json("linux", ["--ram", "12", "--no-floor"], [], model, tmp)
        check(p is not None and any(t.startswith("njae: floor: off (--no-floor)") for t, _ in p["notes"]), "--no-floor: the plan says the floor is off")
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
                got[arm] = (num([str(x) for x in p["argv"]], "--n-cpu-moe"), p["engine"], block_room(p)) if p else (None, None, 0)
            n, ns, no, tol = got["ours"][0], got["stock"][0], got["old"][0], got["ours"][2]
            # LAUNCHER-1728 fix 1: the plugin keeps the layers its long-prompt block's reserve costs (tol), no more; the old target of about 3 was the twin's own count
            ok = n is not None and ns is not None and n <= ns + tol and got["ours"][1] == "plugin" and (not target or n <= ns + tol)
            check(ok, f"Qwen3.6-35B-A3B twin, 16 GB card ({mname}), 64k, --ram {ram}: {n} CPU expert layers (stock twin {ns} + the block's {tol}, old rule {no}, engine {got['ours'][1]}"
                  + ("; target about 3)" if target else "; desktop holds 1.3 GiB: the floor holds, the room itself is smaller)"))
        # LAUNCHER-1728 fix 1a (main 12-26): where the floor must pin the plan (our first plan's -ub 4096 has no measured win), the pinned plan keeps the long-prompt block's
        # room on top of llama.cpp's placement, at llama.cpp's -ub, with the block running (the shape the PC ran on 12-26: Qwen4-35B-A3B 26 CPU layers with the block,
        # -ub 2048, against llama.cpp's 23-24 with the block off: 49.5 s vs 133 s, a screen, forecast); MOE_CACHE_FLOOR_KEEPS_BLOCK=0 gives llama.cpp's placement again
        def plan1a(more, env=()):
            def c(e=env):          # no build pin here: with b13565's measured stock row this machine takes fix 1's own path (first plan within the room), not 1a's
                for k, v in e:
                    os.environ[k] = v
            r = lpt.run_case("pc16", ["--ram", "24", "--ctx", "65536"] + more, [], twin, tmp, flag="--plan-json", call=c)
            lpt.mc._LS_BUILD.clear()
            p = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
            if not p:
                return None, None, {}, "", 0
            return (num([str(x) for x in p["argv"]], "--n-cpu-moe"), num([str(x) for x in p["argv"]], "-ub") or 512, dict((k, v) for k, v in p.get("env") or []),
                    next((t for t, _ in p["notes"] if "floor:" in t), ""), block_room(p))
        n_a, ub_a, env_a, fl_a, room_a = plan1a([])
        n_s1, ub_s1, _, _, _ = plan1a(["--stock"])
        n_o1, ub_o1, _, _, _ = plan1a(["--no-floor"])
        # the 1a path: the floor pinned -ub to llama.cpp's ("took llama.cpp's own -ub"), and the pinned plan kept the block's room, block on (no MIN_TOKENS=0)
        check(None not in (n_a, n_s1) and room_a > 0 and n_s1 < n_a <= n_s1 + room_a and ub_a == ub_s1 and f"took llama.cpp's own -ub {ub_s1}" in fl_a
              and env_a.get("MOE_CACHE_GPU_MIN_TOKENS") != "0"
              and "took llama.cpp's own placement" not in fl_a and "the long-prompt block's room" in fl_a and "NJAE_FLOOR_KEEPS_BLOCK=0 holds the plan" in fl_a,
              f"fix 1a: 16 GB PC, Qwen3.6 twin, 64k, --ram 24: the pinned plan keeps the block's room ({n_a} CPU layers, -ub {ub_a}; llama.cpp {n_s1} / -ub {ub_s1}; "
              f"room {room_a}; --no-floor {n_o1} / -ub {ub_o1}; NJAE_GPU_MIN_TOKENS {env_a.get('MOE_CACHE_GPU_MIN_TOKENS')})")
        n_k, ub_k, env_k, fl_k, _ = plan1a([], (("MOE_CACHE_FLOOR_KEEPS_BLOCK", "0"),))
        check(n_k == n_s1 and ub_k == ub_s1 and "the long-prompt block's room is not kept (NJAE_FLOOR_KEEPS_BLOCK=0)" in fl_k and "block's room (" not in fl_k,
              f"fix 1a off (NJAE_FLOOR_KEEPS_BLOCK=0): llama.cpp's placement again ({n_k} CPU layers, -ub {ub_k}; llama.cpp {n_s1})")
        # LAUNCHER-1861 (a), rule 8 (the owner's PC, RX 9070 XT 16 GB, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, two of four starts): the pin's -ub cap can be lost on the way to the -ub
        # decision (there both re-plans came back at -ub 4096 above the twin's 2048 and the launcher ran the NOT MET plan: about 1 GB spilled into shared GPU memory, the prompt
        # time doubled). The wrapper below loses it the same way: it drops floor_ub_max from every tune call (the launcher reaches tune as gguf_plan.tune, imported inside the
        # function) and forces the long-prompt -ub rule on the plugin's calls, which is where the PC lost it; the twin is planned as --stock (plugin off) and keeps its own -ub
        # ladder, as the real one did. No build pin here either, as plan1a above: with b13565's measured rows this machine's first plan lands inside the block's allowance
        # (fix 1's own path) and the layers pin that holds the fixed plan would be missing. others_mib: pc16's own 1000 is the PC-like figure (the fix 1a row shows the first
        # plan above the twin's -ub there); the loop walks a few values and takes the first whose first plan really is -ub 4096, so the test fails with a message if none does.
        real_tune = gguf_plan.tune
        def lost_cap():
            def tune_no_cap(path, ctx=8192, **kw):
                kw.pop("floor_ub_max", None)        # the PC's path: the pin's cap never reached the -ub decision
                if kw.get("plugin"):
                    kw["long_prompt"] = True        # every pass of ours takes -ub 4096 when it fits; the twin (plugin off) keeps its own rules
                return real_tune(path, ctx=ctx, **kw)
            gguf_plan.tune = tune_no_cap
        p61, o_mib = None, None
        for o_mib in (1000, 700, 400, 200, 100, 40, 0):      # the room grows as the desktop's use falls: the first plan reaches -ub 4096 somewhere in here
            lpt.MACHINES["pc16"]["others_mib"] = o_mib
            try:
                r = lpt.run_case("pc16", ["--ram", "24", "--ctx", "65536"], [], twin, tmp, flag="--plan-json", call=lost_cap)
            finally:
                gguf_plan.tune = real_tune              # restored after the case: the cases below see the real tune
            lpt.mc._LS_BUILD.clear()
            p61 = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
            if p61 is not None and ((p61.get("floor") or {}).get("first") or [None, None])[1] == 4096:
                break                                   # the first plan at -ub 4096 above the twin: the lost-cap shape, the wrapper held for every re-plan too
        lpt.MACHINES["pc16"]["others_mib"] = 1000           # pc16 as the cases below see it
        fl61 = (p61 or {}).get("floor") or {}
        ub61 = num([str(x) for x in (p61 or {}).get("argv") or []], "-ub", "--ubatch-size") or 512
        ub_s61 = (fl61.get("stock") or [None, None, None])[1]
        line61 = next((t for t, _ in (p61 or {}).get("notes") or [] if t.startswith("njae: floor:")), "")
        # the floor's fixed -ub is never the user's: no "you set the micro-batch yourself" line in the notes (long_prompt_stage reads a.ub), and the plan json's decided-setting
        # rows (LaunchPlan.to_dict's "settings", the plan file's rows; the planner's input rows land there too) hold no ub row with source "user" (the plan file's ub row read
        # a.ub as a digit before the fix and said "your --ub / -ub")
        yours61 = [t for t, _ in (p61 or {}).get("notes") or [] if "you set the micro-batch yourself" in t]
        rows61 = list((p61 or {}).get("inputs") or [])        # the planner's own input rows, if the plan json carries them
        _st61 = (p61 or {}).get("settings")
        rows61 += (_st61.get("settings") or []) if isinstance(_st61, dict) else []
        ub_row61 = next((r for r in rows61 if isinstance(r, dict) and r.get("setting") == "ub"), None)
        # the guard (replan's ub_fixed) plans once more at the twin's -ub and runs that: the first plan was -ub 4096 (the floor dict's "first", so the test proves the guard
        # ran: without the fix the re-plan's -ub 4096 is what runs), the plan that runs is at the twin's -ub, the floor line does not say NOT MET and carries the note, and
        # nowhere is that -ub said to be yours
        check(p61 is not None and fl61.get("first") and fl61["first"][1] == 4096 and ub_s61 is not None and ub61 == ub_s61 == 2048 and "NOT MET" not in line61
              and f"the re-plan kept -ub 4096 above llama.cpp's {ub_s61}; planned again at -ub {ub_s61}" in line61
              and not yours61 and ub_row61 is not None and ub_row61.get("source") != "user",
              f"1861 (a): the lost cap (floor_ub_max dropped, our plans forced to -ub 4096): the first plan was -ub {(fl61.get('first') or [None, None])[1]}, the twin runs "
              f"{ub_s61}, and the plan that runs is at the twin's -ub {ub61} with the guard's note, and that -ub is never said to be yours (a 'you set the micro-batch "
              f"yourself' line {'in' if yours61 else 'not in'} the notes; the ub row's source is {(ub_row61 or {}).get('source')}) "
              f"(others_mib {o_mib} of 1000 down to 0, engine {(p61 or {}).get('engine')})")
        # LAUNCHER-1861 (b), rule 8's other half: the same inputs always give the same plan. The plain pc16 case three times in a row in the same tmp (the cache folder
        # persists between runs, so a warm store is part of the inputs); nothing the floor does reads the machine twice, so every pass lands on the same argv.
        argv61 = []
        for _ in range(3):
            r = lpt.run_case("pc16", ["--ram", "24", "--ctx", "65536"], [], twin, tmp, flag="--plan-json")
            lpt.mc._LS_BUILD.clear()
            p = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
            argv61.append([str(x) for x in p["argv"]] if p else None)
        check(all(argv61) and argv61[0] == argv61[1] == argv61[2],
              f"1861 (b): the same pc16 case three times in the same tmp gives the same plan (parsed: {[a is not None for a in argv61]}, "
              f"equal: {argv61[0] == argv61[1] == argv61[2]})")
        # LAUNCHER-1861 (c): your own -ub is never "fixed" by the guard (the same _floor_user_ub test _floor_compare uses): with the cap lost the same way, a typed --ub 4096
        # stays 4096 (the twin runs it too: it is your option, both plans get it); the floor line may say NOT MET, as before the fix.
        try:
            r = lpt.run_case("pc16", ["--ram", "24", "--ctx", "65536", "--ub", "4096"], [], twin, tmp, flag="--plan-json", call=lost_cap)
        finally:
            gguf_plan.tune = real_tune
        lpt.mc._LS_BUILD.clear()
        p61c = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
        ub61c = num([str(x) for x in (p61c or {}).get("argv") or []], "-ub", "--ubatch-size") or 512
        line61c = next((t for t, _ in (p61c or {}).get("notes") or [] if t.startswith("njae: floor:")), "")
        check(p61c is not None and ub61c == 4096 and "planned again at -ub" not in line61c,
              f"1861 (c): your own --ub 4096 with the cap lost: it stays 4096 (final -ub {ub61c}), the guard never touched it")
        if VERBOSE:
            print(f"       1861: (a) first {fl61.get('first')}, twin {fl61.get('stock')}, final -ub {ub61}, engine {(p61 or {}).get('engine')}; "
                  f"(b) {len({tuple(x) for x in argv61 if x})} distinct plans of 3; (c) final -ub {ub61c}")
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
                got[arm] = (lpt.mc.floor_facts(type("P", (), {"cmd": [str(x) for x in p["argv"]]})())[0], p["engine"],
                            dict((k, v) for k, v in p.get("env") or []).get("MOE_CACHE_GPU_MIN_TOKENS") != "0", " ".join(t for t, _ in p.get("notes") or [])) if p else (None, None, None, "")
            n, ns = got["ours"][0], got["stock"][0]
            # LAUNCHER-2050 (PC 01-01: with the block off at llama.cpp's placement the prompt ran 368 against 685 tok/s): one more CPU layer than the twin only for the block's room,
            # with the block running and the floor line saying so
            check(n is not None and ns is not None and got["ours"][1] == "plugin" and got["ours"][2]
                  and (n <= ns or (n == ns + 1 and "the long-prompt block's room (1 layers" in got["ours"][3])),
                  f"Inkling-like looped model, 16 GB PC, 64k, --ram {ram}: engine {got['ours'][1]}, {n} CPU expert layers, block on {got['ours'][2]} "
                  f"(stock twin {ns}; old rule {got['old'][0]}, engine {got['old'][1]})")
        # critic d76e9601 B2 (main 12-23): the floor cannot hold llama.cpp's placement (an old plugin build, MOE_CACHE_GPU_CHUNKS=0) on a model that nearly fits the GPU:
        # the plugin's own plan runs (LAUNCHER-1675; it was plain llama-server at llama.cpp's own placement), and the plan says why
        for label, opts2, env2 in (("old plugin build", ["@oldplugin"], {}), ("NJAE_GPU_CHUNKS=0", [], {"MOE_CACHE_GPU_CHUNKS": "0"})):
            got = {}
            for arm, more in (("ours", []), ("stock", ["--stock"]), ("old", ["--no-floor"])):
                def build_env(tmp=tmp, env2=env2):
                    build(tmp); os.environ.update(env2)
                r = lpt.run_case("pc16", ["--ram", "28", "--ctx", "65536"] + more + (opts2 if arm != "stock" else []), [], twin, tmp, flag="--plan-json", call=build_env)
                lpt.mc._LS_BUILD.clear()
                p = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
                got[arm] = (num([str(x) for x in p["argv"]], "--n-cpu-moe"), p["engine"], [t for t, _ in p["notes"]]) if p else (None, None, [])
            n, eng, notes_ = got["ours"]
            # LAUNCHER-1675 (n1224engpick, 12-24): the plugin's own plan runs there only up to ENGPICK_MAX_RATIO (7 vs 4 measured as a win); this twin's plugin plan keeps
            # 11 vs 4, beyond it, so plain llama-server still runs llama.cpp's plan and the line says the ratio is not measured; --no-floor keeps the old rule
            check(eng == "stock" and n == got["stock"][0] == got["old"][0] and got["old"][1] == "stock"
                  and any("nearly fits the GPU, so the nearly-fits rule picks the engine" in t for t in notes_) and any("not measured" in t and "won on our PC only up to" in t for t in notes_),
                  f"B2 / LAUNCHER-1675: Qwen3.6-35B-A3B twin, 16 GB PC, 64k, {label}: the floor cannot be held and the plugin plan is beyond the measured ratio, so plain llama-server runs llama.cpp's plan "
                  f"(engine {eng}, {n} CPU layers; stock {got['stock'][0]}; --no-floor {got['old'][1]} {got['old'][0]})")
        # critic b29399c1 R1: on a looped model the layers run by -ot (with --n-cpu-moe 0); where the floor gave the block's room to the twin's layers, the plugin is
        # told: a cap, or the block off (the critic's 16 GB Windows card with 1000 MiB of desktop use, 8k to 131k)
        for ctx in ("8192", "32768", "65536", "131072"):
            r = lpt.run_case("pc16", ["--ram", "28", "--ctx", ctx], [], loopm, tmp, flag="--plan-json", call=build)
            lpt.mc._LS_BUILD.clear()
            p = json.loads(r["stdout"]) if r["rc"] in (0, None) else None
            env = dict((k, v) for k, v in (p or {}).get("env") or [])
            fl = (p or {}).get("floor") or {}
            trimmed = bool(fl.get("adopted")) or any("never-slower floor: kept" in str(w) for w in (p or {}).get("reasons") or [])
            told = "MOE_CACHE_GPU_BLOCK_CAP_MIB" in env or env.get("MOE_CACHE_GPU_MIN_TOKENS") == "0"
            check(p is not None and (told or not trimmed),
                  f"R1: looped twin, 16 GB PC, {int(ctx) // 1024}k: the floor's trim reaches the plugin (cap {env.get('MOE_CACHE_GPU_BLOCK_CAP_MIB')}, MIN_TOKENS {env.get('MOE_CACHE_GPU_MIN_TOKENS')}, trimmed {trimmed})")
        lpt.MACHINES.pop("pc16", None)
        lpt.MACHINES.pop("linux16", None)
    kv_rule_test()
    ub_win_scope_test()
    layer_offset_test()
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
