#!/usr/bin/env python3
"""LAUNCHER-1641: the per-machine MTP forecast (mtp_forecast, mtp_forecast_moe) on the measured cases it was built from, and the dense stage (mtp_dense_stage)."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


F = mc.mtp_forecast
# ---- 1. the measured MoE cases (each one the forecast must get right; sources in the MTP_FC_* comments) ----
check(F(65536, layers_lost=0)["on"], "MoE, same placement at 64k (PC Qwen3.6-35B-A3B --n-cpu-moe 21 both arms: MTP whole conversation -5.6 %): on")
r = F(65536, layers_lost=2)
check(r["on"] and r["ratio"] > 1.0, f"MoE, 2 layers lost at 64k (PC Qwen3.6 MTP plan 23 vs 21, Qwen4 29 vs 27: MTP shorter): on (ratio {r['ratio']:.3f})")
r = F(65536, layers_lost=5)
check(not r["on"], f"MoE, 5 layers lost at 64k (PC Qwen4 12-14: 35 vs 30 layers, prompt 0.46x): off (ratio {r['ratio']:.3f})")
check(F(8192, layers_lost=2)["on"], "MoE, 2 layers lost at 8k (outside tester's RTX 3070 Laptop, Qwen4 and Qwen3.6 warm runs: MTP faster): on")
check(F(8192, layers_lost=2)["ratio"] > F(65536, layers_lost=2)["ratio"], "a longer context weighs MTP's slower prompts more (ratio falls with the context)")
check(F(65536, layers_lost=1)["ratio"] > F(65536, layers_lost=3)["ratio"], "more layers lost = a lower ratio")
# ---- 2. the MoE plan pair: layers from the two plans, a smaller micro-batch on the MTP plan ----
M = mc.mtp_forecast_moe
r = M(65536, {"n_cpu_moe": 40, "ub": 1024}, {"n_cpu_moe": 39, "ub": 2048})
r0 = M(65536, {"n_cpu_moe": 40, "ub": 2048}, {"n_cpu_moe": 39, "ub": 2048})
check(r["prefill"] < r0["prefill"] and "-ub 1024 instead of 2048" in r["parts"] and "--n-cpu-moe 40" in r["parts"], f"a smaller -ub on the MTP plan lowers the prompt factor and is named ({r['parts']})")
check(not r["on"] and r0["on"], "our laptop's Qwen4-35B-A3B UD-IQ3_XXS 64k plans (40 at -ub 1024 vs 39 at -ub 2048): off; the same layers at the same -ub would be on")
r = M(8192, {"n_cpu_moe": 33, "ub": 2048}, {"n_cpu_moe": 31, "ub": 2048})
check(r["on"], "our laptop's Qwen4-35B-A3B 8k plans (33 vs 31): on")
r = M(65536, {"n_cpu_moe": 40, "ub": 2048}, None)
check(r["on"] and "could not be made" in r["parts"], "no plan without MTP: counted as no layers lost, said")
r = M(65536, {"n_cpu_moe": 999, "gpu_cache_mib": 2000, "ub": 2048}, {"n_cpu_moe": 999, "gpu_cache_mib": 2400, "ub": 2048})
check(r["on"] and "GPU expert cache" in r["parts"], "a GPU expert cache plan: no layer count, said")
# ---- 3. the dense cases ----
r = F(65536, dense=True, ram_gib_off=0.0, ram_gib_on=0.0, weights_gib=15.0)
check(not r["on"], f"dense, all on the GPU with and without MTP (PC Qwen3.8-27B 64k: 26.8 vs 27.8 tok/s): off (ratio {r['ratio']:.3f})")
r = F(131072, dense=True, ram_gib_off=0.0, ram_gib_on=0.8, weights_gib=15.0)
check(not r["on"] and r["decode"] < 1.0, f"dense, fits without MTP but spills with it (PC 27B 128k: 9.55 vs 15.4): off, decode below 1 (x{r['decode']:.2f})")
r = F(8192, dense=True, ram_gib_off=9.0, ram_gib_on=9.4, weights_gib=15.6)
check(r["on"] and r["decode"] > 1.3, f"dense, most of the model in RAM (outside tester's 3070, 27B Q4_K_M 8k: +50 %): on, decode x{r['decode']:.2f}")
line = mc.mtp_forecast_line(F(8192, dense=True, ram_gib_off=4.3, ram_gib_on=4.9, weights_gib=11.4), 8192, True)
check("per-machine forecast" in line and "not measured on this machine" in line and "--no-mtp turns it off" in line, f"the start line names the forecast, its source and the way out ({line[:90]}...)")

# ---- 4. mtp_dense_stage ----
said = []
real = (mc.say, mc.dense_gpu_fit_pair, mc.mtp_layer_skipped, mc.dense_spill_rule_applies, gguf_plan.mtp_draft_estimate_mib, mc.draft_compute_shared)
mc.say = lambda s, err=False: said.append(s)
mc.mtp_layer_skipped = lambda ls, extra, machine: True
mc.dense_spill_rule_applies = lambda a, ctx, machine, extra: False
est_kw = []
gguf_plan.mtp_draft_estimate_mib = lambda path, ctx, ub, floor=True, shared=False: (est_kw.append(shared), (200.0, "test"))[1]


def fit(over, model=10.5, kv=0.9, free=7.6):
    need = model + kv + 0.3 + 0.25
    r = {"fits": over <= 0, "over_gib": max(over, 0.0), "need_gib": free + max(over, 0.0) if over > 0 else need, "free_gib": free, "model_gib": model, "kv_gib": kv}
    return (r, dict(r))


try:
    fits = {}
    mc.dense_gpu_fit_pair = lambda a, model, ctx, machine, skip_mtp=False, **k: fits[skip_mtp]
    m = mc.MtpArgs(mc.MTP_ARGS); m.added = True
    a = types.SimpleNamespace(mtp=None, model="d.gguf", plan_ub=None)
    fits.update({True: fit(4.3), False: fit(4.5)})
    ex = ["-c", "8192"] + list(mc.MTP_ARGS)
    out = mc.mtp_dense_stage(a, ex, 8192, "ls", None, m, True)
    check(list(out) == mc.MTP_ARGS and ex[-len(mc.MTP_ARGS):] == mc.MTP_ARGS and any("MTP on by the per-machine rule" in x and "41 %" in x and x.endswith("--no-mtp turns it off") for x in said), f"dense spilled at 8k (4.3 of 10.5 GiB in RAM): MTP stays on by the rule, said ({said})")
    said.clear()
    fits.update({True: fit(-0.5, model=13.0, free=15.0), False: fit(-0.2, model=13.2, free=15.0)})
    ex = ["-c", "65536"] + list(mc.MTP_ARGS)
    out = mc.mtp_dense_stage(a, ex, 65536, "ls", None, m, True)
    check(list(out) == [] and not getattr(out, "added", False) and ex == ["-c", "65536"] and any("MTP off by the per-machine rule" in x and "fits the GPU without MTP" in x and x.endswith("--mtp turns it on") for x in said),
          f"dense all on the GPU at 64k: MTP leaves the command, said ({said})")
    said.clear()
    ex = ["-c", "65536"] + list(mc.MTP_ARGS)
    out = mc.mtp_dense_stage(types.SimpleNamespace(mtp=True, model="d.gguf"), ex, 65536, "ls", None, m, True)
    check(list(out) == mc.MTP_ARGS and not said, "your own --mtp: not weighed, nothing said")
    mu = mc.MtpArgs(mc.MTP_ARGS)            # not added by the launcher (yours)
    check(list(mc.mtp_dense_stage(a, list(ex), 65536, "ls", None, mu, True)) == mc.MTP_ARGS and not said, "MTP not added by the launcher: left alone")
    check(mc.mtp_dense_stage(a, list(ex), 65536, "ls", None, m, False) is m, "a MoE model: not this stage's")
    # critic 0fec64fd M5 low (mtp-fit-1): the forecast's draft estimate counts the compute buffer the way the fit does: shared on a build that shares
    for sh in (True, False):
        mc.draft_compute_shared = lambda ls, extra=(), n_devices=1, env=None, _v=sh: _v
        est_kw.clear(); said.clear()
        fits.update({True: fit(4.3), False: fit(4.5)})
        m2 = mc.MtpArgs(mc.MTP_ARGS); m2.added = True
        mc.mtp_dense_stage(a, ["-c", "8192"] + list(mc.MTP_ARGS), 8192, "ls", None, m2, True)
        check(est_kw == [sh], f"dense forecast: the draft estimate gets shared={sh} from draft_compute_shared ({est_kw})")
    # v2c': between 'fits' and 10 % in RAM the rule does not decide; the forecast does, said
    said.clear(); fits.update({True: fit(0.8), False: fit(0.6)})
    m3 = mc.MtpArgs(mc.MTP_ARGS); m3.added = True
    mc.mtp_dense_stage(a, ["-c", "8192"] + list(mc.MTP_ARGS), 8192, "ls", None, m3, True)
    check(len(said) == 2 and "not decided by the per-machine rule" in said[0] and "per-machine forecast" in said[1], f"dense 6 % in RAM: the forecast decides, said ({said})")
    mc.dense_gpu_fit_pair = lambda *x, **k: None
    out = mc.mtp_dense_stage(a, list(ex), 65536, "ls", None, m, True)
    check(list(out) == mc.MTP_ARGS and said and "not known here" in said[-1], "unknown fit: MTP stays on, said (R22)")
finally:
    mc.say, mc.dense_gpu_fit_pair, mc.mtp_layer_skipped, mc.dense_spill_rule_applies, gguf_plan.mtp_draft_estimate_mib, mc.draft_compute_shared = real

# ---- 5. LAUNCHER-1641 v2c': the rule ----
RM = mc.mtp_rule_moe
t = lambda n, **k: dict({"n_cpu_moe": n}, **k)
check(RM(t(23), t(21), 40)["on"] and "58 %" in RM(t(23), t(21), 40)["why"] and "Qwen3.6-35B-A3B" in RM(t(23), t(21), 40)["why"], "MoE 23/40 (PC Qwen3.6 record): on, the nearest record named")
check(RM(t(27), t(26), 40)["on"], "MoE 27/40 (67.5 %): on")
check(not RM(t(28), t(26), 40)["on"] and "Swift-Qwen4" in RM(t(28), t(26), 40)["why"], "MoE 28/40 = 70 %: off (the line is 'under 70 %'), the Swift laptop record named")
check(not RM(t(40), t(37), 40)["on"] and "10 % longer" in RM(t(40), t(37), 40)["why"], "MoE 40/40 (laptop deep record): off")
check(not RM(t(999), t(37), 40)["on"] and "40 of the model's 40" in RM(t(999), t(37), 40)["why"], "a placeholder --n-cpu-moe above the layer count counts as all layers")
check(RM(t(-3), t(-1), 40)["level"] == 0 and "0 of the model's 40" in RM(t(-3), t(-1), 40)["why"] and "without MTP 0)" in RM(t(-3), t(-1), 40)["why"], "critic N4: a negative --n-cpu-moe counts as 0 layers on the CPU (no negative share)")
check("a tie under our bar" in RM(t(28), t(26), 40)["why"], "critic N2: the 70 % record reads as a tie under our bar")
check(RM(t(23), None, 40) is None and RM(t(23), t(21, gpu_cache_mib=500), 40) is None and RM(t(23, gpu_cache_mib=1), t(21), 40) is None and RM(t(23), t(21), None) is None and RM(t(None), t(21), 40) is None,
      "unmatched (no plan without MTP, a GPU expert cache, unknown layer count or placement): the rule does not decide")
for r in (RM(t(23), t(21), 40), RM(t(30), t(28), 40), mc.mtp_rule_dense(5.0, 10.0), mc.mtp_rule_dense(0.0, 10.0)):
    ln = mc.mtp_rule_line(r)
    check(ln.startswith("moe-cache: MTP o") and "by the per-machine rule:" in ln and "nearest record" in ln and ("our laptop" in ln or "our PC" in ln)
          and ln.endswith("--no-mtp turns it off" if r["on"] else "--mtp turns it on"), f"the rule line names the record, its machine label and the way out ({ln[:80]}...{ln[-30:]})")
RD = mc.mtp_rule_dense
check(RD(1.0, 10.0)["on"] and RD(0.0, 10.0)["on"] is False and RD(0.5, 10.0) is None and RD(1.0, 0) is None, "dense: 10 % in RAM on, fits off, 5 % undecided, unknown size undecided")
check(mc.moe_expert_layers("/nonexistent.gguf") is None, "expert layers of an unreadable model: unknown")

print("mtp_fit_test: " + ("all passed" if not fails else f"{len(fails)} failed"))
sys.exit(1 if fails else 0)
