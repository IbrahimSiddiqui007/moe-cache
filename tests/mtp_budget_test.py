#!/usr/bin/env python3
"""LAUNCHER-1389 / LAUNCHER-813 (mtp-budget): the plan counts the MTP draft's GPU memory at a long context, with the numbers the PC measured.

Measured (PC, Qwen3.6-35B-A3B Q4_K_M, patched kit v0.3.10.1, MTP on, -ub 2048, server logs: 128k in chain31 records t1bisect_20261206/run1_A/server-1-mc.err.log:259 (also n1207_pf/run4_A), 256k in sp_1213/n1213sp_spill_draft_1_A and spill_20261206/run1_A (two loads), forecast for other models):
  draft KV 512 MiB at 256k (256 MiB at 128k), draft compute buffer 1196.06 MiB at 256k and 682.06 MiB at 128k (514 MiB per 128k = 2 B x 2048 x 131072), h_nextn 16.03 MiB,
  MTP head weights 525.4 MiB on the GPU (Vulkan1 model buffer 3820.12 with the head, 3294.74 without). The estimate used to be 660 MiB of compute at every context.
Synthetic header of that model (sparse file: only the sizes of the tensors are in it)."""
import os, struct, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner"))
import gguf_plan
bad = 0
MiB = 1 << 20


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")


def qwen36(path, mtp=True):
    meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 41 if mtp else 40, "qwen35moe.nextn_predict_layers": 1 if mtp else 0,
            "qwen35moe.context_length": 262144, "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256, "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8,
            "qwen35moe.expert_feed_forward_length": 512, "qwen35moe.full_attention_interval": 4}
    t = [("token_embd.weight", 150 * MiB), ("output.weight", 150 * MiB)]
    for b in range(40):
        t += [(f"blk.{b}.attn_q.weight", 12 * MiB), (f"blk.{b}.ffn_gate_exps.weight", 154 * MiB), (f"blk.{b}.ffn_up_exps.weight", 154 * MiB), (f"blk.{b}.ffn_down_exps.weight", 153 * MiB)]
    if mtp:       # the MTP block: 525 MiB of non-expert tensors on the GPU (measured), its experts are counted like any layer's
        t += [("blk.40.nextn.eh_proj.weight", 8 * MiB), ("blk.40.attn_q.weight", 517 * MiB), ("blk.40.ffn_gate_exps.weight", 154 * MiB), ("blk.40.ffn_up_exps.weight", 154 * MiB), ("blk.40.ffn_down_exps.weight", 153 * MiB)]
    write_gguf(path, meta, t)
    return path


T = tempfile.mkdtemp()
p = qwen36(os.path.join(T, "q36.gguf"))
est = lambda ctx, ub=2048: gguf_plan.mtp_draft_estimate_mib(p, ctx, ub)
MEAS = {131072: 256.0 + 682.06 + 16.03, 262144: 512.0 + 1196.06 + 16.03}      # the draft context's KV + compute + h_nextn, MiB (head weights are in the weights row)
check(abs(gguf_plan.mtp_draft_kv_bytes(p, 262144) / MiB - 512.0) < 0.01 and abs(gguf_plan.mtp_draft_kv_bytes(p, 131072) / MiB - 256.0) < 0.01, "draft KV from the header: 512 MiB at 256k, 256 MiB at 128k (as the server logged)")
for ctx, m in MEAS.items():
    e, words = est(ctx)
    check(m <= e <= m + 500, f"{ctx // 1024}k, -ub 2048: estimate {e:.0f} MiB covers the measured {m:.0f} (not under it, at most 500 MiB over)")
before = 512 + 64.1 + 81.7 + 0.2826 * 2048
check(est(262144)[0] - before > 800 and "attention mask" in est(262144)[1], f"256k: the old estimate ({before:.0f} MiB) was {MEAS[262144] - before:.0f} MiB under the measured figure; the new one adds the mask term and says so")
check(abs(est(32768)[0] - 870.4) < 1 and "attention mask" not in est(32768)[1], "32k: unchanged (the 870 MiB floor), no mask term")
check(est(262144, 512)[0] < est(262144, 2048)[0], "the mask term follows the draft micro-batch (-ub 512 reserves less than 2048)")
# the plan: the draft's reserve is a row of the plan file with its source and words (R19), and it moves layers to the CPU
GIB = 1 << 30
kw = dict(free=int(14.6 * GIB), want_cache=False, plugin=True, mtp_head_loaded=True)
on, off = gguf_plan.tune(p, 262144, mtp=True, **kw), gguf_plan.tune(qwen36(os.path.join(T, "q36_nomtp.gguf"), mtp=False), 262144, mtp=False, **kw)
row = {r["setting"]: r for r in on["inputs"]}.get("mtp_draft_mib")
check(row is not None and row["value"] > 1900 and row["source"] in ("constant", "estimate") and "attention mask" in row["why"] and "KV cache 512 MiB" in row["why"],
      f"plan row mtp_draft_mib at 256k: {row and row['value']} MiB, source {row and row['source']}, words name the KV, compute and mask")
check(on["n_cpu_moe"] >= off["n_cpu_moe"] + 3, f"256k, 14.6 GiB card: with the draft {on['n_cpu_moe']} expert layers stay on the CPU, without {off['n_cpu_moe']} (the draft's memory is not free)")
check(on["n_cpu_moe"] >= 36, f"the plan keeps at least the 36 CPU expert layers of the measured arm (the sp_1213 arm, device peaks 13521 and 13491 MiB per n1213sp_spill_draft.log, spilled to shared memory): {on['n_cpu_moe']}")
# LAUNCHER-1635: a llama.cpp build that shares the target's compute buffers with the draft (b13565): the draft is KV + h_nextn + a margin, without the 870 MiB floor
sh, shw = gguf_plan.mtp_draft_estimate_mib(p, 32768, 512, shared=True)
check(abs(sh - (gguf_plan.mtp_draft_kv_bytes(p, 32768) / MiB + gguf_plan.MTP_DRAFT_HNEXTN_MIB + gguf_plan.MTP_DRAFT_SHARED_MARGIN_MIB)) < 0.5 and sh < 300 and "shares the target's compute buffers" in shw
      and "floor" not in shw, f"shared estimate at 32k: {sh:.0f} MiB (KV + h_nextn + margin, no floor), the words say why [{shw[:80]}]")
check(gguf_plan.mtp_draft_estimate_mib(p, 32768, 512)[0] > 800, "not shared (older build): the 870 MiB floor stays")
kw8 = dict(free=int(7.6 * GIB), want_cache=False, plugin=True, mtp_head_loaded=True, mtp_draft_ub=512)
t_sh, t_old = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, **kw8), gguf_plan.tune(p, 8192, mtp=True, **kw8)
rsh = {r["setting"]: r for r in t_sh["inputs"]}.get("mtp_draft_mib")
check(t_sh["n_cpu_moe"] < t_old["n_cpu_moe"] and rsh and rsh["value"] < 300, f"8k, 7.6 GiB card: shared draft {rsh and rsh['value']} MiB keeps {t_sh['n_cpu_moe']} expert layers on the CPU, the old reserve {t_old['n_cpu_moe']}")
# a GPU expert cache turns the sharing off (its borrow): the cache's room is the shared plan's room less the draft's own compute
kwc = dict(free=int(14.6 * GIB), want_cache=True, plugin=False, mtp_head_loaded=True, mtp_draft_ub=512)
c_sh, c_old = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, **kwc), gguf_plan.tune(p, 8192, mtp=True, **kwc)
if c_sh.get("gpu_cache_mib") and c_old.get("gpu_cache_mib"):
    check(c_sh["gpu_cache_mib"] <= c_old["gpu_cache_mib"] + 1, f"GPU expert cache plan: no more room than with the draft's own compute counted ({c_sh['gpu_cache_mib']} vs {c_old['gpu_cache_mib']} MiB)")
else:
    check(True, f"GPU expert cache plan not picked on this synthetic model ({c_sh.get('gpu_cache_mib')}, {c_old.get('gpu_cache_mib')}): the cache branch is checked with measured below")
mc_ = {"drafts": {1024: 84.1, 2048: 84.1}, "drafts_shared_compute": {1024: 427.1, 2048: 427.1}}      # a cache plan runs -ub 1024
c_m = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, measured=mc_, **dict(kwc, mtp_draft_ub=None))
c_m0 = gguf_plan.tune(p, 8192, mtp=True, mtp_draft_shared=True, measured={"drafts": {1024: 84.1, 2048: 84.1}}, **dict(kwc, mtp_draft_ub=None))
check(bool(c_m.get("gpu_cache_mib") and c_m0.get("gpu_cache_mib")), f"the measured case picks a GPU cache ({c_m.get('gpu_cache_mib')}, {c_m0.get('gpu_cache_mib')} MiB)")
if c_m.get("gpu_cache_mib") and c_m0.get("gpu_cache_mib"):
    check(c_m0["gpu_cache_mib"] - c_m["gpu_cache_mib"] >= 420, f"measured shared draft + GPU cache: the cache is {c_m0['gpu_cache_mib'] - c_m['gpu_cache_mib']} MiB smaller (the draft's own 427 MiB compute, the sharing is off)")
# the launcher's build check: the log line in the llama library next to llama-server
sys.path.insert(0, os.path.join(R, "bin"))
import importlib.util
_spec = importlib.util.spec_from_file_location("moe_cache_l1635", os.path.join(R, "bin", "moe_cache.py")); mcl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mcl)
for name, body, want in (("new", b"x" * (5 << 20) + b"I sched_new: sharing the compute buffers of the parent context\n", True), ("old", b"no such line", False)):
    d = tempfile.mkdtemp(prefix="share-" + name + "-")
    open(os.path.join(d, "llama-server"), "wb").write(b"\x7fELF")
    open(os.path.join(d, "libllama.so.0.0.1"), "wb").write(body)
    got = mcl.draft_compute_shared(os.path.join(d, "llama-server"), [])
    check(got is want, f"draft_compute_shared: {name} build -> {got} (the line found past a 4 MiB read block: {name == 'new'})")
    if want:
        check(mcl.draft_compute_shared(os.path.join(d, "llama-server"), ["--moe-cache-mib", "1024"]) is False, "draft_compute_shared: --moe-cache-mib (GPU expert cache borrow) -> False")
# critic 94a80126 F1: b13565 shares only when sched_shareable() holds (src/llama-context.cpp): every other case keeps the full draft reserve
dnew = [d for d in os.listdir(tempfile.gettempdir()) if d.startswith("share-new-")]
lsn = os.path.join(tempfile.gettempdir(), sorted(dnew)[-1], "llama-server")
for args, env, ndev, why in (([], {"LLAMA_SHARE_COMPUTE_BUFFERS": "0"}, 1, "LLAMA_SHARE_COMPUTE_BUFFERS=0"), ([], {"LLAMA_SHARE_COMPUTE_BUFFERS": "abc"}, 1, "LLAMA_SHARE_COMPUTE_BUFFERS=abc (atoi reads 0)"),
                             ([], {}, 2, "two devices (pipeline parallelism possible)"), (["-sm", "tensor"], {}, 1, "-sm tensor"), (["--split-mode=tensor"], {}, 1, "--split-mode=tensor"),
                             (["--device", "Vulkan0,Vulkan1"], {}, 1, "--device with two GPUs")):
    check(mcl.draft_compute_shared(lsn, args, n_devices=ndev, env=env) is False, f"draft_compute_shared: {why} -> False (the full draft reserve)")
check(mcl.draft_compute_shared(lsn, ["-sm", "layer", "--device", "Vulkan1"], env={"LLAMA_SHARE_COMPUTE_BUFFERS": "1"}) is True, "draft_compute_shared: one device, layer split, the switch at 1 -> True")
check(mcl.draft_compute_shared("/nonexistent/llama-server", []) is False, "draft_compute_shared: an unreadable build -> False (the old, larger reserve)")
print("mtp_budget_test:", "ok" if not bad else f"{bad} failure(s)")
sys.exit(1 if bad else 0)
