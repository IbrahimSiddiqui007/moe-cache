#!/usr/bin/env python3
"""LAUNCHER-1491: with MTP drafting off the header estimate of the model's GPU weights leaves out the MTP head's block (this llama.cpp does not load it then): the PC
measured 805 MiB non-expert weights on Qwen3.6-35B-A3B Q4_K_M against the header's 1330 (525 MiB over, 6 expert layers at 256k). Synthetic header: 2 main blocks + 1 MTP
block (blk.2.nextn.*), the same plan with MTP on counts it, off does not; a model with no MTP block is unchanged."""
import os, struct, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner"))
import gguf_plan
bad = 0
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
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")      # sparse: the sizes are only in the header
MiB = 1 << 20
T = tempfile.mkdtemp()
meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 3, "qwen35moe.nextn_predict_layers": 1}
base = [("token_embd.weight", 100 * MiB), ("output.weight", 50 * MiB), ("blk.0.attn_q.weight", 40 * MiB), ("blk.0.ffn_gate_exps.weight", 300 * MiB),
        ("blk.1.attn_q.weight", 40 * MiB), ("blk.1.ffn_gate_exps.weight", 300 * MiB)]
mtp = [("blk.2.nextn.eh_proj.weight", 10 * MiB), ("blk.2.attn_q.weight", 40 * MiB), ("blk.2.shared_exp.weight", 25 * MiB), ("blk.2.ffn_gate_exps.weight", 300 * MiB)]
pm, pn = os.path.join(T, "with_mtp.gguf"), os.path.join(T, "no_mtp.gguf")
write_gguf(pm, meta, base + mtp); write_gguf(pn, dict(meta, **{"qwen35moe.nextn_predict_layers": 0, "qwen35moe.block_count": 2}), base)
lm, ln = gguf_plan.model_layout(pm), gguf_plan.model_layout(pn)
check(lm["mtp_blocks"] == 1 and lm["mtp_other_bytes"] == 75 * MiB, f"layout: the MTP block's non-expert tensors are counted apart ({lm['mtp_other_bytes'] / MiB} MiB)")
check(ln["mtp_blocks"] == 0 and ln["mtp_other_bytes"] == 0, "layout: a model with no MTP block has none")
on = gguf_plan.gpu_fixed_weights_bytes(lm)
off = gguf_plan.gpu_fixed_weights_bytes(lm, skip_mtp=True)
check(on - off == 75 * MiB and off == gguf_plan.gpu_fixed_weights_bytes(ln), f"skip_mtp drops exactly the head's block ({(on - off) / MiB} MiB), the rest equals the same model without the head")
check(gguf_plan.gpu_fixed_weights_bytes(ln, skip_mtp=True) == gguf_plan.gpu_fixed_weights_bytes(ln), "no head: skip_mtp changes nothing")
kw = dict(free=12 * 2**30, want_cache=False)
p_off = gguf_plan.tune(pm, 65536, mtp=False, **kw); p_on = gguf_plan.tune(pm, 65536, mtp=True, **kw)
w = lambda t: next(i for i in t["inputs"] if i["setting"] == "gpu_weights_mib")["value"]
check(w(p_on) - w(p_off) == 75, f"tune: MTP off plans with {w(p_off)} MiB of weights, MTP on with {w(p_on)} (75 MiB more)")
# critic f4fdfd51: MTP asked in any --spec-type form (also "ngram-simple,draft-mtp"), by the same helper everywhere the plan reads it; the multi-GPU plan counts it like tune()
import ast
src = open(os.path.join(R, "bin", "moe_cache.py"), encoding="utf-8").read()
fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "mtp_in_args"]
ns = {"os": os}; exec(compile(ast.Module(fns, []), "mtp_in_args", "exec"), ns)
f = ns["mtp_in_args"]
check(f(["--spec-type", "draft-mtp"]) and f(["--spec-type", "ngram-simple,draft-mtp"]) and f(["--spec-type=draft-mtp"]) and not f(["--spec-type", "ngram-simple"]) and not f([]), "mtp_in_args: draft-mtp as a --spec-type value, in a list, or after '='")
check(not f(["-m", "/models/draft-mtp-test.gguf"]) and not f(["--alias", "draft-mtp"]), "a model path or another argument that merely contains the text is not MTP (critic 6404c994)")
check(f([], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) and not f([], {"LLAMA_ARG_SPEC_TYPE": "ngram-simple"}) and f(["--spec-type", "ngram-simple"], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) and f(["--spec_type", "draft-mtp"]) and f(["--spec_type=ngram-simple,draft-mtp"]) and not f(["--spec-type", "ngram-simple"], {}), "LLAMA_ARG_SPEC_TYPE and the command line add up (the same append handler: env draft-mtp + CLI ngram-simple keeps MTP); --spec_type too")
check('"draft-mtp" in extra' not in src and '"draft-mtp" in cmd' not in src, "no exact-token MTP test is left in the launcher")
import multigpu
cards = [{"free_mib": 12000}]
m_off = multigpu.plan(pm, 65536, [12000 * MiB], mtp=False)
# an older llama-server loads the head whatever MTP says: the estimate keeps it
w_old = next(i for i in gguf_plan.tune(pm, 65536, mtp=False, mtp_head_loaded=True, free=12 * 2**30, want_cache=False)["inputs"] if i["setting"] == "gpu_weights_mib")["value"]
calls = []
chk = lambda lay, m, h: gguf_plan.skip_mtp_head(lay, m, h)
check(chk(ln, False, lambda: calls.append(1) or True) and calls == [], "a model with no MTP head never asks whether the build loads it (no extra llama-server --help)")
check(not chk(lm, False, lambda: calls.append(1) or True) and calls == [1], "a model with a head and MTP off asks once")
check(w_old == w(p_on), f"mtp_head_loaded: an old build keeps the head's block in the weights estimate ({w_old} MiB, same as MTP on)")
m_on = multigpu.plan(pm, 65536, [12000 * MiB], mtp=True)
check(m_off is not None and m_on is not None and "skip_mtp=gguf_plan.skip_mtp_head(lay, mtp, mtp_head_loaded)" in open(os.path.join(R, "planner", "multigpu.py"), encoding="utf-8").read(), "multigpu plan counts the MTP head only when MTP is asked, like tune()")
import shutil; shutil.rmtree(T, ignore_errors=True)
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
