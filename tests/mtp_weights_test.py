#!/usr/bin/env python3
"""LAUNCHER-1491: with MTP drafting off the header estimate of the model's GPU weights leaves out the MTP head's block (this llama.cpp does not load it then): the PC
measured 805 MiB non-expert weights on Qwen3.6-35B-A3B Q4_K_M against the header's 1330 (525 MiB over, 6 expert layers at 256k). Synthetic header: 2 main blocks + 1 MTP
block (blk.2.nextn.*), the same plan with MTP on counts it, off does not; a model with no MTP block is unchanged."""
import os, struct, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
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
import ast, io, contextlib, shutil
src = launcher_src.read_launcher_src()
want = {"llama_config_ini_paths", "parse_llama_ini", "config_ini_spec_options", "config_ini_spec_types", "hf_cache_base", "hf_pick_draft_file", "hf_snapshot_dir", "hf_draft_cached", "draft_repo_missing_line", "spec_type_values", "resolve_draft_model", "mtp_in_args"}
# CLEANUP-812 part 1: the draft-model helpers moved to bin/moe_cache_draft.py and read every launcher name as _mc.NAME; the ones that stayed come from
# bin/moe_cache.py (not its thin wrappers), and _mc below is a stand-in that reads the same namespace at call time (the test changes LLAMA_SYSTEM_CONFIG in it)
dsrc = open(os.path.join(R, "bin", "moe_cache_draft.py"), encoding="utf-8").read()
stay = {"llama_config_ini_paths", "parse_llama_ini", "hf_cache_base", "hf_snapshot_dir"}
fns = [n for n in ast.parse(src).body if (isinstance(n, ast.FunctionDef) and n.name in want & stay) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SPEC_OPT_KEYS")]
fns += [n for n in ast.parse(dsrc).body if isinstance(n, ast.FunctionDef) and n.name in want - stay]
assert {n.name for n in fns if isinstance(n, ast.FunctionDef)} == want, "a helper this test runs is in neither file"
import glob as _glob, re as _re
ns = {"os": os, "re": _re, "sys": sys, "glob": _glob, "LLAMA_SYSTEM_CONFIG": "/nonexistent/config.ini", "_MTP_NOTE_SHOWN": set()}
class _StandInMc:          # what the moved code reads as _mc.NAME, looked up in ns when it is read
    def __getattr__(self, k):
        return ns[k]
ns["_mc"] = _StandInMc()
sys.path.insert(0, os.path.join(R, "planner")); exec(compile(ast.Module(fns, []), "mtp_in_args", "exec"), ns)
HOMEDIR = os.path.join(T, "home"); os.makedirs(HOMEDIR, exist_ok=True)      # hermetic: no real config.ini, no real env
# critic fda6e34e L5: every home / config variable of both platforms points into the temp folder (no real environment, same result on Windows and Linux)
BASEENV = {"HOME": HOMEDIR, "USERPROFILE": HOMEDIR, "APPDATA": os.path.join(HOMEDIR, "appdata"), "XDG_CONFIG_HOME": os.path.join(HOMEDIR, ".config")}
f = lambda a, e=None: ns["mtp_in_args"](a, dict(BASEENV) if e is None else {**BASEENV, **e})
check(f(["--spec-type", "draft-mtp"]) and f(["--spec-type", "ngram-simple,draft-mtp"]) and f(["--spec-type=draft-mtp"]) and not f(["--spec-type", "ngram-simple"]) and not f([]), "mtp_in_args: draft-mtp as a --spec-type value, in a list, or after '='")
check(not f(["-m", "/models/draft-mtp-test.gguf"]) and not f(["--alias", "draft-mtp"]), "a model path or another argument that merely contains the text is not MTP (critic 6404c994)")
check(f([], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) and not f([], {"LLAMA_ARG_SPEC_TYPE": "ngram-simple"}) and f(["--spec-type", "ngram-simple"], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}) and f(["--spec_type", "draft-mtp"]) and f(["--spec_type=ngram-simple,draft-mtp"]) and not f(["--spec-type", "ngram-simple"], {}), "LLAMA_ARG_SPEC_TYPE and the command line add up (the same append handler: env draft-mtp + CLI ngram-simple keeps MTP); --spec_type too")
check(all('"draft-mtp" in extra' not in x and '"draft-mtp" in cmd' not in x for x in (src, dsrc)), "no exact-token MTP test is left in the launcher (bin/moe_cache.py, bin/moe_cache_draft.py)")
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
# critic 0c0c8e32: a local draft GGUF with the MTP head switches MTP on when no --spec-type is given (llama-server's own inference)
dm = os.path.join(T, "draft_mtp.gguf"); dn = os.path.join(T, "draft_plain.gguf")
write_gguf(dm, meta, base[:2] + [("blk.2.nextn.eh_proj.weight", 10 * MiB)])
write_gguf(dn, meta, base[:2])
check(gguf_plan.draft_gguf_is_mtp(dm) and not gguf_plan.draft_gguf_is_mtp(dn) and not gguf_plan.draft_gguf_is_mtp(os.path.join(T, "missing.gguf")), "draft_gguf_is_mtp: the last block's nextn.eh_proj.weight marks an MTP draft")
sys.path.insert(0, os.path.join(R, "bin"))
check(f(["-md", dm]) and f(["--spec-draft-model=" + dm]) and not f(["-md", dn]) and not f(["-md", dm, "--spec-type", "ngram-simple"]), "mtp_in_args: a local MTP draft file counts when no --spec-type is given; an explicit --spec-type wins")
# critic 86226883 M2: config.ini presets (default / * sections and keys before a section; other sections and other keys do not count), and the cached file of -hfd
cfg = ns["llama_config_ini_paths"](BASEENV)[-1]; cfgdir = os.path.dirname(cfg); os.makedirs(cfgdir, exist_ok=True)
open(cfg, "w").write("spec-type = draft-mtp  ; comment\n[other-model]\nspec-type = draft-mtp\n")
check(f([]), "config.ini: a key before any section counts")
open(cfg, "w").write("[other-model]\nspec-type = draft-mtp\n[*]\nctx-size = 4096\n")
check(not f([]), "config.ini: a named section and other keys do not count")
open(cfg, "w").write("[*]\nspec-type = ngram-simple, draft-mtp\n")
check(f([]) and f(["--spec-type", "ngram-simple"]), "config.ini: [*] spec-type adds up with the command line")
ns["LLAMA_SYSTEM_CONFIG"] = cfg; os.remove(cfg)
open(os.path.join(HOMEDIR, "sys.ini"), "w").write("[default]\nLLAMA_ARG_SPEC_TYPE=draft-mtp\n"); ns["LLAMA_SYSTEM_CONFIG"] = os.path.join(HOMEDIR, "sys.ini")
check(f([]), "config.ini: the system file counts too")
ns["LLAMA_SYSTEM_CONFIG"] = "/nonexistent/config.ini"
hubdir = ns["hf_cache_base"](BASEENV)
snap = os.path.join(hubdir, "models--acme--drafty", "snapshots", "abc"); os.makedirs(snap)
shutil.copy(dm, os.path.join(snap, "drafty-Q4_K_M.gguf"))
err = io.StringIO()
check(f(["-hfd", "acme/drafty:Q4_K_M"]) and not f(["-hfd", "acme/drafty:Q8_0"]) and f(["--hf-repo-draft=acme/drafty"]), "-hfd: the downloaded file is read for the MTP head")
with contextlib.redirect_stderr(err):
    r = f(["-hfd", "acme/other"])
check(not r and "not downloaded yet" in err.getvalue(), "-hfd not downloaded: one line says the plan cannot know")
# critic fda6e34e L1: a draft model given only by the environment or by config.ini is read too (the server applies config, then env, then the command line)
open(cfg, "w").write("")
check(f([], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dm}) and not f([], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dn}) and f([], {"LLAMA_ARG_SPEC_DRAFT_HF_REPO": "acme/drafty"}), "L1: LLAMA_ARG_SPEC_DRAFT_MODEL / _HF_REPO from the environment are read")
check(not f(["-md", dn], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dm}) and f(["-md", dm], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dn}), "L1: the command line replaces the environment's draft model")
open(cfg, "w").write("[*]\nmd = " + dm + "\n")
check(f([]) and not f([], {"LLAMA_ARG_SPEC_DRAFT_MODEL": dn}), "L1: a draft model from config.ini counts; the environment replaces it")
open(cfg, "w").write("spec-draft-hf = acme/drafty\n")
check(f([]), "L1: a draft repo from config.ini counts")
# L2: -md beside -hfd names the file inside that repo: only that file is read, not every GGUF the repo has
shutil.copy(dn, os.path.join(snap, "drafty-plain.gguf"))
open(cfg, "w").write("")
check(not f(["-hfd", "acme/drafty", "-md", "drafty-plain.gguf"]) and f(["-hfd", "acme/drafty", "-md", "drafty-Q4_K_M.gguf"]), "L2: -md with -hfd reads only the named file of the repo")
# L3: a comment starts at the first ; or # (no blank needed), a repeated key keeps its last value, the same key twice in one section is not counted twice
open(cfg, "w").write("spec-type = draft-mtp;c\n")
check(f([]), "L3: 'draft-mtp;c' is draft-mtp (comment cut without a blank)")
open(cfg, "w").write("spec-type = draft-mtp\nspec-type = ngram-simple\n")
check(not f([]), "L3: a repeated key keeps its last value")
open(cfg, "w").write("[default]\nspec-type = draft-mtp\n[default]\nctx-size = 8\n")
check(not f([]), "L3: a repeated [default] header starts the section again")
# L4: on Windows the server's HF cache lives under USERPROFILE, not HOME (a Git Bash HOME differs)
other = os.path.join(T, "githome")
want_home = "USERPROFILE" if os.name == "nt" else "HOME"
check(ns["hf_cache_base"]({**BASEENV, want_home: other}).startswith(other), f"L4: the HF cache default follows {want_home} on this OS")
shutil.rmtree(T, ignore_errors=True)
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
