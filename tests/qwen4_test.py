#!/usr/bin/env python3
"""MODELS-1364 (Qwen4 and later Qwen4 sizes): the sampling card's label, a separate mtp-*.gguf head (found, passed with -md, counted in the memory plan),
the AMD checkpoint rule and the catalogue entries. Model-free: sparse GGUF headers. Standard library only."""
import contextlib, io, json, os, re, struct, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "bin"), os.path.join(HERE, "planner")]
import moe_cache as mc

fails = 0


def check(ok, what):
    global fails
    print(("ok    " if ok else "FAIL  ") + what)
    fails += 0 if ok else 1


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    def val(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, list):
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        return struct.pack("<I", 4) + struct.pack("<I", v)
    kv = [s(k) + val(v) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", size) + struct.pack("<IQ", 24, off))       # type 24 = I8: one byte per element
        off += size + (-size % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * (-len(head) % 32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + off)


def model(path, name, arch="qwen4exp", head=False, sidecar=False, width=2048, vocab=3):
    meta = {"general.architecture": arch, "general.name": name, f"{arch}.block_count": 4, f"{arch}.expert_count": 8, f"{arch}.embedding_length": width,
            "tokenizer.ggml.tokens": ["t"] * vocab}
    t = [] if sidecar else [("token_embd.weight", 64), ("per_layer_token_embd.weight", 4096), ("blk.0.ffn_up_exps.weight", 1024)]
    if head or sidecar:
        t.append(("blk.3.nextn.eh_proj.weight", 512))
    write_gguf(path, meta, t)
    return path


said = []
mc.say = lambda *a, **k: said.append(" ".join(str(x) for x in a))
mc.ls_help = lambda ls: "--spec-type TYPE  draft-mtp"

with tempfile.TemporaryDirectory() as tmp:
    # ---- sampling card: the label follows the model's name, the values stay ----
    def card(name, extra=(), agent=False):
        return mc.sampling_decide({"arch": "qwen4exp", "name": name}, name + "-Q4_K_M.gguf", list(extra), agent)
    a, why = card("Qwen4-35B-A3B", ["--reasoning", "on"])      # LAUNCHER-1464: temp/top-p only when the mode is fixed on the server
    check("from the Qwen4 model card" in why and "3.8" not in why and a[a.index("--temp") + 1] == "1" and a[a.index("--top-p") + 1] == "0.95", f"sampling: Qwen4-35B says Qwen4 [{why}]")
    check("from the Qwen4 model card" in card("Qwen4-27B")[1], "sampling: a later Qwen4 size needs no new entry")
    check("from the Qwen3.8 model card" in card("Qwen3.8-Flash-Next")[1], "sampling: Flash-Next still says Qwen3.8")
    check("from the Qwen3.8 / Qwen4 model card" in mc.sampling_decide({"arch": "qwen4exp"}, "model.gguf", [], False)[1], "sampling: a nameless qwen4exp file claims neither")
    check(all("Qwen3.8 / Qwen4 model card" in card(n)[1] for n in ("Qwen5-Next", "Qwen4.5-40B")), "sampling: a generation whose card was not read claims none")
    a, why = card("Qwen4-35B-A3B", ["--reasoning", "off"])
    check(a[a.index("--temp") + 1] == "0.7" and "--presence-penalty" not in a and "the card's presence penalty 1.5 is not set" in why,
          "sampling: non-thinking values unchanged; the presence penalty is named, not passed (LAUNCHER-1462)")

    # ---- a separate MTP head file ----
    d = os.path.join(tmp, "a")
    main = model(os.path.join(d, "Qwen4-35B-A3B-UD-Q4_K_M.gguf"), "Qwen4-35B-A3B")
    check(mc.mtp_sidecar(main) is None, "sidecar: none without a head file")
    model(os.path.join(d, "mtp-Qwen4-27B-Q8_0.gguf"), "Qwen4-27B", sidecar=True)
    model(os.path.join(d, "mtp-Qwen4-35B-A3B-F16.gguf"), "Qwen4-35B-A3B", arch="qwen35moe", sidecar=True)
    check(mc.mtp_sidecar(main) is None, "sidecar: another size's head and another architecture's head are not taken")
    model(os.path.join(d, "mtp-Qwen4-35B-Q8_0.gguf"), "Qwen4-35B-A3B", sidecar=True, width=3072)
    model(os.path.join(d, "mtp-Qwen4-35B-F32.gguf"), "Qwen4-35B-A3B", sidecar=True, vocab=4)
    check(mc.mtp_sidecar(main) is None, "sidecar: a same-name head of another width or vocabulary is not taken (llama-server would abort)")
    side = model(os.path.join(d, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), "Qwen4-35B-A3B", sidecar=True)
    got = mc.mtp_sidecar(main)
    check(got and got[0] == side and got[1] == 1 and got[2] == os.path.getsize(side), f"sidecar: found next to the model [{got}]")
    args = mc.mtp_args(True, False, "ls", main, [], dense=False)
    check(args == mc.MTP_ARGS + ["-md", side], f"sidecar: --mtp adds -md, draft length stays 2 [{args}]")
    said.clear()
    check(mc.mtp_args(None, True, "ls", main, [], dense=False) == [] and "--mtp uses it" in said[-1] and os.path.basename(side) in said[-1], "sidecar: never on by default; agent mode says the file is there")
    said.clear()
    check(mc.mtp_args(None, False, "ls", main, [], dense=False) == [], "sidecar: off by default outside agent mode (DECODE-1860 guard: the row mtp is off)")
    import moe_cache_approx as _ax_mtp
    _ax_mtp.token_mode("mtp")["status"] = "kept"      # the default-on path, kept tested for when the gate passes (this process only)
    try:
        said.clear()
        check(mc.mtp_args(None, False, "ls", main, [], dense=False) == [] and said and "--mtp uses it" in said[-1] and "measured slower" in said[-1],
              "sidecar: off by default outside agent mode too (a separate head measured slower), and says the file is there (DEFAULTS-1613: MTP is a default, so its absence is said)")
    finally:
        _ax_mtp.token_mode("mtp")["status"] = "lost"
    check(mc.mtp_args(False, True, "ls", main, [], dense=False) == [], "sidecar: --no-mtp")
    check(mc.mtp_args(True, False, "ls", main, ["-md", "x.gguf"], dense=False) == [], "sidecar: your own -md is left as given")
    d2 = os.path.join(tmp, "draftname")
    main2 = model(os.path.join(d2, "Qwen4-35B-A3B-GSQ-RCO-Q2_0-00001-of-00002.gguf"), "Qwen4-35B-A3B")
    side2 = model(os.path.join(d2, "mtp-Qwen4-35B-A3B-draft.gguf"), "Qwen4-35B-A3B", sidecar=True)
    check((mc.mtp_sidecar(main2) or [None])[0] == side2, "sidecar: a head named mtp-<model>-draft.gguf (no quant in its name) is found (DEFAULTS-1613)")
    check(mc.mtp_args(None, True, "ls", main, [], exact=True) == [], "sidecar: --exact")
    check(mc.mtp_args(True, False, "ls", main, ["--spec-draft-n-max", "3"], dense=False) == ["--spec-type", "draft-mtp", "-md", side], "sidecar: your draft length wins")
    A = lambda **k: types.SimpleNamespace(**dict(dict(mmproj=None, mtp=True, agent=False, approx_spec=False, exact=False, stock=False, fast=False, hybrid=False, always_plugin=False), **k))
    with contextlib.redirect_stdout(io.StringIO()):
        _, mmb, _, _, size = mc.vision_dense_start(A(), [], main, False, 10**9, 0)
        _, mmb0, _, _, size0 = mc.vision_dense_start(A(mtp=None, agent=True), [], main, False, 10**9, 0)
    check(mmb == os.path.getsize(side) and size == 10**9 + mmb, "sidecar: its bytes are counted in the plan (GPU side and RAM floor)")
    proj = os.path.join(d, "mmproj-x.gguf"); open(proj, "wb").write(b"p" * 100)
    with contextlib.redirect_stdout(io.StringIO()):
        _, mm2, _, _, _ = mc.vision_dense_start(A(mmproj=proj), [], main, False, 10**9, 0)
    check(mm2 == 100 + os.path.getsize(side) + mc.MMPROJ_VRAM_HEADROOM, "sidecar beside a projector: a compute buffer for each")
    check(mmb0 == 0 and size0 == 10**9, "sidecar: nothing counted when MTP stays off")
    emb = model(os.path.join(d, "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"), "Qwen4-35B-A3B", head=True)
    check(mc.mtp_args(True, False, "ls", emb, [], dense=False) == mc.MTP_ARGS and mc.mtp_sidecar_planned(True, emb, [], False) is None,
          "sidecar: the head inside the model file wins")
    # ---- DECODE-1860 (2026-12-28): the row mtp is off (wrong-output guard): no MTP by default, in agent mode too; --mtp still turns it on ----
    said.clear()
    check(mc.mtp_args(None, True, "ls", emb, [], dense=False) == [] and said and "MTP off by default" in said[-1] and "--mtp turns it on" in said[-1], f"guard: qwen4exp head, agent mode: off, said [{said[-1:]}]")
    said.clear()
    check(mc.mtp_args(None, False, "ls", emb, [], dense=False) == [] and said and "MTP off by default" in said[-1], f"guard: qwen4exp head, plain server: off, said [{said[-1:]}]")
    check(mc.mtp_args(True, False, "ls", emb, [], dense=False) == mc.MTP_ARGS, "guard: --mtp still turns it on")
    _ax_mtp.token_mode("mtp")["status"] = "kept"      # the default-on checks below, kept for when the gate passes (this process only)
    # ---- the head inside a qwen4exp file: ON by default since DEFAULTS-1613 (owner 2026-12-21; the MODELS-1364 hold is dropped, see MTP_QWEN4_WHY's comment) ----
    said.clear()
    check(mc.mtp_args(None, True, "ls", emb, [], dense=False) == mc.MTP_ARGS and "MTP on: by default" in said[-1], f"qwen4exp head: on by default in agent mode [{said[-1:]}]")
    said.clear()
    check(mc.mtp_args(None, False, "ls", emb, [], dense=False) == mc.MTP_ARGS and "--no-mtp turns it off" in said[-1], f"qwen4exp head: on by default outside agent mode too, said [{said[-1:]}]")
    check(mc.mtp_args(None, True, "ls", emb, [], dense=False, tier=True) == mc.MTP_ARGS, "qwen4exp head: an --approx tier with its own drafting: on")
    check(mc.mtp_args(False, True, "ls", emb, [], dense=False) == [], "qwen4exp head: --no-mtp turns it off")
    other = model(os.path.join(tmp, "c", "Other-35B-Q4_K_M.gguf"), "Other-35B", arch="qwen35moe", head=True)
    said.clear()
    check(mc.mtp_args(None, True, "ls", other, [], dense=False) == mc.MTP_ARGS and "MTP on: by default" in said[-1], "another architecture's head: on by default too")
    check(mc.mtp_args(None, False, "ls", other, [], dense=False, tier=True) == mc.MTP_ARGS, "another architecture's head: an --approx tier with its own drafting: on")
    check(mc.mtp_args(True, True, "ls", other, [], dense=False) == mc.MTP_ARGS, "another architecture's head: --mtp turns it on")
    import moe_cache_ui as ui
    check(ui.mtp_info(emb)["held"] is False and ui.mtp_info(other)["held"] is False, f"no head is held back any more [{ui.mtp_info(emb)} {ui.mtp_info(other)}]")
    has, ui.server_has_mtp = ui.server_has_mtp, lambda ls: True
    auto, forced = ui.mtp_reason(emb, None, True, "ls"), ui.mtp_reason(emb, True, False, "ls")
    ui.server_has_mtp = has
    check(auto.startswith("MTP on: by default") and forced.startswith("MTP on"), f"qwen4exp head: the page's plan line [{auto}] [{forced}]")
    _ax_mtp.token_mode("mtp")["status"] = "lost"
    sub = model(os.path.join(tmp, "b", "UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00001.gguf"), "Qwen4-35B-A3B")
    up = model(os.path.join(tmp, "b", "MTP", "mtp-Qwen4-35B-A3B-Q8_0.gguf"), "Qwen4-35B-A3B", sidecar=True)
    check((mc.mtp_sidecar(sub) or [None])[0] == up, "sidecar: found in the MTP/ folder of the Hugging Face layout")

    # ---- the AMD Windows checkpoint rule stays on the architecture ----
    mc.WINDOWS, mc.win_driver_version = True, lambda name: None
    said.clear()
    r = mc.amd_windows_checkpoint_args(("Vulkan0", "AMD Radeon RX 9070 XT"), main, [])
    check(r == ["--ctx-checkpoints", "0"] and "seen on Qwen3.8-Flash-Next" in said[-1], "AMD checkpoints: Qwen4 (same architecture, untried) keeps the safe side and says so")

# ---- the catalogue ----
cat = {m["id"]: m for m in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))["models"]}
q = [cat.get("qwen4-35b"), cat.get("qwen4-35b-iq3_xxs")]
check(all(q) and all(not m["measured"] and m["fit"]["min_build"] == 12969 for m in q), "catalogue: both Qwen4-35B files, no speed record, needs b12969")
for m, other in (q, q[::-1]):
    f = m["files"][0]["name"]
    check(re.search(m["local_pattern"], f) and not re.search(other["local_pattern"], f) and not re.search(m["local_pattern"], "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
          f"catalogue: {m['id']} matches its own file only")
print("FAILED" if fails else "all ok")
sys.exit(1 if fails else 0)
