#!/usr/bin/env python3
"""DENSE-SWA: the KV cache of sliding-window models (Gemma 2 / 3, Cohere2, EXAONE 4, or any GGUF with a per-layer attention.sliding_window_pattern array) as llama.cpp
b12969 sizes it (src/llama-kv-cache-iswa.cpp:73: window layers keep min(ctx, pad256(window x n_seq + n_ubatch)) cells, full layers ctx cells; load_swa_pattern() in
src/llama-model.cpp:4269 and set_swa_pattern() in src/llama-hparams.cpp:8), and the start line for a dense layout the planner still cannot size (R22: no silent skip).
Before this change kv_bytes() returned None for every model with attention.sliding_window, so the dense f16 -> q8_0 KV step never ran for them.
   python3 tests/dense_swa_test.py"""
import os, struct, sys, tempfile, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import gguf_plan as gp             # noqa: E402
import moe_cache as mc             # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

U32, I32, BOOL, STR, ARR = 4, 5, 7, 8, 9
def s(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b

def val(t, v):
    if t == U32: return struct.pack("<I", v)
    if t == I32: return struct.pack("<i", v)
    if t == BOOL: return struct.pack("<B", 1 if v else 0)
    if t == STR: return s(v)
    et, items = v
    return struct.pack("<IQ", et, len(items)) + b"".join(val(et, x) for x in items)

def make(path, arch, n_layers, heads, kvh, k_len, window=None, pattern=None, pattern_t=None, extra=()):
    """A GGUF header with one small tensor: enough for kv_bytes() (metadata only) and dense_gpu_fit() (reads the tensor table)."""
    kv = [("general.architecture", STR, arch), (f"{arch}.block_count", U32, n_layers), (f"{arch}.context_length", U32, 131072),
          (f"{arch}.embedding_length", U32, heads * k_len), (f"{arch}.attention.head_count", U32, heads), (f"{arch}.attention.head_count_kv", U32, kvh),
          (f"{arch}.attention.key_length", U32, k_len), (f"{arch}.attention.value_length", U32, k_len)]
    if window is not None:
        kv.append((f"{arch}.attention.sliding_window", U32, window))
    if pattern is not None:
        kv.append((f"{arch}.attention.sliding_window_pattern", pattern_t, pattern))
    kv += list(extra)
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, t, v in kv:
        head += s(k) + struct.pack("<I", t) + val(t, v)
    head += s("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 256, 256) + struct.pack("<IQ", 1, 0)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (256 * 256 * 2))

F16 = 2 * 2     # K + V bytes per value pair at f16 (2 + 2)
pad = lambda n: -(-n // 256) * 256

with tempfile.TemporaryDirectory() as tmp:
    # --- Gemma 3 12B shape: 48 layers, 16 heads, 8 KV heads, head 256, window 1024, default pattern 6 (layers 5, 11, ... full: 8 full, 40 window) ---
    g3 = os.path.join(tmp, "gemma-3-12b.gguf"); make(g3, "gemma3", 48, 16, 8, 256, window=1024)
    per_tok_layer = 8 * 256 * F16                                  # 8 KV heads x (K 256 + V 256) x 2 bytes
    want = 8 * 131072 * per_tok_layer + 40 * pad(1024 * 4 + 512) * per_tok_layer
    got = gp.kv_bytes(g3, 131072)
    check(got == want, f"gemma3 12B 128k f16, 4 slots: {got and got / 2**30:.3f} GiB == {want / 2**30:.3f} (8 full layers x 128k + 40 window layers x 4608 cells)")
    check(abs(want / 2**30 - 9.41) < 0.01, "the Gemma 3 12B figure in the docstring (about 8 + 1.4 GiB) is what the formula gives")
    want1 = 8 * 131072 * per_tok_layer + 40 * pad(1024 + 512) * per_tok_layer
    check(gp.kv_bytes(g3, 131072, n_seq=1) == want1, "gemma3, one slot (-np 1): window layers keep pad256(1024 + 512) = 1536 cells")
    check(gp.kv_bytes(g3, 2048) == 48 * 2048 * per_tok_layer, "gemma3 at ctx 2048: a window cache never exceeds the context (all 48 layers x 2048 cells)")
    ek, ev = gp.kv_elems(True)
    q8 = gp.kv_bytes(g3, 131072, kv_q8=True)
    # critic 7d636f2a med 5: the window cache follows the -ub the server runs and --swa-full
    check(gp.kv_bytes(g3, 131072, ub=2048) == 8 * 131072 * per_tok_layer + 40 * pad(1024 * 4 + 2048) * per_tok_layer, "gemma3 at -ub 2048: window layers keep pad256(4096 + 2048) cells")
    check(gp.kv_bytes(g3, 131072, swa_full=True) == 48 * 131072 * per_tok_layer, "gemma3 with --swa-full: every layer keeps the whole context")
    f_full = gp.dense_gpu_fit(g3, 131072, 64 * 2**30, swa_full=True); f_def = gp.dense_gpu_fit(g3, 131072, 64 * 2**30)
    check(f_full and f_def and f_full["kv_gib"] > 4 * f_def["kv_gib"], "dense_gpu_fit passes --swa-full to the KV size")
    # critic b16e4ae9: a stored load sized at another -ub or --swa-full mode is not used for a model with window layers; a plain model's load always is
    rec = {"ub": 512, "np": 4, "swa_full": False}
    check(mc.measured_kv_applies(g3, 131072, ("f16", "f16"), rec, 512, False), "measured load: same -ub and window mode -> used")
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), rec, 2048, False), "measured load at -ub 512 is not used for a -ub 2048 plan of a window model")
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), rec, 512, True), "measured load without --swa-full is not used for a --swa-full plan")
    # critic c355c01f: the plan's own slot count, and records that do not say their window mode
    one = {"ub": 512, "np": 1, "swa_full": False}
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), one, 512, False, 4), "a one-slot load is not used for a four-slot plan of a window model")
    check(mc.measured_kv_applies(g3, 131072, ("f16", "f16"), one, 512, False, 1), "a one-slot load is used for a one-slot plan")
    check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), {"ub": 512, "np": 4}, 512, False, 4), "a record without swa_full (older) is not used")
    # main 12-19 N2: a user -np N plan is sized with N slots
    ka = gp.dense_gpu_fit(g3, 131072, 64 * 1024 ** 3, n_seq=4); kb = gp.dense_gpu_fit(g3, 131072, 64 * 1024 ** 3, n_seq=2)
    check(ka and kb and kb["kv_gib"] < ka["kv_gib"], f"N2: dense_gpu_fit sizes a -np 2 plan with 2 slots (kv {kb and kb['kv_gib']:.3f} < {ka and ka['kv_gib']:.3f} GiB)")
    _ne = os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
    try:
        check((mc.np_in([]), mc.np_in(["-np", "2"]), mc.np_in(["--parallel", "-1"])) == (4, 2, 4), "N2: np_in: default 4, the user's -np, -1 = 4")
        os.environ["LLAMA_ARG_N_PARALLEL"] = "3"
        check(mc.np_in([]) == 3 and mc.np_in(["-np", "1"]) == 1, "N2: np_in reads LLAMA_ARG_N_PARALLEL, the flag wins")
    finally:
        os.environ.pop("LLAMA_ARG_N_PARALLEL", None)
        if _ne is not None:
            os.environ["LLAMA_ARG_N_PARALLEL"] = _ne
    seen_ns = []
    _mn = mc.measured_need
    _ff = mc.dense_fit_free
    try:
        mc.measured_need = lambda *a_, **k_: seen_ns.append(a_[5] if len(a_) > 5 else k_.get("n_seq")) or None
        mc.dense_fit_free = lambda a_, m_: (64 * 1024 ** 3, 0.0)
        pr = mc.dense_gpu_fit_pair(types.SimpleNamespace(vram="64", gpu_margin=None, ub="auto", plan_ub=None), g3, 131072, None, with_q4=True, n_seq=2)
    finally:
        mc.measured_need = _mn; mc.dense_fit_free = _ff
    check(pr and seen_ns and set(seen_ns) == {2}, f"N2: dense_gpu_fit_pair asks for the record of the plan's own slots ({seen_ns})")
    _kb = gp.kv_bytes
    try:
        gp.kv_bytes = lambda *a_, **k_: None          # a layout whose KV size is unknown
        check(not mc.measured_kv_applies(g3, 131072, ("f16", "f16"), {"ub": 512, "np": 4, "swa_full": False}, 512, False, 4),
              "critic bf6c89db low: an unknown KV size (None on both sides) never matches")
    finally:
        gp.kv_bytes = _kb
    import real_room as _rr
    check(_rr.MEASURE_VERSION >= 2, "the measurement version moved on, so version-1 records are not read")
    check(mc.swa_full_in(["-c", "4096", "--swa-full"]) and not mc.swa_full_in(["-c", "4096"]), "swa_full_in reads --swa-full from the server arguments")
    check(q8 == 8 * 131072 * 8 * 256 * (ek + ev) + 40 * pad(4608) * 8 * 256 * (ek + ev), "gemma3 q8_0: the same cells at q8_0 bytes per value")
    full_would_be = 48 * 131072 * per_tok_layer
    check(got < full_would_be / 4, f"gemma3: the window layers make the cache {full_would_be / got:.1f}x smaller than 48 full layers")
    # the GGUF's integer pattern overrides the default (load_swa_pattern reads the key first)
    g3p = os.path.join(tmp, "gemma-3-p4.gguf"); make(g3p, "gemma3", 48, 16, 8, 256, window=1024, pattern=4, pattern_t=U32)
    check(gp.kv_bytes(g3p, 131072) == 12 * 131072 * per_tok_layer + 36 * pad(4608) * per_tok_layer, "gemma3 with sliding_window_pattern = 4 in the GGUF: 12 full, 36 window")
    # gemma3 with window 0: no sliding window (gemma3.cpp: found_swa && n_swa > 0)
    g30 = os.path.join(tmp, "gemma-3-nowin.gguf"); make(g30, "gemma3", 26, 4, 1, 256, window=0)
    check(gp.kv_bytes(g30, 32768) == 26 * 32768 * 1 * 256 * F16, "gemma3 with sliding_window 0: every layer full")
    # --- Gemma 2: pattern 2 (even layers window), window 4096 ---
    g2 = os.path.join(tmp, "gemma-2-9b.gguf"); make(g2, "gemma2", 42, 16, 8, 256, window=4096)
    check(gp.kv_bytes(g2, 65536) == 21 * 65536 * per_tok_layer + 21 * pad(4096 * 4 + 512) * per_tok_layer, "gemma2 9B 64k: 21 full + 21 window layers of 16896 cells")
    # --- a per-layer pattern array in the GGUF wins over the default (cohere2 here) ---
    arr = [True, True, True, False] * 8
    gx = os.path.join(tmp, "cohere2-arr.gguf"); make(gx, "cohere2", 32, 32, 8, 128, window=4096, pattern=(BOOL, arr), pattern_t=ARR)
    check(gp.kv_bytes(gx, 32768) == 8 * 32768 * 8 * 128 * F16 + 24 * pad(4096 * 4 + 512) * 8 * 128 * F16, "a GGUF per-layer pattern array: 8 full + 24 window layers")
    gxa = os.path.join(tmp, "other-arr.gguf"); make(gxa, "someswa", 32, 32, 8, 128, window=4096, pattern=(BOOL, arr), pattern_t=ARR)
    check(gp.kv_bytes(gxa, 32768) is None, "an architecture not read at the source stays None even with a pattern array (Gemma 4 style KV sharing is not modelled)")
    g4 = os.path.join(tmp, "gemma4-like.gguf"); make(g4, "gemma3", 48, 16, 8, 256, window=1024, extra=[("gemma3.attention.shared_kv_layers", U32, 8)])
    check(gp.kv_bytes(g4, 32768) is None, "shared KV layers in the header: None (not modelled)")
    # --- what stays unknown: an architecture not read at the source, chunked windows (llama4), a too-short array ---
    gu = os.path.join(tmp, "olmo2-swa.gguf"); make(gu, "olmo2", 32, 32, 8, 128, window=4096)
    check(gp.kv_bytes(gu, 32768) is None, "an SWA architecture without a known default pattern and no pattern key: still None (not guessed)")
    gl4 = os.path.join(tmp, "llama4.gguf"); make(gl4, "llama4", 48, 40, 8, 128, window=8192, pattern=4, pattern_t=U32)
    check(gp.kv_bytes(gl4, 32768) is None, "llama4 (chunked attention, not a sliding window): None")
    gs = os.path.join(tmp, "short.gguf"); make(gs, "gemma3", 32, 32, 8, 128, window=4096, pattern=(BOOL, [True] * 10), pattern_t=ARR)
    check(gp.kv_bytes(gs, 32768) is None, "a pattern array shorter than the layer count: None")
    # --- a model without a window is unchanged (the old path) ---
    gn = os.path.join(tmp, "plain.gguf"); make(gn, "llama", 32, 32, 8, 128)
    check(mc.measured_kv_applies(gn, 32768, ("f16", "f16"), rec, 2048, True), "a model without window layers: the stored load holds at any -ub")
    check(gp.kv_bytes(gn, 32768) == 32 * 32768 * 8 * 128 * F16 + 0, "a plain dense model: unchanged (32 layers x ctx)")
    # --- dense_gpu_fit now answers for gemma3 (it returned None before), and the f16 / q8_0 pair differs ---
    f16 = gp.dense_gpu_fit(g3, 131072, 16 * 2**30, False); f8 = gp.dense_gpu_fit(g3, 131072, 16 * 2**30, True)
    check(f16 is not None and f8 is not None and f8["kv_gib"] < f16["kv_gib"], "dense_gpu_fit: a Gemma 3 header gets a fit answer (f16 and q8_0) instead of None")
    # --- the start line (R22) ---
    note = mc.dense_kv_unknown_note(gu, 32768)
    check(bool(note) and "olmo2" in note and "cannot size the KV cache" in note and "-ctk q8_0" in note, "dense_kv_unknown_note: an unmodelled layout gets a start line naming the architecture")
    check(mc.dense_kv_unknown_note(g3, 32768) is None and mc.dense_kv_unknown_note(gn, 32768) is None, "dense_kv_unknown_note: no line when the layout is modelled")
    check(mc.dense_kv_unknown_note(os.path.join(tmp, "missing.gguf"), 32768) is None, "dense_kv_unknown_note: an unreadable file gives no line (no crash)")
    # --- the wiring: kv_stage prints the note when the fit is unknown ---
    src = launcher_src.read_launcher_src()
    i = src.index("def kv_stage(")
    body = src[i:src.index("\ndef ", i + 10)]
    check("if triple is None:" in body and "dense_kv_unknown_note(a.model, ctx)" in body, "kv_stage calls dense_kv_unknown_note when the dense fit is unknown")

print("dense SWA checks", "FAILED: %d" % len(fails) if fails else "passed")
sys.exit(1 if fails else 0)
