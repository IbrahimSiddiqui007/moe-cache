"""Math and report of the arch-kit logit-parity harness (TOOLS-1768). numpy only, no torch: tests/arch_kit_test.py imports it.

Inputs: reference arrays (from the PyTorch model) and llama.cpp arrays (from arch_kit_dump), both float32, same shapes.
Outputs: per-position KL(P_ref || P_llama), top-1 agreement, per-probe relative L2 error, the first probe over tolerance.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

# Default probe order inside one decoder layer (graph order of the llama-like builders in src/models/*.cpp).
LAYER_PROBES = ["attn_norm", "Qcur_normed", "Kcur_normed", "kqv_out", "ffn_inp", "ffn_norm", "ffn_out", "l_out"]

# What a divergence first seen at a probe usually means (printed with the verdict; a hint, not a proof).
HINTS = {
    "tok_embd_out": "token embedding: tensor mapping, transpose, or an embedding scale (e.g. *sqrt(n_embd))",
    "attn_norm": "attention norm: norm type (RMS vs LayerNorm), eps, weight offset (1+w); at layer 0 also the embedding (lookup, scale) unless tok_embd_out was compared",
    "Qcur_normed": "q projection or q-norm: head_dim, head split order, q bias, q-norm eps/weight",
    "Kcur_normed": "k projection or k-norm: n_head_kv, head split, k bias, k-norm eps/weight",
    "kqv_out": "attention core: RoPE (theta, type NORM vs NEOX, partial rot dims, scaling), mask (causal / sliding window), kq scale, softcap, sinks",
    "ffn_inp": "attention output projection (wo, bias) or the residual add (post-attn norm? scaled residual?)",
    "ffn_norm": "FFN norm: type, eps, weight offset; or a missing post-attention norm",
    "ffn_out": "FFN: activation (silu/gelu, tanh approx), gate/up order, parallel vs sequential, MoE routing",
    "l_out": "layer output: residual add, post-FFN norm, or a layer-scale",
    "result_norm": "final norm",
    "logits": "lm_head: tied vs untied embeddings, logit softcap or scale",
}


def softmax64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def kld_per_position(ref_logits: np.ndarray, test_logits: np.ndarray) -> np.ndarray:
    """KL(P_ref || P_test) per row, float64, natural log. Rows are positions."""
    if ref_logits.shape != test_logits.shape:
        raise ValueError(f"logit shapes differ: ref {ref_logits.shape} vs test {test_logits.shape}")
    r = ref_logits.astype(np.float64)
    t = test_logits.astype(np.float64)
    lr = r - r.max(axis=-1, keepdims=True)
    lr = lr - np.log(np.exp(lr).sum(axis=-1, keepdims=True))
    lt = t - t.max(axis=-1, keepdims=True)
    lt = lt - np.log(np.exp(lt).sum(axis=-1, keepdims=True))
    p = np.exp(lr)
    k = (p * (lr - lt)).sum(axis=-1)
    return np.maximum(k, 0.0)   # rounding can give -1e-17


def rel_l2(ref: np.ndarray, test: np.ndarray) -> float:
    r = ref.astype(np.float64).ravel()
    t = test.astype(np.float64).ravel()
    den = np.linalg.norm(r)
    num = np.linalg.norm(r - t)
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return float(num / den)


def probe_order(n_layer: int, names: set[str] | None = None) -> list[str]:
    order = ["tok_embd_out"]
    for il in range(n_layer):
        order += [f"{p}-{il}" for p in LAYER_PROBES]
    order += ["result_norm", "logits"]
    if names is not None:
        order = [n for n in order if n in names]
    return order


def base_name(probe: str) -> str:
    return probe.rsplit("-", 1)[0] if probe[-1:].isdigit() and "-" in probe else probe


@dataclass
class ProbeResult:
    name: str
    shape: tuple
    rel_err: float
    max_abs: float


@dataclass
class Verdict:
    passed: bool
    kld_mean: float
    kld_max: float
    kld_argmax: int
    top1: float
    logit_max_abs: float
    ref_logit_std: float
    probes: list[ProbeResult] = field(default_factory=list)
    first_over: str | None = None
    biggest_jump: str | None = None
    not_compared: list[str] = field(default_factory=list)     # one side only (the other side never made it)
    unknown_both: list[str] = field(default_factory=list)     # on both sides, but not a probe this kit knows: not compared
    n_layer_probes: int = 0                                   # per-layer probes compared (0 = the verdict rests on the logits)
    reasons: list[str] = field(default_factory=list)
    nonfinite_first: str | None = None                        # first probe (graph order) with a NaN or infinity on either side: always a FAIL
    warnings: list[str] = field(default_factory=list)         # a PASS with these is weaker: read them


# What a correct graph gave in the kill test (CPU F32): max KLD 2e-12 to 7e-11, probe rel err at most 3.7e-6.
# The mildest planted bug (RMS eps 1e-6 -> 1e-5) gave max KLD 4.2e-5. KLD grows with the square of the logit error, so 1e-8 warns on a
# bug about 65x milder in error than that one (the probe bar 1e-4 sees about 110x milder); it sits two orders over the correct-graph noise.
KLD_WARN = 1e-8


def judge(ref: dict[str, np.ndarray], test: dict[str, np.ndarray], n_layer: int, *, kld_tol: float = 1e-5,
          layer_tol: float = 1e-4, min_logit_std: float = 0.5, kld_warn: float = KLD_WARN) -> Verdict:
    """ref/test: probe name -> array; both must hold "logits" ([n_tokens, n_vocab]). Probes in only one side are listed as
    not compared. A shape mismatch is a failure at that probe (reported, never reshaped)."""
    if "logits" not in ref or "logits" not in test:
        raise ValueError("both sides need 'logits'")
    with np.errstate(all="ignore"):       # NaN / inf logits are judged explicitly below; numpy's warnings add nothing
        kl = kld_per_position(ref["logits"], test["logits"])
    top1 = float(np.mean(ref["logits"].argmax(-1) == test["logits"].argmax(-1)))
    lmax = float(np.max(np.abs(ref["logits"].astype(np.float64) - test["logits"].astype(np.float64))))
    lstd = float(np.mean(ref["logits"].astype(np.float64).std(axis=-1)))

    both = set(ref) & set(test)
    order = probe_order(n_layer, both)
    known = set(probe_order(n_layer))
    not_compared = sorted((set(ref) | set(test)) - both)
    unknown_both = sorted(n for n in both if n not in known)

    v = Verdict(passed=True, kld_mean=float(kl.mean()), kld_max=float(kl.max()), kld_argmax=int(kl.argmax()), top1=top1,
                logit_max_abs=lmax, ref_logit_std=lstd, not_compared=not_compared, unknown_both=unknown_both,
                n_layer_probes=sum(1 for n in order if n not in ("logits", "tok_embd_out", "result_norm")))
    prev = None
    best_ratio = 0.0
    for name in order:
        r, t = ref[name], test[name]
        bad = [side for side, a in (("reference", r), ("llama.cpp", t)) if not np.isfinite(a).all()]
        if bad:      # NaN or infinity compares false against every tolerance: it must be a failure of its own (Codex review cfc5c2fa #6)
            v.probes.append(ProbeResult(name, tuple(r.shape), float("nan"), float("nan")))
            v.reasons.append(f"non-finite value (NaN or infinity) at {name} in the {' and '.join(bad)} output")
            if v.nonfinite_first is None:
                v.nonfinite_first = name
            if v.first_over is None:
                v.first_over = name
            continue
        if r.shape != t.shape:
            v.probes.append(ProbeResult(name, tuple(t.shape), float("inf"), float("inf")))
            v.reasons.append(f"shape differs at {name}: ref {tuple(r.shape)} vs llama {tuple(t.shape)}")
            if v.first_over is None:
                v.first_over = name
            continue
        e = rel_l2(r, t)
        m = float(np.max(np.abs(r.astype(np.float64) - t.astype(np.float64)))) if r.size else 0.0
        v.probes.append(ProbeResult(name, tuple(r.shape), e, m))
        if v.first_over is None and e > layer_tol:
            v.first_over = name
        if prev is not None and prev > 0 and e > 1e-6:
            ratio = e / prev
            if ratio > best_ratio:
                best_ratio, v.biggest_jump = ratio, name
        prev = max(e, 1e-12)

    if not (math.isfinite(v.kld_mean) and math.isfinite(v.kld_max)) and v.nonfinite_first is None:
        v.reasons.append(f"KLD is not a finite number (mean {v.kld_mean}, max {v.kld_max})")
    if v.kld_mean > kld_tol:
        v.reasons.append(f"mean KLD {v.kld_mean:.3e} > {kld_tol:g}")
    if v.kld_max > kld_tol:
        v.reasons.append(f"max KLD {v.kld_max:.3e} (position {v.kld_argmax}) > {kld_tol:g}")
    if top1 < 1.0:
        v.reasons.append(f"top-1 agreement {top1*100:.2f} % < 100 %")
    if v.first_over is not None:
        v.reasons.append(f"probe {v.first_over} over the per-probe tolerance {layer_tol:g}")
    if lstd < min_logit_std:
        v.reasons.append(f"reference logits too flat (mean std {lstd:.3f} < {min_logit_std}): the KLD bar says little; scale lm_head")
    v.passed = not v.reasons
    if v.passed and v.kld_max > kld_warn:
        v.warnings.append(f"max KLD {v.kld_max:.3e} is above {kld_warn:g}: a correct F32 graph gave 2e-12 to 7e-11 in the kill test, "
                          f"so a small bug (a wrong eps gave 4e-5 on a tiny model, less on a big one) may hide here; read the probe table")
    if v.n_layer_probes == 0:
        v.warnings.append("no per-layer probe was compared: the verdict rests on the logits alone (add the cb names or a --probe-map)")
    else:
        layer_one_side = [n for n in v.not_compared if base_name(n) in LAYER_PROBES]
        if layer_one_side:
            v.warnings.append(f"{len(layer_one_side)} layer probe(s) on one side only ({', '.join(layer_one_side[:8])}"
                              f"{', ...' if len(layer_one_side) > 8 else ''}): those steps are not checked one by one")
    return v


def format_report(v: Verdict, *, header: list[str] | None = None, all_probes: bool = False) -> str:
    out = list(header or [])
    word = ("PASS, with warnings" if v.warnings else "PASS") if v.passed else "FAIL"
    out.append(f"{word}: mean KLD {v.kld_mean:.3e}, max KLD {v.kld_max:.3e} (pos {v.kld_argmax}), "
               f"top-1 {v.top1*100:.2f} %, logit max abs diff {v.logit_max_abs:.3e}, ref logit std {v.ref_logit_std:.3f}, "
               f"{v.n_layer_probes} layer probes compared, {len(v.not_compared)} on one side only")
    for r in v.reasons:
        out.append(f"  reason: {r}")
    for w in v.warnings:
        out.append(f"  warning: {w}")
    if v.first_over:
        b = base_name(v.first_over)
        out.append(f"  first divergence: {v.first_over}  -> {HINTS.get(b, '')}")
        idx = [p.name for p in v.probes].index(v.first_over)
        if idx > 0:
            out.append(f"  last probe still matching: {v.probes[idx-1].name} (rel err {v.probes[idx-1].rel_err:.2e})")
    if v.biggest_jump:
        out.append(f"  biggest error jump: at {v.biggest_jump}")
    if all_probes or len(v.probes) <= 40:
        out.append(f"  {'probe':<16} {'shape':<20} {'rel L2 err':>11} {'max abs':>11}")
        for p in v.probes:
            mark = "  <== first over" if p.name == v.first_over else ""
            out.append(f"  {p.name:<16} {str(p.shape):<20} {p.rel_err:>11.3e} {p.max_abs:>11.3e}{mark}")
    else:
        worst = max(v.probes, key=lambda p: p.rel_err)
        out.append(f"  probe table: {len(v.probes)} rows, not printed here (--all-probes prints them; report.txt has all of them); "
                   f"largest rel err {worst.rel_err:.3e} at {worst.name}")
    if v.not_compared:
        out.append(f"  not compared (one side only): {', '.join(v.not_compared)}")
    if v.unknown_both:
        out.append(f"  not compared (on both sides, not a probe this kit knows; add it to LAYER_PROBES): {', '.join(v.unknown_both)}")
    return "\n".join(out)


def verdict_json(v: Verdict) -> dict:
    d = dict(v.__dict__)
    d["probes"] = [p.__dict__ | {"shape": list(p.shape)} for p in v.probes]
    return d


def load_dump(dir_: str) -> tuple[dict[str, np.ndarray], dict]:
    """Read an arch_kit_dump output folder: index.json, logits.f32, <name>.f32."""
    with open(os.path.join(dir_, "index.json"), encoding="utf-8") as f:
        idx = json.load(f)
    n, nv = idx["n_tokens"], idx["n_vocab"]
    arrs: dict[str, np.ndarray] = {"logits": np.fromfile(os.path.join(dir_, "logits.f32"), dtype=np.float32).reshape(n, nv)}
    for name, meta in idx["tensors"].items():
        a = np.fromfile(os.path.join(dir_, name + ".f32"), dtype=np.float32)
        shape = tuple(meta["shape"])
        if int(np.prod(shape)) != a.size:
            raise ValueError(f"{name}: file has {a.size} values, index says {shape}")
        a = a.reshape(shape)
        if name == "result_output":
            continue   # same as logits (all positions are outputs)
        arrs[name] = a
    return arrs, idx
