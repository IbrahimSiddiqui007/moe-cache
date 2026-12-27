#!/usr/bin/env python3
"""arch-kit logit parity (TOOLS-1768): one command that says whether a llama.cpp graph matches the PyTorch reference.

  python3 patches/arch_kit/parity.py --hf HF_DIR --llama-src LLAMA_SRC --llama-build LLAMA_BUILD [options]

Steps:
  1. HF_DIR (config.json + *.safetensors) -> F32 GGUF with LLAMA_SRC's own convert_hf_to_gguf.py (cached by content hash;
     --dummy-vocab writes no tokenizer, only vocab_size, for checkpoints that ship none; --gguf F skips this step).
  2. The reference: transformers AutoModelForCausalLM, float32, CPU, eager attention, fixed threads, deterministic
     algorithms; forward hooks record the probes of the probe map (default: llama-like decoder layers).
  3. arch_kit_dump (built here against LLAMA_BUILD) runs the same token ids on llama.cpp's CPU backend with KV F32,
     flash attention off, one ubatch, and every LLAMA_* / GGML_* environment switch cleared (our patches' switches: the
     launcher's --exact state).
  4. Report: per-position KL(P_ref || P_llama), top-1, every probe's relative L2 error, the first probe over tolerance
     with a hint of what usually breaks there. Exit 0 = PASS, 1 = FAIL, 2 = setup error.

Needs: numpy (always); torch + transformers (+ safetensors) for steps 1-2; a C++17 compiler for step 3.
"""
from __future__ import annotations

import os
import sys


def trusted_pythonpath(entries, cwd=None) -> list[str]:
    """Search-path entries safe to use or hand to a child: nonempty, absolute, not the working directory (an empty entry or a relative one
    imports from the current folder, which can be an untrusted checkpoint folder: Codex review cfc5c2fa #3)."""
    here = os.path.normcase(os.path.realpath(cwd if cwd is not None else os.getcwd()))
    return [e for e in entries if e and os.path.isabs(e) and os.path.normcase(os.path.realpath(e)) != here]


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [HERE] + [e for e in trusted_pythonpath(sys.path) if e != HERE]      # first, before any other import (Codex review cfc5c2fa #3, critic F4)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from typing import NoReturn  # noqa: E402

import arch_kit_report as rep  # noqa: E402

DEFAULT_PROBE_MAP = {
    "embed": "model.embed_tokens",
    "layers": "model.layers",
    "final_norm": "model.norm",
    "per_layer": {
        "attn_norm": "input_layernorm",
        "Qcur_normed": "self_attn.q_norm",
        "Kcur_normed": "self_attn.k_norm",
        "kqv_out": "in:self_attn.o_proj",
        "ffn_norm": "post_attention_layernorm",
        "ffn_out": "mlp",
        "l_out": ".",
    },
    # ffn_inp = layer input + attention block output (the residual after attention): HF has no module for it
    "derived": {"ffn_inp": ["in:.", "self_attn"]},
}


def die(msg: str, code: int = 2) -> NoReturn:
    print(f"parity: {msg}", file=sys.stderr)
    sys.exit(code)


def sha_files(paths: list[str], extra: str = "") -> str:
    h = hashlib.sha256(extra.encode())
    for p in sorted(paths):
        h.update(os.path.relpath(p).encode() if not os.path.isabs(p) else os.path.basename(p).encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def converter_sources(src: str) -> list[str]:
    out = [os.path.join(src, "convert_hf_to_gguf.py")]
    for d in ("conversion", os.path.join("gguf-py", "gguf")):
        full = os.path.join(src, d)
        for root, _, files in os.walk(full):
            out += [os.path.join(root, f) for f in files if f.endswith(".py")]
    return out


# ---------------------------------------------------------------- step 1: convert
def convert(args, work: str, scratch: str) -> str:
    if args.gguf:
        return args.gguf
    hf_files = [os.path.join(args.hf, f) for f in os.listdir(args.hf)
                if f.endswith((".json", ".safetensors", ".model", ".txt", ".py"))]
    if not any(f.endswith(".safetensors") for f in hf_files):
        die(f"{args.hf}: no *.safetensors")
    key = sha_files(hf_files + converter_sources(args.llama_src), extra=f"dummy={args.dummy_vocab}")
    out = os.path.join(work, f"model-{key}-f32.gguf")
    if os.path.exists(out):
        print(f"parity: GGUF cached: {out}")
        return out
    cmd = [sys.executable, os.path.join(HERE, "convert_dummy_vocab.py") if args.dummy_vocab
           else os.path.join(args.llama_src, "convert_hf_to_gguf.py")]
    if args.dummy_vocab:
        cmd.append(args.llama_src)
    cmd += [args.hf, "--outtype", "f32", "--outfile", out + ".tmp"]
    print("parity: convert:", " ".join(cmd))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(trusted_pythonpath([os.path.join(args.llama_src, "gguf-py")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)))
    try:
        if os.path.lexists(out + ".tmp"):
            os.unlink(out + ".tmp")        # a leftover (or a planted link) is removed, never written through
    except OSError as e:
        die(f"{out}.tmp is in the way and cannot be removed ({e})")
    r = subprocess.run(cmd, env=env, capture_output=True, encoding="utf-8", errors="replace", cwd=scratch)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
        die("conversion failed")
    os.replace(out + ".tmp", out)
    return out


# ---------------------------------------------------------------- step 2: reference
def _resolve(root, path: str):
    if path in (".", ""):
        return root
    try:
        return root.get_submodule(path)
    except AttributeError:
        return None


def _first_tensor(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)) and x and isinstance(x[0], torch.Tensor):
        return x[0]
    return getattr(x, "last_hidden_state", None)


def run_reference(args, ids: list[int], probe_map: dict) -> tuple[dict, int, dict]:
    import numpy as np
    try:
        import torch
        import transformers
    except ImportError as e:
        die(f"the reference needs torch and transformers ({e}); see patches/arch_kit/README.md 'Setup'")
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.hf, dtype=torch.float32, attn_implementation="eager", trust_remote_code=args.trust_remote_code)
    model.eval()
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    n_layer = int(cfg.num_hidden_layers)

    rec: dict[str, "np.ndarray"] = {}
    missing: list[str] = []
    hooks = []

    def save(name):
        def fn(t):
            if t is None:
                return
            a = t.detach().to(torch.float32).cpu().numpy()
            if a.ndim >= 1 and a.shape[0] == 1:
                a = a[0]
            rec[name] = a
        return fn

    def add(module, spec_kind, cb):
        if spec_kind == "in":
            def pre(mod, a, kw):
                cb(a[0] if a else kw.get("hidden_states"))
            hooks.append(module.register_forward_pre_hook(pre, with_kwargs=True))
        else:
            def post(mod, a, out):
                cb(_first_tensor(out))
            hooks.append(module.register_forward_hook(post))

    def split(spec: str):
        return ("in", spec[3:]) if spec.startswith("in:") else ("out", spec[4:] if spec.startswith("out:") else spec)

    emb = _resolve(model, probe_map["embed"])
    if emb is not None:
        add(emb, "out", save("tok_embd_out"))
    else:
        missing.append(probe_map["embed"])
    fn = _resolve(model, probe_map["final_norm"])
    if fn is not None:
        add(fn, "out", save("result_norm"))
    else:
        missing.append(probe_map["final_norm"])
    layers = _resolve(model, probe_map["layers"])
    if layers is None:
        die(f"probe map: no module {probe_map['layers']!r} (pass --probe-map)")
    parts: dict[str, dict[int, "np.ndarray"]] = {}
    for il, layer in enumerate(layers):
        for pname, spec in probe_map["per_layer"].items():
            kind, path = split(spec)
            m = _resolve(layer, path)
            if m is None:
                missing.append(f"layers.{il}.{path}") if il == 0 else None
                continue
            add(m, kind, save(f"{pname}-{il}"))
        for dname, specs in probe_map.get("derived", {}).items():
            for j, spec in enumerate(specs):
                kind, path = split(spec)
                m = _resolve(layer, path)
                if m is None:
                    continue
                key = f"{dname}-{il}#{j}"

                def cbd(t, key=key):
                    if t is not None:
                        a = t.detach().to(torch.float32).cpu().numpy()
                        parts.setdefault(key, {})[0] = a[0] if a.shape[0] == 1 else a
                add(m, kind, cbd)

    with torch.no_grad():
        out = model(torch.tensor([ids], dtype=torch.long), use_cache=False)
    for h in hooks:
        h.remove()
    rec["logits"] = out.logits[0].to(torch.float32).numpy()
    for dname, specs in probe_map.get("derived", {}).items():
        for il in range(n_layer):
            ks = [f"{dname}-{il}#{j}" for j in range(len(specs))]
            if all(k in parts for k in ks):
                rec[f"{dname}-{il}"] = sum(parts[k][0].astype(np.float64) for k in ks).astype(np.float32)
    info = {"transformers": transformers.__version__, "torch": torch.__version__, "n_layer": n_layer,
            "hf_class": type(model).__name__, "missing_modules": missing}
    return rec, n_layer, info


# ---------------------------------------------------------------- step 3: llama.cpp dump
def build_dump(args, scratch: str) -> str:
    """Compile the kit's own source into the invocation's private scratch folder and return that output. Nothing already on disk is ever
    run (a checkpoint folder can hold a file of the same name with a fresh timestamp: Codex review cfc5c2fa #1)."""
    src = os.path.join(HERE, "dump", "arch_kit_dump.cpp")
    exe = os.path.join(scratch, "arch_kit_dump")
    bindir = os.path.join(args.llama_build, "bin")
    libs = [os.path.join(bindir, f) for f in os.listdir(bindir) if f.startswith("libllama.so")] if os.path.isdir(bindir) else []
    if not libs:
        die(f"{bindir}: no libllama.so (build llama.cpp with -DBUILD_SHARED_LIBS=ON, the default)")
    L = args.llama_src
    cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", src, "-o", exe,
           f"-I{L}/include", f"-I{L}/ggml/include", f"-I{L}/common", f"-I{L}/vendor",
           f"-L{bindir}", f"-Wl,-rpath,{bindir}", "-lllama-common", "-lllama", "-lggml", "-lggml-base"]
    print("parity: build dump:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", cwd=scratch)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-6000:])
        die("building arch_kit_dump failed")
    return exe


def write_file(path: str, text: str) -> None:
    """Write a user-visible file without following a link at its name: a new file next to it, then a rename (which replaces a link, not its target)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    if os.path.lexists(tmp):
        os.unlink(tmp)
    with open(tmp, "x", encoding="utf-8") as f:      # "x" = O_EXCL: never opens an existing path or a link
        f.write(text)
    os.replace(tmp, path)


def run_dump(args, exe: str, gguf: str, ids: list[int], work: str, scratch: str) -> tuple[dict, dict, list[str]]:
    """Run the dump tool with every file it makes inside the private scratch folder, which is created fresh for this call and deleted by the
    caller as a whole (Codex review cfc5c2fa #2). Only the log is copied to the user's work folder."""
    d = os.path.join(scratch, "dump")
    os.mkdir(d)
    tok = os.path.join(scratch, "tokens.txt")
    with open(tok, "x", encoding="utf-8") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    env = {k: v for k, v in os.environ.items() if not (k.startswith("LLAMA_") or k.startswith("GGML_"))}
    cleared = sorted(k for k in os.environ if k not in env)
    cmd = [exe, "--model", gguf, "--tokens", tok, "--out", d, "--threads", str(args.threads), "--device", args.device]
    # started in the build's own bin folder, never the caller's: a GGML_BACKEND_DL build loads libggml-* from the current folder too (critic F1)
    r = subprocess.run(cmd, env=env, capture_output=True, encoding="utf-8", errors="replace", cwd=os.path.join(args.llama_build, "bin"))
    log = r.stderr
    write_file(os.path.join(work, "dump.log"), log)
    if r.returncode != 0:
        sys.stderr.write(log[-6000:])
        die("arch_kit_dump failed (log: %s)" % os.path.join(work, "dump.log"))
    arrs, idx = rep.load_dump(d)
    exact = [ln for ln in log.splitlines() if "exact conditions" in ln or "not written" in ln]
    return arrs, idx, cleared + exact


# ---------------------------------------------------------------- main
def parse_ids(args, n_vocab: int) -> list[int]:
    if args.tokens:
        if os.path.exists(args.tokens):
            with open(args.tokens, encoding="utf-8") as f:
                txt = f.read()
        else:
            txt = args.tokens
        return [int(x) for x in txt.replace(",", " ").split()]
    import numpy as np
    rng = np.random.default_rng(args.seed)
    return [int(x) for x in rng.integers(0, n_vocab, size=args.prompt_len)]


def gguf_types(args, gguf: str) -> dict[str, int]:
    """Tensor type counts of the GGUF, read with the tree's own gguf-py ({} when it cannot be read: the header says so)."""
    sys.path.insert(0, os.path.join(args.llama_src, "gguf-py"))
    try:
        from gguf import GGUFReader
        out: dict[str, int] = {}
        for t in GGUFReader(gguf).tensors:
            out[t.tensor_type.name] = out.get(t.tensor_type.name, 0) + 1
        return out
    except Exception as e:   # a reader that does not fit this GGUF must not stop the report
        print(f"parity: could not read the GGUF tensor types ({type(e).__name__}: {e})", file=sys.stderr)
        return {}
    finally:
        sys.path.pop(0)


def default_work(hf: str) -> str:
    """Reports and the cached GGUF go to the user's cache, keyed by the model folder: never into the (untrusted) model folder itself."""
    base = os.path.abspath(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"))      # absolute: the converter runs from another folder (critic F3)
    return os.path.join(base, "arch_kit", hashlib.sha256(os.path.abspath(hf).encode()).hexdigest()[:12])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, help="Hugging Face model folder (config.json + *.safetensors)")
    ap.add_argument("--llama-src", required=True, help="llama.cpp source tree (b13565 + patches/llama.cpp + your arch)")
    ap.add_argument("--llama-build", required=True, help="its CMake build folder (bin/libllama.so ...)")
    ap.add_argument("--gguf", help="use this GGUF, skip the conversion (it must be F32 for the gate)")
    ap.add_argument("--dummy-vocab", action="store_true", help="convert without a tokenizer (vocab_size only)")
    ap.add_argument("--tokens", help="token ids: a file or a list '1,2,3' (default: random ids, --prompt-len, --seed)")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "all"], help="all = offload to GPUs too (reported, not the gate)")
    ap.add_argument("--probe-map", help="JSON probe map for a non-llama-like HF layout (see README)")
    ap.add_argument("--trust-remote-code", action="store_true", help="run the checkpoint's own modeling code (read it first)")
    ap.add_argument("--kld-tol", type=float, default=1e-5, help="the gate: mean and max KLD at or under this")
    ap.add_argument("--kld-warn", type=float, default=rep.KLD_WARN,
                    help="a PASS with max KLD over this is printed 'PASS, with warnings' (correct graphs gave 2e-12 to 7e-11)")
    ap.add_argument("--layer-tol", type=float, default=1e-4)
    ap.add_argument("--min-logit-std", type=float, default=0.5)
    ap.add_argument("--work", help="folder for the reports and the cached GGUF (default: <user cache>/arch_kit/<hash of --hf>, never inside the model folder); "
                    "the compiled dump tool and its scratch files are always made in a fresh private temp folder and deleted at the end")
    ap.add_argument("--all-probes", action="store_true", help="print the whole probe table here too (report.txt always has it)")
    args = ap.parse_args(argv)

    for p in (args.hf, args.llama_src, args.llama_build):
        if not os.path.isdir(p):
            die(f"{p}: not a folder")
    for k in ("hf", "llama_src", "llama_build", "gguf", "probe_map"):      # resolved once, before any child runs from another folder
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    work = os.path.abspath(args.work) if args.work else default_work(args.hf)
    os.makedirs(work, exist_ok=True)
    probe_map = DEFAULT_PROBE_MAP
    if args.probe_map:
        with open(args.probe_map, encoding="utf-8") as f:
            probe_map = json.load(f)
    with open(os.path.join(args.hf, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)
    ids = parse_ids(args, int(tcfg["vocab_size"]))

    scratch = tempfile.mkdtemp(prefix="arch_kit_")      # private (mode 0700), fresh, outside the model folder; removed whole at the end
    try:
        return _run(args, work, scratch, probe_map, tcfg, ids)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)       # rmtree unlinks a link, never follows it


def _run(args, work, scratch, probe_map, tcfg, ids) -> int:
    t0 = time.time()
    gguf = convert(args, work, scratch)
    exe = build_dump(args, scratch)
    test, idx, exact_lines = run_dump(args, exe, gguf, ids, work, scratch)
    ref, n_layer, info = run_reference(args, ids, probe_map)
    v = rep.judge(ref, test, n_layer, kld_tol=args.kld_tol, layer_tol=args.layer_tol, min_logit_std=args.min_logit_std,
                  kld_warn=args.kld_warn)
    types = gguf_types(args, gguf)
    if types and set(types) != {"F32"}:
        v.warnings.append(f"the GGUF is not all F32 ({', '.join(f'{k} x{n}' for k, n in sorted(types.items()))}): "
                          "the gate is meant for an F32 GGUF; a FAIL here may be quantization, not the graph")

    patches = ""
    pf = os.path.join(args.llama_src, "PATCHES-applied.txt")
    if os.path.exists(pf):
        with open(pf, encoding="utf-8") as f:
            patches = f.readline().strip()
    header = [
        f"arch-kit parity: {info['hf_class']} ({tcfg.get('model_type', '?')}), {n_layer} layers, {len(ids)} tokens, "
        f"gguf {os.path.basename(gguf)} (tensor types: {', '.join(f'{k} x{n}' for k, n in sorted(types.items())) or 'not read'})",
        f"  reference: transformers {info['transformers']}, torch {info['torch']}, float32, CPU, eager attention, "
        f"{args.threads} threads, deterministic",
        f"  llama.cpp: {args.llama_src} (patches {patches or 'none listed'}), build {args.llama_build}",
        *[f"  {ln.strip()}" for ln in exact_lines if ln.startswith("arch_kit_dump")],
        f"  cleared env: {', '.join(k for k in exact_lines if not k.startswith('arch_kit_dump')) or 'none set'}",
    ]
    if info["missing_modules"]:
        header.append(f"  reference modules not in this model (probes skipped): {', '.join(info['missing_modules'])}")
    if args.device != "cpu":
        header.append("  NOTE: --device all is reported, not the gate (the gate is CPU F32)")
    print(rep.format_report(v, header=header, all_probes=args.all_probes))
    print(f"  ({time.time() - t0:.1f} s; report and JSON in {work})")
    write_file(os.path.join(work, "report.txt"), rep.format_report(v, header=header, all_probes=True) + "\n")
    write_file(os.path.join(work, "report.json"), json.dumps(rep.verdict_json(v) | {"info": info, "ids": ids, "gguf": gguf}, indent=1, default=str))
    return 0 if v.passed else 1


if __name__ == "__main__":
    sys.exit(main())
