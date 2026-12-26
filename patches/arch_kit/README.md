# arch kit: add a new model architecture to the bundled llama.cpp

The kit for a model whose architecture llama.cpp does not have yet (TOOLS-1768). It does three things:

| Piece | What it does |
|---|---|
| `touch_points.py` | Lists every place in the llama.cpp tree that names the closest existing architecture: what a new one must copy (MUST), per-architecture lists it may belong to (DECIDE), and architectures built on it (CHILD). Read-only. |
| `template/model.cpp.tmpl` | An annotated model file (hparams, tensors, graph) with the probe names the harness compares and a note for each common difference (q/k norm, biases, sliding window, MoE, embedding scale, softcap). |
| `parity.py` | One command: converts the Hugging Face checkpoint to an F32 GGUF, runs the PyTorch reference and llama.cpp on the same token ids, and says PASS (KLD <= 1e-5) or names the first probe that differs. |

The steps for a new model are in [ADD_ARCH.md](ADD_ARCH.md).

## Setup (once, laptop)

```bash
python3 -m venv --system-site-packages ~/.cache/moe-cache-archkit/venv
~/.cache/moe-cache-archkit/venv/bin/pip install transformers safetensors tokenizers huggingface_hub sentencepiece protobuf
```

`--system-site-packages` reuses an installed torch. Measured on our laptop 2026-12-26: transformers 5.27.1 with torch 2.15.0, 195 MB of venv. The llama.cpp tree is b13565 with `patches/llama.cpp` applied (`tools/apply_llama_patches.sh`), built with shared libraries (the default). A CPU-only build is enough: `cmake -B build-cpu -DGGML_VULKAN=OFF && cmake --build build-cpu --target llama llama-common`.

## The parity check

```bash
PY=~/.cache/moe-cache-archkit/venv/bin/python
$PY patches/arch_kit/parity.py --hf <hf_folder> --llama-src <llama.cpp> --llama-build <llama.cpp>/build-cpu
```

| Option | Default | Meaning |
|---|---|---|
| `--tokens` | random ids | a file or `1,2,3`; otherwise `--prompt-len 64 --seed 0` random ids in the vocab |
| `--prompt-len` | 64 | use 512 or more for sliding window or long RoPE; the whole prompt is one ubatch |
| `--dummy-vocab` | off | the checkpoint has no tokenizer (test models): the GGUF gets `vocab_size` only |
| `--gguf` | convert | use this GGUF; it must be F32 for the gate |
| `--probe-map` | llama-like | a JSON map for other Hugging Face layouts (below) |
| `--trust-remote-code` | off | run the checkpoint's own modeling code (read it first) |
| `--device all` | `cpu` | also offload to GPUs: the report is printed but it is not the gate (not run yet: a GPU model run on the laptop must run alone) |
| `--kld-tol` / `--layer-tol` | 1e-5 / 1e-4 | the bars |

What it holds fixed, so a difference is the graph and not the setup:

| Side | Conditions |
|---|---|
| Reference | float32, CPU, eager attention, `torch.use_deterministic_algorithms(True)`, `--threads` threads |
| llama.cpp | CPU backend only, KV cache F32, flash attention off, no KQV or op offload, one sequence, `n_ctx = n_batch = n_ubatch` = prompt length (the dump refuses a split), every position outputs logits, every `LLAMA_*` and `GGML_*` environment variable cleared (our patches' switches off: the `--exact` state). The report prints all of it. |

**PASS** means all of these hold:
- mean and max per-position KL(P_ref || P_llama) <= 1e-5;
- top-1 agrees at 100 % of positions;
- every probe's relative L2 error is <= 1e-4;
- the reference logits are not flat (mean std >= 0.5, otherwise the KLD bar says little).

Otherwise the report gives **FAIL** with each reason, the first probe over tolerance, the last probe that still matched, and a hint of what usually breaks there. The report goes to the terminal and to `<work>/report.txt` and `report.json` (default `<hf>/.arch_kit/`). Exit code 0 = PASS, 1 = FAIL, 2 = setup error.

### Probes

The dump keeps the graph tensors named by `cb(cur, "<name>", il)` that the probe map knows. The reference records the same points with forward hooks.

| llama.cpp name | Hugging Face module (default map) |
|---|---|
| `tok_embd_out` | `model.embed_tokens` (needs `cb(inpL, "tok_embd_out", -1)` in the model file; b13565 does not name it) |
| `attn_norm-i` | `model.layers[i].input_layernorm` |
| `Qcur_normed-i`, `Kcur_normed-i` | `.self_attn.q_norm`, `.self_attn.k_norm` |
| `kqv_out-i` | the input of `.self_attn.o_proj` (attention before the output projection) |
| `ffn_inp-i` | the layer input + `.self_attn` output (the residual after attention) |
| `ffn_norm-i` | `.post_attention_layernorm` |
| `ffn_out-i` | `.mlp` |
| `l_out-i` | `model.layers[i]` |
| `result_norm` | `model.norm` |
| `logits` | the model's logits |

A probe that exists on one side only is listed as "not compared", never dropped silently.

### Probe maps

Pass a JSON with the same keys as `DEFAULT_PROBE_MAP` in `parity.py`:
- `embed`, `layers`, `final_norm`: module paths;
- `per_layer`: llama.cpp name -> module path inside a layer; `in:` takes the module's input, `.` is the layer itself;
- `derived`: a name that is the sum of several hooks.

A new llama.cpp probe name also goes into the dump's `--filter` default (`dump/arch_kit_dump.cpp`) and into `LAYER_PROBES` (`arch_kit_report.py`).

## Kill test (2026-12-26, laptop, CPU F32, 4 threads; reference transformers 5.27.1 / torch 2.15.0)

Run on stock llama.cpp b13565 first, then on our fork (b13565 + all `patches/llama.cpp` patches, CPU build). The results match on both.

| Run | Model | Stock b13565 | Our fork |
|---|---|---|---|
| K1 | random-weight Qwen3 (3 layers, hidden 256, head_dim 64, GQA 4/2, vocab 1024), untied, 64 / 512 tokens | PASS: max KLD 2.1e-12 / 6.7e-11 | PASS: max KLD 2.1e-12 / 6.7e-11 |
| K1 tied | same, tied embeddings, 64 / 512 tokens | PASS: max KLD 1.8e-12 / 4.2e-11 | PASS: max KLD 1.8e-12 / 4.2e-11 |
| K2 | K1 with q-norm removed from `src/models/qwen3.cpp` (fork build) | not run | FAIL: max KLD 0.17, top-1 53 %, first divergence `Qcur_normed-0`; `attn_norm-0` and `Kcur_normed-0` still match |
| K2b | K1 with the GGUF's RMS eps changed 1e-6 -> 1e-5 | FAIL, first divergence `attn_norm-0` | not run |
| K2c | K1 with RoPE theta 1e6 -> 1e4 | FAIL, first divergence `kqv_out-0`; `Kcur_normed-0` still matches | not run |
| K3 | Qwen/Qwen3-0.6B (real weights, real converter and tokenizer), 64 tokens | PASS: max KLD 2.9e-11 | PASS: max KLD 2.9e-11 |

In every PASS, top-1 agreement is 100 % and every probe's relative error is about 1e-6 or less.

`make_tiny.py` writes the random-weight models. It re-draws every weight, because the default init leaves norm weights at 1 and would hide norm bugs.

## Limits

- The gate is CPU F32. GPU backends and quantized types are reported, not gated: their differences are not graph bugs.
- The kit only covers graphs built from existing ggml ops. A model that needs a new op needs an op patch first.
- Token ids are compared, not text. Tokenizer parity is the converter's and the ingest's job (TOOLS-1769).
- Recurrent, SSM and multimodal models dump fine, but they need their own probe map.
- RoPE scaling is checked only up to the prompt length that was run.
