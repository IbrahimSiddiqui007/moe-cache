# Adding a new architecture (runbook)

In b13565 an architecture is a class `llama_model_<arch>` declared in `src/models/models.h` and written in `src/models/<arch>.cpp`. It has `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` and a nested `graph : llm_graph_context` that builds the layers. CMake picks up every `src/models/*.cpp`. The converter side is gguf-py's `MODEL_ARCH`, the name and tensor tables, and a `@ModelBase.register` class in `conversion/*.py` listed in `conversion/__init__.py`.

| Step | Do | Check |
|---|---|---|
| 1 | Read the checkpoint's `config.json` and its modeling file (in transformers, or the repo's own `modeling_*.py`). Write down every difference from the closest llama.cpp architecture: norm type and place, q/k norm, biases, RoPE type, theta, scaling and partial dims, attention scale, softcap, sliding window pattern, MoE routing (softmax or sigmoid, top-k, normalisation, shared experts), activation, embedding scale, tied head, logit softcap. | The list goes in the patch's README section. |
| 2 | `python3 patches/arch_kit/touch_points.py --llama-src <tree> --like <closest> --new <arch>` | Every MUST line has a copy for the new arch. Every DECIDE line has a decision: in or out. Read the CHILD lines for quirks of the closest arch. |
| 3 | Copy `template/model.cpp.tmpl` (or the closest arch's model file) to `src/models/<arch>.cpp`. Add the struct to `models.h`, then the enum, name table and factory case. Edit hparams, tensors and graph for each difference from step 1, using the ggml helpers the template names. Keep the probe names (`attn_norm`, `Qcur_normed`, `kqv_out`, `ffn_inp`, `ffn_norm`, `ffn_out`, `l_out`, `result_norm`) and add `cb(inpL, "tok_embd_out", -1)`. | It builds: `cmake --build build-cpu --target llama`. |
| 4 | Converter: add `MODEL_ARCH.<X>`, its name and its tensor list in `gguf-py/gguf/constants.py`, plus a converter class. Usually that is a subclass of the closest one with `model_arch` set, `set_gguf_parameters` for new keys, and `modify_tensors` for renames or splits. Register the checkpoint's `architectures` name in the class decorator and in `TEXT_MODEL_MAP`. | `convert_hf_to_gguf.py <hf> --outtype f32` writes a GGUF that loads. |
| 5 | Parity on a small checkpoint of the new family. If there is none, make one: shrink `config.json` (layers 3, hidden 256), save random weights with `make_tiny.py` or with the family's own model class, then run `parity.py --dummy-vocab`. | PASS with no warnings. On FAIL, fix the first divergence it names and run again. A warning is read and either explained or fixed. |
| 6 | Parity on the real checkpoint (the smallest size of the family) when its F32 copy fits in RAM (about 4 bytes per parameter, twice: reference plus GGUF). | PASS with no warnings at 64 and 512 tokens, once with random ids and once with the ids of a real text (`--tokens`). Use 2x the sliding window for a model that has one. |
| 7 | `tests/test-llama-archs` in the tree: add the arch to its per-arch cases (a DECIDE line of step 2). It checks CPU against the other backends on random weights. | `build-cpu/bin/test-llama-archs` passes for it. |
| 8 | The usual patch rules (`patches/llama.cpp/README.md`): one patch file `01xx-arch-<arch>.patch` made with `git diff` in the tree, its README section, the identity CI, and a review by a second reader. | CI green, review passed for the commit. |

## What a first divergence usually means

`parity.py` prints a hint with the probe. In short:

| First probe over tolerance | Look at |
|---|---|
| `tok_embd_out` | tensor name mapping or transpose in the converter; an embedding scale |
| `attn_norm-0` | norm type and eps (`--dummy-vocab` runs keep the config's eps); a `1 + w` weight offset; at layer 0 also the embedding |
| `Qcur_normed` / `Kcur_normed` | head_dim, the head split order (some converters permute q/k for RoPE), q/k bias, q/k norm |
| `kqv_out` with q/k fine | RoPE (theta, NORM vs NEOX in `llama_model_rope_type`, partial dims, scaling), the mask (causal, sliding window size and pattern), kq scale, softcap, sinks |
| `ffn_inp` | the output projection, a post-attention norm, a scaled residual |
| `ffn_norm` | its type and eps, or a norm that is missing |
| `ffn_out` | activation (silu, gelu, gelu tanh), gate/up order, MoE routing |
| `l_out` | post-FFN norm, residual, layer scale |
| only the late layers | a per-layer pattern (sliding vs full attention every N layers, a dense-then-MoE switch) |
| `logits` only | tied head, logit softcap or scale |

## Dead ends to avoid

- **Do not gate on a quantized or GPU run.** Fix the graph at F32 on CPU first. Then check quant quality with the same-meaning gate (`tools/quality_gate.py`).
- **Do not trust a random-weight model alone.** Its activations are small and smooth. Step 6 with real weights is what catches scale-dependent bugs (overflow, an eps that only matters at small norms).
- **Do not copy a CHILD architecture's quirks.** A class built on the closest one may override its hparams or tensors. Read the CHILD list from step 2 before copying.
