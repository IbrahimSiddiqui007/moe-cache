#!/usr/bin/env python3
"""Write a small random-weight Hugging Face checkpoint for the arch-kit kill test (no download): config + safetensors.

  make_tiny.py OUT_DIR [--arch qwen3] [--layers 3] [--hidden 256] [--heads 4] [--kv-heads 2] [--head-dim 64]
               [--ff 512] [--vocab 1024] [--tie] [--seed 0] [--rms-eps 1e-6] [--rope-theta 1e6]

Every parameter is re-drawn after init (seeded), because the transformers init leaves norm weights at 1 and hides norm bugs
(plan review finding 9): norm weights U[0.5, 1.5], linear weights N(0, 1/sqrt(fan_in)), biases N(0, 0.02), embeddings
N(0, 0.02) like real checkpoints, lm_head N(0, 1/sqrt(hidden)) so the logits have spread.
"""
import argparse
import json
import os

ARCHS = {
    # arch: (transformers config class, model class, extra config keys)
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {}),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {}),
    "llama": ("LlamaConfig", "LlamaForCausalLM", {}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--arch", default="qwen3", choices=sorted(ARCHS))
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--tie", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rms-eps", type=float, default=1e-6)
    ap.add_argument("--rope-theta", type=float, default=1e6)
    ap.add_argument("--max-pos", type=int, default=4096)
    a = ap.parse_args()

    import torch
    import transformers

    cfg_cls, model_cls, extra = ARCHS[a.arch]
    cfg = getattr(transformers, cfg_cls)(
        vocab_size=a.vocab, hidden_size=a.hidden, intermediate_size=a.ff, num_hidden_layers=a.layers,
        num_attention_heads=a.heads, num_key_value_heads=a.kv_heads, head_dim=a.head_dim, rms_norm_eps=a.rms_eps,
        rope_theta=a.rope_theta, max_position_embeddings=a.max_pos, tie_word_embeddings=a.tie,
        torch_dtype="float32", **extra)
    torch.manual_seed(a.seed)
    model = getattr(transformers, model_cls)(cfg).to(torch.float32)
    g = torch.Generator().manual_seed(a.seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(torch.rand(p.shape, generator=g) + 0.5)
            elif name.endswith("bias"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            elif "embed_tokens" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            elif "lm_head" in name:
                p.copy_(torch.randn(p.shape, generator=g) / a.hidden ** 0.5)
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
        if a.tie:
            # tied: the embedding is also the head; scale it so logits have spread (embedding rows ~ N(0, 1/sqrt(hidden)))
            model.get_input_embeddings().weight.mul_(1.0 / (0.02 * a.hidden ** 0.5))
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    with open(os.path.join(a.out, "arch_kit_tiny.json"), "w", encoding="utf-8") as f:
        json.dump(vars(a), f, indent=1)
    print(f"make_tiny: {model_cls} {sum(p.numel() for p in model.parameters())} params -> {a.out}")


if __name__ == "__main__":
    main()
