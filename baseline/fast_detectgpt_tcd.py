"""Analytic Fast-DetectGPT + TCD. https://github.com/RecursionM/TCD"""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from _common import forward, gold, run


def options(parser):
    parser.add_argument("--attention-chunk-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)


def entropy(q, k, scale, size):
    # Single unpadded causal document. Q/K already include RoPE and QK norm.
    n = q.size(2)
    k = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
    pos = torch.arange(n, device=q.device)
    blocks = []
    for i in range(0, n, size):
        j = min(n, i + size)
        logits = (q[:, :, i:j] @ k[:, :, :j].transpose(-1, -2)).float()
        logits.mul_(scale).masked_fill_(pos[:j] > pos[i:j, None], -torch.inf)
        prob = logits.softmax(-1)
        blocks.append(-(prob * (prob + 1e-10).log()).sum(-1).mean(1)[0])
        del prob, logits
    return torch.cat(blocks)


def score(model, ids, args, _peer):
    if args.temperature <= 0 or args.attention_chunk_size < 1:
        raise ValueError("Temperature and attention chunk size must be positive.")
    cfg = model.backbone.config
    if cfg._attn_implementation != "sdpa" or getattr(cfg, "use_sliding_window", False):
        raise ValueError("TCD requires full causal SDPA attention.")
    layers = []
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def capture(module, query, key, value, *a, **kw):
        scale = kw.get("scaling") or query.size(-1) ** -0.5
        layers.append(entropy(query, key, scale, args.attention_chunk_size))
        return sdpa(module, query, key, value, *a, **kw)

    # Keep SDPA's original output and retain only one entropy vector per layer.
    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture
    try:
        states = forward(model, ids).last_hidden_state[0, :-1]
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa
    if len(layers) != cfg.num_hidden_layers:
        raise RuntimeError("Failed to capture all attention layers.")
    h = torch.stack(layers)
    means = h.mean(1)
    late = torch.arange(len(h), device=h.device) > (len(h) - 1) // 2
    selected = late & (means < means.mean())
    if not selected.any():
        selected = late
    # Official TCD uses attention at the observed token, not the previous row.
    w = (-h[selected, 1:].mean(0) / args.temperature).softmax(0).double()
    num, var = w.new_zeros(()), w.new_zeros(())
    for i in range(0, len(states), args.token_chunk_size):
        j = min(len(states), i + args.token_chunk_size)
        z = model.head(states[i:j]).float()
        p = z.softmax(-1)
        delta = z - (p * z).sum(-1, keepdim=True)
        num += w[i:j] @ gold(delta, ids[1+i:1+j]).double()
        var += w[i:j].square() @ (p * delta.square()).sum(-1).double()
    return num / (var.sqrt() + 1e-8)


if __name__ == "__main__":
    run("Fast-DetectGPT+TCD", score, options)
