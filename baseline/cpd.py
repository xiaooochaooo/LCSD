"""Context Perturbation Discrepancy: full prefix vs last k tokens."""
import math

from _common import chunks, forward, gold, run


def score(model, ids, args, _peer):
    k = args.context_tokens
    if k < 1:
        raise ValueError("--context-tokens must be positive")
    if ids.numel() <= k:
        return None
    windows = ids.unfold(0, k, 1)
    residual = variance = 0.0
    for start, end, full, y in chunks(model, ids, args.token_chunk_size):
        first = max(start, k - 1)
        if first >= end:
            continue
        short_states = forward(model, windows[first-k+1:end-k+1].contiguous()).last_hidden_state
        short = model.head(short_states[:, -1, :]).float()
        full = full[first-start:]
        diff = full - short
        probs = full.softmax(-1)
        centered = diff - (probs * diff).sum(-1, keepdim=True)
        residual += float(gold(centered, y[first-start:]).double().sum())
        variance += float((probs * centered.square()).double().sum())
    return residual / math.sqrt(max(variance, 1e-8))


def options(parser):
    parser.add_argument("--context-tokens", type=int, default=1)


if __name__ == "__main__":
    run("CPD", score, options)
