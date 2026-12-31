"""Analytic Fast-DetectGPT, single-surrogate setting."""
import math

from _common import chunks, gold, run


def score(model, ids, args, _peer):
    observed = variance = 0.0
    for _, _, logits, y in chunks(model, ids, args.token_chunk_size):
        probs = logits.softmax(-1)
        centered = logits - (probs * logits).sum(-1, keepdim=True)
        observed += float(gold(centered, y).double().sum())
        variance += float((probs * centered.square()).double().sum())
    return observed / math.sqrt(max(variance, 1e-12))


if __name__ == "__main__":
    run("Fast-DetectGPT", score)
