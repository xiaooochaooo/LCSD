"""Normalized Temperature Sensitivity (NTS)."""
from _common import chunks, gold, run


def score(model, ids, args, _peer):
    if not 0 < args.low_temperature < args.high_temperature:
        raise ValueError("Require 0 < low temperature < high temperature.")
    observed = expectation = std = 0.0
    for _, _, logits, y in chunks(model, ids, args.token_chunk_size):
        delta = ((logits / args.low_temperature).log_softmax(-1)
                 - (logits / args.high_temperature).log_softmax(-1))
        probs = logits.softmax(-1)
        mean = (probs * delta).sum(-1)
        sigma = (probs * (delta - mean[:, None]).square()).sum(-1).sqrt()
        observed += float(gold(delta, y).double().sum())
        expectation += float(mean.double().sum())
        std += float(sigma.double().sum())
    return (abs(observed) - expectation) / max(std, 1e-12 * (ids.numel() - 1))


def options(parser):
    parser.add_argument("--low-temperature", type=float, default=0.7)
    parser.add_argument("--high-temperature", type=float, default=1.4)


if __name__ == "__main__":
    run("NTS", score, options)
