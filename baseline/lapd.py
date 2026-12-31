"""Full-text Qwen adaptation of https://github.com/creator-xi/LAPD."""
import torch
from _common import chunks, run


def options(parser):
    parser.add_argument("--samples", type=int, default=10000)


def score(model, ids, args, peer):
    if args.samples < 2:
        raise ValueError("LAPD needs at least two draws.")
    draws = torch.zeros(args.samples, device=model.device, dtype=torch.float64)
    observed = draws.new_zeros(())
    aligned = chunks(model, ids, args.token_chunk_size)
    base = chunks(peer, ids.to(peer.device), args.token_chunk_size)
    for (_, _, z, y), (_, _, b, _) in zip(aligned, base, strict=True):
        if z.shape != b.shape:
            raise ValueError("Base and aligned output vocabularies must match.")
        # Same token IDs for both models; draw only from the base distribution.
        sampled = torch.multinomial(b.softmax(-1), args.samples, replacement=True)
        idx = torch.cat((y[:, None], sampled.to(y.device)), dim=1)
        def lookup(logits):
            return logits.log_softmax(-1).gather(1, idx.to(logits.device)).to(y.device)
        inst = lookup(z)
        stat = (inst * (lookup(b) - inst)).double().sum(0)
        observed += stat[0]
        draws += stat[1:]
    # The common sequence-length divisor cancels in the standardized score.
    std, mean = torch.std_mean(draws, unbiased=True)
    return (observed - mean) / std.clamp_min(1e-12)


if __name__ == "__main__":
    run("LAPD", score, options, peer_default="Qwen3-8B-Base")
