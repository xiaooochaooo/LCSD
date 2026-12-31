"""Lastde++ with overlapping scale averaging and sample-standardized Lastde."""
import math

import torch
from torch.nn import functional as F

from _common import chunks, gold, run


def lastde(values, embedding, scales, bins_factor):
    # values: [positions, observed + sample rounds]
    bins = bins_factor * len(values)
    entropies = []
    for scale in range(1, scales + 1):
        coarse = values.unfold(0, scale, 1).mean(-1)
        orbit = coarse.unfold(0, embedding, 1)
        similarity = F.cosine_similarity(orbit[:-1], orbit[1:], dim=-1)
        index = ((similarity + 1) * (bins / 2)).long().clamp_(0, bins - 1)
        counts = torch.zeros((bins, values.shape[1]), device=values.device)
        counts.scatter_add_(0, index, torch.ones_like(similarity))
        probs = counts / similarity.shape[0]
        entropies.append(-(probs * probs.clamp_min(1e-30).log()).sum(0) / math.log(bins))
    scale_std = torch.stack(entropies).std(0, unbiased=True)
    return values.mean(0) / scale_std.clamp_min(1e-12)


def score(model, ids, args, _peer):
    if min(args.embed_size, args.bins_factor) < 1 or min(args.scales, args.sample_rounds) < 2:
        raise ValueError("Invalid Lastde++ parameters.")
    if ids.numel() - 1 < args.embed_size + args.scales:
        return None
    values = []
    for _, _, logits, y in chunks(model, ids, args.token_chunk_size):
        lp = logits.log_softmax(-1)
        draws = torch.multinomial(lp.exp(), args.sample_rounds, replacement=True)
        values.append(torch.cat((gold(lp, y)[:, None], lp.gather(1, draws)), dim=1))
    result = lastde(torch.cat(values), args.embed_size,
                    args.scales, args.bins_factor)
    return (result[0] - result[1:].mean()) / result[1:].std(unbiased=True).clamp_min(1e-12)


def options(parser):
    parser.add_argument("--embed-size", type=int, default=4)
    parser.add_argument("--scales", type=int, default=15)
    parser.add_argument("--bins-factor", type=int, default=8)
    parser.add_argument("--sample-rounds", type=int, default=100)


if __name__ == "__main__":
    run("Lastde++", score, options)
