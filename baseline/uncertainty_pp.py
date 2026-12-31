"""Uncertainty++: bottom-tail sampling discrepancy with Rényi fusion."""
import math

import torch

from _common import chunks, gold, run


def score(model, ids, args, _peer):
    rho, order, mix = args.tail_fraction, args.renyi_order, args.z_weight
    if not 0 < rho <= 1 or order <= 0 or order == 1 or not 0 <= mix <= 1 or args.sample_rounds < 2:
        raise ValueError("Invalid Uncertainty++ parameters.")
    observed, sampled, entropy = [], [], []
    for _, _, logits, y in chunks(model, ids, args.token_chunk_size):
        lp = logits.log_softmax(-1)
        draws = torch.multinomial(lp.exp(), args.sample_rounds, replacement=True)
        observed.append(gold(lp, y))
        sampled.append(lp.gather(1, draws))
        entropy.append((lp * order).logsumexp(-1) / ((1 - order) * math.log(lp.shape[-1])))
    obs = torch.cat(observed)
    k = math.ceil(rho * len(obs))
    tail = obs.topk(k, largest=False)
    reference = torch.cat(sampled).topk(k, dim=0, largest=False).values.double().mean(0)
    z = (tail.values.double().mean() - reference.mean()) / (reference.std(unbiased=False) + 1e-12)
    return mix * z + (1 - mix) * (1 - torch.cat(entropy)[tail.indices].double().mean())


def options(parser):
    parser.add_argument("--tail-fraction", type=float, default=0.13)
    parser.add_argument("--renyi-order", type=float, default=1.6)
    parser.add_argument("--z-weight", type=float, default=0.1)
    parser.add_argument("--sample-rounds", type=int, default=100)


if __name__ == "__main__":
    run("Uncertainty++", score, options)
