"""Exons-Detect with a base observer and an instruction-tuned performer."""
import torch
from torch.nn import functional as F

from _common import forward, gold, run


def score(performer, ids, args, observer):
    if args.hidden_layers < 1 or args.alpha < 0 or args.tau < 0:
        raise ValueError("Invalid Exons-Detect parameters.")
    perf = forward(performer, ids, hidden=True)
    obs = forward(observer, ids, hidden=True)
    count = min(args.hidden_layers, len(obs.hidden_states), len(perf.hidden_states))
    distances = torch.zeros(ids.numel() - 1, device=performer.device)
    for left, right in zip(obs.hidden_states[-count:], perf.hidden_states[-count:]):
        left = left[0, 1:].to(performer.device, dtype=torch.float32)
        right = right[0, 1:].float()
        distances += 1 - F.cosine_similarity(left, right, dim=-1)
    weights = 2 - torch.exp(-args.alpha * (distances / count - args.tau).clamp_min(0))
    p_states, o_states = perf.last_hidden_state[0, :-1], obs.last_hidden_state[0, :-1]
    del perf, obs, left, right
    numerator = denominator = 0.0
    size = args.token_chunk_size
    for start in range(0, len(p_states), size):
        end = min(len(p_states), start + size)
        p = performer.head(p_states[start:end]).float().log_softmax(-1)
        q = observer.head(o_states[start:end]).float().softmax(-1).to(performer.device)
        if p.shape != q.shape:
            raise ValueError("Exons-Detect requires equal output vocabularies.")
        y = ids[start + 1:end + 1]
        w = weights[start:end]
        numerator += float((w * (-gold(p, y) - p.max(dim=-1).values)).double().sum())
        denominator += float((w * -(q * p).sum(dim=-1)).double().sum())
    # Official ratio is smaller for likely machine text.
    return -numerator / max(denominator, 1e-12)


def options(parser):
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--hidden-layers", type=int, default=32)


if __name__ == "__main__":
    run("Exons-Detect", score, options, peer_default="Qwen3-8B-Base", model_default="Qwen3-8B")
