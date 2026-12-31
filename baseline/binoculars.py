"""Binoculars with a base observer and an instruction-tuned performer."""
from _common import forward, gold, run


def score(performer, ids, args, observer):
    perf = forward(performer, ids).last_hidden_state[0]
    obs = forward(observer, ids).last_hidden_state[0]
    pad = observer.tokenizer.pad_token_id
    if pad is None:
        pad = observer.tokenizer.eos_token_id

    nll_sum = cross_sum = 0.0
    cross_count = 0
    size = args.token_chunk_size
    for start in range(0, ids.numel(), size):
        end = min(start + size, ids.numel())
        p = performer.head(perf[start:end]).float().log_softmax(-1)
        q = observer.head(obs[start:end]).float().softmax(-1).to(p.device)
        if p.shape != q.shape:
            raise ValueError("Binoculars requires equal output vocabularies.")
        # The official cross-entropy includes the last prediction position.
        cross = -(q * p).sum(-1)
        if pad is not None:
            cross = cross[ids[start:end] != pad]
        cross_sum += float(cross.double().sum())
        cross_count += cross.numel()

        # The observed-token NLL only includes positions with a target.
        targets = ids[start + 1:end + 1]
        nll_sum -= float(gold(p[:targets.numel()], targets).double().sum())

    if not cross_count or cross_sum <= 0:
        return None
    ratio = (nll_sum / (ids.numel() - 1)) / (cross_sum / cross_count)
    return -ratio  # Smaller official ratios indicate machine text.


if __name__ == "__main__":
    run("Binoculars", score, peer_default="Qwen3-8B-Base", model_default="Qwen3-8B")
