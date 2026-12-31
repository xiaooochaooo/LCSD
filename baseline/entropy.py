from _common import chunks, run


def score(model, ids, args, _peer):
    total = 0.0
    for _, _, logits, _ in chunks(model, ids, args.token_chunk_size):
        lp = logits.log_softmax(-1)
        total += float((lp.exp() * lp).sum(dtype=lp.dtype))
    return total / (ids.numel() - 1)


if __name__ == "__main__":
    run("Entropy", score)
