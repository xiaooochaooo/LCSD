from _common import chunks, gold, run


def score(model, ids, args, _peer):
    total = 0.0
    for _, _, logits, y in chunks(model, ids, args.token_chunk_size):
        rank = 1 + (logits > gold(logits, y)[:, None]).sum(dim=-1)
        total -= float(rank.float().log().sum())
    return total / (ids.numel() - 1)


if __name__ == "__main__":
    run("LogRank", score)
