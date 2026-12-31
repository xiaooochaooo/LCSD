from _common import chunks, gold, run


def score(model, ids, args, _peer):
    return sum(float(gold(logits.log_softmax(-1), y).sum())
               for _, _, logits, y in chunks(model, ids, args.token_chunk_size)) / (ids.numel() - 1)


if __name__ == "__main__":
    run("Likelihood", score)
