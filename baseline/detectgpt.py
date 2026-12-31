"""DetectGPT: T5 span perturbations and normalized log-likelihood discrepancy.
Reference: https://github.com/eric-mitchell/detect-gpt
"""
import random
import re
import statistics
from functools import lru_cache
from pathlib import Path

import torch
from _common import ROOT, chunks, encode, gold, run


def options(p):
    p.add_argument("--mask-model", type=Path, default=ROOT/"model"/"t5-large")
    p.add_argument("--perturbations", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)


@lru_cache(maxsize=1)
def infiller(path):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "cuda:1" if torch.cuda.device_count() > 1 else (
        "cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = AutoModelForSeq2SeqLM.from_pretrained(
        path, local_files_only=True, device_map={"": device},
        torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32
    ).eval()
    return tok, net


def mask(text, rng):
    # Use character spans for unsegmented Chinese, whitespace-delimited words otherwise.
    words = list(re.finditer(r"[\u3400-\u9fff]|[^\s\u3400-\u9fff]+", text))
    width = min(2, len(words))
    count = max(1, int(.3 * len(words) / (width + 2)))
    starts = sorted(rng.sample(range(len(words)-width+1-width*(count-1)), count))
    parts, last = [], 0
    for i, pos in enumerate(starts):
        j = pos + i * width
        parts.append(text[last:words[j].start()])
        last = words[j+width-1].end()
    parts.append(text[last:])
    prompt = "".join(f"{s}<extra_id_{i}>" for i, s in enumerate(parts[:-1])) + parts[-1]
    return prompt, parts


def split_text(text, tok):
    if len(text.split()) <= 120 and len(tok.encode(text, verbose=False)) <= 440:
        yield text
        return
    mid = len(text)//2
    cut = text.rfind(" ", mid//2, mid+1)
    if cut < 1 or not text[:cut].strip() or not text[cut:].strip():
        cut = mid
    if not text[:cut].strip() or not text[cut:].strip():
        yield text
        return
    yield from split_text(text[:cut], tok)
    yield from split_text(text[cut:], tok)


def perturb(text, n, tok, net, rng):
    outputs = []
    for attempt in range(12):
        jobs = [mask(text, rng) for _ in range(n-len(outputs))]
        count = len(jobs[0][1])-1
        inputs = tok([p for p, _ in jobs], padding=True, return_tensors="pt").to(net.device)
        stop = tok.convert_tokens_to_ids(f"<extra_id_{count}>")
        generated = net.generate(**inputs, do_sample=True, top_k=0, top_p=1.0,
                                 max_new_tokens=max(64, 12*count), eos_token_id=stop)
        for ids, (_, parts) in zip(generated.tolist(), jobs):
            markers = [tok.convert_tokens_to_ids(f"<extra_id_{i}>") for i in range(count+1)]
            try:
                indices = [ids.index(m) for m in markers]
            except ValueError:
                continue
            if indices != sorted(indices):
                continue
            fills = [tok.decode(ids[a+1:b], skip_special_tokens=True).strip()
                     for a, b in zip(indices, indices[1:])]
            outputs.append("".join(s+f for s, f in zip(parts, fills)) + parts[-1])
        if len(outputs) == n:
            return outputs
    raise RuntimeError("T5 did not produce enough complete sentinel sequences; check mask model.")


def likelihood(model, ids, size):
    total = torch.zeros((), dtype=torch.float64, device=model.device)
    for _, _, logits, target in chunks(model, ids, size):
        total += (gold(logits, target)-logits.logsumexp(-1)).double().sum()
    return total.item() / (len(ids)-1)


def score(model, ids, args, _peer):
    if args.perturbations < 2 or args.batch_size < 1:
        raise ValueError("Require --perturbations >= 2 and --batch-size >= 1")
    tok, net = infiller(args.mask_model)
    rng = random.Random(torch.initial_seed())
    text = model.tokenizer.decode(ids.tolist(), clean_up_tokenization_spaces=False)
    segments = list(split_text(text, tok))
    observed = likelihood(model, ids, args.token_chunk_size)
    values = []
    for _ in range(2*args.perturbations):
        n = min(args.batch_size, args.perturbations-len(values))
        batches = [perturb(s, n, tok, net, rng) for s in segments]
        for pieces in zip(*batches):
            other = encode(model, "".join(pieces))
            if len(other) >= 2 and (not model.limit or len(other) <= model.limit):
                values.append(likelihood(model, other, args.token_chunk_size))
        if len(values) == args.perturbations:
            break
    if len(values) != args.perturbations:
        raise ValueError("Insufficient valid full-length perturbations")
    return (observed-statistics.mean(values))/(statistics.pstdev(values) or 1.0)


if __name__ == "__main__":
    run("DetectGPT", score, options)
