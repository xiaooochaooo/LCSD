"""Shared HC3 protocol: 5000 question pairs, one detector per method."""
import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score
from tqdm import tqdm

import lensct
import text_fluoroscopy as tf

DATA = lensct.DATA
MODEL = lensct.ROOT / "model/Qwen3-8B"
POOL = DATA / "train/HC3_balanced_10k.jsonl"
OUT = lensct.ROOT / "results/hc3"


def prepare():
    if POOL.exists():
        print("Reusing", POOL)
        return
    rng = random.Random(42)
    seen = {lensct.key(r["text"]) for n in lensct.NAMES for r in lensct.lines(DATA / (n+".jsonl"))}
    questions = set()
    raw = list(lensct.lines(DATA / "train/HC3_en.jsonl"))
    rng.shuffle(raw)
    rows = []
    for r in raw:
        q = lensct.key(r["question"])
        if q in questions:
            continue
        pair = []
        for field in ("human_answers", "chatgpt_answers"):
            choices = [x for x in r[field] if x and x.strip() and lensct.key(x) not in seen]
            if not choices:
                break
            pair.append(rng.choice(choices))
        if len(pair) != 2 or lensct.key(pair[0]) == lensct.key(pair[1]):
            continue
        questions.add(q)
        split = "train" if len(questions) <= 4500 else "val"
        for y, text in enumerate(pair):
            seen.add(lensct.key(text))
            rows.append(dict(text=text, label=y, question_id=q.hex(), split=split))
        if len(rows) == 10000:
            break
    if len(rows) != 10000:
        raise ValueError("Not enough unique, non-overlapping HC3 pairs")
    rng.shuffle(rows)
    tmp = POOL.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    tmp.replace(POOL)
    print(POOL, "5000 human + 5000 ChatGPT; 9000 train / 1000 validation")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(name):
    path = POOL if name == "HC3" else DATA / (name + ".jsonl")
    rows = list(lensct.lines(path))
    if name == "HC3":
        from collections import Counter
        counts = Counter((r["split"], r["label"]) for r in rows)
        assert len(rows) == 10000 and all(counts[s,y] == n for s,n in
            (("train",4500),("val",500)) for y in (0,1))
        assert len({r["text"] for r in rows}) == 10000
        assert len({(r["question_id"], r["split"]) for r in rows}) == len({r["question_id"] for r in rows}) == 5000
    else:
        train = {lensct.key(r["text"]) for r in lensct.lines(POOL)}
        if any(lensct.key(r["text"]) in train for r in rows):
            raise ValueError(f"{name} overlaps with HC3")
    folder = root / name / digest(path)[:16]
    return rows, folder


def extract(names):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rank = int(os.getenv("LOCAL_RANK", 0))
    world = int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    lm = None
    # lensct.image uses the torch globals of its standalone CLI.
    lensct.torch, lensct.F = torch, F
    feature = lensct.image if lens else tf.feature
    with torch.inference_mode():
        for name in names:
            rows, folder = inputs(name)
            folder.mkdir(parents=True, exist_ok=True)
            pending = [i for i in range(rank,len(rows),world) if not (folder/f"{i}.pt").exists()]
            if pending and lm is None:
                tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
                lm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                     device_map={"":rank}, local_files_only=True, attn_implementation="sdpa").eval()
            for i in tqdm(pending, desc=f"{name} GPU{rank}", position=rank):
                lensct.save(feature(rows[i]["text"], tok, lm), folder/f"{i}.pt")


def loader(folder, labels, idx, shuffle=False):
    lensct.torch = torch
    return torch.utils.data.DataLoader(lensct.Images(folder, labels, idx),
        batch_size=64 if lens else 16, shuffle=shuffle, num_workers=2, persistent_workers=True)


@torch.no_grad()
def predict(net, dl):
    net.eval()
    return torch.cat([net(x.cuda()).softmax(1).cpu() for x, _ in dl]).numpy()


def model(dim):
    if not lens:
        return tf.classifier(dim).cuda()
    import timm
    return timm.create_model("resnet18", pretrained=False, num_classes=2,
                             drop_rate=.1, drop_path_rate=.05).cuda()


def train():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    rows, folder = inputs("HC3")
    labels = [r["label"] for r in rows]
    tr, va = [[i for i,r in enumerate(rows) if r["split"] == s] for s in ("train","val")]
    dl, val = loader(folder, labels, tr, True), loader(folder, labels, va)
    dim = torch.load(folder/"0.pt", weights_only=True).size(0)
    net = model(dim)
    opt = (torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=.05) if lens
           else torch.optim.Adam(net.parameters(), lr=.003))
    best, wait = -1, 0
    for e in range(50 if lens else 10):
        if lens:
            lr = 2e-4*(e+1)/3 if e < 3 else 1e-6 + 1.99e-4*(1+math.cos(math.pi*(e-3)/47))/2
            opt.param_groups[0]["lr"] = lr
        net.train()
        for x,y in dl:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x.cuda()), y.cuda()).backward()
            opt.step()
        pred = predict(net,val).argmax(1)
        gold = np.array(labels)[va]
        score = f1_score(gold,pred,average="macro") if lens else float((gold==pred).mean())
        print(e+1, "val macro-F1" if lens else "val accuracy", score, flush=True)
        if score > best + 1e-6:
            best, wait = score, 0
            lensct.save(dict(net=net.state_dict(), dim=dim, epoch=e+1, pool=digest(POOL)), root/"detector.pt")
        else:
            wait += 1
            if wait >= 10:
                break


def test(names):
    state = torch.load(root/"detector.pt", map_location="cpu", weights_only=True)
    if state["pool"] != digest(POOL):
        raise ValueError("HC3 split changed; retrain")
    net = model(state["dim"])
    net.load_state_dict(state["net"])
    summary = ["dataset,auroc_percent"]
    values = []
    for name in names:
        rows, folder = inputs(name)
        labels = [r["label"] for r in rows]
        scores = predict(net, loader(folder,labels,range(len(rows))))[:,1]
        auc = float(roc_auc_score(labels,scores))
        values.append(100*auc)
        summary.append(f"{name},{100*auc:.4f}")
        print(summary[-1], flush=True)
        metrics = dict(auroc=auc, epoch=state["epoch"], pool=state["pool"],
                       test=folder.name, documents=len(rows))
        (folder.parent/"metrics.json").write_text(json.dumps(metrics, indent=2))
        with (folder.parent/"scores.jsonl").open("w") as f:
            for i,score in enumerate(scores):
                print(json.dumps(dict(index=i,label=labels[i],score=float(score))),file=f)
    if len(names)>1:
        summary.append(f"Avg.,{np.mean(values):.4f}")
        print(summary[-1])
        (root/"summary.csv").write_text("\n".join(summary)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method",choices=["lensct","text_fluoroscopy"])
    p.add_argument("stage",choices=["prepare","extract","train","test"])
    p.add_argument("dataset", choices=["HC3","all"]+lensct.NAMES, default="HC3", nargs="?")
    a = p.parse_args()
    lens = a.method == "lensct"
    root = OUT / a.method
    names = lensct.NAMES if a.dataset == "all" else [a.dataset]
    lensct.torch = torch
    if a.stage == "prepare":
        prepare()
        inputs("HC3")
    elif a.stage == "extract":
        extract(names)
    elif a.stage == "train":
        train()
    else:
        if "HC3" in names:
            p.error("Choose all or a held-out dataset")
        test(names)
