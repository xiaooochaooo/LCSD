"""Binary LensCT for local Qwen3-8B. Protocol: https://github.com/MarkGHX/LensCT"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
TRAIN = DATA / "train"
OUT = ROOT / "results/lensct"
NAMES = ["M4", "DetectRL_multidomain", "DetectRL_multillm", "RealDet_cn", "RealDet_en", "RAID"]


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def source(name):
    if name == "RAID":
        csv.field_size_limit(100_000_000)
        with (TRAIN / "train.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["attack"].strip().lower() == "none":
                    yield r["generation"], int(r["model"].lower() != "human"), r["model"]
    elif name == "M4":
        for r in lines(TRAIN / "subtaskA_train_monolingual.jsonl"):
            yield r["text"], int(r["label"]), r["model"]
    elif name.startswith("RealDet"):
        for y, prefix in enumerate(["HWT", "MGT"]):
            for r in lines(TRAIN / f"{prefix}_{name[-2:]}_all.jsonl"):
                yield r["text"], y, r["label"]
    else:
        prefix = "multi_domains" if name.endswith("domain") else "multi_llms"
        for p in sorted(TRAIN.glob(prefix + "_*_train.json")):
            for r in json.loads(p.read_text(encoding="utf-8-sig")):
                y = {"human": 0, "llm": 1}[r["label"].lower()]
                yield r["text"], y, r.get("llm_type") if y else "human"


def key(text):
    return hashlib.sha256(" ".join(text.split()).encode()).digest()


def prepare(name):
    rng = random.Random(42)
    seen = {key(r["text"]) for n in NAMES for r in lines(DATA / (n + ".jsonl"))}
    pools = [[], []]
    counts = [0, 0]
    for i, (text, y, model) in enumerate(source(name), 1):
        if i % 100000 == 0:
            print(name, i, counts, flush=True)
        if y not in (0, 1):
            raise ValueError(y)
        if not text or not text.strip():
            continue
        h = key(text)
        if h in seen:
            continue
        seen.add(h)
        counts[y] += 1
        j = rng.randrange(counts[y])
        if j < 5000:
            row = dict(text=text, label=y, model=model)
            if len(pools[y]) < 5000:
                pools[y].append(row)
            else:
                pools[y][j] = row
    if min(counts) < 5000:
        raise ValueError(f"{name}: insufficient unique non-test records {counts}")
    rows = pools[0] + pools[1]
    rng.shuffle(rows)
    path = DATA / "lensct_train" / (name + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("w", encoding="utf-8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    path.with_suffix(".tmp").replace(path)
    print(path, "5000 human + 5000 machine", flush=True)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def image(text, tok, lm):
    ids = tok(text, truncation=True, max_length=2048, return_tensors="pt").input_ids.cuda()
    if ids.size(1) < 4:
        return torch.zeros(3, 224, 224)
    targets = ids[0].unfold(0, 3, 1)
    states = lm.model(ids, use_cache=False, output_hidden_states=True).hidden_states[1:]
    probes = []
    for state in states:
        parts = []
        for start in range(0, len(targets), 128):
            t = targets[start:start+128]
            logits = lm.lm_head(lm.model.norm(state[0, start:start+len(t)]))
            parts.append(logits.log_softmax(-1, dtype=torch.float32).gather(1, t))
        probes.append(torch.cat(parts))
    raw = torch.stack(probes).permute(2, 0, 1).float()
    raw = (raw - raw.mean()) / (raw.std() + 1e-6)
    return F.interpolate(raw[None], (224, 224), mode="bilinear", align_corners=False)[0].cpu()


def extract(names, split):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from tqdm import tqdm
    rank = int(os.getenv("LOCAL_RANK", 0))
    world = int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    model = ROOT / "model/Qwen3-8B"
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16,
            device_map={"": rank}, local_files_only=True, attn_implementation="sdpa").eval()
    with torch.inference_mode():
        for name in names:
            rows, folder = inputs(name, split)
            folder.mkdir(parents=True, exist_ok=True)
            for i in tqdm(range(rank, len(rows), world), desc=f"{name}/{split}/GPU{rank}", position=rank):
                path = folder / f"{i}.pt"
                if not path.exists():
                    save(image(rows[i]["text"], tok, lm), path)


def inputs(name, split):
    path = (DATA / "lensct_train" if split == "train" else DATA) / (name + ".jsonl")
    rows = list(lines(path))
    if split == "train":
        if len(rows) != 10000 or sum(r["label"] for r in rows) != 5000:
            raise ValueError("Expected balanced 10k training pool")
        test = {key(r["text"]) for r in lines(DATA / (name + ".jsonl"))}
        if any(key(r["text"]) in test for r in rows):
            raise ValueError("Train/test overlap; prepare again")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return rows, OUT / name / (split + "-" + digest)


class Images:
    def __init__(self, folder, labels, indices):
        self.folder, self.labels, self.indices = folder, labels, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        return torch.load(self.folder / f"{i}.pt", weights_only=True), self.labels[i]


def run(name, mode):
    import numpy as np
    import timm
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rows, folder = inputs(name, mode)
    labels = [r["label"] for r in rows]
    checkpoint = folder.parent / "detector.pt"
    net = timm.create_model("resnet18", pretrained=False, num_classes=2,
                            drop_rate=.1, drop_path_rate=.05).cuda()

    def loader(idx, shuffle=False):
        return torch.utils.data.DataLoader(Images(folder, labels, idx), batch_size=64,
                shuffle=shuffle, num_workers=2, pin_memory=True, persistent_workers=True)

    @torch.no_grad()
    def predict(dl):
        net.eval()
        return torch.cat([net(x.cuda()).softmax(1).cpu() for x, _ in dl]).numpy()

    ids = np.arange(len(rows))
    if mode == "test":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["train"] != inputs(name, "train")[1].name:
            raise ValueError("Training split changed since fitting")
        net.load_state_dict(state["net"])
        scores = predict(loader(ids))[:, 1]
        auc = float(roc_auc_score(labels, scores))
        with (folder.parent / "scores.jsonl").open("w") as f:
            for i, score in enumerate(scores):
                print(json.dumps(dict(index=i, label=labels[i], score=float(score))), file=f)
        metrics = dict(dataset=name, auroc=auc, documents=len(rows), test=folder.name,
                       train=state["train"], epoch=state["epoch"])
        (folder.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(name, f"AUROC={100*auc:.4f}%")
        return

    tr, va = train_test_split(ids, test_size=.1, stratify=labels, random_state=42)
    train, val = loader(tr, True), loader(va)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=.05)
    best, wait = -1, 0
    for e in range(50):
        lr = 2e-4*(e+1)/3 if e < 3 else 1e-6 + 1.99e-4*(1+math.cos(math.pi*(e-3)/47))/2
        for group in opt.param_groups:
            group["lr"] = lr
        net.train()
        for x, y in train:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x.cuda()), y.cuda()).backward()
            opt.step()
        f1 = f1_score(np.array(labels)[va], predict(val).argmax(1), average="macro")
        print(name, e+1, "val macro-F1", f1, flush=True)
        if f1 > best + 1e-6:
            best, wait = f1, 0
            save(dict(net=net.state_dict(), train=folder.name, epoch=e+1), checkpoint)
        else:
            wait += 1
            if wait >= 10:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "extract", "train", "test"])
    p.add_argument("dataset", choices=NAMES + ["all"])
    p.add_argument("--split", choices=["train", "test"], default="train")
    a = p.parse_args()
    names = NAMES if a.dataset == "all" else [a.dataset]
    if a.mode == "prepare":
        for name in names:
            prepare(name)
    else:
        import torch
        import torch.nn.functional as F
        if a.mode == "extract":
            extract(names, a.split)
        else:
            if int(os.getenv("WORLD_SIZE", 1)) != 1:
                p.error("Use torchrun only for extract")
            for name in names:
                run(name, a.mode)
