"""Shared full-text JSONL runner. Scores are oriented toward machine text."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=dtype,
        device_map={"": str(device)}, attn_implementation="sdpa",
    ).eval()
    return SimpleNamespace(
        tokenizer=tokenizer, device=device, backbone=model.base_model,
        head=model.get_output_embeddings(), limit=getattr(model.config, "max_position_embeddings", None),
    )


def encode(model, text, bos=False):
    ids = model.tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if bos and model.tokenizer.bos_token_id is not None:
        ids.insert(0, model.tokenizer.bos_token_id)
    return torch.tensor(ids, device=model.device, dtype=torch.long)


def forward(model, ids, hidden=False):
    length = ids.shape[-1]
    if model.limit is not None and length > model.limit:
        raise ValueError(f"{length} tokens exceeds context {model.limit}; no truncation.")
    if ids.ndim == 1:
        ids = ids[None, :]
    return model.backbone(input_ids=ids.to(model.device), use_cache=False,
                          output_hidden_states=hidden, return_dict=True)


def chunks(model, ids, size):
    states = forward(model, ids).last_hidden_state[0, :-1]
    for start in range(0, len(states), size):
        end = min(start + size, len(states))
        yield start, end, model.head(states[start:end]).float(), ids[start + 1:end + 1]


def gold(values, ids):
    return values.gather(-1, ids[:, None]).squeeze(-1)


@torch.inference_mode()
def run(name, score, options=None, peer_default=None, model_default="Qwen3-8B"):
    parser = argparse.ArgumentParser(description=name)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "model" / model_default)
    parser.add_argument("--token-chunk-size", type=int, default=32)
    if peer_default:
        parser.add_argument("--reference-model", type=Path, default=ROOT / "model" / peer_default)
    if options:
        options(parser)
    args = parser.parse_args()
    if args.token_chunk_size < 1:
        parser.error("--token-chunk-size must be positive")
    if args.output.resolve() == args.data.resolve():
        parser.error("--output must differ from --data")
    if args.output.exists() or args.output.with_suffix(".metrics.json").exists():
        parser.error("output already exists; choose a new --output")
    from lcsd import binary_metrics, load_m4_records, save_json_atomic
    import numpy as np

    rows = load_m4_records(args.data)
    primary = load(args.model, torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    peer = None
    if peer_default:
        if args.reference_model.resolve() == args.model.resolve():
            parser.error("this method requires distinct checkpoints")
        peer_device = torch.device("cuda:1") if torch.cuda.device_count() > 1 else primary.device
        peer = load(args.reference_model, peer_device)
        if primary.tokenizer.get_vocab() != peer.tokenizer.get_vocab():
            parser.error("paired model tokenizers must share token IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    labels, scores = [], []
    with temporary.open("w", encoding="utf-8") as out:
        for index, row in enumerate(rows):
            torch.manual_seed(20261125 + index)
            ids = encode(primary, row["text"], bos=name == "Uncertainty++")
            value = None if ids.numel() < 2 else score(primary, ids, args, peer)
            if value is not None:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"{name}: non-finite score at document {index}")
                labels.append(row["label"])
                scores.append(value)
            out.write(json.dumps({"index": index, "id": row["id"], "label": row["label"],
                                  "score": value}, ensure_ascii=False) + "\n")
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(f"{name}: {index + 1}/{len(rows)}", flush=True)
    metrics = binary_metrics(np.asarray(labels), np.asarray(scores))
    temporary.replace(args.output)
    save_json_atomic(args.output.with_suffix(".metrics.json"), {
        "method": name, "score_direction": "higher_is_more_machine",
        "unscored": len(rows) - len(scores),
        "configuration": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()}, **metrics,
    })
    print(f"{name}: AUROC={metrics['auroc']:.4f}")
