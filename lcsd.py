"""Probability–entropy LCSD with document-level sampling calibration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from transformers import AutoModelForCausalLM, AutoTokenizer

import numpy as np


def model_kwargs(device_index: int) -> dict[str, Any]:
    device_map: Any = {"": device_index} if torch.cuda.is_available() else {"": "cpu"}
    return {
        "local_files_only": True,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }


def get_backbone_and_norm(model: Any) -> tuple[Any, Any]:
    backbone = getattr(model, "model", None)
    final_norm = getattr(backbone, "norm", None) if backbone is not None else None
    if backbone is None or final_norm is None:
        raise TypeError("Expected Qwen-style model.model and model.model.norm.")
    return backbone, final_norm


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def binary_metrics(
    labels: np.ndarray, scores: np.ndarray
) -> dict[str, float | int]:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("Metrics require both Human and Machine records.")

    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while (
            end < len(scores)
            and sorted_scores[end] == sorted_scores[start]
        ):
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    auroc = (
        ranks[labels == 1].sum()
        - positives * (positives + 1) / 2
    ) / (positives * negatives)

    return {
        "documents": len(labels),
        "human": negatives,
        "machine": positives,
        "auroc": float(auroc),
    }

def layer_quantiles(output, rows):
    data = [row["lcsd"] for row in rows]
    if not data or any(x is None for x in data):
        raise ValueError("Layer audit requires every document to be scored.")
    z, sigma, w = (np.asarray([x[k] for x in data], dtype=np.float64)
                   for k in ("z", "sigma", "layer_weights"))
    first = data[0]["first_layer"]
    if not all(x["first_layer"] == first for x in data) or not (
            np.isfinite(z).all() and np.isfinite(sigma).all() and (sigma >= 0).all()):
        raise ValueError("Invalid layer audit data.")
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose((w*z).sum(1), [x["score"] for x in data],
                               atol=1e-10, rtol=1e-8)
    q = np.quantile(np.vstack([z.T, sigma.T]), [.01, .50, .99], axis=1).T
    path = output.with_suffix(".quantiles.csv")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer", "n", "Z_p01", "Z_p50", "Z_p99",
                         "sigma_p01", "sigma_p50", "sigma_p99"])
        for j, (a, b) in enumerate(zip(*np.split(q, 2))):
            writer.writerow([first+j, len(data), *a, *b])
    print(f"Saved {path}", flush=True)


def merge_results(
    root: Path,
    output: Path,
    expected_documents: int,
    args: argparse.Namespace,
) -> None:
    paths = sorted(root.glob("rank_*/*.json"))
    if len(paths) != expected_documents:
        raise RuntimeError(
            f"Expected {expected_documents} checkpoints, found {len(paths)}."
        )
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in paths
    ]
    rows.sort(key=lambda row: int(row["index"]))
    if len({row["index"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate record indices in checkpoints.")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )
    temporary.replace(output)

    usable = [row for row in rows if row["lcsd"] is not None]
    labels = np.asarray(
        [row["label"] for row in usable], dtype=np.int8
    )
    scores = np.asarray(
        [row["lcsd"]["score"] for row in usable],
        dtype=np.float64,
    )
    metrics = {
        "seed": args.seed,
        "method": "LCSD power match", "alpha": 3,
        "lambda": args.lam,
        "score_direction": "higher_is_more_machine",
        "layer_weighting": "late-half-curvature",
        "token_statistic": "logprob",
        "token_selection": "raw-match",
        "reference_positions": "matched-original-weights",
        "entropy_scale": "other_entropy_div_log_V_minus_1",
        "token_aggregation": "final",
        "sample_rounds": args.sample_rounds,
        "epsilon": args.epsilon,
        **binary_metrics(labels, scores),
    }
    if args.layer_quantiles:
        layer_quantiles(output, rows)
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    # Keep checkpoints for interrupted runs only.
    for path in paths:
        path.unlink()
    for directory in root.glob("rank_*"):
        directory.rmdir()
    (root / "seed.json").unlink(missing_ok=True)
    root.rmdir()
    if not any(root.parent.iterdir()):
        root.parent.rmdir()
    print(f"Saved {output} and {metrics_path}", flush=True)
    print(f"AUROC={metrics['auroc']:.4f}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training-free LCSD detector")
    parser.add_argument("--data", type=Path, default=Path("datasets/M4.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("model/Qwen3-8B"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lambda", dest="lam", type=float, default=0.3)
    parser.add_argument("--sample-rounds", type=int, default=100)
    parser.add_argument("--layer-quantiles", action="store_true",
                        help="Save per-document Z and sample std and export layer quantiles.")
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--token-chunk-size", type=int, default=32)
    parser.add_argument("--late-half", action="store_true", default=True, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.lam) or args.lam < 0:
        parser.error("--lambda must be finite and nonnegative")
    if args.output is None:
        tag = f"lambda{args.lam:g}"
        args.output = Path("results/raw_match") / f"{args.data.stem}_{tag}.jsonl"
    if args.sample_rounds < 2 or args.token_chunk_size < 1:
        parser.error("Need at least two rounds and positive chunk size.")
    if not math.isfinite(args.epsilon) or args.epsilon <= 0:
        parser.error("Use a finite positive epsilon.")
    if not args.output.stem.endswith("_late"):
        args.output = args.output.with_name(args.output.stem + "_late.jsonl")
    return args


def load_m4_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error
            text, label = row.get("text"), row.get("label")
            if not isinstance(text, str) or not text.strip():
                continue
            if label not in {0, 1}:
                raise ValueError(
                    f"Expected label 0 or 1 on line {line_number}, "
                    f"got {label!r}."
                )
            records.append(
                {
                    "text": text.strip(),
                    "label": int(label),
                    "id": row.get("id"),
                    "model": row.get("model"),
                    "source": row.get("source") or row.get("domain"),
                }
            )
    if not records:
        raise ValueError(f"No valid M4 records found in {path}.")
    return records


def checkpoint_root(
    args: argparse.Namespace, world_size: int
) -> Path:
    data_stat = args.data.stat()
    identity = {
        "version": 3, "alpha": 3,
        "token_chunk_size": args.token_chunk_size,
        "data": str(args.data.resolve()),
        "data_size": data_stat.st_size,
        "data_mtime_ns": data_stat.st_mtime_ns,
        "model": str(args.model.resolve()),
        "sample_rounds": args.sample_rounds,
        "epsilon": args.epsilon,
        "world_size": world_size,
        "token_selection": "raw-match",
        "token_aggregation": "raw-match-logV-matched-ref-v1",
        "lam": args.lam,
        "lambda_sweep": False,  # Preserve existing checkpoint keys.
    }
    identity["late_half"] = True
    if args.layer_quantiles:
        identity["layer_quantiles"] = True
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return args.output.parent / f".{args.output.stem}.checkpoints" / digest


def read_tokens(logits, ids):
    return logits.gather(1, ids) - logits.logsumexp(dim=-1, keepdim=True)


@torch.inference_mode()
def lcsd_document(
    text: str,
    tokenizer: Any,
    backbone: Any,
    final_norm: Any,
    output_head: Any,
    input_device: torch.device,
    context_limit: int | None,
    sample_rounds: int,
    epsilon: float,
    chunk_size: int,
    lam: float = 0.3,
    late_half: bool = True,
    audit: bool = False,
) -> dict[str, Any] | None:
    if not late_half:
        raise ValueError("LCSD only scores the second half of the model.")
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_tensors="pt",
    )
    token_count = int(encoded["attention_mask"].sum())
    if token_count < 2:
        return None
    if context_limit is not None and token_count > context_limit:
        raise ValueError(
            f"Text has {token_count} tokens but model context limit is "
            f"{context_limit}; LCSD refuses to truncate."
        )
    encoded = {name: value.to(input_device) for name, value in encoded.items()}
    position_count = token_count - 1
    decoder_layers = backbone.layers
    layer_count = len(decoder_layers)
    if layer_count < 2:
        raise ValueError("LCSD requires at least two Transformer layers.")
    head_device = output_head.weight.device
    targets = encoded["input_ids"][0, 1:].to(head_device)

    # Pass 1: sample independently at every position from the final layer.
    def forward():
        return backbone(**encoded, output_hidden_states=False, use_cache=False, return_dict=True)

    final_states = forward().last_hidden_state[0, :position_count].to(head_device)
    shape = (position_count, sample_rounds)
    true_final = torch.empty(position_count, dtype=torch.float32, device=head_device)
    sampled_ids = torch.empty(shape, dtype=torch.long, device=head_device)
    weights = torch.empty(position_count, dtype=torch.float64, device=head_device)
    for start in range(0, position_count, chunk_size):
        end = min(start + chunk_size, position_count)
        logits = output_head(final_states[start:end]).float()
        probs = logits.softmax(dim=-1)
        ids = torch.multinomial(probs, sample_rounds, replacement=True)
        # Remove the observed ID after sampling. Sum others to avoid cancellation near P=1.
        other = probs.double()
        idx = targets[start:end, None]
        p = other.gather(1, idx).squeeze(1)
        other.scatter_(1, idx, 0.)
        mass = other.sum(1)
        other.div_(mass.clamp_min(torch.finfo(other.dtype).tiny)[:, None])
        e = (torch.special.entr(other).sum(1) / math.log(other.size(1) - 1)).clamp(0, 1)
        weights[start:end] = (1 - p).pow(3) * (1 + lam * torch.exp(-(p - e).square()))
        del other
        del probs
        true_final[start:end] = read_tokens(logits, targets[start:end, None]).squeeze(1)
        sampled_ids[start:end] = ids
        del logits, ids
    del final_states

    total = weights.sum()
    weights = torch.where(total > 0, weights / total.clamp_min(torch.finfo(weights.dtype).tiny),
                          torch.full_like(weights, 1 / position_count))
    first = layer_count // 2
    width = layer_count - 1 - first
    if width < 1:
        raise ValueError("No intermediate layers in the selected range.")
    ref = weights.new_zeros((width, sample_rounds))
    # Include both curvature neighbours: layers 18..36 for scores 19..35.
    observed_trajectory = torch.empty(width + 2, dtype=torch.float32, device=head_device)
    observed_trajectory[-1] = true_final.mean()
    token_logprob = torch.empty((position_count, width), device=head_device, dtype=torch.float32)

    # Reuse the observed position weights in every round, never rerank the draws.
    def capture(layer_index: int, layer_output: Any) -> None:
        col = layer_index - first
        hidden = layer_output[0] if isinstance(layer_output, tuple) else layer_output
        states = final_norm(hidden[0, :position_count].to(final_norm.weight.device)).to(head_device)
        observed_sum = torch.zeros((), dtype=torch.float32, device=head_device)
        for start in range(0, position_count, chunk_size):
            end = min(start + chunk_size, position_count)
            logits = output_head(states[start:end]).float()
            if col < 0:
                observed_sum += read_tokens(logits, targets[start:end, None]).sum()
                del logits
                continue
            reference = sampled_ids[start:end]
            candidates = torch.cat((targets[start:end, None], reference), dim=1)
            values = read_tokens(logits, candidates)
            observed, sampled = values[:, 0], values[:, 1:]
            token_logprob[start:end, col] = observed
            observed_sum += observed.sum()
            ref[col] += weights[start:end] @ sampled.double()
            del logits, candidates, values, observed, sampled
        observed_trajectory[col + 1] = observed_sum / position_count

    handles = []
    try:
        for layer_index, layer in enumerate(decoder_layers[:-1]):
            if layer_index < first - 1:
                continue
            handles.append(layer.register_forward_hook(
                lambda _module, _inputs, output, index=layer_index: capture(index, output)
            ))
        forward()
    finally:
        for handle in handles:
            handle.remove()

    curvature = observed_trajectory.double().diff(n=2).abs() / 2
    layer_weights = (curvature + epsilon).square()
    layer_weights /= layer_weights.sum()
    std, mean = torch.std_mean(ref, dim=1, unbiased=True)
    z = (weights @ token_logprob.double() - mean) / (std + epsilon)
    result = {"score": float(layer_weights @ z), "token_count": token_count,
              "layer_weights": layer_weights.tolist()}
    if audit:
        result.update(first_layer=first+1, z=z.tolist(), sigma=std.tolist())
    return result


@record
def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed LCSD requires CUDA/NCCL.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            "nccl", timeout=timedelta(hours=72)
        )

    records = load_m4_records(args.data)
    root = checkpoint_root(args, world_size)
    seed_file = root / "seed.json"
    if rank == 0 and not seed_file.exists():
        # Only old, partially completed runs predate the seed file.
        seed = 20261125 if any(root.glob("rank_*/*.json")) else time.time_ns() % (2**63)
        save_json_atomic(seed_file, {"seed": seed})
    if distributed:
        dist.barrier()
    args.seed = json.loads(seed_file.read_text(encoding="utf-8"))["seed"]
    if rank == 0:
        print(f"Run seed: {args.seed}", flush=True)
    rank_dir = root / f"rank_{rank:03d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    pending = [i for i in range(rank, len(records), world_size)
               if not (rank_dir / f"{i:08d}.json").exists()]

    if pending:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, **model_kwargs(local_rank)
        ).eval()
        backbone, final_norm = get_backbone_and_norm(model)
        output_head = model.get_output_embeddings()
        input_device = model.get_input_embeddings().weight.device
        context_limit = getattr(
            model.config, "max_position_embeddings", None
        )

        for completed, index in enumerate(pending, start=1):
            record_item = records[index]
            text = record_item["text"]
            label = record_item["label"]
            torch.manual_seed(args.seed + index)
            result = lcsd_document(
                text,
                tokenizer,
                backbone,
                final_norm,
                output_head,
                input_device,
                context_limit,
                args.sample_rounds,
                args.epsilon,
                args.token_chunk_size,
                lam=args.lam,
                audit=args.layer_quantiles,
            )
            payload = {
                "index": index,
                "label": label,
                "id": record_item["id"],
                "model": record_item["model"],
                "source": record_item["source"],
                "lcsd": result,
            }
            save_json_atomic(
                rank_dir / f"{index:08d}.json", payload
            )
            score_text = (
                "unscored"
                if result is None
                else f"{result['score']:.6f}"
            )
            print(
                f"[rank {rank}] {completed}/{len(pending)} "
                f"index={index} score={score_text}",
                flush=True,
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print(
            f"[rank {rank}] all assigned documents already complete",
            flush=True,
        )

    if distributed:
        dist.barrier()
    if rank == 0:
        merge_results(root, args.output, len(records), args)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
