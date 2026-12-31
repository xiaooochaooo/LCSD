# LCSD: Layerwise Conditional Sampling Discrepancy

Implementation of **Beyond the Final Layer: Tracing Conditional Sampling Discrepancy for Machine-Generated Text Detection**.

[Method](#how-lcsd-works) · [Quick start](#quick-start) · [Datasets](#datasets) · [Evaluation](#evaluation) · [Baselines](#baselines) · [Robustness](#robustness)

LCSD is a training-free detector that uses a single frozen language model. It asks **how the model's preference for the observed token develops across layers**, rather than looking only at the probability assigned by the final layer.

[![LCSD overview: frozen proxy, shared reference tokens, and document scoring](figures/LCSD-Fig2-D.png)](figures/LCSD-Fig2-D.pdf)

*Figure 2. [Open the vector PDF](figures/LCSD-Fig2-D.pdf). The illustration shows six token positions. The token weights are normalized over the full document, and the layer scores use all scored positions.*

## How LCSD works

In the figure, the model assigns nearly identical log probabilities to *appeared* at layers 27 and 30. Yet the alternatives lose support between those layers. Comparing the observed token against the same alternatives reveals a change that its log probability alone misses.

1. **Draw references once.** At each position, keep the original prefix and draw 100 tokens with replacement from the final-layer distribution. Reuse their IDs across layers. A draw can equal the observed token.
2. **Weight positions.** Let $P_t$ be the final probability of the observed token. Remove it, renormalize the remaining probabilities, and divide their entropy by $\log(|V|-1)$ to obtain $E_t$. Normalize the following weights over the document:

$$
C_t=(1-P_t)^3\left[1+0.3\exp\left(-(P_t-E_t)^2\right)\right],
\qquad a_t=\frac{C_t}{\sum_j C_j}.
$$

3. **Score each layer.** Apply the same position weights to the observed log probabilities and to each reference draw. Standardize the observed document score using the mean and sample standard deviation of the 100 reference document scores. This gives $Z_\ell$.
4. **Combine layers.** Compute the absolute second difference of the document's *unweighted* mean observed log probability, divided by two. Square the resulting curvature after adding a small stabilizer and normalize across scored layers. The document score is $S(X)=\sum_\ell w_\ell Z_\ell$.

For Qwen3-8B, layers 19–35 contribute to the score. Layers 18 and 36 supply the neighboring values needed for boundary curvature. Higher scores indicate stronger evidence of machine generation; they are not calibrated probabilities.

## Quick start

Run the commands from the repository root in a Bash shell. Use Python 3.12 and install a matching PyTorch and torchvision build for your CUDA environment using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
conda create -n lcsd python=3.12 -y
conda activate lcsd
# Install the appropriate PyTorch and torchvision builds first.
python -m pip install -r requirements.txt
```

Download [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) to `model/Qwen3-8B/`, or pass an existing local checkpoint directory with `--model`. The detector loads weights and tokenizer files locally.

```bash
CUDA_VISIBLE_DEVICES=0 python lcsd.py \
  --data datasets/M4.jsonl \
  --model model/Qwen3-8B \
  --output results/lcsd/M4_late.jsonl
```

The command writes per-document results to `results/lcsd/M4_late.jsonl` and dataset counts and AUROC to `results/lcsd/M4_late.metrics.json`. AUROC is stored on a 0–1 scale. The runner appends `_late` if the output stem does not already end with it.

## Datasets

The [datasets](datasets/) directory contains six balanced diagnostic subsets, each with 2,000 human and 2,000 machine-generated documents.

| Source | Local JSONL files |
| --- | --- |
| M4 | `M4.jsonl` |
| DetectRL | `DetectRL_multidomain.jsonl`, `DetectRL_multillm.jsonl` |
| RealDet | `RealDet_cn.jsonl`, `RealDet_en.jsonl` |
| RAID | `RAID.jsonl` |

**Evaluation scope.** These subsets were selected using detector scores and labels to target particular AUROC values. They are useful for inspecting detector behavior, but their AUROCs are not independent estimates of generalization. For benchmark comparisons, use official held-out splits or sample independently of detector scores.

For custom data, provide one UTF-8 JSON object per line. The evaluation runner requires both classes: `0` for human and `1` for machine. Only `text` and `label` are required.

```json
{"id": 0, "text": "Example document text.", "label": 0}
```

LCSD processes each document without truncation. Inputs exceeding the model's context limit raise an error. Documents with fewer than two tokens cannot be scored.

## Evaluation

Run all six subsets on two GPUs. Each process loads its own copy of the model and scores a different shard of documents.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0,1
for name in M4 DetectRL_multidomain DetectRL_multillm RealDet_cn RealDet_en RAID; do
  torchrun --standalone --nproc_per_node=2 lcsd.py \
    --data "datasets/${name}.jsonl" \
    --model model/Qwen3-8B \
    --output "results/lcsd/${name}_late.jsonl" \
    --sample-rounds 100 --lambda 0.3 --token-chunk-size 32
done
```

To resume an interrupted dataset, rerun its command with the same input, output, parameters and process count. The runner removes temporary checkpoints after a successful merge. Running a completed dataset again recomputes it.

| Argument | Default | Meaning |
| --- | ---: | --- |
| `--sample-rounds` | 100 | Reference draws per position |
| `--lambda` | 0.3 | Strength of the probability–entropy match |
| `--token-chunk-size` | 32 | Positions per vocabulary projection chunk; reduce to save memory |
| `--epsilon` | 1e-6 | Stabilizer for curvature weights and standardization |

## Baselines

The [baseline](baseline/) directory contains standalone evaluation scripts. Use a new output path for each run.

```bash
CUDA_VISIBLE_DEVICES=0 python baseline/fast_detectgpt.py \
  --data datasets/M4.jsonl --output results/fast_detectgpt/M4.jsonl

CUDA_VISIBLE_DEVICES=0,1 python baseline/lapd.py \
  --model model/Qwen3-8B --reference-model model/Qwen3-8B-Base \
  --data datasets/M4.jsonl --output results/lapd/M4.jsonl
```

| Group | Implementations |
| --- | --- |
| Token statistics | Likelihood, Entropy, LogRank |
| Sampling and token weighting | DetectGPT, Fast-DetectGPT, Fast-DetectGPT + [TCD](https://github.com/RecursionM/TCD), Lastde++, Uncertainty++, NTS, CPD |
| Paired models | Binoculars, Exons-Detect, [LAPD](https://github.com/creator-xi/LAPD) |
| Supervised | LensCT, Text Fluoroscopy |

Paired detectors also require [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base). DetectGPT uses a separate mask-filling model at `model/t5-large`. The supervised baselines require training data and checkpoints; see [hc3.py](baseline/hc3.py) for their entry point.

## Robustness

[attack.py](attack.py) modifies machine-generated documents and leaves human documents unchanged. Generate a perturbed dataset, then score it with the same LCSD settings.

```bash
mkdir -p results/robustness
python attack.py --data datasets/M4.jsonl --attack char \
  --output results/robustness/M4_char.jsonl
CUDA_VISIBLE_DEVICES=0 python lcsd.py \
  --data results/robustness/M4_char.jsonl \
  --output results/robustness/M4_char_late.jsonl
```

- `char`: character perturbation. Use `--language zh` for Chinese.
- `decoherence`: adjacent-word swaps. Install the English sentence tokenizer with `python -m nltk.downloader punkt_tab`.
- `paraphrase`: sends machine-generated text to an external rewriting API. Set `DS_DASHSCOPE_API_KEY` in the environment and pass `--base-url`. Requests may incur charges. Use `--resume` to continue a partial run.

## Repository layout

```text
LCSD/
├── lcsd.py           # Detector, distributed evaluation and AUROC
├── attack.py         # Robustness data generation
├── baseline/         # Baseline detectors and shared utilities
├── datasets/         # JSONL diagnostic subsets
├── figures/          # Method diagram (PNG and PDF)
└── requirements.txt  # Python dependencies
```
