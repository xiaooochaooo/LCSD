"""Text Fluoroscopy, Qwen3-8B adaptation of github.com/Fish-and-Sheep/Text-Fluoroscopy."""
import torch
from torch import nn


def feature(text, tok, lm):
    ids = tok(text, truncation=True, max_length=512, return_tensors="pt").input_ids.cuda()
    h = lm.model(ids, output_hidden_states=True, use_cache=False).hidden_states
    # KL(first || middle) + KL(last || middle); endpoint entropies
    # are constant across candidate layers, so only cross entropy is needed.
    scores = torch.zeros(len(h) - 2, device=ids.device)
    for start in range(0, ids.size(1), 64):
        def project(state):
            return lm.lm_head(state[0, start:start+64]).float()
        p = project(h[0]).softmax(-1) + project(h[-1]).softmax(-1)
        for i, state in enumerate(h[1:-1]):
            scores[i] -= (p * project(state).log_softmax(-1)).sum()
    selected = 1 + scores.argmax().item()
    return h[selected][0, -1].float().cpu()


def classifier(dim):
    return nn.Sequential(nn.Dropout(.4), nn.Linear(dim, 1024), nn.Tanh(),
                         nn.Dropout(.4), nn.Linear(1024, 512), nn.Tanh(),
                         nn.Linear(512, 2))
