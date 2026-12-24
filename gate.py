"""Evidence gate of CEG: combines the image expert, the tweet-only expert and the DeBERTa expert.

For every aspect the gate reads 22 features: the class probabilities, entropy and confidence of
each expert (15), the Jensen-Shannon divergence and agreement of each pair of experts (6), and the
relevance score (1). It outputs one weight per expert, and the prediction is p = sum_k w_k p_k.
It is trained with the negative log-likelihood of p on the out-of-fold predictions of the training
set. The number of epochs is chosen on a random 20% of these data; the gate is then retrained on
all of them.

  python gate.py --dataset twitter2015 --experts runs/twitter2015     # experts you trained
  python gate.py --dataset twitter2015 --experts results/twitter2015  # expert outputs in this repo

Runs on CPU in a few seconds.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from data import load_relevance, read_tsv, scores

EXPERTS = ["qwen_image_text", "qwen_text", "deberta_text"]


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def load_experts(folder, seed):
    """Returns out-of-fold and test probabilities [N, 3 experts, 3 classes] in the order of the TSV files."""
    folder = Path(folder)
    if (folder / "expert_oof.jsonl").exists():
        return tuple(np.array([[r["probs"][n] for n in EXPERTS] for r in read_jsonl(folder / f"expert_{s}.jsonl")])
                     for s in ("oof", "test"))
    oof, test = [], []
    for name in EXPERTS:
        rows = [r for f in sorted((folder / name).glob("fold*")) for r in
                read_jsonl(f / f"seed{seed}" / "oof_predictions.jsonl")]
        rows.sort(key=lambda r: r["train_index"])
        assert [r["train_index"] for r in rows] == list(range(len(rows))), f"{name}: folds are incomplete"
        oof.append([r["probs"] for r in rows])
        test.append([r["probs"] for r in read_jsonl(folder / name / "full" / f"seed{seed}" / "test_predictions.jsonl")])
    return np.array(oof).transpose(1, 0, 2), np.array(test).transpose(1, 0, 2)


def features(probs, relevance):
    p = torch.as_tensor(probs, dtype=torch.float32)
    entropy = -(p * p.clamp_min(1e-8).log()).sum(-1)
    confidence = p.max(-1).values
    pairs = []
    for i, j in itertools.combinations(range(p.size(1)), 2):
        m = 0.5 * (p[:, i] + p[:, j])
        kl = lambda a: (a * (a.clamp_min(1e-8).log() - m.clamp_min(1e-8).log())).sum(-1)
        pairs += [0.5 * (kl(p[:, i]) + kl(p[:, j])), (p[:, i].argmax(-1) == p[:, j].argmax(-1)).float()]
    r = torch.as_tensor(relevance, dtype=torch.float32).unsqueeze(-1)
    return torch.cat([p.flatten(1), entropy, confidence, torch.stack(pairs, -1), r], -1)


class Gate(torch.nn.Module):
    def __init__(self, n_features, n_experts, hidden=32):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_features, hidden), torch.nn.GELU(),
                                       torch.nn.Dropout(0.1), torch.nn.Linear(hidden, n_experts))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)  # start from the equal-weight average

    def forward(self, x, p):
        w = torch.softmax(self.net(x), -1)
        return (w.unsqueeze(-1) * p).sum(1), w


def fit(x, p, y, epochs, seed, lr=1e-2, wd=1e-3):
    torch.manual_seed(seed)
    gate = Gate(x.size(1), p.size(1))
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=wd)
    gate.train()
    for _ in range(epochs):
        mix, _ = gate(x, p)
        loss = torch.nn.functional.nll_loss(mix.clamp_min(1e-8).log(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    gate.eval()
    return gate


def choose_epochs(x, p, y, seed, grid=(25, 50, 100, 200, 400, 800)):
    """Pick gate training length on an internal 80/20 split of the out-of-fold data."""
    idx = np.random.RandomState(seed).permutation(len(y))
    cut = int(0.8 * len(y))
    tr, va = torch.as_tensor(idx[:cut]), torch.as_tensor(idx[cut:])
    best = None
    for epochs in grid:
        gate = fit(x[tr], p[tr], y[tr], epochs, seed)
        with torch.no_grad():
            mix, _ = gate(x[va], p[va])
            nll = float(torch.nn.functional.nll_loss(mix.clamp_min(1e-8).log(), y[va]))
        if best is None or nll < best[1]:
            best = (epochs, nll)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["twitter2015", "twitter2017"])
    ap.add_argument("--experts", required=True, help="folder with the expert predictions")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out_dir", default="", help="default: runs/<dataset>/ceg")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    torch.set_num_threads(2)  # the network is tiny; more threads only slow it down

    root = Path(args.data_root)
    train, test = (read_tsv(root / args.dataset / f"{s}.tsv") for s in ("train", "test"))
    p_train, p_test = load_experts(args.experts, args.seed)
    assert len(p_train) == len(train) and len(p_test) == len(test), "predictions do not match the data files"
    relevance = load_relevance(root / f"{args.dataset}_obj")
    if not relevance:
        raise SystemExit(f"no relevance scores in {root / (args.dataset + '_obj')} (see README, Data)")
    y_train = torch.as_tensor([r["label"] for r in train])
    y_test = [r["label"] for r in test]

    x_train = features(p_train, [relevance.get(r["image_id"], 0.5) for r in train])
    x_test = features(p_test, [relevance.get(r["image_id"], 0.5) for r in test])
    mean, std = x_train.mean(0), x_train.std(0).clamp_min(1e-6)
    x_train, x_test = (x_train - mean) / std, (x_test - mean) / std
    p_train = torch.as_tensor(p_train, dtype=torch.float32)
    p_test = torch.as_tensor(p_test, dtype=torch.float32)

    epochs = choose_epochs(x_train, p_train, y_train, args.seed)
    gate = fit(x_train, p_train, y_train, epochs, args.seed)
    with torch.no_grad():
        mix, w = gate(x_test, p_test)
    result = scores(y_test, mix.argmax(-1).tolist())
    result.update({"dataset": args.dataset, "seed": args.seed, "gate_epochs": epochs,
                   "mean_weights": {n: round(float(v), 4) for n, v in zip(EXPERTS, w.mean(0))}})

    out = Path(args.out_dir or f"runs/{args.dataset}/ceg")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(out / "test_predictions.jsonl", "w", encoding="utf-8") as handle:
        for i, (label, p, ww) in enumerate(zip(y_test, mix.tolist(), w.tolist())):
            handle.write(json.dumps({"test_index": i, "label": label, "pred": int(np.argmax(p)),
                                     "probs": [round(v, 6) for v in p],
                                     "weights": {n: round(v, 4) for n, v in zip(EXPERTS, ww)}}) + "\n")
    print(f"{args.dataset}: accuracy {result['accuracy'] * 100:.2f}  macro-F1 {result['macro_f1'] * 100:.2f}  "
          f"weights {result['mean_weights']}")


if __name__ == "__main__":
    main()
