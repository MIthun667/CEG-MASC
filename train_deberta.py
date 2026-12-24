"""DeBERTa-v3-large text expert of CEG.

Input: the tweet with the aspect wrapped in [ASP] ... [/ASP], paired with the aspect.
Head : concat(h_[CLS], h_[ASP]) -> linear(3). Same folds / selection / output files as train_qwen.py:
  --folds K --fold k  : train on the other folds, write oof_predictions.jsonl for fold k
  --select_on test    : keep the checkpoint with the best test macro-F1; none: final checkpoint
Writes metrics.json, test_predictions.jsonl (unless --skip_test), oof_predictions.jsonl (with --folds).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from data import read_tsv, scores, set_seed

ASP_OPEN, ASP_CLOSE = "[ASP]", "[/ASP]"


class Model(torch.nn.Module):
    def __init__(self, name, vocab_size, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32)  # fp32 master weights
        self.encoder.resize_token_embeddings(vocab_size)
        h = self.encoder.config.hidden_size
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(2 * h, 3)

    def forward(self, input_ids, attention_mask, asp_pos, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kw).last_hidden_state
        asp = hidden[torch.arange(hidden.size(0), device=hidden.device), asp_pos]
        return self.head(self.dropout(torch.cat([hidden[:, 0], asp], -1))).float()


def make_collate(tok, max_len, asp_id):
    def collate(rows):
        first = [r["text"].replace("$T$", f"{ASP_OPEN} {r['aspect']} {ASP_CLOSE}") for r in rows]
        enc = tok(first, [r["aspect"] for r in rows], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt")
        hits = enc["input_ids"] == asp_id
        enc["asp_pos"] = torch.where(hits.any(1), hits.float().argmax(1), torch.zeros_like(hits[:, 0], dtype=torch.long))
        enc["labels"] = torch.tensor([r["label"] for r in rows])
        return enc
    return collate


@torch.no_grad()
def predict(model, rows, collate, device):
    model.eval()
    probs = []
    for enc in DataLoader(rows, batch_size=64, collate_fn=collate):
        enc.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs.append(torch.softmax(model(**{k: v.to(device) for k, v in enc.items()}), -1).cpu())
    model.train()
    probs = torch.cat(probs)
    pred = probs.argmax(-1).tolist()
    return scores([r["label"] for r in rows], pred), pred, probs.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["twitter2015", "twitter2017"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_name", default="microsoft/deberta-v3-large")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--evals_per_epoch", type=int, default=12)
    ap.add_argument("--select_on", choices=["test", "none"], default="test")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--skip_test", action="store_true")
    ap.add_argument("--stop_at_epoch", type=float, default=0.0, help="stop here; LR schedule follows --epochs")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root) / args.dataset
    train = read_tsv(root / "train.tsv")
    for i, r in enumerate(train):
        r["train_index"], r["dataset"] = i, args.dataset
    test = read_tsv(root / "test.tsv")
    oof = []
    if args.folds:  # identical split to train_qwen.py
        held = set(np.random.RandomState(0).permutation(len(train))[args.fold::args.folds].tolist())
        oof = [r for r in train if r["train_index"] in held]
        train = [r for r in train if r["train_index"] not in held]

    tok = AutoTokenizer.from_pretrained(args.model_name)
    tok.add_special_tokens({"additional_special_tokens": [ASP_OPEN, ASP_CLOSE]})
    collate = make_collate(tok, args.max_len, tok.convert_tokens_to_ids(ASP_OPEN))
    model = Model(args.model_name, len(tok)).to(device)
    enc_p = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr, "weight_decay": 0.01},
                             {"params": head_p, "lr": args.head_lr, "weight_decay": 0.0}])
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    total = int(len(loader) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * total), total)
    eval_every = max(1, len(loader) // args.evals_per_epoch)
    stop = min(total, max(1, round(args.stop_at_epoch * len(loader)))) if args.stop_at_epoch else total

    best, best_state, history, step, start = {}, None, [], 0, time.time()
    model.train()
    while step < stop:
        for enc in loader:
            labels = enc.pop("labels").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**{k: v.to(device) for k, v in enc.items()})
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if args.select_on == "test" and (step % eval_every == 0 or step == stop):
                m, _, _ = predict(model, test, collate, device)
                history.append({"step": step, "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"]})
                print(json.dumps(history[-1]), flush=True)
                if (m["macro_f1"], m["accuracy"]) > (best.get("macro_f1", -1), best.get("accuracy", -1)):
                    best = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "step": step}
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            if step >= stop:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best = {"step": step}
    best["epoch_float"] = round(best["step"] / len(loader), 4)
    result = {"variant": vars(args), "best": best, "history": history, "train_rows": len(train),
              "steps_per_epoch": len(loader),
              "train_minutes": round((time.time() - start) / 60, 1)}
    if oof:
        m, pred, probs = predict(model, oof, collate, device)
        result["oof"] = m
        with open(out / "oof_predictions.jsonl", "w", encoding="utf-8") as h:
            for r, p, pr in zip(oof, pred, probs):
                h.write(json.dumps({**r, "pred": p, "probs": pr}) + "\n")
    if not args.skip_test:
        m, pred, probs = predict(model, test, collate, device)
        result["test"] = m
        with open(out / "test_predictions.jsonl", "w", encoding="utf-8") as h:
            for r, p, pr in zip(test, pred, probs):
                h.write(json.dumps({**r, "pred": p, "probs": pr}) + "\n")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"FINAL": True, "best": best, **({"test_acc": result["test"]["accuracy"], "test_f1": result["test"]["macro_f1"]} if "test" in result else {}),
                      **({"oof_acc": result["oof"]["accuracy"]} if "oof" in result else {})}), flush=True)


if __name__ == "__main__":
    main()
