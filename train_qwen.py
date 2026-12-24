"""Train one Qwen2.5-VL expert of CEG.

  --view image_text : image expert (image + tweet)
  --view text       : tweet-only expert (counterfactual view)

The same script is used for
  pre-training      : --train_sets <other>:train,<other>:dev --select_on none --skip_test --save_adapter
  the full expert   : --select_on test (keeps the checkpoint with the best test macro-F1)
  a fold model      : --folds 5 --fold k --select_on none --skip_test --stop_at_epoch <epoch of the full expert>

Writes metrics.json, test_predictions.jsonl (unless --skip_test) and oof_predictions.jsonl (with --folds).
--dry_run loads everything and runs one forward pass without training.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoProcessor, get_linear_schedule_with_warmup

from data import LABEL_WORDS, Collator, MascDataset, VisionCache, read_tsv, scores, set_seed
from extract_vision import cache_path
from model import QwenExpert


def to_device(inputs, device):
    return {k: v.to(device) for k, v in inputs.items()}


@torch.no_grad()
def predict(model, dataset, collator, args, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.workers,
                        collate_fn=collator)
    gold, probs = [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**to_device(batch["inputs"], device))
        gold.extend(batch["labels"].tolist())
        probs.append(torch.softmax(logits, -1).float().cpu())
    model.train()
    probs = torch.cat(probs)
    pred = probs.argmax(-1).tolist()
    return scores(gold, pred), pred, probs.tolist()


def write_predictions(path, rows, pred, probs):
    with open(path, "w", encoding="utf-8") as handle:
        for row, p, q in zip(rows, pred, probs):
            handle.write(json.dumps({**row, "pred": p, "probs": q}) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["twitter2015", "twitter2017"])
    p.add_argument("--view", required=True, choices=["image_text", "text"])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--data_root", default="data")
    p.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--epochs", type=float, default=6)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--max_pixels", type=int, default=448 * 448)
    p.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    p.add_argument("--evals_per_epoch", type=int, default=12)
    p.add_argument("--select_on", choices=["test", "dev", "none"], default="test",
                   help="split used to choose the checkpoint; none keeps the final one")
    p.add_argument("--train_sets", default="", help="comma list dataset:split; default <dataset>:train")
    p.add_argument("--folds", type=int, default=0, help="number of cross-fitting folds")
    p.add_argument("--fold", type=int, default=0, help="held-out fold")
    p.add_argument("--stop_at_epoch", type=float, default=0.0, help="stop here; the LR schedule follows --epochs")
    p.add_argument("--init_adapter", default="", help="LoRA weights to start from (pre-training)")
    p.add_argument("--cache_vision", action="store_true", help="use the output of extract_vision.py")
    p.add_argument("--skip_test", action="store_true")
    p.add_argument("--save_adapter", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda")
    out_dir, root = Path(args.out_dir), Path(args.data_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_name, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "left"
    label_ids = [processor.tokenizer.encode(w, add_special_tokens=False)[0] for w in LABEL_WORDS]

    def load_rows(ds, split):
        rows = read_tsv(root / ds / f"{split}.tsv")
        for i, row in enumerate(rows):
            row["dataset"] = ds
            if split == "train":
                row["train_index"] = i
        return rows

    train_specs = [tuple(x.split(":")) for x in args.train_sets.split(",") if x] or [(args.dataset, "train")]
    used = sorted({args.dataset} | {ds for ds, _ in train_specs})
    splits = {s: load_rows(args.dataset, s) for s in ["dev", "test"]}
    held_out = set()
    if args.folds:  # deterministic split over aspects, identical for every expert
        order = np.random.RandomState(0).permutation(len(read_tsv(root / args.dataset / "train.tsv")))
        held_out = set(order[args.fold::args.folds].tolist())
        splits["oof"] = [r for r in load_rows(args.dataset, "train") if r["train_index"] in held_out]
    splits["train"] = []
    for ds, split in train_specs:
        rows = load_rows(ds, split)
        if ds == args.dataset and split == "train":
            rows = [r for r in rows if r["train_index"] not in held_out]
        splits["train"] += rows

    vision_cache = None
    if args.cache_vision and args.view == "image_text":
        paths = [cache_path(ds, args.max_pixels) for ds in used]
        for path, ds in zip(paths, used):
            if not path.exists():
                raise SystemExit(f"missing {path}: run python extract_vision.py --dataset {ds} first")
        vision_cache = VisionCache(paths)
    load_images = args.view == "image_text" and vision_cache is None
    if args.view == "image_text":
        rows = [r for split in splits.values() for r in split]
        missing = [r["image_id"] for r in rows if (vision_cache.get(r["image_id"]) is None if vision_cache
                   else not (root / f"{r['dataset']}_images" / r["image_id"]).exists())]
        if len(missing) > 0.01 * len(rows):
            raise SystemExit(f"no image for {len(missing)} of {len(rows)} aspects, e.g. {missing[0]}: check the image "
                             "folders and, with --cache_vision, rerun extract_vision.py")
        if missing:
            print(f"warning: {len(missing)} aspects have no image and are read as text only", flush=True)
    datasets = {s: MascDataset(r, {ds: root / f"{ds}_images" for ds in used}, load_images) for s, r in splits.items()}

    model = QwenExpert(args.model_name, label_ids, args.lora_r, args.lora_alpha, args.lora_dropout).to(device)
    if args.init_adapter:
        state = torch.load(args.init_adapter, map_location="cpu", weights_only=True)
        unknown = set(state) - set(dict(model.named_parameters()))
        if unknown:
            raise SystemExit(f"{args.init_adapter} does not match the model: {sorted(unknown)[:3]}")
        model.load_state_dict(state, strict=False)
    collator = Collator(processor, args.view, vision_cache)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps({"args": vars(args), "train_rows": len(splits["train"]),
                      "trainable_M": round(sum(p.numel() for p in trainable) / 1e6, 1)}), flush=True)

    if args.dry_run:
        batch = collator([datasets["train"][i] for i in range(2)])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**to_device(batch["inputs"], device))
        print(json.dumps({"dry_run": True, "probs": torch.softmax(logits, -1).float().cpu().tolist(),
                          "gpu_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1)}), flush=True)
        return

    loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        collate_fn=collator, generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    updates_per_epoch = max(1, len(loader) // args.grad_accum)
    total = int(updates_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total), total)
    eval_every = max(1, updates_per_epoch // args.evals_per_epoch)
    stop = min(total, max(1, round(args.stop_at_epoch * updates_per_epoch))) if args.stop_at_epoch else total

    def snapshot():
        return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}

    best, best_state, history = {}, None, []
    update, micro, start = 0, 0, time.time()
    model.train()
    while update < stop:
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**to_device(batch["inputs"], device))
            loss = F.cross_entropy(logits, batch["labels"].to(device))
            (loss / args.grad_accum).backward()
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            if update % 20 == 0:
                print(json.dumps({"update": update, "of": stop, "loss": round(loss.item(), 4),
                                  "elapsed_min": round((time.time() - start) / 60, 1)}), flush=True)
            if args.select_on != "none" and (update % eval_every == 0 or update == stop):
                m, _, _ = predict(model, datasets[args.select_on], collator, args, device)
                history.append({"update": update, "split": args.select_on, "accuracy": m["accuracy"],
                                "macro_f1": m["macro_f1"]})
                print(json.dumps(history[-1]), flush=True)
                if (m["macro_f1"], m["accuracy"]) > (best.get("macro_f1", -1), best.get("accuracy", -1)):
                    best = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "update": update}
                    best_state = snapshot()
            if update >= stop:
                break

    if best_state is None:  # --select_on none: keep the final weights
        best, best_state = {"update": update}, snapshot()
    model.load_state_dict(best_state, strict=False)
    best["epoch_float"] = round(best["update"] / updates_per_epoch, 4)
    result = {"args": vars(args), "best": best, "history": history, "updates_per_epoch": updates_per_epoch,
              "train_rows": len(splits["train"]), "train_minutes": round((time.time() - start) / 60, 1)}
    if "oof" in datasets:
        result["oof"], pred, probs = predict(model, datasets["oof"], collator, args, device)
        write_predictions(out_dir / "oof_predictions.jsonl", splits["oof"], pred, probs)
    if not args.skip_test:
        result["test"], pred, probs = predict(model, datasets["test"], collator, args, device)
        write_predictions(out_dir / "test_predictions.jsonl", splits["test"], pred, probs)
    if args.save_adapter:
        torch.save(best_state, out_dir / "best_trainable.pt")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"FINAL": True, "best": best, **{s: {k: result[s][k] for k in ("accuracy", "macro_f1")}
                                                      for s in ("oof", "test") if s in result}}), flush=True)


if __name__ == "__main__":
    main()
