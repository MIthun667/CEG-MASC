"""Data loading, prompts and batching for Twitter-2015 / Twitter-2017.

Files expected under the data root (see README):
  <dataset>/{train,dev,test}.tsv     tab-separated splits (label 0=NEG, 1=NEU, 2=POS)
  <dataset>_images/                  tweet images
  <dataset>_obj/{train,dev,test}.json  relevance scores released with CORSA

Views of one example:
  "image_text" : image + tweet + question   (image expert)
  "text"       : tweet + question, no image (tweet-only expert)
"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import Dataset

LABELS = ["NEG", "NEU", "POS"]
LABEL_WORDS = ["negative", "neutral", "positive"]


def read_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(reader)
        for line in reader:
            if len(line) < 5:
                continue
            _, label, image_id, text, aspect = line[:5]
            rows.append({"label": int(label), "image_id": image_id, "text": text, "aspect": aspect.strip()})
    return rows


def load_relevance(obj_dir):
    """image_id -> image-text relevance score in [0,1] (released with CORSA)."""
    scores = {}
    for split in ["train", "dev", "test"]:
        path = Path(obj_dir) / f"{split}.json"
        if path.exists():
            for item in json.load(open(path, encoding="utf-8")):
                scores[item["image_id"]] = float(item.get("score", 0.5))
    return scores


def build_prompt(row, view):
    aspect = row["aspect"]
    tweet = row["text"].replace("$T$", f"[[{aspect}]]")
    question = (f"Tweet: {tweet}\n"
                f"Aspect: {aspect}\n"
                f"What sentiment does the tweet express toward the aspect \"{aspect}\" (marked with [[ ]])?"
                + (" Use both the tweet and the image." if view == "image_text" else "")
                + " Answer with one word: negative, neutral, or positive.")
    content = ([{"type": "image"}] if view == "image_text" else []) + [{"type": "text", "text": question}]
    return [{"role": "user", "content": content}]


class VisionCache:
    """Frozen vision-tower outputs from extract_vision.py: image_id -> (merged visual tokens, grid_thw).
    Accepts one cache file or several (e.g. both datasets; image ids do not collide across them)."""

    def __init__(self, paths):
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        self.parts, self.index = [], {}
        for part, path in enumerate(paths):
            path = Path(path)
            # mmap: features stay on disk and are paged in as read, so RAM does not grow with the cache
            data = torch.load(path, weights_only=True, mmap=True)
            raw = np.memmap(path.parent / data["embeds_file"], dtype=np.int16, mode="r")
            embeds = raw.reshape(-1, data["hidden"])
            self.parts.append((embeds, data["offsets"], data["grid"]))
            for i, image_id in enumerate(data["ids"]):
                self.index[image_id] = (part, i)

    def get(self, image_id):
        hit = self.index.get(image_id)
        if hit is None:
            return None
        embeds, offsets, grid = self.parts[hit[0]]
        i = hit[1]
        # copy the slice out of the memmap and reinterpret the bits as bf16
        rows = np.array(embeds[int(offsets[i]):int(offsets[i + 1])])
        return torch.from_numpy(rows).view(torch.bfloat16), grid[i]


class MascDataset(Dataset):
    def __init__(self, rows, image_dirs, load_images=True):
        """image_dirs: {dataset_name: folder}; each row carries row["dataset"]."""
        self.rows = rows
        self.image_dirs = {k: Path(v) for k, v in image_dirs.items()}
        self.load_images = load_images  # False when the vision cache supplies image features

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = None
        if self.load_images:
            try:
                image = Image.open(self.image_dirs[row["dataset"]] / row["image_id"]).convert("RGB")
            except Exception:
                image = None
        return row, image, idx


class Collator:
    """Encodes a batch for one view.

    With a VisionCache, image views carry the cached visual tokens ("image_embeds") instead of
    pixels; the image placeholder is expanded to the cached token count and only the tokenizer runs.
    """

    def __init__(self, processor, view, vision_cache=None):
        self.processor = processor
        self.view = view
        self.cache = vision_cache
        self.image_token = processor.image_token
        self.image_token_id = processor.tokenizer.convert_tokens_to_ids(self.image_token)

    def _chat(self, row, view):
        return self.processor.apply_chat_template(build_prompt(row, view), tokenize=False, add_generation_prompt=True)

    def encode(self, batch, view):
        if self.cache is not None:
            return self._encode_cached(batch, view)
        texts, images = [], []
        for row, image, _ in batch:
            use_view = view
            if view == "image_text" and image is None:
                use_view = "text"  # unreadable image: fall back to the text view
            texts.append(self._chat(row, use_view))
            if use_view != "text":
                images.append(image)
        return dict(self.processor(text=texts, images=images or None, return_tensors="pt", padding=True))

    def _encode_cached(self, batch, view):
        texts, embeds, grids = [], [], []
        for row, _, _ in batch:
            cached = self.cache.get(row["image_id"]) if view == "image_text" else None
            if cached is None:
                texts.append(self._chat(row, "text"))
                continue
            emb, grid = cached
            texts.append(self._chat(row, view).replace(self.image_token, self.image_token * emb.size(0), 1))
            embeds.append(emb)
            grids.append(grid)
        enc = dict(self.processor.tokenizer(texts, return_tensors="pt", padding=True))
        enc["mm_token_type_ids"] = (enc["input_ids"] == self.image_token_id).long()
        if embeds:
            enc["image_embeds"] = torch.cat(embeds)
            enc["image_grid_thw"] = torch.stack(grids)
        return enc

    def __call__(self, batch):
        out = {"inputs": self.encode(batch, self.view)}
        out["labels"] = torch.tensor([row["label"] for row, _, _ in batch], dtype=torch.long)
        return out


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scores(gold, pred):
    per_class = f1_score(gold, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
        **{f"{name}_f1": float(v) for name, v in zip(LABELS, per_class)},
        "confusion": confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
    }
