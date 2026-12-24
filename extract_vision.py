"""Cache the frozen Qwen2.5-VL vision-tower output for every image of a dataset (memory-safe).

python extract_vision.py --dataset twitter2015 [--max_pixels 200704] [--limit 500]

The vision tower (and its patch merger) is frozen during LoRA training, so its output for an
image never changes: compute it once and reuse it every epoch.

Only the vision tower is loaded, and features are appended to disk batch by batch, so memory use
stays small.

Writes, next to each other in cache/:
  <dataset>_px<max_pixels>.pt    small index: ids, grid [N,3], offsets [N+1], hidden, embeds_file
  <dataset>_px<max_pixels>.bf16  raw bfloat16 features [sum_tokens, hidden], read by data.VisionCache
Features are computed in fp32.
Images that cannot be read are left out (the data pipeline falls back to the text view).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
from huggingface_hub import snapshot_download


def image_ids(data_dir):
    ids = set()
    for split in ["train", "dev", "test"]:
        if not (data_dir / f"{split}.tsv").exists():
            continue
        with open(data_dir / f"{split}.tsv", encoding="utf-8") as handle:
            reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            next(reader)
            ids.update(line[2] for line in reader if len(line) >= 5)
    return sorted(ids)


def cache_path(dataset, max_pixels):
    return Path(__file__).parent / "cache" / f"{dataset}_px{max_pixels}.pt"


def load_vision_tower(model_name):
    """Build only the vision tower and load its weights (keys 'visual.*') from the checkpoint."""
    config = AutoConfig.from_pretrained(model_name)
    vcfg = config.vision_config
    vcfg._attn_implementation = "sdpa"
    model = Qwen2_5_VisionTransformerPretrainedModel(vcfg)
    root = Path(snapshot_download(model_name, allow_patterns=["*.json"]))
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({f for k, f in weight_map.items() if k.startswith("visual.")})
    state = {}
    for shard in shards:
        with safe_open(str(Path(snapshot_download(model_name, allow_patterns=[shard])) / shard), framework="pt") as f:
            for key in f.keys():
                if key.startswith("visual."):
                    state[key[len("visual."):]] = f.get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and not [m for m in missing if "inv_freq" not in m], (missing, unexpected)
    return model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max_pixels", type=int, default=448 * 448)
    parser.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="test: only the first N images")
    args = parser.parse_args()

    root = Path(args.data_root)
    ids = image_ids(root / args.dataset)
    if args.limit:
        ids = ids[: args.limit]
    processor = AutoProcessor.from_pretrained(args.model_name, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    tower = load_vision_tower(args.model_name).to("cuda", torch.float32).eval()

    path = cache_path(args.dataset, args.max_pixels)
    path.parent.mkdir(exist_ok=True)
    data_file = path.with_suffix(".bf16")
    tmp_file = data_file.with_suffix(".bf16.part")
    kept, grids, sizes, missing, hidden = [], [], [], 0, None
    with open(tmp_file, "wb") as sink:
        for start in range(0, len(ids), args.batch_size):
            batch_ids, images = [], []
            for image_id in ids[start:start + args.batch_size]:
                try:
                    images.append(Image.open(root / f"{args.dataset}_images" / image_id).convert("RGB"))
                    batch_ids.append(image_id)
                except Exception:
                    missing += 1
            if not images:
                continue
            enc = processor.image_processor(images=images, return_tensors="pt")
            grid = enc["image_grid_thw"]
            out = tower(enc["pixel_values"].to("cuda", torch.float32), grid_thw=grid.to("cuda"))
            merged = out.pooler_output.to(torch.bfloat16).cpu()
            split = (grid.prod(-1) // tower.spatial_merge_size ** 2).tolist()
            hidden = merged.size(-1)
            sink.write(merged.view(torch.int16).numpy().tobytes())  # bf16 bit patterns, exact
            kept += batch_ids
            grids.append(grid)
            sizes += split
            if (start // args.batch_size) % 50 == 0:
                print(f"{len(kept)}/{len(ids)}", flush=True)
    sizes_t = torch.tensor(sizes, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), sizes_t.cumsum(0)])
    tmp_file.replace(data_file)
    torch.save({"ids": kept, "grid": torch.cat(grids), "offsets": offsets, "hidden": hidden,
                "embeds_file": data_file.name, "max_pixels": args.max_pixels, "min_pixels": args.min_pixels}, path)
    print(f"DONE {path} images={len(kept)} missing={missing} tokens={int(offsets[-1])} "
          f"avg_tokens={sizes_t.float().mean():.0f} size_GB={data_file.stat().st_size / 1e9:.2f}", flush=True)


if __name__ == "__main__":
    main()
