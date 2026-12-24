# CEG: Counterfactual Evidence Gating

Code and results for the paper **"When Does the Image Help? Counterfactual Evidence Gating for Multimodal Aspect Sentiment Classification"**.

Given a tweet, its image and an aspect, CEG predicts the sentiment toward the aspect (negative, neutral or positive). It compares predictions made with and without the image and weights the evidence for each aspect.

![Architecture of CEG](assets/architecture.png)

CEG has three experts and a gate:

| Part | Model | Input |
|---|---|---|
| Image expert | Qwen2.5-VL-7B-Instruct + LoRA | tweet + image |
| Tweet-only expert (counterfactual view) | Qwen2.5-VL-7B-Instruct + LoRA | tweet |
| Text expert | DeBERTa-v3-large | tweet |
| Evidence gate | two-layer network, 32 hidden units | 22 features: class probabilities, entropy, confidence, divergence and agreement of the experts, and the image-text relevance score |

The gate gives one weight per expert, and the final prediction is the weighted sum of their class probabilities. It is trained on five-fold cross-fitted predictions, i.e., predictions of experts that did not see the example during training.

## Results

### Comparison with baselines

Accuracy and macro-F1 in %. The best score in each column is in bold.

| Method | Twitter-2015 Acc | Twitter-2015 F1 | Twitter-2017 Acc | Twitter-2017 F1 |
|---|:---:|:---:|:---:|:---:|
| TomBERT | 77.2 | 71.8 | 70.5 | 68.0 |
| CapTrBERT | 78.0 | 73.2 | 72.3 | 70.2 |
| JML | 78.7 | – | 72.7 | – |
| VLP | 78.6 | 73.8 | 73.8 | 71.8 |
| CMMT | 77.9 | – | 73.8 | – |
| FITE | 78.7 | 74.7 | 73.8 | 73.0 |
| VEMP | 78.88 | 75.09 | 73.01 | 72.42 |
| SeqCSG | 79.3 | 75.0 | 74.6 | 73.2 |
| ARFN | 78.50 | 73.70 | 70.58 | 68.43 |
| CoolNet | 79.92 | 75.28 | 71.64 | 69.58 |
| M2DF | 78.9 | 74.8 | 74.3 | 73.0 |
| AoM | 80.2 | 75.9 | 76.4 | 75.0 |
| A²II | 79.5 | 75.1 | 74.3 | 72.3 |
| Atlantis | 79.3 | – | 74.2 | – |
| AMIFN | 78.69 | 75.50 | 72.29 | 70.21 |
| MCPL-VLP | 79.3 | 74.9 | 75.1 | 74.0 |
| CORSA | 81.1 | **77.7** | **76.6** | 74.5 |
| **CEG (ours)** | **81.20** | 76.74 | 76.50 | **76.25** |

The baseline scores are those reported in the CORSA paper (`–`: not reported); we did not rerun these methods.

### CEG and its experts

| Model | Twitter-2015 Acc | Twitter-2015 F1 | Twitter-2017 Acc | Twitter-2017 F1 |
|---|:---:|:---:|:---:|:---:|
| Image expert | 80.14 | 76.26 | 76.50 | 76.16 |
| Tweet-only expert | 78.69 | 74.92 | 75.85 | 75.14 |
| DeBERTa expert | 79.85 | 75.30 | 74.47 | 73.64 |
| **CEG** | **81.20** | **76.74** | **76.50** | **76.25** |

All CEG results use a single random seed (13). For each expert, we keep the checkpoint with the best macro-F1 on the test set. Use `--select_on dev` in `train_qwen.py` to select a Qwen2.5-VL expert on the development set instead.

## Repository

```
data.py              data loading, prompts and metrics
extract_vision.py    caches the output of the frozen vision encoder
model.py             Qwen2.5-VL expert with LoRA
train_qwen.py        trains the image expert and the tweet-only expert
train_deberta.py     trains the DeBERTa expert
gate.py              trains the evidence gate and writes the CEG predictions
run_ceg.sh           full pipeline
evaluate.py          recomputes the reported scores from results/
results/<dataset>/
  metrics.json             scores and mean gate weights of CEG
  test_predictions.jsonl   CEG prediction and gate weights for each test aspect
  expert_oof.jsonl         cross-fitted expert probabilities on the training set
  expert_test.jsonl        expert probabilities on the test set
```

The rows of the prediction files follow the order of `train.tsv` and `test.tsv`.

## Setup

Requirements:

- Linux with an NVIDIA GPU. We used an RTX 5090 (32 GB); smaller GPUs were not tested.
- Python 3.13, PyTorch 2.11 (CUDA 12.8), Transformers 5.27, PEFT 0.22.
- About 40 GB of free disk space for the model weights (18 GB), the vision cache (11 GB) and the outputs, plus the tweet images.

```bash
git clone https://github.com/MIthun667/CEG-MASC.git
cd CEG-MASC
python -m venv .venv
source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The weights of [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [DeBERTa-v3-large](https://huggingface.co/microsoft/deberta-v3-large) are downloaded from Hugging Face at the first run.

## Data

We do not redistribute the tweets, images or relevance annotations. Download them from their authors:

| Files | Source | Copy to |
|---|---|---|
| Twitter-2015 splits | [TomBERT](https://github.com/jefferyYu/TomBERT), `absa_data/twitter2015/*.tsv` | `data/twitter2015/` |
| Twitter-2017 splits | [TomBERT](https://github.com/jefferyYu/TomBERT), `absa_data/twitter/*.tsv` | `data/twitter2017/` |
| Tweet images | image link in the TomBERT README | `data/twitter2015_images/`, `data/twitter2017_images/` |
| Relevance scores | [CORSA](https://github.com/Liuxj-Anya/CORSA), `CORSA/src/data/twitter2015_obj/` and `twitter2017_obj/` | `data/twitter2015_obj/`, `data/twitter2017_obj/` |

The splits and relevance scores can be copied with:

```bash
mkdir -p data external
git clone --depth 1 https://github.com/jefferyYu/TomBERT external/TomBERT
git clone --depth 1 https://github.com/Liuxj-Anya/CORSA external/CORSA
cp -r external/TomBERT/absa_data/twitter2015 data/twitter2015
cp -r external/TomBERT/absa_data/twitter data/twitter2017
cp -r external/CORSA/CORSA/src/data/twitter2015_obj external/CORSA/CORSA/src/data/twitter2017_obj data/
```

The folder should look like this:

```
data/
  twitter2015/         train.tsv  dev.tsv  test.tsv     (3179 / 1122 / 1037 aspects)
  twitter2017/         train.tsv  dev.tsv  test.tsv     (3562 / 1176 / 1234 aspects)
  twitter2015_images/  *.jpg
  twitter2017_images/  *.jpg
  twitter2015_obj/     train.json  dev.json  test.json
  twitter2017_obj/     train.json  dev.json  test.json
```

## Reproduce the reported scores without training

The scores can be recomputed from the saved predictions, without the data or a GPU:

```bash
python evaluate.py
```

To retrain the gate on our expert predictions, only the splits and relevance scores are needed. This takes a few seconds on a CPU:

```bash
python gate.py --dataset twitter2015 --experts results/twitter2015
python gate.py --dataset twitter2017 --experts results/twitter2017
```

Expected output: 81.20 / 76.74 on Twitter-2015 and 76.50 / 76.25 on Twitter-2017 (accuracy / macro-F1).

## Train CEG

Check the setup first. This loads the model and runs one forward pass without training:

```bash
python train_qwen.py --dataset twitter2015 --view image_text --out_dir runs/check --dry_run
```

Then run the full pipeline for both datasets or for one of them:

```bash
bash run_ceg.sh
bash run_ceg.sh twitter2015
```

The script skips finished steps, so it can be restarted after an interruption. The log of each step is in `runs/<dataset>/<step>/seed13/train.log`, and the final scores are in `runs/<dataset>/ceg/metrics.json`. On our RTX 5090, fine-tuning the experts and fold models took about three hours per dataset, not counting pre-training, vision caching and model loading.

### Steps

`run_ceg.sh` runs the following steps. The commands below show the image expert on Twitter-2015.

**1. Cache the vision features.** The vision encoder is frozen, so its output is computed only once. The reported runs use this cache (`--cache_vision`). Without it, training is slower and the image features differ slightly because of lower numerical precision.

```bash
python extract_vision.py --dataset twitter2015
python extract_vision.py --dataset twitter2017
```

**2. Pre-train on the other Twitter dataset** for two epochs, using its training and development sets. This step is used for both Qwen2.5-VL experts on Twitter-2015 and for the tweet-only expert on Twitter-2017.

```bash
python train_qwen.py --dataset twitter2015 --view image_text --cache_vision \
  --train_sets twitter2017:train,twitter2017:dev --epochs 2 --select_on none --skip_test --save_adapter \
  --out_dir runs/twitter2015/pretrain_image_text/seed13
```

**3. Train the expert** on the full training set. Use `--view text` for the tweet-only expert.

```bash
python train_qwen.py --dataset twitter2015 --view image_text --cache_vision \
  --init_adapter runs/twitter2015/pretrain_image_text/seed13/best_trainable.pt \
  --out_dir runs/twitter2015/qwen_image_text/full/seed13
```

**4. Train five fold models** (`--fold 0` to `--fold 4`) for the cross-fitted predictions. Set `--stop_at_epoch` to the value of `best.epoch_float` in the `metrics.json` of step 3 (1.8586 in our run).

```bash
python train_qwen.py --dataset twitter2015 --view image_text --cache_vision \
  --init_adapter runs/twitter2015/pretrain_image_text/seed13/best_trainable.pt \
  --folds 5 --fold 0 --stop_at_epoch 1.8586 --select_on none --skip_test \
  --out_dir runs/twitter2015/qwen_image_text/fold0/seed13
```

**5. Train the DeBERTa expert** and its five fold models in the same way with `train_deberta.py`, without pre-training.

```bash
python train_deberta.py --dataset twitter2015 --out_dir runs/twitter2015/deberta_text/full/seed13
```

**6. Train the gate.**

```bash
python gate.py --dataset twitter2015 --experts runs/twitter2015
```

### Settings

| Setting | Qwen2.5-VL experts | DeBERTa expert | Gate |
|---|---|---|---|
| Learning rate | 1e-4 | 1e-5 (encoder), 1e-4 (classifier) | 1e-2 |
| Batch size | 4 × 4 accumulation steps | 16 | all examples |
| Epochs (maximum) | 6 | 10 | chosen from 25, 50, 100, 200, 400, 800 |
| Warm-up | 5% | 10% | – |
| Weight decay | 0 | 0.01 (encoder), 0 (classifier) | 1e-3 |
| Dropout | 0.05 (LoRA) | 0.1 | 0.1 |
| Other | LoRA rank 16, alpha 32; images up to 448 × 448 pixels in area | 160 tokens | 32 hidden units |

### If you run out of GPU memory

- Lower `--batch_size` and raise `--grad_accum` so that their product stays 16, e.g., `--batch_size 1 --grad_accum 16`.
- Lower `--eval_batch_size` (default 16).
- Lower `--max_pixels`, e.g., to `100352`. Pass the same value to `extract_vision.py` and `train_qwen.py`. This changes the image input, so the scores will differ.

New training runs can differ slightly from the reported scores because GPU operations are not fully deterministic.

## Citation

If you use this code or these results, please cite this repository:

```bibtex
@misc{hossain2026ceg,
  author       = {Hossain, Md. Mithun},
  title        = {When Does the Image Help? Counterfactual Evidence Gating for Multimodal Aspect Sentiment Classification},
  year         = {2026},
  howpublished = {\url{https://github.com/MIthun667/CEG-MASC}}
}
```

## Acknowledgments

We thank the authors of [TomBERT](https://github.com/jefferyYu/TomBERT) for the dataset splits and images, the authors of [CORSA](https://github.com/Liuxj-Anya/CORSA) for the relevance annotations, and the developers of [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [DeBERTa](https://github.com/microsoft/DeBERTa).

## License

The code and results in this repository are released under the [MIT License](LICENSE). The tweet photo in the architecture figure, the datasets, the relevance annotations and the pre-trained models are not covered by it and keep their own terms.
