#!/usr/bin/env bash
# Full CEG pipeline. A step whose metrics.json exists is skipped, so an interrupted run can be resumed.
#   bash run_ceg.sh                # both datasets
#   bash run_ceg.sh twitter2015    # one dataset
# Environment variables: DATA (default data), SEED (13), PYTHON_BIN (python)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON_BIN:-python}"; DATA="${DATA:-data}"; SEED="${SEED:-13}"
FOLDS=5; QWEN_EPOCHS=6; DEBERTA_EPOCHS=10
read -ra DATASETS <<< "${1:-twitter2015 twitter2017}"

step() {  # step <out_dir> <script> <args...>
  local out="$1" script="$2"; shift 2
  if [[ -f "$out/metrics.json" ]]; then echo "skip $out"; return 0; fi
  mkdir -p "$out"; echo "=== $out  $(date +%T)"
  "$PY" "$script" --out_dir "$out" --data_root "$DATA" --seed "$SEED" "$@" > "$out/train.log" 2>&1 \
    || { echo "FAILED: see $out/train.log"; exit 1; }
}
best_epoch() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['epoch_float'])" "$1/metrics.json"; }

# 0. cache the output of the frozen vision encoder (pre-training uses both datasets)
for ds in twitter2015 twitter2017; do
  [[ -f "cache/${ds}_px200704.pt" ]] || "$PY" extract_vision.py --dataset "$ds" --data_root "$DATA"
done

for ds in "${DATASETS[@]}"; do
  other=$([[ "$ds" == twitter2015 ]] && echo twitter2017 || echo twitter2015)
  R="runs/$ds"
  for view in image_text text; do
    # 1. pre-training on the other dataset; not used for the image expert of Twitter-2017
    init=()
    if [[ "$ds" == twitter2015 || "$view" == text ]]; then
      step "$R/pretrain_$view/seed$SEED" train_qwen.py --dataset "$ds" --view "$view" --cache_vision \
        --train_sets "$other:train,$other:dev" --epochs 2 --select_on none --skip_test --save_adapter
      init=(--init_adapter "$R/pretrain_$view/seed$SEED/best_trainable.pt")
    fi
    # 2. full expert
    full="$R/qwen_$view/full/seed$SEED"
    step "$full" train_qwen.py --dataset "$ds" --view "$view" --cache_vision "${init[@]}" --epochs $QWEN_EPOCHS
    # 3. five fold models: same schedule, stopped at the epoch selected for the full expert
    stop=$(best_epoch "$full")
    for ((k = 0; k < FOLDS; k++)); do
      step "$R/qwen_$view/fold$k/seed$SEED" train_qwen.py --dataset "$ds" --view "$view" --cache_vision "${init[@]}" \
        --epochs $QWEN_EPOCHS --folds $FOLDS --fold "$k" --stop_at_epoch "$stop" --select_on none --skip_test
    done
  done
  # 4. DeBERTa expert, trained in the same way
  full="$R/deberta_text/full/seed$SEED"
  step "$full" train_deberta.py --dataset "$ds" --epochs $DEBERTA_EPOCHS
  stop=$(best_epoch "$full")
  for ((k = 0; k < FOLDS; k++)); do
    step "$R/deberta_text/fold$k/seed$SEED" train_deberta.py --dataset "$ds" --epochs $DEBERTA_EPOCHS \
      --folds $FOLDS --fold "$k" --stop_at_epoch "$stop" --select_on none --skip_test
  done
  # 5. evidence gate
  "$PY" gate.py --dataset "$ds" --experts "$R" --data_root "$DATA" --seed "$SEED"
done
