"""Recompute the reported CEG scores from the predictions in results/ (no data or GPU needed).

  python evaluate.py
"""

import json
from pathlib import Path

from data import scores

for ds in ("twitter2015", "twitter2017"):
    rows = [json.loads(line) for line in open(Path(__file__).parent / "results" / ds / "test_predictions.jsonl")]
    m = scores([r["label"] for r in rows], [r["pred"] for r in rows])
    print(f"{ds}: accuracy {m['accuracy'] * 100:.2f}  macro-F1 {m['macro_f1'] * 100:.2f}  "
          f"NEG {m['NEG_f1'] * 100:.2f}  NEU {m['NEU_f1'] * 100:.2f}  POS {m['POS_f1'] * 100:.2f}")
