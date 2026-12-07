#!/bin/bash
set -euo pipefail

# Strict GPU access policy: only physical GPU 2 (or 3 if present); never 0 or 1.
GPU="${1:-2}"
if [[ "${GPU}" != "2" && "${GPU}" != "3" ]]; then
  echo "ERROR: Only physical GPU 2 or 3 is permitted (got '${GPU}')." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/junjie/.conda/envs/wespeaker/bin/python"
cd "${REPO_ROOT}"

nvidia-smi -i "${GPU}" --query-gpu=index,name,memory.used,memory.total --format=csv

for fold in 1 2 3 4 5; do
  echo "============================================================"
  echo "  Fold ${fold} / 5 — Stage 1 (Frozen W2V-BERT)"
  echo "============================================================"
  "${PYTHON}" scripts/train.py --config configs/iemocap_s1_frozen.yaml --fold "${fold}"

  echo "============================================================"
  echo "  Fold ${fold} / 5 — Stage 2 (Joint Fine-Tuning)"
  echo "============================================================"
  "${PYTHON}" scripts/train.py \
    --config configs/iemocap_s2_ft.yaml \
    --fold "${fold}" \
    --init_ckpt "exp/iemocap/fold_${fold}/s1_frozen/best.pt"

  echo "============================================================"
  echo "  Fold ${fold} / 5 — 4-Method Uncertainty-Aware Evaluation"
  echo "============================================================"
  "${PYTHON}" scripts/evaluate.py \
    --ckpt "exp/iemocap/fold_${fold}/s2_ft/best.pt" \
    --fold "${fold}"
done

"${PYTHON}" - <<'PY'
import json
import numpy as np
from pathlib import Path

methods = ["standard_cos", "scheme_a1_uproj", "scheme_a2_ucos", "scheme_b_probit"]
agg = {m: {"wa": [], "ua": [], "macro_f1": [], "ece": [], "nll": []} for m in methods}

for fold in range(1, 6):
    p = Path(f"exp/iemocap/fold_{fold}/s2_ft/eval_results.json")
    data = json.loads(p.read_text())
    for m in methods:
        t = data["methods"][m]["test"]
        for k in agg[m]:
            agg[m][k].append(t[k])

print("\n================ 5-Fold LOSO Summary (Mean +/- Std) ================")
print(f"{'Method':<18} | {'WA (%)':>15} | {'UA (%)':>15} | {'Macro-F1 (%)':>15} | {'ECE':>13} | {'NLL':>13}")
print("-" * 102)
summary = {}
for m in methods:
    summary[m] = {}
    row = []
    for k, scale in [("wa", 100), ("ua", 100), ("macro_f1", 100), ("ece", 1), ("nll", 1)]:
        vals = np.array(agg[m][k]) * scale
        summary[m][k] = {"mean": float(vals.mean()), "std": float(vals.std())}
        fmt = f"{vals.mean():6.2f} +/- {vals.std():4.2f}" if scale == 100 else f"{vals.mean():6.4f}+/-{vals.std():.4f}"
        row.append(fmt)
    print(f"{m:<18} | {row[0]:>15} | {row[1]:>15} | {row[2]:>15} | {row[3]:>13} | {row[4]:>13}")

Path("exp/iemocap/summary_5fold.json").write_text(json.dumps(summary, indent=2))
print("\nSaved 5-fold summary to exp/iemocap/summary_5fold.json")
PY
