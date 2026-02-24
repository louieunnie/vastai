#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f "config.py" ]]; then
  echo "[ERROR] config.py not found in: $SCRIPT_DIR"
  exit 1
fi

python3 - <<'PY'
import importlib
mods = ["torch", "transformers", "numpy", "sklearn", "PIL"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception:
        missing.append(m)
if missing:
    print("[ERROR] Missing Python packages:", ", ".join(missing))
    raise SystemExit(1)
print("[INFO] Python dependency check passed.")
PY

python3 - <<'PY'
import os
import config

errors = []
for p in [config.train_json, config.dev_json, config.test_json]:
    if not os.path.isfile(p):
        errors.append(f"Missing JSONL: {p}")

if not os.path.isdir(config.img_dir):
    errors.append(f"Missing image dir: {config.img_dir}")
if not os.path.isdir(config.npz_dir):
    errors.append(f"Missing npz dir: {config.npz_dir}")

if errors:
    print("[ERROR] Data path validation failed:")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)

print("[INFO] Data path validation passed.")
PY

LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train_${RUN_TS}.log}"
touch "${LOG_FILE}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[INFO] Logging to ${LOG_FILE}"
echo "[INFO] Working dir: ${SCRIPT_DIR}"
echo "[INFO] SEED=${SEED:-42}"
echo "[INFO] Command: compat wrapper via run_train.sh"

echo "[INFO] Starting training: main_train.py (compat wrapper)"
python3 - <<'PY'
import main_train as mt

orig_evaluate_dev = mt.evaluate_dev

def evaluate_dev_compat(model, arg2, arg3=None, iou_thresh=0.5):
    # Supports both:
    # 1) evaluate_dev(model, device, loader, ...)
    # 2) evaluate_dev(model, loader, ...)  <- existing line in original main_train.py
    if arg3 is None:
        loader = arg2
        return orig_evaluate_dev(model, mt.DEVICE, loader, iou_thresh=iou_thresh)
    return orig_evaluate_dev(model, arg2, arg3, iou_thresh=iou_thresh)

mt.evaluate_dev = evaluate_dev_compat
mt.main()
PY

