#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f "config.py" ]]; then
  echo "[ERROR] config.py not found in: $SCRIPT_DIR"
  echo "        main_train.py imports train_json/dev_json/test_json/npz_dir/img_dir from config.py"
  echo "        Please create config.py first, then re-run this script."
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
    print("        Please install requirements first.")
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
echo "[INFO] Command: python3 main_train.py $*"

echo "[INFO] Starting training: main_train.py"
python3 main_train.py "$@"
