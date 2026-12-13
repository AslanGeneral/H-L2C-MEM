#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_SLUG="takedamakoto/hl2c-v22-t4-cal-kaggle"
KERNEL_SLUG="takedamakoto/h-l2c-v2-2-t4-x2-ieee-cal-runner"

echo "=== [1/5] Checking Kaggle CLI & Authentication ==="
if ! command -v kaggle >/dev/null 2>&1; then
  echo "Installing kaggle CLI..."
  pip install -q kaggle
fi
if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -z "${KAGGLE_KEY:-}" ]; then
  echo "ERROR: Missing Kaggle credentials. Place ~/.kaggle/kaggle.json (chmod 600) or export KAGGLE_USERNAME & KAGGLE_KEY / KAGGLE_API_TOKEN."
  exit 1
fi

echo "=== [2/5] Rebuilding verified notebook & dataset archive ==="
python3 "$SCRIPT_DIR/build_kaggle_bundle.py"

echo "=== [3/5] Pushing updated dataset ($DATASET_SLUG) ==="
if kaggle datasets status "$DATASET_SLUG" >/dev/null 2>&1; then
  kaggle datasets version -p "$SCRIPT_DIR/dataset" \
    -m "Fix recursive /kaggle/input mount + true single-variable causal Arm A/A0 + microarch breakdown" \
    --dir-mode zip
else
  kaggle datasets create -p "$SCRIPT_DIR/dataset" --dir-mode zip
fi

echo "Waiting 20s for Kaggle dataset version indexing..."
sleep 20

echo "=== [4/5] Pushing fixed T4 x2 IEEE CAL kernel ($KERNEL_SLUG) ==="
kaggle kernels push -p "$SCRIPT_DIR/kernel"

echo "=== [5/5] Checking initial kernel status ==="
kaggle kernels status "$KERNEL_SLUG"

echo ""
echo "Monitor progress with:  kaggle kernels status $KERNEL_SLUG"
echo "Download outputs with:  kaggle kernels output $KERNEL_SLUG -p ./kaggle_cal_outputs"
