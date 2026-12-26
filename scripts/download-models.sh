#!/usr/bin/env bash
set -euo pipefail

# Resumable Hugging Face downloader for the Dual B580 xe-serve Cookbook.
# Usage:
#   MODELS_DIR=/path/to/nvme/llm-models ./scripts/download-models.sh [qwen4|glimmer15|all]

TARGET="${1:-all}"
MODELS_DIR="${MODELS_DIR:-$HOME/llm-models}"

if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CMD=(huggingface-cli download)
else
  echo "Error: neither 'hf' nor 'huggingface-cli' is installed."
  echo "Install with: pip install -U huggingface_hub"
  exit 1
fi

download_qwen4() {
  echo "=== Downloading Qwen4-35B-A3B XeBit4.3 (17.5 GiB + 852 MiB Vision) ==="
  "${HF_CMD[@]}" SergiioB/Qwen4-35B-A3B-XeBit4.3 \
    --local-dir "${MODELS_DIR}/xeserve/Qwen4-35B-A3B-XeBit4.3"

  echo "=== Downloading Qwen4-35B-A3B PLE N-gram Table (9.54 GiB) ==="
  "${HF_CMD[@]}" SergiioB/Qwen4-35B-A3B-PLE ngram_lm4_row128.bin \
    --local-dir "${MODELS_DIR}/xeserve/Qwen4-35B-A3B-PLE"

  echo "=== Downloading Qwen4-35B-A3B DFlash-2 Drafter (754 MiB) ==="
  "${HF_CMD[@]}" RadixArk/Qwen4-35B-A3B-Dflash2 \
    --local-dir "${MODELS_DIR}/drafters/dflash2"
}

download_glimmer15() {
  echo "=== Downloading Meta Muse Glimmer 1.5 30B INT4 W4A8 (15.0 GiB) ==="
  "${HF_CMD[@]}" meta-models/Muse-Glimmer-1.5-30B-INT4 \
    --local-dir "${MODELS_DIR}/xeserve/Muse-Glimmer-1.5-30B-INT4"

  echo "=== Downloading Meta Muse Glimmer 1.5 DFlash-2 Assistant (1.63 GiB) ==="
  "${HF_CMD[@]}" meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
    --local-dir "${MODELS_DIR}/drafters/Muse-Glimmer-1.5-30B-INT4-assistant"
}

mkdir -p "${MODELS_DIR}/xeserve" "${MODELS_DIR}/drafters"

case "$TARGET" in
  qwen4)     download_qwen4 ;;
  glimmer15) download_glimmer15 ;;
  all)       download_qwen4; download_glimmer15 ;;
  *)
    echo "Usage: MODELS_DIR=/path/to/nvme/llm-models $0 [qwen4|glimmer15|all]"
    exit 1
    ;;
esac

echo
echo "Done! Check sizes:"
du -sh "${MODELS_DIR}/xeserve"/* "${MODELS_DIR}/drafters"/* 2>/dev/null || true
