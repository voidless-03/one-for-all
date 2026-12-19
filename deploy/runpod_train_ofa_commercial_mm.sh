#!/usr/bin/env bash
set -euo pipefail

# Fast commercial-safe multimodal completion pass (reuses verified Stage-1 `ofa-core-150m/best.pt`):
#   1. Exports Stage-1 FP16 ONNX + Browser ONNX heads + tokenizer
#   2. Trains Stage-2 `ofa-vision` (streaming 128-image mini-batch extraction, <25 MB image RAM)
#   3. Trains Stage-2.1 `ofa-audio` (100% CC-BY-4.0: AudioSet + MINDS-14 + Speech Commands + LibriSpeech)
#   4. Exports multimodal FP16 ONNX + MultimodalBridge ONNX
cd "$(dirname "$0")/.."

if [[ -f /etc/rp_environment ]]; then
  set -a
  # shellcheck disable=SC1091
  source /etc/rp_environment || true
  set +a
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0), 'VRAM_GB:', round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1))"

PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip uninstall -y kernels >/dev/null 2>&1 || true
PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --no-cache-dir -q \
  "transformers>=4.51.0,<5.0.0" \
  "datasets>=3.0.0" \
  "av>=12.0.0" \
  "soundfile>=0.12.1" \
  "pillow>=10.0.0" \
  "onnx>=1.16.0" \
  "onnxscript>=0.1.0" \
  "onnxruntime>=1.19.0" \
  "scipy>=1.13.0" \
  hf_transfer fastapi uvicorn pydantic httpx numpy

echo "=== Step 1: Exporting Stage-1 FP16 ONNX + Browser ONNX heads ==="
python3 -u training/export_tact_onnx.py \
  --checkpoint checkpoints/ofa-core-150m/best.pt \
  --out-dir checkpoints/ofa-core-150m \
  --threads 2

echo "=== Step 2: Training Stage-2 OFA Vision/Video plug-in (CC-BY-4.0 / Apache-2.0) ==="
python3 -u training/train_vision.py \
  --core-checkpoint checkpoints/ofa-core-150m/best.pt \
  --vision-model google/siglip-base-patch16-224 \
  --out-dir checkpoints/ofa-vision \
  --epochs 12 \
  --batch-size 128 \
  --extract-batch-size 128 \
  --lr 3e-4 \
  --video-frames 4 \
  --seed 42

echo "=== Cleaning Stage-2 HF dataset cache ==="
rm -rf /workspace/.cache/huggingface/hub/datasets--* /workspace/.cache/huggingface/datasets/* ~/.cache/huggingface/hub/datasets--* ~/.cache/huggingface/datasets/* 2>/dev/null || true

echo "=== Step 3: Training Stage-2.1 OFA Audio plug-in (100% CC-BY-4.0) ==="
python3 -u training/train_audio.py \
  --core-checkpoint checkpoints/ofa-core-150m/best.pt \
  --vision-checkpoint checkpoints/ofa-vision/best.pt \
  --audio-model openai/whisper-tiny \
  --out-dir checkpoints/ofa-audio \
  --epochs 10 \
  --batch-size 32 \
  --lr-encoder 8e-5 \
  --lr-adapter 3e-4 \
  --seed 42

echo "=== Cleaning Stage-2.1 HF dataset cache ==="
rm -rf /workspace/.cache/huggingface/hub/datasets--* /workspace/.cache/huggingface/datasets/* ~/.cache/huggingface/hub/datasets--* ~/.cache/huggingface/datasets/* 2>/dev/null || true

echo "=== Step 4: Exporting multimodal FP16 ONNX + bridge ONNX ==="
python3 -u training/export_multimodal_onnx.py \
  --vision-dir checkpoints/ofa-vision \
  --audio-dir checkpoints/ofa-audio \
  --threads 2

python3 -u training/export_bridge_onnx.py \
  --adapters-path checkpoints/ofa-vision/vision_adapters.pt \
  --out-dir checkpoints/ofa-vision/onnx_bridge

echo "=== Commercial-safe multimodal export & training COMPLETE ==="
