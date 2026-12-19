#!/usr/bin/env bash
set -euo pipefail

# Final fast commercial-safe audio + ONNX export pass (reuses verified Stage-1 & Stage-2 `best.pt`):
#   1. Exports Stage-1 FP16 ONNX + Browser ONNX heads + tokenizer
#   2. Trains Stage-2.1 `ofa-audio` (100% CC-BY-4.0, streaming AudioSet + MINDS-14 + Speech Commands + LibriSpeech)
#   3. Exports multimodal FP16 ONNX (`ofa-vision` + `ofa-audio`) + MultimodalBridge ONNX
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

echo "=== Step 2: Training Stage-2.1 OFA Audio plug-in (100% CC-BY-4.0, streaming) ==="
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

echo "=== Step 3: Exporting multimodal FP16 ONNX + bridge ONNX ==="
python3 -u training/export_multimodal_onnx.py \
  --vision-dir checkpoints/ofa-vision \
  --audio-dir checkpoints/ofa-audio \
  --threads 2

python3 -u training/export_bridge_onnx.py \
  --adapters-path checkpoints/ofa-vision/vision_adapters.pt \
  --out-dir checkpoints/ofa-vision/onnx_bridge

echo "=== Commercial-safe audio & full ONNX bundle export COMPLETE ==="
