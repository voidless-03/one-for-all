#!/usr/bin/env bash
set -euo pipefail

# Clean 100% Commercial-Safe (`Apache-2.0` eligible) FROM-SCRATCH training pipeline for One For All (OFA):
#   - Stage 1 (`ofa-core-150m`, NO warm-start):
#       Base: jhu-clsp/ettin-encoder-150m (MIT)
#       Data: Apache-2.0 / CC-BY-4.0 / open corpora (MNLI, PAWS, Nemotron-PII, Gretel PII,
#             deepset/prompt-injections, jackhhao/jailbreak-classification, Balanced-COPA,
#             WikiText-103, SQuAD v2, Few-NERD inter, jev-corpus-v3, synthetic)
#   - Stage 2 (`ofa-vision`):
#       Base: google/siglip-base-patch16-224 (Apache-2.0)
#       Data: commoncatalog-cc-by (CC-BY-4.0), RekaDaily-10k-processed (Apache-2.0 stills + video),
#             amazon-berkeley-objects (CC-BY-4.0)
#   - Stage 2.1 (`ofa-audio`):
#       Base: openai/whisper-tiny (Apache-2.0)
#       Data: AudioSet balanced (CC-BY-4.0), PolyAI/minds14 (CC-BY-4.0),
#             pollen-robotics/speech-commands-v0.02 (CC-BY-4.0), LibriSpeech clean (CC-BY-4.0)
#   - Exports exact-parity FP16 ONNX bundles + Browser ONNX heads + MultimodalBridge ONNX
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

echo "=== Stage 1.1: Generating 5 core OFA commercial-safe tasks ==="
python3 -u training/generate_multitask_data.py \
  --out-dir data/ofa-commercial \
  --align-train 16000 \
  --delta-train 10000 \
  --span-train 18000 \
  --cluster-train 10000 \
  --graph-train 13000 \
  --val-per-task 400 \
  --test-per-task 400 \
  --use-hf-datasets \
  --seed 42

echo "=== Stage 1.2: Generating commercial-safe Extract task (SQuAD v2 + Few-NERD + synthetic) ==="
python3 -u training/generate_extract_data.py \
  --use-hf-datasets \
  --out-dir data/ofa-commercial/extract \
  --squad-train 24000 \
  --squad-val 600 \
  --squad-test 600 \
  --ner-train 12000 \
  --ner-val 400 \
  --ner-test 400 \
  --syn-train 6000 \
  --syn-val 300 \
  --syn-test 300 \
  --seed 42

echo "=== Stage 1.3: Training 7-head ofa-core-150m FROM SCRATCH (no warm-start) ==="
python3 -u training/train_multitask.py \
  --backbone hf_encoder \
  --base-model "${OFA_CORE_BASE:-jhu-clsp/ettin-encoder-150m}" \
  --data-dir data/ofa-commercial \
  --out-dir checkpoints/ofa-core-150m \
  --epochs 5 \
  --batch-size 32 \
  --decide-batch-size 128 \
  --decide-max-tokens 256 \
  --decide-per-epoch 110000 \
  --lr 2e-4 \
  --backbone-lr 6e-5 \
  --bf16 \
  --log-every 300 \
  --calibrate

echo "=== Stage 1.4: Evaluating all 7 text heads on unseen test splits ==="
python3 -u training/eval_multitask.py \
  --checkpoint checkpoints/ofa-core-150m/best.pt \
  --data-dir data/ofa-commercial \
  --out-json checkpoints/ofa-core-150m/eval_report.json

echo "=== Stage 1.5: Exporting Stage-1 FP16 ONNX + Browser ONNX heads ==="
python3 -u training/export_tact_onnx.py \
  --checkpoint checkpoints/ofa-core-150m/best.pt \
  --out-dir checkpoints/ofa-core-150m \
  --threads 2

echo "=== Cleaning Stage-1 data & HF dataset cache ==="
rm -rf data/ofa-commercial /workspace/.cache/huggingface/hub/datasets--* /workspace/.cache/huggingface/datasets/* ~/.cache/huggingface/hub/datasets--* ~/.cache/huggingface/datasets/* 2>/dev/null || true

echo "=== Stage 2: Training OFA Vision/Video plug-in (CC-BY-4.0 / Apache-2.0) ==="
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

echo "=== Stage 2.1: Training OFA Audio plug-in (100% CC-BY-4.0) ==="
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

echo "=== Stage 3: Exporting multimodal FP16 ONNX + bridge ONNX ==="
python3 -u training/export_multimodal_onnx.py \
  --vision-dir checkpoints/ofa-vision \
  --audio-dir checkpoints/ofa-audio \
  --threads 2

python3 -u training/export_bridge_onnx.py \
  --adapters-path checkpoints/ofa-vision/vision_adapters.pt \
  --out-dir checkpoints/ofa-vision/onnx_bridge

echo "=== Commercial-safe One For All training & export COMPLETE ==="
