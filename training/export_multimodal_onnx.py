"""Export Stage-2 `ofa-vision` (Image/Video) and `ofa-audio` checkpoints to weight-only FP16 ONNX."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.multimodal import HFAudioEncoder, HFVisionEncoder, MultimodalBridge, VideoTemporalPooler
from training.export_tact_onnx import _convert_weights_to_fp16, _export_onnx, _patch_mha


class _VisionExportWrapper(nn.Module):
    def __init__(self, enc: HFVisionEncoder):
        super().__init__()
        self.enc = enc

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.enc.vision_model(pixel_values=pixel_values)
        feat = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state.mean(dim=1)
        return self.enc.adapter(feat.float())


class _VideoPoolerExportWrapper(nn.Module):
    def __init__(self, pooler: VideoTemporalPooler):
        super().__init__()
        self.pooler = _patch_mha(pooler)

    def forward(self, frames_emb: torch.Tensor) -> torch.Tensor:
        return self.pooler(frames_emb)


class _AudioExportWrapper(nn.Module):
    def __init__(self, enc: HFAudioEncoder):
        super().__init__()
        self.enc = enc

    def forward(self, mel: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.enc.encoder(input_features=mel).last_hidden_state
        return self.enc.adapter(hidden.float(), frame_mask=frame_mask)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = (np.linalg.norm(af) * np.linalg.norm(bf)) + 1e-12
    return float(np.dot(af, bf) / denom)


def export_vision(vision_dir: Path, threads: int = 2) -> dict:
    ckpt = torch.load(vision_dir / "best.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model_name = str(cfg["vision_model"])
    d_model = int(cfg["hidden_size"])

    print(f"Exporting vision encoder from {vision_dir / 'best.pt'} ({model_name})...")
    vis = HFVisionEncoder(model_name=model_name, out_dim=d_model, freeze_backbone=True, attn_implementation="eager").eval()
    vis.adapter.load_state_dict(ckpt["adapter"])

    pooler = VideoTemporalPooler(dim=d_model).eval()
    pooler.load_state_dict(ckpt["video_pooler"])

    bridge = MultimodalBridge(hidden_size=d_model).eval()
    bridge.load_state_dict(ckpt["mm_bridge"])

    # 1. Vision encoder FP16 ONNX
    tmp_fp32 = vision_dir / "_vision_encoder.fp32.onnx"
    fp16_path = vision_dir / "vision_encoder.fp16.onnx"
    sample_px = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        ref_out = _VisionExportWrapper(vis)(sample_px).numpy()

    _export_onnx(
        _VisionExportWrapper(vis),
        (sample_px,),
        tmp_fp32,
        input_names=["pixel_values"],
        output_names=["embeddings"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embeddings": {0: "batch"}},
    )
    converted = _convert_weights_to_fp16(tmp_fp32, fp16_path)
    tmp_fp32.unlink(missing_ok=True)

    # 2. Video temporal pooler ONNX (browser-ready, tiny)
    pooler_onnx = vision_dir / "video_pooler.onnx"
    sample_f = torch.randn(1, 4, d_model, dtype=torch.float32)
    _export_onnx(
        _VideoPoolerExportWrapper(pooler),
        (sample_f,),
        pooler_onnx,
        input_names=["frames_emb"],
        output_names=["clip_emb"],
        dynamic_axes={"frames_emb": {0: "batch", 1: "frames"}, "clip_emb": {0: "batch"}},
    )

    # 3. Save lightweight Python adapter weights (`video_pooler` + `mm_bridge`)
    torch.save(
        {
            "config": cfg,
            "video_pooler": pooler.state_dict(),
            "mm_bridge": bridge.state_dict(),
        },
        vision_dir / "vision_adapters.pt",
    )

    # 4. Parity + CPU latency check
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(fp16_path), sess_options=opts, providers=["CPUExecutionProvider"])
    (ort_out,) = sess.run(None, {"pixel_values": sample_px.numpy()})
    cos = _cos_sim(ref_out, ort_out)

    single = sample_px[:1].numpy()
    sess.run(None, {"pixel_values": single})  # warmup
    times = []
    for _ in range(5):
        ts = time.perf_counter()
        sess.run(None, {"pixel_values": single})
        times.append((time.perf_counter() - ts) * 1000.0)
    times.sort()

    report = {
        "vision_model": model_name,
        "vision_fp16_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        "video_pooler_mb": round(pooler_onnx.stat().st_size / (1024 * 1024), 2),
        "fp16_converted_tensors": converted,
        "cosine_sim": round(cos, 6),
        "cpu_p50_ms": round(times[len(times) // 2], 2),
    }
    (vision_dir / "onnx_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== Vision FP16 ONNX Report ===")
    print(json.dumps(report, indent=2))
    return report


def export_audio(audio_dir: Path, threads: int = 2) -> dict:
    ckpt = torch.load(audio_dir / "best.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model_name = str(cfg["audio_model"])
    d_model = int(cfg["hidden_size"])

    print(f"Exporting audio encoder from {audio_dir / 'best.pt'} ({model_name})...")
    aud = HFAudioEncoder(model_name=model_name, out_dim=d_model, freeze_backbone=True, attn_implementation="eager").eval()
    aud.load_state_dict(ckpt["state_dict"])

    tmp_fp32 = audio_dir / "_audio_encoder.fp32.onnx"
    fp16_path = audio_dir / "audio_encoder.fp16.onnx"
    sample_mel = torch.randn(1, 80, 3000, dtype=torch.float32)
    sample_mask = torch.zeros(1, 1500, dtype=torch.float32)
    sample_mask[:, :250] = 1.0
    with torch.no_grad():
        ref_out = _AudioExportWrapper(aud)(sample_mel, sample_mask).numpy()

    _export_onnx(
        _AudioExportWrapper(aud),
        (sample_mel, sample_mask),
        tmp_fp32,
        input_names=["mel", "frame_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "mel": {0: "batch"},
            "frame_mask": {0: "batch"},
            "embeddings": {0: "batch"},
        },
    )
    converted = _convert_weights_to_fp16(tmp_fp32, fp16_path)
    tmp_fp32.unlink(missing_ok=True)

    torch.save(
        {
            "config": cfg,
            "mm_bridge": ckpt.get("mm_bridge"),
        },
        audio_dir / "audio_adapters.pt",
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(fp16_path), sess_options=opts, providers=["CPUExecutionProvider"])
    (ort_out,) = sess.run(None, {"mel": sample_mel.numpy(), "frame_mask": sample_mask.numpy()})
    cos = _cos_sim(ref_out, ort_out)

    sess.run(None, {"mel": sample_mel.numpy(), "frame_mask": sample_mask.numpy()})  # warmup
    times = []
    for _ in range(5):
        ts = time.perf_counter()
        sess.run(None, {"mel": sample_mel.numpy(), "frame_mask": sample_mask.numpy()})
        times.append((time.perf_counter() - ts) * 1000.0)
    times.sort()

    report = {
        "audio_model": model_name,
        "audio_fp16_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        "fp16_converted_tensors": converted,
        "cosine_sim": round(cos, 6),
        "cpu_p50_ms": round(times[len(times) // 2], 2),
    }
    (audio_dir / "onnx_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== Audio FP16 ONNX Report ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-dir", default="checkpoints/ofa-vision")
    ap.add_argument("--audio-dir", default="checkpoints/ofa-audio")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    vdir = Path(args.vision_dir)
    adir = Path(args.audio_dir)
    if (vdir / "best.pt").is_file():
        export_vision(vdir, threads=args.threads)
    if (adir / "best.pt").is_file():
        export_audio(adir, threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
