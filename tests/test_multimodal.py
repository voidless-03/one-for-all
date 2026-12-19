"""Comprehensive unit & integration tests for Stage-2 Multimodal OFA (`ofa-vision`, `ofa-audio`)."""

from __future__ import annotations

import base64
import io
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one import server
from system_one.media import load_audio_mel, load_image_tensor, load_video_frames, whisper_log_mel
from system_one.model import SystemOneModel
from system_one.multimodal import MultimodalBridge, TinyAudioEncoder, TinyVisionEncoder, VideoTemporalPooler


def _make_png_data_uri(color: tuple[int, int, int] = (200, 60, 40), size: tuple[int, int] = (64, 48)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_gif_b64() -> str:
    frames = [
        Image.new("RGB", (32, 32), color=(255, 0, 0)),
        Image.new("RGB", (32, 32), color=(0, 255, 0)),
        Image.new("RGB", (32, 32), color=(0, 0, 255)),
    ]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_wav_data_uri(duration_s: float = 1.0, freq_hz: float = 440.0, sr: int = 16000, channels: int = 1) -> str:
    n_samples = int(duration_s * sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(16000.0 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            for _ in range(channels):
                frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_tiny_multimodal_model() -> SystemOneModel:
    torch.manual_seed(0)
    m = SystemOneModel(backbone_kind="tiny", hidden_size=64, proj_dim=32)
    m.vision_encoder = TinyVisionEncoder(out_dim=64)
    m.video_pooler = VideoTemporalPooler(dim=64, num_heads=4)
    m.audio_encoder = TinyAudioEncoder(out_dim=64, d_model=32)
    m.mm_bridge = MultimodalBridge(hidden_size=64)
    m.eval()
    return m


def test_media_preprocessors_shapes_and_masks() -> None:
    img_uri = _make_png_data_uri((10, 120, 240))
    arr = load_image_tensor(img_uri)
    assert arr.shape == (3, 224, 224)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()
    assert -1.01 <= float(arr.min()) <= float(arr.max()) <= 1.01

    vid_from_list = load_video_frames(frames=[img_uri, _make_png_data_uri((200, 10, 10))], max_frames=4)
    assert vid_from_list.shape == (2, 3, 224, 224)
    assert np.isfinite(vid_from_list).all()

    vid_from_gif = load_video_frames(data=_make_gif_b64(), max_frames=4)
    assert vid_from_gif.shape == (3, 3, 224, 224)

    wav_uri = _make_wav_data_uri(duration_s=1.0, freq_hz=440.0, sr=22050, channels=2)
    mel, fmask = load_audio_mel(wav_uri)
    assert mel.shape == (80, 3000)
    assert fmask.shape == (1500,)
    assert np.isfinite(mel).all()
    assert 40 <= int(fmask.sum()) <= 65  # ~1.0s => ~50 encoder frames at 50 Hz
    assert fmask[0] == 1.0 and fmask[-1] == 0.0

    mel2, fmask2 = whisper_log_mel(np.zeros((8000,), dtype=np.float32), sample_rate=16000)
    assert mel2.shape == (80, 3000) and np.isfinite(mel2).all()
    assert 20 <= int(fmask2.sum()) <= 30

    # Pure-Python IEEE float32 WAV (`format_tag == 3`, used by some speech corpora)
    sr = 8000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    samples = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4").tobytes()
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    riff_body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk + b"data" + struct.pack("<I", len(samples)) + samples
    float_wav = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
    mel_f32, fmask_f32 = load_audio_mel(float_wav)
    assert mel_f32.shape == (80, 3000) and np.isfinite(mel_f32).all()
    assert 20 <= int(fmask_f32.sum()) <= 30


def test_multimodal_endpoints_and_text_passthrough() -> None:
    model = _build_tiny_multimodal_model()
    orig_get_model = server.get_model
    server.get_model = lambda: model  # type: ignore[assignment]
    try:
        client = TestClient(server.app)

        # /health reports all 4 modalities
        h = client.get("/health").json()
        assert h["ok"] is True
        assert h["modalities"] == ["text", "image", "video", "audio"]
        assert "embed" in h["heads"]

        img_a = {"type": "image", "data": _make_png_data_uri((220, 30, 30))}
        img_b = {"type": "image", "data": _make_png_data_uri((30, 30, 220))}
        vid = {"type": "video", "frames": [img_a["data"], img_b["data"], img_a["data"]]}
        aud = {"type": "audio", "data": _make_wav_data_uri(0.5, 440.0)}

        # Plain-text Decide still works identically
        rt = client.post("/v1/decide", json={
            "state": "Server returned 503 outage",
            "question": "Is service degraded?",
            "kind": "noul",
        })
        assert rt.status_code == 200 and rt.json()["output_tokens"] == 0

        # Image Decide (choice + noul)
        ri_ch = client.post("/v1/decide", json={
            "media": img_a,
            "question": "What color is this?",
            "kind": "choice",
            "options": ["red", "green", "blue"],
        })
        assert ri_ch.status_code == 200 and ri_ch.json()["answer"] in ("red", "green", "blue")
        assert ri_ch.json()["output_tokens"] == 0

        ri_nl = client.post("/v1/decide", json={
            "media": img_a,
            "question": "Is this a red square?",
            "kind": "noul",
        })
        assert ri_nl.status_code == 200 and ri_nl.json()["answer"] in ("false", "true")

        # Video Decide + Audio Decide
        rv = client.post("/v1/decide", json={
            "media": vid,
            "question": "What action is happening?",
            "kind": "choice",
            "options": ["color flashing", "sleeping"],
        })
        assert rv.status_code == 200 and rv.json()["answer"] in ("color flashing", "sleeping")

        ra = client.post("/v1/decide", json={
            "media": aud,
            "question": "What sound is this?",
            "kind": "choice",
            "options": ["pure tone", "dog bark"],
        })
        assert ra.status_code == 200 and ra.json()["answer"] in ("pure tone", "dog bark")

        # Multimodal Align (image <-> text), Cluster (mixed), Delta (frames), Graph (video frames)
        ral = client.post("/v1/align", json={
            "left": [img_a, img_b],
            "right": ["a red image", "a blue image"],
            "threshold": 0.0,
        })
        assert ral.status_code == 200 and len(ral.json()["matches"]) >= 1

        rcl = client.post("/v1/cluster", json={
            "items": [img_a, img_b, aud, "a text description"],
            "threshold": 0.5,
        })
        assert rcl.status_code == 200 and len(rcl.json()["clusters"]) >= 1

        rdl = client.post("/v1/delta", json={
            "before": [img_a],
            "after": [img_b],
        })
        assert rdl.status_code == 200 and len(rdl.json()["deltas"]) == 1

        rgr = client.post("/v1/graph", json={
            "items": [img_a, img_b, img_a],
            "threshold": 0.1,
            "enforce_dag": True,
        })
        assert rgr.status_code == 200 and rgr.json()["topological_order"] is not None

        # Cross-modal /v1/embed
        remb = client.post("/v1/embed", json={"items": ["hello world", img_a, vid, aud]})
        assert remb.status_code == 200
        body = remb.json()
        assert body["dim"] == 64
        assert body["modalities"] == ["text", "image", "video", "audio"]
        assert len(body["embeddings"]) == 4 and all(len(v) == 64 for v in body["embeddings"])

        # /v1/pipe with embed + multimodal decide
        rpipe = client.post("/v1/pipe", json={
            "steps": [
                {"id": "emb", "kind": "embed", "params": {"items": [img_a, "red"]}},
                {"id": "dec", "kind": "decide", "params": {
                    "media": img_a,
                    "question": "Is it red?",
                    "kind": "noul",
                }},
            ],
        })
        assert rpipe.status_code == 200
        assert rpipe.json()["total_output_tokens"] == 0
        assert rpipe.json()["results"]["emb"]["dim"] == 64
    finally:
        server.get_model = orig_get_model  # type: ignore[assignment]


def test_synthetic_multimodal_training_smoke(tmp_path: Path) -> None:
    vis_dir = tmp_path / "vis"
    aud_dir = tmp_path / "aud"
    subprocess.run(
        [sys.executable, str(ROOT / "training" / "train_vision.py"), "--synthetic-only", "--epochs", "2", "--out-dir", str(vis_dir)],
        check=True,
    )
    assert (vis_dir / "best.pt").is_file()
    assert (vis_dir / "eval_report.json").is_file()

    subprocess.run(
        [sys.executable, str(ROOT / "training" / "train_audio.py"), "--synthetic-only", "--epochs", "2", "--out-dir", str(aud_dir)],
        check=True,
    )
    assert (aud_dir / "best.pt").is_file()
    assert (aud_dir / "eval_report.json").is_file()
