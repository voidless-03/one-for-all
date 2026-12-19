"""Pure-Python media preprocessing for One For All (Image, Video, Audio).

Zero heavy runtime dependencies: uses only stdlib `base64`/`io`/`wave`/`shutil`/`subprocess`,
`numpy`, and `Pillow` (optional `ffmpeg` fallback for compressed video/audio containers).
"""

from __future__ import annotations

import base64
import io
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageSequence

IMAGE_SIZE = 224
WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_N_MELS = 80
WHISPER_N_FRAMES = 3000
WHISPER_ENCODER_FRAMES = 1500
WHISPER_CHUNK_SAMPLES = WHISPER_N_FRAMES * WHISPER_HOP_LENGTH  # 480000 (30 s)

_MEL_FILTER_CACHE: np.ndarray | None = None
_HANN_WINDOW_CACHE: np.ndarray | None = None


def _decode_bytes(data: str) -> tuple[bytes, str | None]:
    """Decode base64 / data URI / local file path into raw bytes plus optional mime/ext hint."""
    s = data.strip()
    if s.startswith("data:") and "," in s:
        header, b64_part = s.split(",", 1)
        mime = header[5:].split(";", 1)[0].strip().lower() or None
        return base64.b64decode(b64_part), mime

    p = Path(s)
    if len(s) < 512 and "\n" not in s and p.is_file():
        return p.read_bytes(), p.suffix.lower().lstrip(".") or None

    # Raw base64 string (strip whitespace)
    cleaned = "".join(s.split())
    return base64.b64decode(cleaned), None


def pil_to_siglip_tensor(img: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Convert a PIL image to SigLIP normalized float32 tensor `[3, H, W]` in `[-1, 1]`."""
    rgb = img.convert("RGB")
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1)).astype(np.float32, copy=False)


def load_image_tensor(data: str | Image.Image | bytes, size: int = IMAGE_SIZE) -> np.ndarray:
    """Load an image from PIL, raw bytes, base64, data URI, or file path -> `[3, 224, 224]` float32."""
    if isinstance(data, Image.Image):
        return pil_to_siglip_tensor(data, size=size)
    if isinstance(data, (bytes, bytearray)):
        with Image.open(io.BytesIO(bytes(data))) as im:
            return pil_to_siglip_tensor(im, size=size)
    raw, _ = _decode_bytes(data)
    with Image.open(io.BytesIO(raw)) as im:
        return pil_to_siglip_tensor(im, size=size)


def _uniform_indices(total: int, max_frames: int) -> list[int]:
    if total <= 0:
        return []
    k = max(1, min(total, int(max_frames)))
    if k == 1:
        return [0]
    return [int(round(i * (total - 1) / (k - 1))) for i in range(k)]


def _extract_video_frames_ffmpeg(raw: bytes, ext: str | None, max_frames: int, size: int) -> list[np.ndarray]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Decoding compressed video files requires `ffmpeg` or explicit `frames` images.")
    suffix = f".{ext}" if ext and len(ext) <= 5 and ext.isalnum() else ".mp4"
    with tempfile.TemporaryDirectory(prefix="ofa-vid-") as tmpdir:
        in_path = Path(tmpdir) / f"in{suffix}"
        in_path.write_bytes(raw)
        out_pattern = str(Path(tmpdir) / "frame_%04d.png")
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_path),
                "-vf",
                f"fps=1,scale={size}:{size}:flags=bicubic",
                "-frames:v",
                str(max(max_frames * 2, 16)),
                out_pattern,
            ],
            check=True,
        )
        paths = sorted(Path(tmpdir).glob("frame_*.png"))
        if not paths:
            raise RuntimeError("ffmpeg extracted 0 frames from video input.")
        idxs = _uniform_indices(len(paths), max_frames)
        out: list[np.ndarray] = []
        for idx in idxs:
            with Image.open(paths[idx]) as im:
                out.append(pil_to_siglip_tensor(im, size=size))
        return out


def load_video_frames(
    frames: Sequence[str | Image.Image | bytes] | None = None,
    data: str | bytes | None = None,
    max_frames: int = 8,
    size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Load `K` uniformly sampled video frames -> `[K, 3, 224, 224]` float32."""
    if frames:
        idxs = _uniform_indices(len(frames), max_frames)
        arrs = [load_image_tensor(frames[i], size=size) for i in idxs]
        return np.stack(arrs, axis=0).astype(np.float32, copy=False)

    if data is None:
        raise ValueError("Video item requires either `frames` or `data`.")

    if isinstance(data, (bytes, bytearray)):
        raw, ext = bytes(data), None
    else:
        raw, ext = _decode_bytes(data)

    # First try PIL (handles animated GIF, WebP, TIFF, or single image fallback)
    try:
        with Image.open(io.BytesIO(raw)) as im:
            seq = [frame.copy() for frame in ImageSequence.Iterator(im)]
            if seq:
                idxs = _uniform_indices(len(seq), max_frames)
                arrs = [pil_to_siglip_tensor(seq[i], size=size) for i in idxs]
                return np.stack(arrs, axis=0).astype(np.float32, copy=False)
    except Exception:
        pass

    arrs = _extract_video_frames_ffmpeg(raw, ext, max_frames=max_frames, size=size)
    return np.stack(arrs, axis=0).astype(np.float32, copy=False)


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    """Slaney mel scale matching `openai/whisper` / `transformers.WhisperFeatureExtractor`."""
    f = np.asarray(freq, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / (200.0 / 3.0)  # 15.0
    logstep = math.log(6.4) / 27.0
    mel = np.where(
        f < min_log_hz,
        f / (200.0 / 3.0),
        min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep,
    )
    return mel


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    m = np.asarray(mel, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / (200.0 / 3.0)
    logstep = math.log(6.4) / 27.0
    return np.where(
        m < min_log_mel,
        (200.0 / 3.0) * m,
        min_log_hz * np.exp(logstep * (m - min_log_mel)),
    )


def _whisper_mel_filters() -> np.ndarray:
    """Build Slaney-normalized 80-bin mel filterbank `[80, 201]` matching Whisper."""
    global _MEL_FILTER_CACHE
    if _MEL_FILTER_CACHE is not None:
        return _MEL_FILTER_CACHE

    n_freqs = WHISPER_N_FFT // 2 + 1  # 201
    fft_freqs = np.linspace(0.0, WHISPER_SAMPLE_RATE / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hz_to_mel_slaney(0.0)
    mel_max = _hz_to_mel_slaney(WHISPER_SAMPLE_RATE / 2.0)
    mel_pts = np.linspace(mel_min, mel_max, WHISPER_N_MELS + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    filters = np.zeros((WHISPER_N_MELS, n_freqs), dtype=np.float64)
    for i in range(WHISPER_N_MELS):
        lower = -ramps[i] / np.maximum(fdiff[i], 1e-12)
        upper = ramps[i + 2] / np.maximum(fdiff[i + 1], 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / np.maximum(hz_pts[2 : WHISPER_N_MELS + 2] - hz_pts[:WHISPER_N_MELS], 1e-12)
    filters *= enorm[:, None]
    _MEL_FILTER_CACHE = filters.astype(np.float32)
    return _MEL_FILTER_CACHE


def _whisper_hann_window() -> np.ndarray:
    global _HANN_WINDOW_CACHE
    if _HANN_WINDOW_CACHE is None:
        # Periodic Hann window matching `torch.hann_window(n_fft, periodic=True)`
        _HANN_WINDOW_CACHE = np.hanning(WHISPER_N_FFT + 1)[:-1].astype(np.float32)
    return _HANN_WINDOW_CACHE


def resample_linear(waveform: np.ndarray, orig_sr: int, target_sr: int = WHISPER_SAMPLE_RATE) -> np.ndarray:
    """Simple pure-numpy linear resampler for 1D float32 waveforms."""
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if orig_sr == target_sr or wav.size == 0:
        return wav
    new_len = max(1, int(round(wav.size * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, wav.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)


def whisper_log_mel(
    waveform: np.ndarray,
    sample_rate: int = WHISPER_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Whisper 80-bin log-mel spectrogram and valid encoder frame mask.

    Returns:
        mel: `[80, 3000]` float32
        frame_mask: `[1500]` float32 (`1.0` for valid frames covering the clip, `0.0` for padding)
    """
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1 if wav.shape[1] <= 8 else 0)
    wav = wav.reshape(-1)
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != WHISPER_SAMPLE_RATE:
        wav = resample_linear(wav, int(sample_rate), WHISPER_SAMPLE_RATE)

    orig_samples = min(int(wav.size), WHISPER_CHUNK_SAMPLES)
    valid_mel_frames = max(1, int(math.ceil(orig_samples / float(WHISPER_HOP_LENGTH))))
    valid_enc_frames = max(1, min(WHISPER_ENCODER_FRAMES, int(math.ceil(valid_mel_frames / 2.0))))

    if wav.size > WHISPER_CHUNK_SAMPLES:
        wav = wav[:WHISPER_CHUNK_SAMPLES]
    elif wav.size < WHISPER_CHUNK_SAMPLES:
        wav = np.pad(wav, (0, WHISPER_CHUNK_SAMPLES - wav.size), mode="constant")

    # Reflect-pad like torch.stft(center=True, pad_mode="reflect")
    pad = WHISPER_N_FFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect")
    win = _whisper_hann_window()

    # Exact frame slicing for 3000 mel frames (drop final STFT frame like Whisper)
    n_frames = WHISPER_N_FRAMES
    strides = (padded.strides[0] * WHISPER_HOP_LENGTH, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, WHISPER_N_FFT),
        strides=strides,
        writeable=False,
    )
    windowed = frames * win[None, :]
    spec = np.fft.rfft(windowed, n=WHISPER_N_FFT, axis=1)
    magnitudes = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # [3000, 201]

    mel_filters = _whisper_mel_filters()
    mel_spec = mel_filters @ magnitudes.T  # [80, 3000]
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    frame_mask = np.zeros((WHISPER_ENCODER_FRAMES,), dtype=np.float32)
    frame_mask[:valid_enc_frames] = 1.0
    return log_spec.astype(np.float32, copy=False), frame_mask


def _decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM8/16/24/32 WAV bytes via stdlib `wave`."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, int(sr)


def _decode_wav_float32(raw: bytes) -> tuple[np.ndarray, int]:
    """Pure-Python decoder for IEEE float32 WAV (`format_tag == 3`)."""
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE header")
    pos = 12
    fmt_tag = 0
    n_channels = 1
    sr = WHISPER_SAMPLE_RATE
    bits = 32
    data_bytes = b""
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        start = pos + 8
        end = min(len(raw), start + chunk_size)
        if chunk_id == b"fmt " and end - start >= 16:
            fmt_tag, n_channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", raw, start)
        elif chunk_id == b"data":
            data_bytes = raw[start:end]
            break
        pos = start + chunk_size + (chunk_size % 2)
    if fmt_tag != 3 or bits != 32 or not data_bytes:
        raise ValueError(f"Not IEEE float32 WAV (fmt_tag={fmt_tag}, bits={bits})")
    n_samples = len(data_bytes) // 4
    arr = np.frombuffer(data_bytes[: n_samples * 4], dtype="<f4").astype(np.float32)
    if n_channels > 1:
        usable = (len(arr) // n_channels) * n_channels
        arr = arr[:usable].reshape(-1, n_channels).mean(axis=1)
    return arr, int(sr)


def _decode_audio_ffmpeg(raw: bytes, ext: str | None) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Decoding non-WAV audio requires `ffmpeg` (or pass 16-bit PCM WAV).")
    suffix = f".{ext}" if ext and len(ext) <= 6 and ext.isalnum() else ".audio"
    with tempfile.TemporaryDirectory(prefix="ofa-aud-") as tmpdir:
        in_path = Path(tmpdir) / f"in{suffix}"
        out_path = Path(tmpdir) / "out.wav"
        in_path.write_bytes(raw)
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_path),
                "-ac",
                "1",
                "-ar",
                str(WHISPER_SAMPLE_RATE),
                "-f",
                "wav",
                str(out_path),
            ],
            check=True,
        )
        return _decode_wav_bytes(out_path.read_bytes())


def load_audio_mel(
    data: str | bytes,
    sample_rate: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load audio from WAV/base64/data URI/path (with optional ffmpeg fallback) -> `(mel, frame_mask)`."""
    if isinstance(data, (bytes, bytearray)):
        raw, ext = bytes(data), None
    else:
        raw, ext = _decode_bytes(data)

    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            wav, sr = _decode_wav_bytes(raw)
            return whisper_log_mel(wav, sample_rate=sample_rate or sr)
        except Exception:
            pass
        try:
            wav, sr = _decode_wav_float32(raw)
            return whisper_log_mel(wav, sample_rate=sample_rate or sr)
        except Exception:
            pass

    # Try soundfile if installed (training pods), else ffmpeg
    try:
        import soundfile as sf  # type: ignore

        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        return whisper_log_mel(np.asarray(wav, dtype=np.float32), sample_rate=sample_rate or int(sr))
    except ImportError:
        pass
    except Exception:
        pass

    wav, sr = _decode_audio_ffmpeg(raw, ext)
    return whisper_log_mel(wav, sample_rate=sample_rate or sr)
