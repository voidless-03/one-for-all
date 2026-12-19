"""Stage-2 Multimodal Plug-In Encoders & Bridges for One For All (`ofa-vision`, `ofa-audio`).

Plugs Image/Video (`google/siglip-base-patch16-224` + `VisionAdapter` + `VideoTemporalPooler`)
and Audio (`openai/whisper-tiny` encoder + `AudioAdapter`) directly into frozen `ofa-core-150m`'s
shared 768-d embedding space and 7 zero-output-token heads.

Zero `transformers` imports at inference time when using ONNX bundles.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionAdapter(nn.Module):
    """Residual MLP mapping SigLIP vision features into `ofa-core-150m` aligned space."""

    def __init__(self, in_dim: int = 768, out_dim: int = 768, hidden_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.skip(x) + self.net(x))


class VideoTemporalPooler(nn.Module):
    """Temporal positional encoding + 1-layer self-attention pooling + motion-delta residual."""

    def __init__(self, dim: int = 768, num_heads: int = 8, max_frames: int = 16):
        super().__init__()
        while dim % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.dim = dim
        self.max_frames = max_frames
        self.register_buffer("pos_emb", self._build_sinusoidal(max_frames, dim), persistent=False)
        self.temporal_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pool_query = nn.Linear(dim, 1)
        self.motion_proj = nn.Linear(dim, dim)
        self.out_norm = nn.LayerNorm(dim)

    @staticmethod
    def _build_sinusoidal(max_len: int, dim: int) -> torch.Tensor:
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
        return pe.unsqueeze(0)

    def encode_frames(self, frames_emb: torch.Tensor) -> torch.Tensor:
        """Condition frame embeddings `[B, K, D]` with temporal positions + self-attention."""
        _, k, _ = frames_emb.shape
        if k <= self.max_frames:
            pe = self.pos_emb[:, :k, :].to(device=frames_emb.device, dtype=frames_emb.dtype)
        else:
            pe = self._build_sinusoidal(k, self.dim).to(device=frames_emb.device, dtype=frames_emb.dtype)
        x = frames_emb + pe
        return self.temporal_layer(x)

    def forward(self, frames_emb: torch.Tensor) -> torch.Tensor:
        """Pool `[B, K, D]` video frames -> `[B, D]` clip vector preserving temporal direction."""
        h = self.encode_frames(frames_emb)
        attn_w = torch.softmax(self.pool_query(h).squeeze(-1), dim=1).unsqueeze(-1)
        pooled = (h * attn_w).sum(dim=1)
        motion = self.motion_proj(h[:, -1, :] - h[:, 0, :])
        return self.out_norm(pooled + 0.5 * motion)


class MaskedAttentionPool(nn.Module):
    """Learned query attention pooling over variable-length sequence `[B, T, D]` with float mask."""

    def __init__(self, dim: int = 384):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, max(64, dim // 2)),
            nn.Tanh(),
            nn.Linear(max(64, dim // 2), 1),
        )

    def forward(self, hidden: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.score(hidden).squeeze(-1)  # [B, T]
        if frame_mask is not None:
            mask = frame_mask.to(dtype=logits.dtype, device=logits.device)
            logits = logits + (1.0 - mask) * (-1e4)
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
        return (hidden * weights).sum(dim=1)


class AudioAdapter(nn.Module):
    """Masked attention pool + projection MLP mapping Whisper encoder frames -> `ofa-core-150m` space."""

    def __init__(self, in_dim: int = 384, out_dim: int = 768, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.pool = MaskedAttentionPool(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, seq_hidden: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        pooled = self.pool(seq_hidden, frame_mask=frame_mask)
        return self.proj(pooled)


class MultimodalBridge(nn.Module):
    """Shared cross-modal alignment & calibrated bridges into frozen 7-head `ofa-core-150m`."""

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.hidden_size = hidden_size
        self.text_mlp = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
        )
        self.text_norm = nn.LayerNorm(hidden_size)

        # Gated fusion combining (media_emb, question_emb) -> fused ctx for DecideHead
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(hidden_size * 3),
            nn.Linear(hidden_size * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
        )
        self.fuse_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid(),
        )
        self.fuse_norm = nn.LayerNorm(hidden_size)

        # Learnable cosine logit scale (clamped <= ln(50)) & blend weight with DecideHead
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
        self.decide_alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Binary yes/no (`noul`) verifier over [media, query, media*query, |media-query|]
        self.noul_head = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
        )

        # Pair calibration for multimodal align / cluster
        self.pair_scale = nn.Parameter(torch.tensor(10.0, dtype=torch.float32))
        self.pair_bias = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.align_dustbin = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Frame/media semantic delta classifier (matches DELTA_LABELS = 6)
        self.delta_mlp = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 6),
        )
        self.delta_severity = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Directed temporal / causal frame graph head (matches GRAPH_RELATIONS = 4)
        self.graph_src = nn.Linear(hidden_size, 128)
        self.graph_dst = nn.Linear(hidden_size, 128)
        self.frame_graph_mlp = nn.Sequential(
            nn.LayerNorm(128 * 4),
            nn.Linear(128 * 4, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )

    def project_text(self, text_emb: torch.Tensor) -> torch.Tensor:
        """Align standalone `ofa-core-150m` text embeddings into the shared multimodal space."""
        return self.text_norm(text_emb + self.text_mlp(text_emb))

    def fuse_decide_context(self, media_emb: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        """Fuse `[B, D]` media embedding and `[B, D]` question embedding -> `[B, 1, D]`."""
        feat = torch.cat([media_emb, q_emb, media_emb * q_emb], dim=-1)
        gate = self.fuse_gate(torch.cat([media_emb, q_emb], dim=-1))
        fused = self.fuse_norm(media_emb + gate * self.fuse_mlp(feat))
        return fused.unsqueeze(1)

    def cosine_logits(self, query_emb: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        """Scaled cosine similarity logits between `query_emb [B, D]` and `cand_emb [B, K, D]` -> `[B, K]`."""
        scale = self.logit_scale.exp().clamp(max=50.0)
        q_n = F.normalize(query_emb.float(), dim=-1)
        c_n = F.normalize(cand_emb.float(), dim=-1)
        return scale * torch.bmm(c_n, q_n.unsqueeze(-1)).squeeze(-1)

    def noul_logits(self, media_emb: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        """Binary `[false, true]` verification logits -> `[B, 2]`."""
        feat = torch.cat([media_emb, q_emb, media_emb * q_emb, (media_emb - q_emb).abs()], dim=-1)
        return self.noul_head(feat)

    def pair_logits(self, left_emb: torch.Tensor, right_emb: torch.Tensor) -> torch.Tensor:
        """Calibrated pairwise similarity logits `[B, M, N]` for align & cluster."""
        l_n = F.normalize(left_emb.float(), dim=-1)
        r_n = F.normalize(right_emb.float(), dim=-1)
        sim = torch.bmm(l_n, r_n.transpose(1, 2))
        return sim * self.pair_scale.clamp(min=1.0, max=40.0) + self.pair_bias

    def predict_delta(self, before_emb: torch.Tensor, after_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify paired media/frame embeddings -> `(logits [P, 6], severity [P])`."""
        feat = torch.cat([before_emb, after_emb, before_emb * after_emb, (before_emb - after_emb).abs()], dim=-1)
        return self.delta_mlp(feat), torch.sigmoid(self.delta_severity(feat)).squeeze(-1)

    def predict_frame_graph(self, frames_emb: torch.Tensor) -> torch.Tensor:
        """Predict directed pairwise edge probabilities `[B, K, K, 4]` for ordered media frames."""
        bsz, k, _ = frames_emb.shape
        s = self.graph_src(frames_emb)
        t = self.graph_dst(frames_emb)
        s_i = s.unsqueeze(2).expand(bsz, k, k, -1)
        t_j = t.unsqueeze(1).expand(bsz, k, k, -1)
        pair_feat = torch.cat([s_i, t_j, s_i - t_j, s_i * t_j], dim=-1)
        logits = self.frame_graph_mlp(pair_feat)
        return logits


class HFVisionEncoder(nn.Module):
    """Training wrapper: `google/siglip-base-patch16-224` vision tower + `VisionAdapter`."""

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        out_dim: int = 768,
        freeze_backbone: bool = True,
        attn_implementation: str | None = None,
    ):
        super().__init__()
        from transformers import SiglipVisionModel

        self.model_name = model_name
        kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.vision_model = SiglipVisionModel.from_pretrained(model_name, **kwargs)
        in_dim = int(self.vision_model.config.hidden_size)
        self.adapter = VisionAdapter(in_dim=in_dim, out_dim=out_dim)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.vision_model.parameters():
                p.requires_grad = False
            self.vision_model.eval()

    def encode_raw(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                out = self.vision_model(pixel_values=pixel_values)
        else:
            out = self.vision_model(pixel_values=pixel_values)
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        return out.last_hidden_state.mean(dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.encode_raw(pixel_values).float())


class HFAudioEncoder(nn.Module):
    """Training wrapper: `openai/whisper-tiny` encoder + `AudioAdapter`."""

    def __init__(
        self,
        model_name: str = "openai/whisper-tiny",
        out_dim: int = 768,
        freeze_backbone: bool = False,
        attn_implementation: str | None = None,
    ):
        super().__init__()
        from transformers import WhisperModel

        self.model_name = model_name
        kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        whisper = WhisperModel.from_pretrained(model_name, **kwargs)
        self.encoder = whisper.encoder
        in_dim = int(self.encoder.config.d_model)
        self.adapter = AudioAdapter(in_dim=in_dim, out_dim=out_dim)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def forward(self, input_features: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                hidden = self.encoder(input_features=input_features).last_hidden_state
        else:
            hidden = self.encoder(input_features=input_features).last_hidden_state
        return self.adapter(hidden.float(), frame_mask=frame_mask)


class OnnxVisionEncoder(nn.Module):
    """ONNX Runtime CPU/Browser-compatible vision encoder (`[B, 3, 224, 224]` -> `[B, 768]`)."""

    def __init__(self, onnx_path: str | Path, threads: int = 2):
        super().__init__()
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def forward(self, pixel_values: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(pixel_values, torch.Tensor):
            arr = np.ascontiguousarray(pixel_values.detach().cpu().numpy(), dtype=np.float32)
            device = pixel_values.device
        else:
            arr = np.ascontiguousarray(pixel_values, dtype=np.float32)
            device = torch.device("cpu")
        (emb,) = self.sess.run(None, {"pixel_values": arr})
        return torch.from_numpy(emb).to(device=device, dtype=torch.float32)


class OnnxAudioEncoder(nn.Module):
    """ONNX Runtime CPU/Browser-compatible audio encoder (`(mel, frame_mask)` -> `[B, 768]`)."""

    def __init__(self, onnx_path: str | Path, threads: int = 2):
        super().__init__()
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def forward(
        self,
        mel: torch.Tensor | np.ndarray,
        frame_mask: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        if isinstance(mel, torch.Tensor):
            mel_np = np.ascontiguousarray(mel.detach().cpu().numpy(), dtype=np.float32)
            device = mel.device
        else:
            mel_np = np.ascontiguousarray(mel, dtype=np.float32)
            device = torch.device("cpu")
        if frame_mask is None:
            mask_np = np.ones((mel_np.shape[0], 1500), dtype=np.float32)
        elif isinstance(frame_mask, torch.Tensor):
            mask_np = np.ascontiguousarray(frame_mask.detach().cpu().numpy(), dtype=np.float32)
        else:
            mask_np = np.ascontiguousarray(frame_mask, dtype=np.float32)
        (emb,) = self.sess.run(None, {"mel": mel_np, "frame_mask": mask_np})
        return torch.from_numpy(emb).to(device=device, dtype=torch.float32)


class TinyVisionEncoder(nn.Module):
    """Lightweight offline vision encoder for CPU unit tests (no HF downloads)."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64, out_dim),
        )
        self.adapter = VisionAdapter(in_dim=out_dim, out_dim=out_dim, hidden_dim=out_dim * 2)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.conv(pixel_values))


class TinyAudioEncoder(nn.Module):
    """Lightweight offline audio encoder for CPU unit tests (no HF downloads)."""

    def __init__(self, out_dim: int = 64, d_model: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(80, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.adapter = AudioAdapter(in_dim=d_model, out_dim=out_dim)

    def forward(self, mel: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.stem(mel).transpose(1, 2)  # [B, 1500, d_model]
        return self.adapter(hidden, frame_mask=frame_mask)
