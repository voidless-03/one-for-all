"""Unified System-One Model: one shared cross-attention backbone + 5 zero-token heads."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

from system_one.encoding import (
    FastTokenizerAdapter,
    HFTokenizerAdapter,
    SimpleHashTokenizer,
    TokenizerLike,
    pack_decide_batch,
    pack_document,
    pack_documents_batch,
    pack_extract_batch,
    pack_items,
    pack_items_batch,
    pack_sets,
    pack_sets_batch,
)
from system_one.heads import (
    ALIGN_RELATIONS,
    DELTA_LABELS,
    GRAPH_RELATIONS,
    PAIRED_DELTA_INDICES,
    SPAN_OP_LABELS,
    AlignHead,
    ClusterHead,
    DecideHead,
    DeltaHead,
    ExtractHead,
    GraphHead,
    SpanOpsHead,
    apply_span_ops,
    decode_bio_spans,
    decode_log_norm,
    log_sinkhorn,
    solve_clusters,
    solve_dag,
)
from system_one.media import load_audio_mel, load_image_tensor, load_video_frames
from system_one.multimodal import (
    MultimodalBridge,
    OnnxAudioEncoder,
    OnnxVisionEncoder,
    VideoTemporalPooler,
)
from system_one.schemas import (
    AlignMatch,
    AlignRequest,
    AlignResponse,
    ClusterGroup,
    ClusterRequest,
    ClusterResponse,
    DecideRequest,
    DecideResponse,
    DeltaItem,
    DeltaRequest,
    DeltaResponse,
    EmbedRequest,
    EmbedResponse,
    ExtractFieldResult,
    ExtractRequest,
    ExtractResponse,
    GraphEdge,
    GraphRequest,
    GraphResponse,
    ItemInput,
    MediaItem,
    ModalityType,
    SpanOp,
    SpanOpsRequest,
    SpanOpsResponse,
    UnmatchedItem,
)


class TinyCrossEncoderBackbone(nn.Module):
    """Lightweight bidirectional Transformer encoder for fast CPU training, tests, and local API dev."""

    def __init__(self, vocab_size: int = 8192, hidden_size: int = 192, num_layers: int = 2, num_heads: int = 6):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        while hidden_size % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(4096, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).clamp(max=4095).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos_ids)
        pad_mask = attention_mask == 0
        out = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.norm(out)


class HFLLMBackbone(nn.Module):
    """Shared 4B open-weight backbone (e.g. Qwen/Qwen3-4B) adapted with LoRA for GPU training & serving."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B",
        lora_r: int = 16,
        lora_alpha: int = 32,
        dtype: str = "bfloat16",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoConfig, AutoModel

        torch_dtype = getattr(torch, dtype, torch.bfloat16)
        cfg = AutoConfig.from_pretrained(model_name)
        base = AutoModel.from_pretrained(model_name, torch_dtype=torch_dtype, attn_implementation="sdpa")
        if gradient_checkpointing:
            base.config.use_cache = False
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()

        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.model = get_peft_model(base, lora_cfg)
        if gradient_checkpointing and hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        self.hidden_size = int(getattr(cfg, "hidden_size", 2560))
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if input_ids.device.type == "cuda"
            else nullcontext()
        )
        with amp_ctx:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return out.last_hidden_state


class HFEncoderBackbone(nn.Module):
    """Bidirectional pretrained encoder (e.g. jhu-clsp/ettin-encoder-150m / 68m) for full fine-tuning & CPU ONNX."""

    def __init__(
        self,
        model_name: str = "jhu-clsp/ettin-encoder-150m",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(model_name)
        try:
            self.model = AutoModel.from_pretrained(model_name, attn_implementation="sdpa")
        except Exception:
            self.model = AutoModel.from_pretrained(model_name)
        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        self.hidden_size = int(getattr(cfg, "hidden_size", 768))
        self.model_name = model_name

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if input_ids.device.type == "cuda"
            else nullcontext()
        )
        with amp_ctx:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return out.last_hidden_state


class OnnxEncoderBackbone(nn.Module):
    """MatMul-INT8 ONNX Runtime CPU encoder backbone with zero `transformers` dependency."""

    def __init__(self, onnx_path: str | Path, hidden_size: int = 768, threads: int = 2):
        super().__init__()
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        self.hidden_size = int(hidden_size)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        import numpy as np

        ids_np = np.ascontiguousarray(input_ids.detach().cpu().numpy(), dtype=np.int64)
        mask_np = np.ascontiguousarray(attention_mask.detach().cpu().numpy(), dtype=np.int64)
        (hidden,) = self.sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np})
        return torch.from_numpy(hidden).to(input_ids.device)


def pool_spans_at(hidden_row: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    """Mean-pool token representations across each `(start, end)` span for one sequence -> [1, K, D]."""
    pooled = []
    for start, end in spans:
        end = max(end, start + 1)
        pooled.append(hidden_row[start:end].float().mean(dim=0))
    return torch.stack(pooled, dim=0).unsqueeze(0)


def pool_spans(hidden: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    """Mean-pool token representations across each `(start, end)` span -> [1, K, D]."""
    return pool_spans_at(hidden[0], spans)


class SystemOneModel(nn.Module):
    """Unified multi-head Tact / System-One model: one shared backbone + 7 specialized zero-token heads."""

    def __init__(
        self,
        backbone_kind: Literal["tiny", "hf", "hf_encoder", "onnx_encoder"] = "tiny",
        model_name: str = "Qwen/Qwen3-4B",
        hidden_size: int = 192,
        proj_dim: int = 128,
        vocab_size: int = 8192,
        gradient_checkpointing: bool = False,
        onnx_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        onnx_threads: int = 2,
    ):
        super().__init__()
        self.backbone_kind = backbone_kind
        self.model_name = model_name
        self.gradient_checkpointing = gradient_checkpointing
        self.thresholds: dict[str, float] = {}

        if backbone_kind == "tiny":
            self.tokenizer: TokenizerLike = SimpleHashTokenizer(vocab_size=vocab_size)
            self.backbone: nn.Module = TinyCrossEncoderBackbone(vocab_size=vocab_size, hidden_size=hidden_size)
            d_model = hidden_size
        elif backbone_kind == "hf":
            self.tokenizer = HFTokenizerAdapter(model_name)
            self.backbone = HFLLMBackbone(model_name=model_name, gradient_checkpointing=gradient_checkpointing)
            d_model = self.backbone.hidden_size
            proj_dim = max(proj_dim, 256)
        elif backbone_kind == "hf_encoder":
            self.tokenizer = HFTokenizerAdapter(model_name)
            self.backbone = HFEncoderBackbone(model_name=model_name, gradient_checkpointing=gradient_checkpointing)
            d_model = self.backbone.hidden_size
            proj_dim = max(proj_dim, 256)
        elif backbone_kind == "onnx_encoder":
            if not onnx_path or not tokenizer_dir:
                raise ValueError("onnx_encoder requires both onnx_path and tokenizer_dir")
            self.tokenizer = FastTokenizerAdapter(str(tokenizer_dir))
            self.backbone = OnnxEncoderBackbone(onnx_path=onnx_path, hidden_size=hidden_size, threads=onnx_threads)
            d_model = hidden_size
            proj_dim = max(proj_dim, 256)
        else:
            raise ValueError(f"Unknown backbone_kind: {backbone_kind}")

        self.hidden_size = d_model
        self.proj_dim = proj_dim
        self.align_head = AlignHead(d_model, proj_dim=proj_dim)
        self.delta_head = DeltaHead(d_model, proj_dim=proj_dim)
        self.span_ops_head = SpanOpsHead(d_model)
        self.cluster_head = ClusterHead(d_model, proj_dim=proj_dim)
        self.graph_head = GraphHead(d_model, proj_dim=min(proj_dim, 128))
        self.extract_head = ExtractHead(d_model, proj_dim=proj_dim)
        self.decide_head = DecideHead(d_model, proj_dim=proj_dim)
        # Optional Stage-2 multimodal plug-in encoders & cross-modal bridge
        self.vision_encoder: nn.Module | None = None
        self.video_pooler: VideoTemporalPooler | None = None
        self.audio_encoder: nn.Module | None = None
        self.mm_bridge: MultimodalBridge | None = None

    def active_modalities(self) -> list[ModalityType]:
        mods: list[ModalityType] = ["text"]
        if self.vision_encoder is not None:
            mods.append("image")
            if self.video_pooler is not None:
                mods.append("video")
        if self.audio_encoder is not None:
            mods.append("audio")
        return mods

    @staticmethod
    def _is_plain_text_item(item: ItemInput) -> bool:
        return isinstance(item, str) or (isinstance(item, MediaItem) and item.type == "text")

    @staticmethod
    def _as_text(item: ItemInput) -> str:
        if isinstance(item, str):
            return item
        return item.text or ""

    def _has_media(self, items: list[ItemInput]) -> bool:
        return any(not self._is_plain_text_item(it) for it in items)

    def _ensure_mm_bridge(self) -> MultimodalBridge:
        if self.mm_bridge is None:
            raise RuntimeError("Multimodal bridge is not attached; load `ofa-vision` or `ofa-audio` first.")
        return self.mm_bridge

    def attach_multimodal(
        self,
        vision_dir: str | Path | None = None,
        audio_dir: str | Path | None = None,
        threads: int = 2,
    ) -> None:
        """Attach exported FP16 ONNX `ofa-vision` (image/video) and/or `ofa-audio` plug-in bundles."""
        if vision_dir is not None:
            vdir = Path(vision_dir)
            onnx_v = vdir / "vision_encoder.fp16.onnx"
            adapters_v = vdir / "vision_adapters.pt"
            if onnx_v.is_file() and adapters_v.is_file():
                self.vision_encoder = OnnxVisionEncoder(onnx_v, threads=threads)
                payload = torch.load(adapters_v, map_location="cpu", weights_only=True)
                self.video_pooler = VideoTemporalPooler(dim=self.hidden_size)
                if payload.get("video_pooler"):
                    self.video_pooler.load_state_dict(payload["video_pooler"])
                self.mm_bridge = MultimodalBridge(hidden_size=self.hidden_size)
                if payload.get("mm_bridge"):
                    self.mm_bridge.load_state_dict(payload["mm_bridge"])
                self.video_pooler.to(self.device).eval()
                self.mm_bridge.to(self.device).eval()

        if audio_dir is not None:
            adir = Path(audio_dir)
            onnx_a = adir / "audio_encoder.fp16.onnx"
            adapters_a = adir / "audio_adapters.pt"
            if onnx_a.is_file():
                self.audio_encoder = OnnxAudioEncoder(onnx_a, threads=threads)
                if self.mm_bridge is None and adapters_a.is_file():
                    payload = torch.load(adapters_a, map_location="cpu", weights_only=True)
                    if payload.get("mm_bridge"):
                        self.mm_bridge = MultimodalBridge(hidden_size=self.hidden_size)
                        self.mm_bridge.load_state_dict(payload["mm_bridge"])
                        self.mm_bridge.to(self.device).eval()
                elif self.mm_bridge is None:
                    self.mm_bridge = MultimodalBridge(hidden_size=self.hidden_size).to(self.device).eval()

    @torch.inference_mode()
    def encode_standalone_text(self, texts: list[str], project: bool = True, max_tokens: int = 128) -> torch.Tensor:
        """Encode standalone texts via frozen backbone mean-pooling -> `[N, D]`."""
        if not texts:
            return torch.empty(0, self.hidden_size, device=self.device, dtype=torch.float32)
        rows = [self.tokenizer.encode(t)[:max_tokens] for t in texts]
        seq_max = max(max(len(r), 1) for r in rows)
        pad_id = getattr(self.tokenizer, "pad_id", 0)
        ids = torch.full((len(rows), seq_max), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(rows), seq_max), dtype=torch.long, device=self.device)
        for i, r in enumerate(rows):
            if r:
                ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=self.device)
                mask[i, : len(r)] = 1
            else:
                mask[i, 0] = 1
        hidden = self.backbone(ids, mask).float()
        m = mask.unsqueeze(-1).float()
        pooled = (hidden * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1.0)
        if project and self.mm_bridge is not None:
            pooled = self.mm_bridge.project_text(pooled)
        return pooled

    @torch.inference_mode()
    def encode_item(self, item: ItemInput, return_frames: bool = False) -> torch.Tensor:
        """Encode a single text, image, video, or audio item -> `[D]` (or `[K, D]` if `return_frames`)."""
        if self._is_plain_text_item(item):
            emb = self.encode_standalone_text([self._as_text(item)], project=(self.mm_bridge is not None))[0]
            return emb.unsqueeze(0) if return_frames else emb

        assert isinstance(item, MediaItem)
        if item.type == "image":
            if self.vision_encoder is None:
                raise RuntimeError("Image input received, but `ofa-vision` encoder is not loaded.")
            arr = load_image_tensor(item.data or "")
            t = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            emb = self.vision_encoder(t).float()[0]
            return emb.unsqueeze(0) if return_frames else emb

        if item.type == "video":
            if self.vision_encoder is None or self.video_pooler is None:
                raise RuntimeError("Video input received, but `ofa-vision` video pooler is not loaded.")
            arr = load_video_frames(frames=item.frames, data=item.data, max_frames=8)
            t = torch.from_numpy(arr).to(self.device)
            f_emb = self.vision_encoder(t).float().unsqueeze(0)  # [1, K, D]
            if return_frames:
                return self.video_pooler.encode_frames(f_emb)[0]
            return self.video_pooler(f_emb)[0]

        if item.type == "audio":
            if self.audio_encoder is None:
                raise RuntimeError("Audio input received, but `ofa-audio` encoder is not loaded.")
            mel, fmask = load_audio_mel(item.data or "", sample_rate=item.sample_rate)
            mel_t = torch.from_numpy(mel).unsqueeze(0).to(self.device)
            mask_t = torch.from_numpy(fmask).unsqueeze(0).to(self.device)
            emb = self.audio_encoder(mel_t, mask_t).float()[0]
            return emb.unsqueeze(0) if return_frames else emb

        raise ValueError(f"Unsupported modality: {item.type!r}")

    @torch.inference_mode()
    def encode_items_multimodal(self, items: list[ItemInput]) -> torch.Tensor:
        """Encode mixed-modality items into `[1, N, D]` in shared aligned embedding space."""
        vecs = [self.encode_item(it, return_frames=False) for it in items]
        return torch.stack(vecs, dim=0).unsqueeze(0)

    @torch.inference_mode()
    def run_embed(self, req: EmbedRequest) -> EmbedResponse:
        import torch.nn.functional as _F

        t0 = time.perf_counter()
        self.eval()
        mods: list[ModalityType] = [
            "text" if self._is_plain_text_item(it) else it.type  # type: ignore[union-attr]
            for it in req.items
        ]
        if self._has_media(req.items) or self.mm_bridge is not None:
            embs = self.encode_items_multimodal(req.items)[0]
        else:
            embs = self.encode_standalone_text([self._as_text(it) for it in req.items], project=False)
        if req.normalize:
            embs = _F.normalize(embs.float(), dim=-1)
        return EmbedResponse(
            model=req.model,
            dim=int(embs.shape[-1]),
            embeddings=[[round(float(x), 6) for x in row] for row in embs.detach().cpu().tolist()],
            modalities=mods,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @property
    def device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        return torch.device("cpu")

    def forward_align(
        self,
        left: list[str],
        right: list[str],
        mode: str = "one_to_one",
        context: str | None = None,
    ) -> dict[str, torch.Tensor]:
        packed = pack_sets(self.tokenizer, left, right, context=context, device=self.device)
        hidden = self.backbone(packed.input_ids, packed.attention_mask)
        l_emb = pool_spans(hidden, packed.left_spans)
        r_emb = pool_spans(hidden, packed.right_spans)
        return self.align_head(l_emb, r_emb, mode=mode)

    def _amp_ctx(self, use_bf16: bool):
        return (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (use_bf16 and self.device.type == "cuda")
            else nullcontext()
        )

    def _encode_sets_batch(
        self,
        items_list: list[tuple[list[str], list[str], str | None]],
        use_bf16: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        packed = pack_sets_batch(self.tokenizer, items_list, device=self.device)
        with self._amp_ctx(use_bf16):
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
        return [
            (pool_spans_at(hidden[idx], packed.left_spans[idx]), pool_spans_at(hidden[idx], packed.right_spans[idx]))
            for idx in range(len(items_list))
        ]

    def _encode_items_batch(
        self,
        items_list: list[tuple[list[str], str | None]],
        use_bf16: bool = False,
    ) -> list[torch.Tensor]:
        packed = pack_items_batch(self.tokenizer, items_list, device=self.device)
        with self._amp_ctx(use_bf16):
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
        return [pool_spans_at(hidden[idx], packed.item_spans[idx]) for idx in range(len(items_list))]

    def forward_align_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        """Encode a batch of alignment examples in one backbone pass, then run AlignHead per item."""
        embs = self._encode_sets_batch(
            [(r["left"], r["right"], r.get("domain")) for r in rows],
            use_bf16=use_bf16,
        )
        return [
            self.align_head(l_emb, r_emb, mode=row.get("mode", "one_to_one"))
            for row, (l_emb, r_emb) in zip(rows, embs)
        ]

    def forward_delta_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        """Encode a batch of `(before, after)` examples, then classify paired clauses via DeltaHead."""
        embs = self._encode_sets_batch(
            [(r["before"], r["after"], r.get("domain")) for r in rows],
            use_bf16=use_bf16,
        )
        outputs: list[dict[str, torch.Tensor]] = []
        for row, (b_emb, a_emb) in zip(rows, embs):
            pairs = [(int(a), int(b)) for a, b in row["pairs"]]
            outputs.append(self.delta_head(b_emb, a_emb, pairs))
        return outputs

    def forward_delta_with_align_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
    ) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
        """Encode `(before, after)` once and return both `DeltaHead` and `AlignHead` outputs for joint training."""
        embs = self._encode_sets_batch(
            [(r["before"], r["after"], r.get("domain")) for r in rows],
            use_bf16=use_bf16,
        )
        outputs: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
        for row, (b_emb, a_emb) in zip(rows, embs):
            pairs = [(int(a), int(b)) for a, b in row["pairs"]]
            d_out = self.delta_head(b_emb, a_emb, pairs)
            a_out = self.align_head(b_emb, a_emb, mode="one_to_one")
            outputs.append((d_out, a_out))
        return outputs

    def forward_span_ops_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
        max_tokens: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor, list[list[tuple[int, int]]], torch.Tensor]:
        """Encode a batch of documents, returning `(logits, probs, offsets, attention_mask)`."""
        packed = pack_documents_batch(
            self.tokenizer,
            [r["text"] for r in rows],
            max_tokens=max_tokens,
            device=self.device,
        )
        with self._amp_ctx(use_bf16):
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
        logits = self.span_ops_head.forward_logits(hidden, attention_mask=packed.attention_mask)
        probs = torch.softmax(logits / self.span_ops_head.temperature, dim=-1)
        return logits, probs, packed.offsets, packed.attention_mask

    def forward_cluster_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
    ) -> list[torch.Tensor]:
        """Encode a batch of item sets, returning per-item `[1, N, N]` same-cluster probabilities."""
        embs = self._encode_items_batch(
            [(r["items"], r.get("domain")) for r in rows],
            use_bf16=use_bf16,
        )
        return [self.cluster_head(emb) for emb in embs]

    def forward_graph_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
    ) -> list[torch.Tensor]:
        """Encode a batch of item sets, returning per-item `[1, N, N, 4]` directed edge probabilities."""
        embs = self._encode_items_batch(
            [(r["items"], r.get("domain")) for r in rows],
            use_bf16=use_bf16,
        )
        return [self.graph_head(emb) for emb in embs]

    @torch.inference_mode()
    def extract_align_embeddings(
        self,
        rows: list[dict],
        batch_size: int = 8,
        use_bf16: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Cache pooled item embeddings `(left_emb, right_emb)` on device for fast temperature scaling."""
        self.eval()
        cached: list[tuple[torch.Tensor, torch.Tensor]] = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            for l_emb, r_emb in self._encode_sets_batch(
                [(r["left"], r["right"], r.get("domain")) for r in batch],
                use_bf16=use_bf16,
            ):
                cached.append((l_emb.detach(), r_emb.detach()))
        return cached

    @torch.inference_mode()
    def extract_items_embeddings(
        self,
        rows: list[dict],
        batch_size: int = 8,
        use_bf16: bool = False,
    ) -> list[torch.Tensor]:
        """Cache pooled item embeddings `[1, N, D]` on device for Cluster/Graph temperature scaling."""
        self.eval()
        cached: list[torch.Tensor] = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            for emb in self._encode_items_batch([(r["items"], r.get("domain")) for r in batch], use_bf16=use_bf16):
                cached.append(emb.detach())
        return cached

    @torch.inference_mode()
    def run_align(self, req: AlignRequest) -> AlignResponse:
        t0 = time.perf_counter()
        self.eval()
        use_mm = self._has_media(req.left) or self._has_media(req.right)
        if use_mm:
            bridge = self._ensure_mm_bridge()
            l_emb = self.encode_items_multimodal(req.left)
            r_emb = self.encode_items_multimodal(req.right)
            scores = bridge.pair_logits(l_emb, r_emb)
            bsz, m, n = scores.shape
            dust = bridge.align_dustbin.view(1, 1, 1)
            l_dust = dust.expand(bsz, m, 1)
            r_dust = dust.expand(bsz, 1, n)
            corner = torch.zeros((bsz, 1, 1), device=scores.device, dtype=scores.dtype)
            top = torch.cat([scores, l_dust], dim=2)
            bottom = torch.cat([r_dust, corner], dim=2)
            aug_logits = torch.cat([top, bottom], dim=1)
            if req.mode == "one_to_one":
                probs = log_sinkhorn(aug_logits, n_iters=12).exp().clamp(0.0, 1.0)
                mat = probs[0, :m, :n].detach().cpu()
                unm_l = probs[0, :m, n].detach().cpu()
                unm_r = probs[0, m, :n].detach().cpu()
            elif req.mode == "many_to_one":
                row_p = torch.softmax(top, dim=-1)[0]
                mat = row_p[:, :n].detach().cpu()
                unm_l = row_p[:, n].detach().cpu()
                unm_r = torch.clamp(1.0 - mat, min=1e-6).prod(dim=0)
            else:
                col_p = torch.softmax(torch.cat([scores, r_dust], dim=1), dim=1)[0]
                mat = col_p[:m, :].detach().cpu()
                unm_r = col_p[m, :].detach().cpu()
                unm_l = torch.clamp(1.0 - mat, min=1e-6).prod(dim=1)
            out = {"left_proj": l_emb[:, :, : self.proj_dim], "right_proj": r_emb[:, :, : self.proj_dim]}
        else:
            left_txt = [self._as_text(x) for x in req.left]
            right_txt = [self._as_text(x) for x in req.right]
            out = self.forward_align(left_txt, right_txt, mode=req.mode, context=req.context)
            mat = out["match_probs"][0].detach().cpu()
            unm_l = out["unmatched_left"][0].detach().cpu()
            unm_r = out["unmatched_right"][0].detach().cpu()
            m, n = mat.shape

        selected: list[tuple[int, int, float]] = []
        if req.mode == "one_to_one":
            # Greedy global assignment by highest probability enforces strict 1-to-1 uniqueness.
            candidates = sorted(
                ((float(mat[i, j].item()), i, j) for i in range(m) for j in range(n)),
                reverse=True,
            )
            used_l, used_r = set(), set()
            for p, i, j in candidates:
                if p < req.threshold:
                    break
                if i not in used_l and j not in used_r:
                    used_l.add(i)
                    used_r.add(j)
                    selected.append((i, j, p))
        elif req.mode == "many_to_one":
            used_l, used_r = set(), set()
            for i in range(m):
                j = int(torch.argmax(mat[i]).item())
                p = float(mat[i, j].item())
                if p >= req.threshold:
                    used_l.add(i)
                    used_r.add(j)
                    selected.append((i, j, p))
        else:  # one_to_many
            used_l, used_r = set(), set()
            for j in range(n):
                i = int(torch.argmax(mat[:, j]).item())
                p = float(mat[i, j].item())
                if p >= req.threshold:
                    used_l.add(i)
                    used_r.add(j)
                    selected.append((i, j, p))

        if use_mm:
            rel_probs = torch.zeros((len(selected), len(ALIGN_RELATIONS)))
            for idx, (_, _, p) in enumerate(selected):
                if p >= 0.85:
                    rel_probs[idx, 0] = p  # exact
                    rel_probs[idx, 1] = 1.0 - p
                else:
                    rel_probs[idx, 1] = p  # partial
                    rel_probs[idx, 0] = 1.0 - p
        else:
            rel_probs = self.align_head.classify_pairs(
                out["left_proj"],
                out["right_proj"],
                [(i, j) for i, j, _ in selected],
            )

        matches: list[AlignMatch] = []
        for idx, (i, j, p) in enumerate(sorted(selected, key=lambda x: (x[0], x[1]))):
            r_row = rel_probs[idx]
            r_idx = int(torch.argmax(r_row).item())
            matches.append(
                AlignMatch(
                    left=i,
                    right=j,
                    p=round(p, 4),
                    relation=ALIGN_RELATIONS[r_idx],
                    relation_p=round(float(r_row[r_idx].item()), 4),
                    needs_review=p < req.escalate_below,
                )
            )

        matched_l = {m_item.left for m_item in matches}
        matched_r = {m_item.right for m_item in matches}
        unmatched_left = [
            UnmatchedItem(index=i, p=round(float(unm_l[i].item()), 4))
            for i in range(m)
            if i not in matched_l
        ]
        unmatched_right = [
            UnmatchedItem(index=j, p=round(float(unm_r[j].item()), 4))
            for j in range(n)
            if j not in matched_r
        ]

        return AlignResponse(
            model=req.model,
            mode=req.mode,
            matches=matches,
            unmatched_left=unmatched_left,
            unmatched_right=unmatched_right,
            matrix=[[round(float(mat[i, j].item()), 4) for j in range(n)] for i in range(m)] if req.return_matrix else None,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @torch.inference_mode()
    def run_delta(self, req: DeltaRequest) -> DeltaResponse:
        t0 = time.perf_counter()
        self.eval()
        use_mm = self._has_media(req.before) or self._has_media(req.after)
        if use_mm:
            bridge = self._ensure_mm_bridge()
            b_emb = self.encode_items_multimodal(req.before)
            a_emb = self.encode_items_multimodal(req.after)
            m, n = b_emb.shape[1], a_emb.shape[1]
            deltas_mm: list[DeltaItem] = []
            max_change_p = 0.0
            n_pair = min(m, n)
            paired = [(i, i) for i in range(n_pair)]
            if paired:
                bv = torch.stack([b_emb[0, i] for i, _ in paired], dim=0)
                av = torch.stack([a_emb[0, j] for _, j in paired], dim=0)
                d_logits, d_sev = bridge.predict_delta(bv, av)
                d_probs = torch.softmax(d_logits, dim=-1).detach().cpu()
                d_sev_cpu = d_sev.detach().cpu()
                for idx, (bi, aj) in enumerate(paired):
                    row = d_probs[idx]
                    paired_sub = row[list(PAIRED_DELTA_INDICES)]
                    paired_sub = paired_sub / torch.clamp(paired_sub.sum(), min=1e-6)
                    rel_idx = int(torch.argmax(paired_sub).item())
                    lbl_idx = PAIRED_DELTA_INDICES[rel_idx]
                    p_val = float(paired_sub[rel_idx].item())
                    label = DELTA_LABELS[lbl_idx]
                    sev_val = float(d_sev_cpu[idx].item())
                    if label != "unchanged":
                        max_change_p = max(max_change_p, p_val)
                    deltas_mm.append(DeltaItem(before_index=bi, after_index=aj, label=label, p=round(p_val, 4), severity=round(sev_val, 4)))
            for i in range(n_pair, m):
                max_change_p = max(max_change_p, 0.85)
                deltas_mm.append(DeltaItem(before_index=i, after_index=None, label="removed", p=0.85, severity=0.8))
            for j in range(n_pair, n):
                max_change_p = max(max_change_p, 0.85)
                deltas_mm.append(DeltaItem(before_index=None, after_index=j, label="added", p=0.85, severity=0.7))
            return DeltaResponse(
                model=req.model,
                has_material_change=max_change_p >= req.threshold,
                material_change_p=round(max_change_p, 4),
                deltas=deltas_mm,
                output_tokens=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        before_txt = [self._as_text(x) for x in req.before]
        after_txt = [self._as_text(x) for x in req.after]
        packed = pack_sets(self.tokenizer, before_txt, after_txt, context=req.context, device=self.device)
        hidden = self.backbone(packed.input_ids, packed.attention_mask)
        b_emb = pool_spans(hidden, packed.left_spans)
        a_emb = pool_spans(hidden, packed.right_spans)

        # Pair corresponding segments via AlignHead first so reordered clauses still compare cleanly.
        align_out = self.align_head(b_emb, a_emb, mode="one_to_one")
        mat = align_out["match_probs"][0].detach().cpu()
        m, n = mat.shape
        candidates = sorted(((float(mat[i, j].item()), i, j) for i in range(m) for j in range(n)), reverse=True)
        used_b, used_a = set(), set()
        paired: list[tuple[int, int]] = []
        for p, i, j in candidates:
            if p < 0.35:
                break
            if i not in used_b and j not in used_a:
                used_b.add(i)
                used_a.add(j)
                paired.append((i, j))

        deltas: list[DeltaItem] = []
        max_change_p = 0.0
        if paired:
            d_out = self.delta_head(b_emb, a_emb, paired)
            probs = d_out["label_probs"].detach().cpu()
            sev = d_out["severity"].detach().cpu()
            for idx, (bi, aj) in enumerate(paired):
                # Identical normalized text is deterministically unchanged.
                if before_txt[bi].strip() == after_txt[aj].strip():
                    deltas.append(DeltaItem(before_index=bi, after_index=aj, label="unchanged", p=0.99, severity=0.0))
                    continue
                row = probs[idx]
                paired_sub = row[list(PAIRED_DELTA_INDICES)]
                paired_sub = paired_sub / torch.clamp(paired_sub.sum(), min=1e-6)
                rel_idx = int(torch.argmax(paired_sub).item())
                lbl_idx = PAIRED_DELTA_INDICES[rel_idx]
                p_val = float(paired_sub[rel_idx].item())
                label = DELTA_LABELS[lbl_idx]
                sev_val = float(sev[idx].item())
                if label != "unchanged":
                    max_change_p = max(max_change_p, p_val)
                deltas.append(DeltaItem(before_index=bi, after_index=aj, label=label, p=round(p_val, 4), severity=round(sev_val, 4)))

        for i in range(m):
            if i not in used_b:
                p_rem = float(align_out["unmatched_left"][0, i].item())
                max_change_p = max(max_change_p, p_rem)
                deltas.append(DeltaItem(before_index=i, after_index=None, label="removed", p=round(p_rem, 4), severity=0.8))
        for j in range(n):
            if j not in used_a:
                p_add = float(align_out["unmatched_right"][0, j].item())
                max_change_p = max(max_change_p, p_add)
                deltas.append(DeltaItem(before_index=None, after_index=j, label="added", p=round(p_add, 4), severity=0.7))

        return DeltaResponse(
            model=req.model,
            has_material_change=max_change_p >= req.threshold and any(d.label != "unchanged" for d in deltas),
            material_change_p=round(max_change_p, 4),
            deltas=deltas,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @torch.inference_mode()
    def run_span_ops(self, req: SpanOpsRequest) -> SpanOpsResponse:
        t0 = time.perf_counter()
        self.eval()
        packed = pack_document(self.tokenizer, req.text, device=self.device)
        hidden = self.backbone(packed.input_ids, packed.attention_mask)
        probs = self.span_ops_head(hidden, attention_mask=packed.attention_mask)[0].detach().cpu()  # [T, num_ops]

        allowed_set = set(req.allowed_ops)
        raw_spans: list[tuple[int, int, str, float]] = []
        cur_op: str | None = None
        cur_start, cur_end = 0, 0
        cur_probs: list[float] = []

        for tok_idx, (c_start, c_end) in enumerate(packed.offsets):
            if c_end <= c_start:
                continue
            row = probs[tok_idx]
            best_idx = int(torch.argmax(row).item())
            op_name = SPAN_OP_LABELS[best_idx]
            op_p = float(row[best_idx].item())
            if op_name == "KEEP" or op_name not in allowed_set or op_p < req.threshold:
                if cur_op is not None:
                    raw_spans.append((cur_start, cur_end, cur_op, sum(cur_probs) / len(cur_probs)))
                    cur_op = None
                    cur_probs = []
                continue

            if cur_op == op_name and c_start <= cur_end + 1:
                cur_end = max(cur_end, c_end)
                cur_probs.append(op_p)
            else:
                if cur_op is not None:
                    raw_spans.append((cur_start, cur_end, cur_op, sum(cur_probs) / len(cur_probs)))
                cur_op = op_name
                cur_start, cur_end = c_start, c_end
                cur_probs = [op_p]

        if cur_op is not None:
            raw_spans.append((cur_start, cur_end, cur_op, sum(cur_probs) / len(cur_probs)))

        ops: list[SpanOp] = []
        for s, e, op, p in raw_spans:
            if op != "SPLIT_CHUNK":
                while s < e and req.text[s].isspace():
                    s += 1
                while e > s and req.text[e - 1].isspace():
                    e -= 1
            if e > s:
                ops.append(SpanOp(start=s, end=e, op=op, p=round(p, 4), snippet=req.text[s:e]))
        sanitized_text = None
        chunks = None
        if req.apply_patch:
            sanitized_text, chunks = apply_span_ops(req.text, ops, redaction_mask=req.redaction_mask)

        return SpanOpsResponse(
            model=req.model,
            ops=ops,
            sanitized_text=sanitized_text,
            chunks=chunks,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @torch.inference_mode()
    def run_cluster(self, req: ClusterRequest) -> ClusterResponse:
        t0 = time.perf_counter()
        self.eval()
        if self._has_media(req.items):
            bridge = self._ensure_mm_bridge()
            emb = self.encode_items_multimodal(req.items)
            mat = torch.sigmoid(bridge.pair_logits(emb, emb))[0].detach().cpu()
            mat.fill_diagonal_(1.0)
        else:
            items_txt = [self._as_text(x) for x in req.items]
            packed = pack_items(self.tokenizer, items_txt, context=req.context, device=self.device)
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
            emb = pool_spans(hidden, packed.item_spans)
            mat = self.cluster_head(emb)[0].detach().cpu()
        groups = [ClusterGroup(**g) for g in solve_clusters(mat, threshold=req.threshold)]
        return ClusterResponse(
            model=req.model,
            clusters=groups,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @torch.inference_mode()
    def run_graph(self, req: GraphRequest) -> GraphResponse:
        t0 = time.perf_counter()
        self.eval()
        if self._has_media(req.items):
            bridge = self._ensure_mm_bridge()
            emb = self.encode_items_multimodal(req.items)
            probs = torch.sigmoid(bridge.predict_frame_graph(emb))[0].detach().cpu()
        else:
            items_txt = [self._as_text(x) for x in req.items]
            packed = pack_items(self.tokenizer, items_txt, device=self.device)
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
            emb = pool_spans(hidden, packed.item_spans)
            probs = self.graph_head(emb)[0].detach().cpu()  # [N, N, R]

        n = len(req.items)
        allowed = set(req.relations)
        raw_edges: list[dict] = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for r_idx, rel_name in enumerate(GRAPH_RELATIONS):
                    if rel_name not in allowed:
                        continue
                    p = float(probs[i, j, r_idx].item())
                    if p >= req.threshold:
                        raw_edges.append({"source": i, "target": j, "relation": rel_name, "p": round(p, 4)})

        topo = None
        if req.enforce_dag:
            raw_edges, topo = solve_dag(raw_edges, n)

        return GraphResponse(
            model=req.model,
            edges=[GraphEdge(**e) for e in raw_edges],
            topological_order=topo,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def forward_extract_batch(
        self,
        queries: list[tuple[str, str, str, str]],
        use_bf16: bool = False,
        max_tokens: int = 512,
    ) -> tuple[dict[str, torch.Tensor], list[list[tuple[int, int]]], torch.Tensor, list[int]]:
        """Encode `(field_name, kind, instructions, state)` queries and run ExtractHead."""
        packed = pack_extract_batch(self.tokenizer, queries, max_tokens=max_tokens, device=self.device)
        with self._amp_ctx(use_bf16):
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
        out = self.extract_head(hidden, attention_mask=packed.attention_mask)
        return out, packed.offsets, packed.attention_mask, packed.state_start_indices

    @torch.inference_mode()
    def run_extract(self, req: ExtractRequest) -> ExtractResponse:
        import re as _re

        t0 = time.perf_counter()
        self.eval()
        items = list(req.schema_fields.items())
        queries = [(fname, spec.kind, spec.instructions, req.state) for fname, spec in items]
        out, offsets, _, _ = self.forward_extract_batch(queries)

        answers: dict[str, ExtractFieldResult] = {}
        for idx, (fname, spec) in enumerate(items):
            p_null = float(out["p_null"][idx].item())
            if spec.kind == "estimate":
                lo = spec.min_val if spec.min_val is not None else 0.0
                hi = spec.max_val if spec.max_val is not None else 100.0
                q10_u, q50_u, q90_u = [float(x) for x in out["quantiles"][idx].detach().cpu().tolist()]
                mean_u = float(out["mean_norm"][idx].item())
                p10 = round(decode_log_norm(q10_u, lo, hi), 4)
                med = round(decode_log_norm(q50_u, lo, hi), 4)
                p90 = round(decode_log_norm(q90_u, lo, hi), 4)
                mean_v = round(decode_log_norm(mean_u, lo, hi), 4)
                answers[fname] = ExtractFieldResult(
                    kind="estimate",
                    value=med,
                    p_null=0.0,
                    confidence=round(max(0.0, 1.0 - (q90_u - q10_u)), 4),
                    mean=mean_v,
                    median=med,
                    p10=p10,
                    p90=p90,
                )
                continue

            if p_null >= req.null_threshold:
                answers[fname] = ExtractFieldResult(
                    kind=spec.kind,
                    value=None,
                    p_null=round(p_null, 4),
                    confidence=round(p_null, 4),
                )
                continue

            spans = decode_bio_spans(req.state, offsets[idx], out["bio_probs"][idx].detach().cpu())
            if spec.kind == "list":
                vals = [s for s, _ in spans]
                conf = sum(c for _, c in spans) / len(spans) if spans else (1.0 - p_null)
                answers[fname] = ExtractFieldResult(
                    kind="list",
                    value=vals,
                    p_null=round(p_null, 4),
                    confidence=round(conf, 4),
                )
            elif spec.kind == "number":
                num_val: float | None = None
                conf = 1.0 - p_null
                if spans:
                    m = _re.search(r"-?\d+(?:\.\d+)?", spans[0][0].replace(",", ""))
                    if m:
                        num_val = float(m.group(0))
                        conf = spans[0][1]
                answers[fname] = ExtractFieldResult(
                    kind="number",
                    value=num_val,
                    p_null=round(p_null, 4),
                    confidence=round(conf, 4),
                )
            else:
                text_val = spans[0][0] if spans else None
                conf = spans[0][1] if spans else p_null
                answers[fname] = ExtractFieldResult(
                    kind="text",
                    value=text_val,
                    p_null=round(p_null, 4),
                    confidence=round(conf, 4),
                )

        return ExtractResponse(
            model=req.model,
            answers=answers,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _encode_decide_batch(
        self,
        queries: list[tuple[str, str, str, list[str], str | None]],
        use_bf16: bool = False,
        max_tokens: int = 512,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode decide queries in one backbone pass and return `[(ctx_emb [1,1,D], opt_emb [1,K,D]), ...]`."""
        packed = pack_decide_batch(self.tokenizer, queries, max_tokens=max_tokens, device=self.device)
        with self._amp_ctx(use_bf16):
            hidden = self.backbone(packed.input_ids, packed.attention_mask)
        return [
            (
                pool_spans_at(hidden[idx], [packed.ctx_spans[idx]]),
                pool_spans_at(hidden[idx], packed.option_spans[idx]),
            )
            for idx in range(len(queries))
        ]

    def forward_decide_batch(
        self,
        rows: list[dict],
        use_bf16: bool = False,
        max_tokens: int = 256,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Encode a batch of `decide` rows, pad variable option counts, and run `DecideHead` vectorized."""
        queries = [
            (r["state"], r["question"], r.get("kind", "choice"), list(r["options"]), r.get("domain"))
            for r in rows
        ]
        embs = self._encode_decide_batch(queries, use_bf16=use_bf16, max_tokens=max_tokens)
        bsz = len(embs)
        k_max = max(o_emb.shape[1] for _, o_emb in embs)
        d_model = embs[0][0].shape[-1]
        dev = embs[0][0].device
        dtype = embs[0][0].dtype

        ctx_batch = torch.cat([c_emb for c_emb, _ in embs], dim=0)  # [B, 1, D]
        opt_batch = torch.zeros((bsz, k_max, d_model), device=dev, dtype=dtype)
        opt_mask = torch.zeros((bsz, k_max), dtype=torch.bool, device=dev)
        for idx, (_, o_emb) in enumerate(embs):
            k_len = o_emb.shape[1]
            opt_batch[idx, :k_len, :] = o_emb[0]
            opt_mask[idx, :k_len] = True

        return self.decide_head(ctx_batch, opt_batch, opt_mask=opt_mask), opt_mask

    @torch.inference_mode()
    def run_decide(self, req: DecideRequest) -> DecideResponse:
        t0 = time.perf_counter()
        self.eval()
        raw_options = list(req.options or [])
        opt_labels = [
            o if isinstance(o, str) else (o.text if o.type == "text" and o.text is not None else f"{o.type}_{idx}")
            for idx, o in enumerate(raw_options)
        ]
        use_mm = (req.media is not None) or self._has_media(raw_options)
        if use_mm:
            bridge = self._ensure_mm_bridge()
            if req.media is not None:
                m_emb = self.encode_item(req.media).unsqueeze(0)  # [1, D]
            else:
                m_emb = self.encode_standalone_text([req.state], project=True)
            q_text = f"{req.state.strip()} {req.question.strip()}".strip() if req.state.strip() else req.question
            q_emb = self.encode_standalone_text([q_text], project=True)  # [1, D]
            o_emb = self.encode_items_multimodal(raw_options)  # [1, K, D]
            if req.kind == "noul" and not self._has_media(raw_options) and [s.lower() for s in opt_labels] == ["false", "true"]:
                logits_noul = bridge.noul_logits(m_emb, q_emb)
                fused_ctx = bridge.fuse_decide_context(m_emb, q_emb)
                d_logits = self.decide_head(fused_ctx, o_emb)["logits"]
                alpha = torch.sigmoid(bridge.decide_alpha)
                logits = (1.0 - alpha) * logits_noul + alpha * d_logits
                probs_t = torch.softmax(logits, dim=-1)[0].detach().cpu()
            else:
                cos_logits = bridge.cosine_logits(m_emb, o_emb)
                fused_ctx = bridge.fuse_decide_context(m_emb, q_emb)
                d_logits = self.decide_head(fused_ctx, o_emb)["logits"]
                alpha = torch.sigmoid(bridge.decide_alpha)
                logits = (1.0 - alpha) * cos_logits + alpha * d_logits
                probs_t = torch.softmax(logits, dim=-1)[0].detach().cpu()
            options = opt_labels
        else:
            options = opt_labels
            c_emb, o_emb = self._encode_decide_batch(
                [(req.state, req.question, req.kind, options, req.domain)]
            )[0]
            out = self.decide_head(c_emb, o_emb)
            probs_t = out["probs"][0].detach().cpu()
        dist = [round(float(p), 6) for p in probs_t.tolist()]

        best_idx = int(torch.argmax(probs_t).item())
        answer = options[best_idx]
        sorted_p = sorted((float(p) for p in probs_t.tolist()), reverse=True)
        conf = sorted_p[0]
        margin = sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0)

        exp_score: float | None = None
        if req.kind == "score":
            vals = []
            for idx, opt in enumerate(options):
                try:
                    vals.append(float(opt))
                except ValueError:
                    vals.append(float(idx))
            exp_score = round(sum(p * v for p, v in zip(dist, vals)), 4)

        return DecideResponse(
            model=req.model,
            kind=req.kind,
            answer=answer,
            probs={opt: round(p, 4) for opt, p in zip(options, dist)},
            distribution=[round(p, 4) for p in dist],
            confidence=round(conf, 4),
            margin=round(margin, 4),
            expected_score=exp_score,
            needs_review=conf < req.escalate_below,
            output_tokens=0,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict | None = None,
        weights_mode: Literal["auto", "full", "adapter_and_heads"] = "auto",
    ) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        resolved_mode = (
            "adapter_and_heads"
            if (weights_mode == "adapter_and_heads" or (weights_mode == "auto" and self.backbone_kind == "hf"))
            else "full"
        )
        head_prefixes = (
            "align_head.",
            "delta_head.",
            "span_ops_head.",
            "cluster_head.",
            "graph_head.",
            "extract_head.",
            "decide_head.",
        )
        if resolved_mode == "adapter_and_heads":
            trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
            state_to_save = {
                k: v.detach().cpu()
                for k, v in self.state_dict().items()
                if k.startswith(head_prefixes) or k in trainable_names or "lora_" in k
            }
        elif self.backbone_kind == "hf_encoder":
            state_to_save = {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.state_dict().items()
            }
        else:
            state_to_save = {k: v.detach().cpu() for k, v in self.state_dict().items()}

        meta = dict(metadata or {})
        if self.thresholds:
            meta.setdefault("thresholds", self.thresholds)

        payload = {
            "checkpoint_kind": resolved_mode,
            "config": {
                "backbone_kind": self.backbone_kind,
                "model_name": self.model_name,
                "hidden_size": self.hidden_size,
                "proj_dim": self.proj_dim,
                "vocab_size": getattr(self.tokenizer, "vocab_size", 8192),
            },
            "state_dict": state_to_save,
            "metadata": meta,
        }
        torch.save(payload, dest)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
        gradient_checkpointing: bool = False,
    ) -> "SystemOneModel":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        raw_cfg = payload["config"]
        allowed_keys = ("backbone_kind", "model_name", "hidden_size", "proj_dim", "vocab_size")
        cfg = {k: raw_cfg[k] for k in allowed_keys if k in raw_cfg}
        model = cls(**cfg, gradient_checkpointing=gradient_checkpointing)
        target_sd = model.state_dict()
        saved_state = {
            k: (v.to(target_sd[k].dtype) if k in target_sd else v)
            for k, v in payload["state_dict"].items()
        }
        ckpt_kind = payload.get("checkpoint_kind", "full")
        target_keys = set(target_sd.keys())
        missing_saved = set(saved_state.keys()) - target_keys
        if missing_saved:
            raise RuntimeError(f"Saved keys missing in target model: {sorted(missing_saved)[:5]}")
        res = model.load_state_dict(saved_state, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in checkpoint: {res.unexpected_keys[:5]}")
        if ckpt_kind == "full":
            non_optional_missing = [
                k for k in res.missing_keys if not (k.startswith("extract_head.") or k.startswith("decide_head."))
            ]
            if non_optional_missing:
                raise RuntimeError(f"Missing required weights in full checkpoint: {non_optional_missing[:5]}")
        meta = payload.get("metadata") or {}
        if isinstance(meta.get("thresholds"), dict):
            model.thresholds = {str(k): float(v) for k, v in meta["thresholds"].items()}
        model.eval()
        return model

    @classmethod
    def load_onnx_bundle(
        cls,
        bundle_dir: str | Path,
        threads: int = 2,
        vision_dir: str | Path | None = None,
        audio_dir: str | Path | None = None,
    ) -> "SystemOneModel":
        """Load FP16/INT8 ONNX backbone + calibrated heads + optional vision/audio plugins with zero `transformers` import."""
        bdir = Path(bundle_dir)
        payload = torch.load(bdir / "heads.pt", map_location="cpu", weights_only=True)
        cfg = payload["config"]
        onnx_file = bdir / "backbone.fp16.onnx"
        if not onnx_file.is_file():
            onnx_file = bdir / "backbone.int8.onnx"
        model = cls(
            backbone_kind="onnx_encoder",
            model_name=str(cfg.get("model_name", "ofa-core-150m")),
            hidden_size=int(cfg["hidden_size"]),
            proj_dim=int(cfg["proj_dim"]),
            onnx_path=onnx_file,
            tokenizer_dir=bdir / "tokenizer",
            onnx_threads=threads,
        )
        res = model.load_state_dict(payload["state_dict"], strict=False)
        head_missing = [k for k in res.missing_keys if not k.startswith("backbone.")]
        if head_missing:
            raise RuntimeError(f"Missing head weights in ONNX bundle: {head_missing[:5]}")
        meta = payload.get("metadata") or {}
        if isinstance(meta.get("thresholds"), dict):
            model.thresholds = {str(k): float(v) for k, v in meta["thresholds"].items()}
        if vision_dir is not None or audio_dir is not None:
            model.attach_multimodal(vision_dir=vision_dir, audio_dir=audio_dir, threads=threads)
        model.eval()
        return model

    def load_partial_weights(
        self,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, int]:
        """Warm-start matching LoRA & head weights from a prior checkpoint without failing on new/upgraded heads."""
        payload = torch.load(path, map_location=map_location, weights_only=True)
        saved_state: dict[str, torch.Tensor] = payload["state_dict"]
        target_state = self.state_dict()
        matched = {
            k: v
            for k, v in saved_state.items()
            if k in target_state and target_state[k].shape == v.shape
        }
        res = self.load_state_dict(matched, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"Unexpected keys during partial warm-start: {res.unexpected_keys[:5]}")
        stats = {"matched": len(matched), "skipped": len(saved_state) - len(matched)}
        print(f"Warm-started from {path}: matched={stats['matched']} keys, skipped={stats['skipped']} keys")
        return stats
