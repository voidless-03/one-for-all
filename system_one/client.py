"""Python SDK for One For All (OFA) — remote HTTP client (`OFAClient`) & in-process engine (`LocalOFA`)."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Sequence

import httpx

from system_one.schemas import (
    AlignRequest,
    ClusterRequest,
    DecideRequest,
    DeltaRequest,
    EmbedRequest,
    ExtractRequest,
    GraphRequest,
    PipeRequest,
    SpanOpsRequest,
)


def _to_data_uri(src: str | Path | bytes, default_mime: str) -> str:
    if isinstance(src, str) and src.startswith("data:"):
        return src
    if isinstance(src, (bytes, bytearray)):
        b64 = base64.b64encode(bytes(src)).decode("ascii")
        return f"data:{default_mime};base64,{b64}"
    p = Path(src)
    if p.is_file():
        mime, _ = mimetypes.guess_type(str(p))
        mime = mime or default_mime
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    # Assume caller passed raw base64 string
    return f"data:{default_mime};base64,{src}"


def encode_image(src: str | Path | bytes, mime: str = "image/png") -> dict[str, Any]:
    """Encode an image path/bytes/base64/data URI into a `MediaItem` dict."""
    return {"type": "image", "data": _to_data_uri(src, mime)}


def encode_audio(src: str | Path | bytes, mime: str = "audio/wav", sample_rate: int | None = None) -> dict[str, Any]:
    """Encode an audio path/bytes/base64/data URI into a `MediaItem` dict."""
    out: dict[str, Any] = {"type": "audio", "data": _to_data_uri(src, mime)}
    if sample_rate is not None:
        out["sample_rate"] = int(sample_rate)
    return out


def encode_video(
    frames_or_path: str | Path | bytes | Sequence[str | Path | bytes],
    mime: str = "video/mp4",
) -> dict[str, Any]:
    """Encode a list of frame images or a video file/GIF/bytes into a `MediaItem` dict."""
    if isinstance(frames_or_path, (str, Path, bytes, bytearray)):
        return {"type": "video", "data": _to_data_uri(frames_or_path, mime)}
    return {"type": "video", "frames": [_to_data_uri(f, "image/png") for f in frames_or_path]}


class OFAClient:
    """Synchronous HTTP client for any One For All FastAPI server (`output_tokens = 0`)."""

    encode_image = staticmethod(encode_image)
    encode_audio = staticmethod(encode_audio)
    encode_video = staticmethod(encode_video)

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8090",
        timeout: float = 30.0,
        api_key: str | None = None,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client if client is not None else httpx.Client(base_url=self.base_url, timeout=timeout, headers=headers)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "OFAClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get(self, path: str) -> dict[str, Any]:
        r = self._client.get(path)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._client.post(path, json=payload)
        r.raise_for_status()
        return r.json()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def decide(
        self,
        question: str,
        *,
        state: str = "",
        media: dict[str, Any] | None = None,
        kind: str = "choice",
        options: list[Any] | None = None,
        domain: str | None = None,
        escalate_below: float = 0.70,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state": state,
            "question": question,
            "kind": kind,
            "escalate_below": escalate_below,
        }
        if media is not None:
            payload["media"] = media
        if options is not None:
            payload["options"] = options
        if domain is not None:
            payload["domain"] = domain
        return self._post("/v1/decide", payload)

    def extract(
        self,
        state: str,
        schema: dict[str, Any],
        *,
        null_threshold: float = 0.5,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/extract",
            {"state": state, "schema": schema, "null_threshold": null_threshold},
        )

    def span_ops(
        self,
        text: str,
        *,
        allowed_ops: list[str] | None = None,
        threshold: float = 0.5,
        apply_patch: bool = True,
        redaction_mask: str = "[REDACTED]",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "threshold": threshold,
            "apply_patch": apply_patch,
            "redaction_mask": redaction_mask,
        }
        if allowed_ops is not None:
            payload["allowed_ops"] = allowed_ops
        return self._post("/v1/span-ops", payload)

    def align(
        self,
        left: list[Any],
        right: list[Any],
        *,
        mode: str = "one_to_one",
        context: str | None = None,
        threshold: float = 0.5,
        escalate_below: float = 0.80,
        return_matrix: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "left": left,
            "right": right,
            "mode": mode,
            "threshold": threshold,
            "escalate_below": escalate_below,
            "return_matrix": return_matrix,
        }
        if context is not None:
            payload["context"] = context
        return self._post("/v1/align", payload)

    def delta(
        self,
        before: list[Any],
        after: list[Any],
        *,
        context: str | None = None,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"before": before, "after": after, "threshold": threshold}
        if context is not None:
            payload["context"] = context
        return self._post("/v1/delta", payload)

    def cluster(
        self,
        items: list[Any],
        *,
        context: str | None = None,
        threshold: float = 0.6,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"items": items, "threshold": threshold}
        if context is not None:
            payload["context"] = context
        return self._post("/v1/cluster", payload)

    def graph(
        self,
        items: list[Any],
        *,
        relations: list[str] | None = None,
        threshold: float = 0.55,
        enforce_dag: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"items": items, "threshold": threshold, "enforce_dag": enforce_dag}
        if relations is not None:
            payload["relations"] = relations
        return self._post("/v1/graph", payload)

    def embed(self, items: list[Any], *, normalize: bool = True) -> dict[str, Any]:
        return self._post("/v1/embed", {"items": items, "normalize": normalize})

    def pipe(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/v1/pipe", {"steps": steps})


class LocalOFA:
    """In-process zero-network wrapper matching `OFAClient` using local ONNX bundles or a `SystemOneModel`."""

    encode_image = staticmethod(encode_image)
    encode_audio = staticmethod(encode_audio)
    encode_video = staticmethod(encode_video)

    def __init__(self, model: Any):
        self.model = model

    @classmethod
    def from_bundles(
        cls,
        core_dir: str | Path,
        *,
        vision_dir: str | Path | None = None,
        audio_dir: str | Path | None = None,
        threads: int = 2,
    ) -> "LocalOFA":
        from system_one.model import SystemOneModel

        core_p = Path(core_dir)
        if vision_dir is None and (core_p.parent / "ofa-vision" / "vision_encoder.fp16.onnx").is_file():
            vision_dir = core_p.parent / "ofa-vision"
        if audio_dir is None and (core_p.parent / "ofa-audio" / "audio_encoder.fp16.onnx").is_file():
            audio_dir = core_p.parent / "ofa-audio"
        m = SystemOneModel.load_onnx_bundle(core_p, threads=threads, vision_dir=vision_dir, audio_dir=audio_dir)
        return cls(m)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "brand": "one-for-all",
            "backbone": self.model.backbone_kind,
            "model_name": self.model.model_name,
            "hidden_size": self.model.hidden_size,
            "modalities": self.model.active_modalities(),
            "heads": ["decide", "extract", "align", "delta", "span_ops", "cluster", "graph", "embed"],
            "output_tokens": 0,
        }

    def decide(
        self,
        question: str,
        *,
        state: str = "",
        media: dict[str, Any] | None = None,
        kind: str = "choice",
        options: list[Any] | None = None,
        domain: str | None = None,
        escalate_below: float = 0.70,
    ) -> dict[str, Any]:
        req = DecideRequest(
            state=state,
            media=media,
            question=question,
            kind=kind,
            options=options,
            domain=domain,
            escalate_below=escalate_below,
        )
        return self.model.run_decide(req).model_dump()

    def extract(self, state: str, schema: dict[str, Any], *, null_threshold: float = 0.5) -> dict[str, Any]:
        return self.model.run_extract(ExtractRequest(state=state, schema=schema, null_threshold=null_threshold)).model_dump()

    def span_ops(
        self,
        text: str,
        *,
        allowed_ops: list[str] | None = None,
        threshold: float = 0.5,
        apply_patch: bool = True,
        redaction_mask: str = "[REDACTED]",
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {"text": text, "threshold": threshold, "apply_patch": apply_patch, "redaction_mask": redaction_mask}
        if allowed_ops is not None:
            kw["allowed_ops"] = allowed_ops
        return self.model.run_span_ops(SpanOpsRequest(**kw)).model_dump()

    def align(
        self,
        left: list[Any],
        right: list[Any],
        *,
        mode: str = "one_to_one",
        context: str | None = None,
        threshold: float = 0.5,
        escalate_below: float = 0.80,
        return_matrix: bool = False,
    ) -> dict[str, Any]:
        return self.model.run_align(
            AlignRequest(
                left=left,
                right=right,
                mode=mode,
                context=context,
                threshold=threshold,
                escalate_below=escalate_below,
                return_matrix=return_matrix,
            )
        ).model_dump()

    def delta(
        self,
        before: list[Any],
        after: list[Any],
        *,
        context: str | None = None,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        return self.model.run_delta(DeltaRequest(before=before, after=after, context=context, threshold=threshold)).model_dump()

    def cluster(self, items: list[Any], *, context: str | None = None, threshold: float = 0.6) -> dict[str, Any]:
        return self.model.run_cluster(ClusterRequest(items=items, context=context, threshold=threshold)).model_dump()

    def graph(
        self,
        items: list[Any],
        *,
        relations: list[str] | None = None,
        threshold: float = 0.55,
        enforce_dag: bool = True,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {"items": items, "threshold": threshold, "enforce_dag": enforce_dag}
        if relations is not None:
            kw["relations"] = relations
        return self.model.run_graph(GraphRequest(**kw)).model_dump()

    def embed(self, items: list[Any], *, normalize: bool = True) -> dict[str, Any]:
        return self.model.run_embed(EmbedRequest(items=items, normalize=normalize)).model_dump()

    def pipe(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        from system_one.pipeline import PipelineRunner

        return PipelineRunner(self.model).run(PipeRequest(steps=steps)).model_dump()
