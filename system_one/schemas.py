"""Strict Pydantic v2 schemas for all 5 System-One primitives and /v1/pipe composer."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# 0. Shared Multimodal Input & Embedding Schemas
# ---------------------------------------------------------------------------

ModalityType = Literal["text", "image", "audio", "video"]


class MediaItem(BaseModel):
    """Unified multimodal input item for text, image, audio, or video."""

    type: ModalityType = Field(default="text")
    text: str | None = Field(default=None, description="Text content when type='text'.")
    data: str | None = Field(
        default=None,
        description="Base64 / data URI / local path for image, audio WAV/compressed, or animated video file.",
    )
    frames: list[str] | None = Field(
        default=None,
        description="Optional list of image frames (base64 / data URI / path) when type='video'.",
    )
    sample_rate: int | None = Field(default=None, description="Optional override sample rate for audio.")

    @model_validator(mode="after")
    def _validate_payload(self) -> "MediaItem":
        if self.type == "text":
            if self.text is None:
                raise ValueError("MediaItem(type='text') requires `text`")
        elif self.type in ("image", "audio"):
            if not self.data:
                raise ValueError(f"MediaItem(type={self.type!r}) requires `data`")
        elif self.type == "video":
            if not self.frames and not self.data:
                raise ValueError("MediaItem(type='video') requires `frames` or `data`")
        return self


ItemInput = str | MediaItem


class EmbedRequest(BaseModel):
    model: str = Field(default="ofa-embed")
    items: list[ItemInput] = Field(..., min_length=1, max_length=256)
    normalize: bool = Field(default=True)


class EmbedResponse(BaseModel):
    model: str
    dim: int
    embeddings: list[list[float]]
    modalities: list[ModalityType]
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 1. ALIGN (/v1/align) — Set-to-Set Matching ("SQL JOIN for AI")
# ---------------------------------------------------------------------------

AlignMode = Literal["one_to_one", "many_to_one", "one_to_many"]
AlignRelation = Literal["exact", "partial", "fx_match", "split_match", "conflict"]


class AlignRequest(BaseModel):
    model: str = Field(default="ofa-align", description="Model/head identifier.")
    mode: AlignMode = Field(default="one_to_one", description="Global matching constraint.")
    left: list[ItemInput] = Field(..., min_length=1, max_length=256, description="Left-hand items.")
    right: list[ItemInput] = Field(..., min_length=1, max_length=256, description="Right-hand items.")
    context: str | None = Field(default=None, description="Optional domain hint (e.g. 'bank_receipts', 'csv_schema', '3d_bones').")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Minimum calibrated probability to emit a match.")
    escalate_below: float = Field(default=0.80, ge=0.0, le=1.0, description="Flag matches below this confidence for review or LLM escalation.")
    return_matrix: bool = Field(default=False, description="Include full MxN calibrated probability matrix.")


class AlignMatch(BaseModel):
    left: int
    right: int
    p: float = Field(..., ge=0.0, le=1.0)
    relation: AlignRelation = "exact"
    relation_p: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_review: bool = False


class UnmatchedItem(BaseModel):
    index: int
    p: float = Field(..., ge=0.0, le=1.0)


class AlignResponse(BaseModel):
    model: str
    mode: AlignMode
    matches: list[AlignMatch]
    unmatched_left: list[UnmatchedItem]
    unmatched_right: list[UnmatchedItem]
    matrix: list[list[float]] | None = None
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 2. DELTA (/v1/delta) — Semantic Diff & Contradiction Detection
# ---------------------------------------------------------------------------

DeltaLabel = Literal["unchanged", "added", "removed", "modified", "contradicts", "weakened"]


class DeltaRequest(BaseModel):
    model: str = Field(default="ofa-delta")
    before: list[ItemInput] = Field(..., min_length=1, max_length=256, description="Clauses, lines, images, or frames in the original state.")
    after: list[ItemInput] = Field(..., min_length=1, max_length=256, description="Clauses, lines, images, or frames in the updated state.")
    context: str | None = Field(default=None, description="Optional domain hint (e.g. 'contract', 'policy', 'api_spec').")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class DeltaItem(BaseModel):
    before_index: int | None = None
    after_index: int | None = None
    label: DeltaLabel
    p: float = Field(..., ge=0.0, le=1.0)
    severity: float = Field(..., ge=0.0, le=1.0)


class DeltaResponse(BaseModel):
    model: str
    has_material_change: bool
    material_change_p: float = Field(..., ge=0.0, le=1.0)
    deltas: list[DeltaItem]
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 3. SPAN-OPS (/v1/span-ops) — Surgical Zero-Hallucination Redact & Sanitize
# ---------------------------------------------------------------------------

SpanOpType = Literal["KEEP", "REDACT_PII", "STRIP_INJECTION", "DELETE_BOILERPLATE", "SPLIT_CHUNK", "FLAG_POLICY"]


class SpanOpsRequest(BaseModel):
    model: str = Field(default="ofa-span")
    text: str = Field(..., min_length=1, max_length=100_000)
    allowed_ops: list[SpanOpType] = Field(
        default_factory=lambda: ["REDACT_PII", "STRIP_INJECTION", "DELETE_BOILERPLATE", "SPLIT_CHUNK", "FLAG_POLICY"]
    )
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    apply_patch: bool = Field(default=True, description="Deterministically apply non-KEEP ops to return sanitized_text.")
    redaction_mask: str = Field(default="[REDACTED]")


class SpanOp(BaseModel):
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)
    op: SpanOpType
    p: float = Field(..., ge=0.0, le=1.0)
    snippet: str


class SpanOpsResponse(BaseModel):
    model: str
    ops: list[SpanOp]
    sanitized_text: str | None = None
    chunks: list[str] | None = None
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 4. CLUSTER (/v1/cluster) — Cross-Item Grouping & Deduplication
# ---------------------------------------------------------------------------

class ClusterRequest(BaseModel):
    model: str = Field(default="ofa-cluster")
    items: list[ItemInput] = Field(..., min_length=1, max_length=256)
    context: str | None = None
    threshold: float = Field(default=0.6, ge=0.0, le=1.0)


class ClusterGroup(BaseModel):
    cluster_id: int
    representative: int
    members: list[int]
    cohesion: float = Field(..., ge=0.0, le=1.0)


class ClusterResponse(BaseModel):
    model: str
    clusters: list[ClusterGroup]
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 5. GRAPH (/v1/graph) — Directed Causal / Dependency / Contradiction DAG
# ---------------------------------------------------------------------------

GraphRelation = Literal["before", "causes", "blocks", "contradicts"]


class GraphRequest(BaseModel):
    model: str = Field(default="ofa-graph")
    items: list[ItemInput] = Field(..., min_length=2, max_length=128)
    relations: list[GraphRelation] = Field(default_factory=lambda: ["before", "causes", "blocks", "contradicts"])
    threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    enforce_dag: bool = Field(default=True, description="Break lowest-confidence cycles on ordering edges and return topological_order.")


class GraphEdge(BaseModel):
    source: int
    target: int
    relation: GraphRelation
    p: float = Field(..., ge=0.0, le=1.0)


class GraphResponse(BaseModel):
    model: str
    edges: list[GraphEdge]
    topological_order: list[int] | None = None
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 6. EXTRACT (/v1/extract) — Tact Extract: Nullable Spans, Numbers & Quantiles
# ---------------------------------------------------------------------------

ExtractKind = Literal["text", "number", "list", "estimate"]


class ExtractFieldSpec(BaseModel):
    kind: ExtractKind = Field(default="text")
    instructions: str = Field(default="", max_length=512)
    min_val: float | None = Field(default=None, description="Lower bound for `estimate` distributions.")
    max_val: float | None = Field(default=None, description="Upper bound for `estimate` distributions.")
    unit: str | None = Field(default=None)


class ExtractRequest(BaseModel):
    model: str = Field(default="ofa-extract")
    state: str = Field(..., min_length=1, max_length=32_000)
    schema_fields: dict[str, ExtractFieldSpec] = Field(..., alias="schema", min_length=1, max_length=32)
    null_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    model_config = {"populate_by_name": True}


class ExtractFieldResult(BaseModel):
    kind: ExtractKind
    value: Any = None
    p_null: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    mean: float | None = None
    median: float | None = None
    p10: float | None = None
    p90: float | None = None


class ExtractResponse(BaseModel):
    model: str
    answers: dict[str, ExtractFieldResult]
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 7. DECIDE (/v1/decide) — Tact Decide: Calibrated Yes/No, Choice & Score
# ---------------------------------------------------------------------------

DecideKind = Literal["noul", "choice", "score"]


class DecideRequest(BaseModel):
    model: str = Field(default="ofa-decide")
    state: str = Field(default="", max_length=32_000)
    media: MediaItem | None = Field(default=None, description="Optional image, audio, or video item to decide over.")
    question: str = Field(..., min_length=1, max_length=2_048)
    kind: DecideKind = Field(default="choice")
    options: list[ItemInput] | None = Field(default=None, max_length=64)
    domain: str | None = Field(default=None)
    escalate_below: float = Field(default=0.70, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _resolve_options(self) -> "DecideRequest":
        if not self.state.strip() and self.media is None:
            raise ValueError("DecideRequest requires non-empty `state` or `media`")
        if not self.options:
            if self.kind == "noul":
                self.options = ["false", "true"]
            elif self.kind == "score":
                self.options = ["0", "1", "2", "3", "4", "5"]
            else:
                raise ValueError("options must contain at least 2 items for kind='choice'")
        if len(self.options) < 2:
            raise ValueError("options must contain at least 2 items")
        return self


class DecideResponse(BaseModel):
    model: str
    kind: DecideKind
    answer: str
    probs: dict[str, float]
    distribution: list[float]
    confidence: float = Field(..., ge=0.0, le=1.0)
    margin: float = Field(..., ge=0.0, le=1.0)
    expected_score: float | None = None
    needs_review: bool = False
    output_tokens: int = 0
    latency_ms: float


# ---------------------------------------------------------------------------
# 8. PIPE (/v1/pipe) — Multi-Model Tact / System-One Composer + Escalation
# ---------------------------------------------------------------------------

StepKind = Literal["span_ops", "align", "delta", "cluster", "graph", "extract", "decide", "embed"]


class PipeStep(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    kind: StepKind
    params: dict[str, Any] = Field(default_factory=dict)
    escalate_below: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Items with confidence below this threshold are collected into escalations[] for optional System-2 LLM fallback.",
    )


class PipeRequest(BaseModel):
    steps: list[PipeStep] = Field(..., min_length=1, max_length=16)


class EscalationItem(BaseModel):
    step_id: str
    kind: StepKind
    confidence: float
    reason: str
    payload: dict[str, Any]


class PipeResponse(BaseModel):
    results: dict[str, Any]
    escalations: list[EscalationItem]
    llm_calls_avoided: int
    llm_escalations_needed: int
    total_output_tokens: int = 0
    total_latency_ms: float
