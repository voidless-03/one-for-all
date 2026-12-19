"""Multi-model System-One pipeline composer (/v1/pipe) with confidence-based escalation."""

from __future__ import annotations

import time
from typing import Any

from system_one.model import SystemOneModel
from system_one.schemas import (
    AlignRequest,
    ClusterRequest,
    DecideRequest,
    DeltaRequest,
    EmbedRequest,
    EscalationItem,
    ExtractRequest,
    GraphRequest,
    PipeRequest,
    PipeResponse,
    PipeStep,
    SpanOpsRequest,
    StepKind,
)


def _lookup_ref(ref: str, results: dict[str, dict[str, Any]]) -> Any:
    """Resolve '$steps.<step_id>.<field>.<nested>' against prior step results."""
    parts = ref[len("$steps."):].split(".")
    cur: Any = results[parts[0]]
    for part in parts[1:]:
        if isinstance(cur, dict):
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            cur = cur[int(part)]
        else:
            raise KeyError(f"Cannot resolve reference {ref!r} at {part!r}")
    return cur


def _resolve_params(obj: Any, results: dict[str, dict[str, Any]]) -> Any:
    if isinstance(obj, str) and obj.startswith("$steps."):
        return _lookup_ref(obj, results)
    if isinstance(obj, list):
        return [_resolve_params(x, results) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve_params(v, results) for k, v in obj.items()}
    return obj


def _collect_escalations(step: PipeStep, out: dict[str, Any]) -> list[EscalationItem]:
    if step.escalate_below is None:
        return []
    thr = step.escalate_below
    items: list[EscalationItem] = []

    if step.kind == "align":
        for m in out.get("matches", []):
            if m["p"] < thr:
                items.append(
                    EscalationItem(
                        step_id=step.id,
                        kind="align",
                        confidence=m["p"],
                        reason=f"align match ({m['left']} -> {m['right']}) below {thr}",
                        payload=m,
                    )
                )
    elif step.kind == "delta":
        for d in out.get("deltas", []):
            if d["label"] != "unchanged" and d["p"] < thr:
                items.append(
                    EscalationItem(
                        step_id=step.id,
                        kind="delta",
                        confidence=d["p"],
                        reason=f"delta {d['label']} below {thr}",
                        payload=d,
                    )
                )
    elif step.kind == "span_ops":
        for op in out.get("ops", []):
            if op["op"] != "KEEP" and op["p"] < thr:
                items.append(
                    EscalationItem(
                        step_id=step.id,
                        kind="span_ops",
                        confidence=op["p"],
                        reason=f"span op {op['op']} below {thr}",
                        payload=op,
                    )
                )
    elif step.kind == "cluster":
        for c in out.get("clusters", []):
            if c["cohesion"] < thr:
                items.append(
                    EscalationItem(
                        step_id=step.id,
                        kind="cluster",
                        confidence=c["cohesion"],
                        reason=f"cluster {c['cluster_id']} cohesion below {thr}",
                        payload=c,
                    )
                )
    elif step.kind == "graph":
        for e in out.get("edges", []):
            if e["p"] < thr:
                items.append(
                    EscalationItem(
                        step_id=step.id,
                        kind="graph",
                        confidence=e["p"],
                        reason=f"graph edge {e['source']}->{e['target']} below {thr}",
                        payload=e,
                    )
                )
    elif step.kind == "extract":
        for fname, ans in (out.get("answers") or {}).items():
            if ans.get("confidence", 1.0) < thr:
                items.append(
                    EscalationItem(
                        step_id=step.id,
                        kind="extract",
                        confidence=ans["confidence"],
                        reason=f"extract field {fname} confidence below {thr}",
                        payload={"field": fname, **ans},
                    )
                )
    elif step.kind == "decide":
        conf = float(out.get("confidence", 1.0))
        if conf < thr:
            items.append(
                EscalationItem(
                    step_id=step.id,
                    kind="decide",
                    confidence=conf,
                    reason=f"decide confidence below {thr}",
                    payload=out,
                )
            )
    return items


class PipelineRunner:
    """Executes chained System-One primitives in deterministic order with zero LLM calls."""

    def __init__(self, model: SystemOneModel):
        self.model = model

    def _dispatch(self, kind: StepKind, params: dict[str, Any]) -> dict[str, Any]:
        if kind == "align":
            return self.model.run_align(AlignRequest(**params)).model_dump()
        if kind == "delta":
            return self.model.run_delta(DeltaRequest(**params)).model_dump()
        if kind == "span_ops":
            return self.model.run_span_ops(SpanOpsRequest(**params)).model_dump()
        if kind == "cluster":
            return self.model.run_cluster(ClusterRequest(**params)).model_dump()
        if kind == "graph":
            return self.model.run_graph(GraphRequest(**params)).model_dump()
        if kind == "extract":
            return self.model.run_extract(ExtractRequest(**params)).model_dump()
        if kind == "decide":
            return self.model.run_decide(DecideRequest(**params)).model_dump()
        if kind == "embed":
            return self.model.run_embed(EmbedRequest(**params)).model_dump()
        raise ValueError(f"Unsupported step kind: {kind}")

    def run(self, req: PipeRequest) -> PipeResponse:
        t0 = time.perf_counter()
        results: dict[str, dict[str, Any]] = {}
        escalations: list[EscalationItem] = []

        for step in req.steps:
            resolved = _resolve_params(step.params, results)
            out = self._dispatch(step.kind, resolved)
            results[step.id] = out
            escalations.extend(_collect_escalations(step, out))

        return PipeResponse(
            results=results,
            escalations=escalations,
            llm_calls_avoided=len(req.steps),
            llm_escalations_needed=len(escalations),
            total_output_tokens=0,
            total_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
