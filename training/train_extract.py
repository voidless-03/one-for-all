"""Train Tact Extract (`ettin-encoder-68m` + ExtractHead), export INT8 ONNX, and evaluate."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.encoding import pack_extract_batch
from system_one.heads import (
    decode_bio_spans,
    decode_log_norm,
    encode_log_norm,
    extract_estimate_loss,
    extract_span_loss,
)
from system_one.model import SystemOneModel


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_bio_targets(
    offsets_batch: list[list[tuple[int, int]]],
    attn_mask: torch.Tensor,
    state_starts: list[int],
    rows: list[dict],
    device: torch.device,
) -> torch.Tensor:
    """Align ground-truth character spans onto state tokens (`0=O, 1=B-VAL, 2=I-VAL`, `-100=query/pad`)."""
    bsz, seq_len = attn_mask.shape
    targets = torch.full((bsz, seq_len), -100, dtype=torch.long, device=device)
    for b, row in enumerate(rows):
        if row["kind"] == "estimate":
            continue
        spans = row.get("spans") or []
        st_idx = state_starts[b]
        active_span = -1
        for t in range(st_idx, seq_len):
            if int(attn_mask[b, t].item()) == 0:
                continue
            cs, ce = offsets_batch[b][t]
            if ce <= cs:
                continue
            lbl = 0
            hit = -1
            for si, (ss, se) in enumerate(spans):
                if cs < se and ce > ss:
                    hit = si
                    lbl = 1 if active_span != si else 2
                    break
            active_span = hit
            targets[b, t] = lbl
    return targets


def _compute_batch_loss(model: SystemOneModel, batch: list[dict], use_bf16: bool) -> torch.Tensor:
    queries = [(r["field_name"], r["kind"], r.get("instructions", ""), r["state"]) for r in batch]
    out, offsets, attn, st_starts = model.forward_extract_batch(queries, use_bf16=use_bf16)
    dev = out["p_null"].device

    est_mask = torch.tensor([r["kind"] == "estimate" for r in batch], dtype=torch.bool, device=dev)
    span_mask = ~est_mask

    total_loss = out["p_null"].sum() * 0.0
    if bool(est_mask.any()):
        tgt_q = torch.tensor(
            [
                [
                    encode_log_norm(r.get("p10", 1.0), r.get("min_val") or 0.05, r.get("max_val") or 30.0) if r["kind"] == "estimate" else 0.0,
                    encode_log_norm(r.get("median", 1.0), r.get("min_val") or 0.05, r.get("max_val") or 30.0) if r["kind"] == "estimate" else 0.0,
                    encode_log_norm(r.get("p90", 1.0), r.get("min_val") or 0.05, r.get("max_val") or 30.0) if r["kind"] == "estimate" else 0.0,
                ]
                for r in batch
            ],
            dtype=torch.float32,
            device=dev,
        )
        tgt_m = torch.tensor(
            [
                encode_log_norm(r.get("mean", 1.0), r.get("min_val") or 0.05, r.get("max_val") or 30.0) if r["kind"] == "estimate" else 0.0
                for r in batch
            ],
            dtype=torch.float32,
            device=dev,
        )
        total_loss = total_loss + 8.0 * extract_estimate_loss(out["quantiles"], out["mean_norm"], tgt_q, tgt_m, mask=est_mask)

    if bool(span_mask.any()):
        tgt_null = torch.tensor([1.0 if r.get("is_null") else 0.0 for r in batch], dtype=torch.float32, device=dev)
        tgt_bio = build_bio_targets(offsets, attn, st_starts, batch, dev)
        total_loss = total_loss + extract_span_loss(out["p_null"], out["bio_probs"], tgt_null, tgt_bio, mask=span_mask)

    return total_loss


def _tok_f1_str(pred: str, gold: str) -> float:
    p_toks = pred.lower().split()
    g_toks = gold.lower().split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = 0
    g_counts: dict[str, int] = {}
    for t in g_toks:
        g_counts[t] = g_counts.get(t, 0) + 1
    for t in p_toks:
        if g_counts.get(t, 0) > 0:
            common += 1
            g_counts[t] -= 1
    if common == 0:
        return 0.0
    p = common / len(p_toks)
    r = common / len(g_toks)
    return 2 * p * r / (p + r)


def evaluate_extract(model: SystemOneModel, rows: list[dict], batch_size: int = 32, use_bf16: bool = False) -> dict:
    model.eval()
    est_log_errs: list[float] = []
    est_rel_errs: list[float] = []
    est_in_band: list[int] = []
    clairic_log_errs: list[float] = []
    clairic_in_band: list[int] = []

    null_correct = 0
    null_total = 0
    span_exact = 0
    span_f1s: list[float] = []
    span_total = 0

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            queries = [(r["field_name"], r["kind"], r.get("instructions", ""), r["state"]) for r in batch]
            out, offsets, _, _ = model.forward_extract_batch(queries, use_bf16=use_bf16)
            for idx, r in enumerate(batch):
                if r["kind"] == "estimate":
                    lo = r.get("min_val") or 0.05
                    hi = r.get("max_val") or 30.0
                    q10_u, q50_u, q90_u = [float(x) for x in out["quantiles"][idx].detach().cpu().tolist()]
                    p10 = decode_log_norm(q10_u, lo, hi)
                    med = decode_log_norm(q50_u, lo, hi)
                    p90 = decode_log_norm(q90_u, lo, hi)
                    gold_med = float(r["median"])
                    log_err = abs(math.log1p(med) - math.log1p(gold_med))
                    rel_err = abs(med - gold_med) / max(gold_med, 0.05)
                    in_band = 1 if (p10 <= gold_med <= p90) else 0
                    est_log_errs.append(log_err)
                    est_rel_errs.append(rel_err)
                    est_in_band.append(in_band)
                    if r.get("source") == "clairic_log":
                        clairic_log_errs.append(log_err)
                        clairic_in_band.append(in_band)
                else:
                    p_null = float(out["p_null"][idx].item())
                    pred_null = p_null >= 0.5
                    gold_null = bool(r.get("is_null"))
                    null_total += 1
                    if pred_null == gold_null:
                        null_correct += 1
                    span_total += 1
                    if pred_null and gold_null:
                        span_exact += 1
                        span_f1s.append(1.0)
                    elif not pred_null and not gold_null:
                        spans = decode_bio_spans(r["state"], offsets[idx], out["bio_probs"][idx].detach().cpu())
                        gold_str = str(r.get("value_str") or "").strip()
                        if r["kind"] == "number":
                            m = re.search(r"-?\d+(?:\.\d+)?", spans[0][0].replace(",", "")) if spans else None
                            pred_v = m.group(0) if m else ""
                            if pred_v == gold_str:
                                span_exact += 1
                            span_f1s.append(1.0 if pred_v == gold_str else 0.0)
                        elif r["kind"] == "list":
                            pred_list = [s.lower() for s, _ in spans]
                            gold_list = [x.strip().lower() for x in gold_str.split(",") if x.strip()]
                            if pred_list == gold_list:
                                span_exact += 1
                            span_f1s.append(_tok_f1_str(" ".join(pred_list), " ".join(gold_list)))
                        else:
                            pred_s = spans[0][0].strip() if spans else ""
                            if pred_s.lower() == gold_str.lower():
                                span_exact += 1
                            span_f1s.append(_tok_f1_str(pred_s, gold_str))
                    else:
                        span_f1s.append(0.0)

    log_mae = sum(est_log_errs) / max(1, len(est_log_errs))
    band_cov = sum(est_in_band) / max(1, len(est_in_band))
    null_acc = null_correct / max(1, null_total)
    span_acc = span_exact / max(1, span_total)
    span_tok_f1 = sum(span_f1s) / max(1, len(span_f1s))
    score = 0.5 * max(0.0, 1.0 - log_mae) + 0.5 * max(span_acc, span_tok_f1)
    return {
        "score": score,
        "estimate_n": len(est_log_errs),
        "estimate_log_mae": log_mae,
        "estimate_median_rel_err": float(np.median(est_rel_errs)) if est_rel_errs else 0.0,
        "estimate_p10_p90_coverage": band_cov,
        "clairic_n": len(clairic_log_errs),
        "clairic_log_mae": sum(clairic_log_errs) / max(1, len(clairic_log_errs)) if clairic_log_errs else None,
        "clairic_p10_p90_coverage": sum(clairic_in_band) / max(1, len(clairic_in_band)) if clairic_in_band else None,
        "span_n": span_total,
        "null_acc": null_acc,
        "span_exact_acc": span_acc,
        "span_token_f1": span_tok_f1,
    }


class _ExtractOnnxModule(nn.Module):
    def __init__(self, backbone: nn.Module, extract_head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.extract_head = extract_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.backbone(input_ids, attention_mask)
        out = self.extract_head(hidden, attention_mask=attention_mask)
        return out["p_null"], out["quantiles"], out["mean_norm"], out["bio_probs"]


def export_extract_onnx(model: SystemOneModel, out_dir: Path, test_rows: list[dict]) -> dict:
    """Export CPU model to dynamic-INT8 ONNX and measure single-request CPU latency."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cpu_model = SystemOneModel.load_checkpoint(out_dir / "best.pt", map_location="cpu").to("cpu")
    cpu_model.eval()
    wrapper = _ExtractOnnxModule(cpu_model.backbone, cpu_model.extract_head).eval()

    sample_packed = pack_extract_batch(
        cpu_model.tokenizer,
        [("height_meters", "estimate", "Estimate height", "rusty wooden treasure chest")],
        max_tokens=128,
        device=torch.device("cpu"),
    )
    fp32_onnx = out_dir / "model.fp32.onnx"
    int8_onnx = out_dir / "model.int8.onnx"
    torch.onnx.export(
        wrapper,
        (sample_packed.input_ids, sample_packed.attention_mask),
        str(fp32_onnx),
        input_names=["input_ids", "attention_mask"],
        output_names=["p_null", "quantiles", "mean_norm", "bio_probs"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "p_null": {0: "batch"},
            "quantiles": {0: "batch"},
            "mean_norm": {0: "batch"},
            "bio_probs": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp32_onnx),
        str(int8_onnx),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
    )
    fp32_onnx.unlink(missing_ok=True)
    if hasattr(cpu_model.tokenizer, "tok"):
        cpu_model.tokenizer.tok.save_pretrained(str(out_dir / "tokenizer"))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    lats: list[float] = []
    for r in test_rows[:50]:
        pk = pack_extract_batch(
            cpu_model.tokenizer,
            [(r["field_name"], r["kind"], r.get("instructions", ""), r["state"])],
            max_tokens=256,
            device=torch.device("cpu"),
        )
        t0 = time.perf_counter()
        sess.run(None, {"input_ids": pk.input_ids.numpy(), "attention_mask": pk.attention_mask.numpy()})
        lats.append((time.perf_counter() - t0) * 1000)

    size_mb = round(int8_onnx.stat().st_size / 1e6, 2)
    return {
        "int8_onnx_mb": size_mb,
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        "cpu_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tact Extract (Clairic replacement) model.")
    ap.add_argument("--backbone", choices=["tiny", "hf_encoder"], default="hf_encoder")
    ap.add_argument("--base-model", default="jhu-clsp/ettin-encoder-68m")
    ap.add_argument("--data-dir", default="data/tact-extract")
    ap.add_argument("--out-dir", default="checkpoints/tact-extract-68m")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    test_rows = load_jsonl(data_dir / "test.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() and args.backbone != "tiny" else "cpu")
    use_bf16 = args.bf16 or (args.backbone != "tiny" and device.type == "cuda")

    model = SystemOneModel(backbone_kind=args.backbone, model_name=args.base_model).to(device)
    params = list(model.backbone.parameters()) + list(model.extract_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)

    batches_per_ep = max(1, math.ceil(len(train_rows) / args.batch_size))
    total_steps = max(1, batches_per_ep * args.epochs)
    warmup = max(1, int(total_steps * args.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        rng = random.Random(args.seed + epoch)
        shuffled = list(train_rows)
        rng.shuffle(shuffled)

        total_loss = 0.0
        for step_start in range(0, len(shuffled), args.batch_size):
            batch = shuffled[step_start : step_start + args.batch_size]
            optimizer.zero_grad()
            loss = _compute_batch_loss(model, batch, use_bf16=use_bf16)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(batch)

        vm = evaluate_extract(model, val_rows, batch_size=args.batch_size, use_bf16=use_bf16)
        print(
            f"Epoch {epoch}/{args.epochs} ({time.perf_counter()-t0:.1f}s) | "
            f"loss={total_loss/max(1, len(shuffled)):.4f} | "
            f"val score={vm['score']:.3f} est_log_mae={vm['estimate_log_mae']:.3f} "
            f"p10_90={vm['estimate_p10_p90_coverage']:.3f} null_acc={vm['null_acc']:.3f} span_acc={vm['span_exact_acc']:.3f}"
        )
        if vm["score"] >= best_score:
            best_score = vm["score"]
            model.save_checkpoint(out_dir / "best.pt", metadata={"epoch": epoch, "val": vm})

    best_model = SystemOneModel.load_checkpoint(out_dir / "best.pt", map_location=device).to(device)
    test_metrics = evaluate_extract(best_model, test_rows, batch_size=args.batch_size, use_bf16=use_bf16)
    onnx_stats = {}
    if args.export_onnx:
        onnx_stats = export_extract_onnx(best_model, out_dir, test_rows)

    report = {
        "model": args.base_model if args.backbone != "tiny" else "tiny",
        "checkpoint": str(out_dir / "best.pt"),
        "output_tokens": 0,
        "test": test_metrics,
        "onnx": onnx_stats,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== Tact Extract Evaluation ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
