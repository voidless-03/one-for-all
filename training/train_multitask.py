"""Unified multi-task training for Tact / System-One (up to 7 heads: Align, Delta, SpanOps, Cluster, Graph, Extract, Decide)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.encoding import pack_documents_batch
from system_one.heads import (
    DELTA_LABELS,
    GRAPH_RELATIONS,
    PAIRED_DELTA_INDICES,
    SPAN_OP_LABELS,
    align_loss,
    cluster_loss,
    compute_brier,
    compute_ece,
    decide_loss,
    decide_loss_batch,
    delta_loss,
    extract_span_loss,
    graph_loss,
    span_ops_loss,
)
from system_one.model import SystemOneModel
from training.train_align import evaluate_rows as evaluate_align_rows
from training.train_extract import (
    _compute_batch_loss as _extract_batch_loss,
    build_bio_targets,
    evaluate_extract,
)

ALL_TASKS = ("align", "delta", "span_ops", "cluster", "graph", "extract", "decide")
DELTA_TO_ID = {lbl: idx for idx, lbl in enumerate(DELTA_LABELS)}
SPAN_TO_ID = {lbl: idx for idx, lbl in enumerate(SPAN_OP_LABELS)}
REL_TO_ID = {lbl: idx for idx, lbl in enumerate(GRAPH_RELATIONS)}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_span_targets(
    offsets_batch: list[list[tuple[int, int]]],
    attn_mask: torch.Tensor,
    rows: list[dict],
    device: torch.device,
) -> torch.Tensor:
    """Align character-level op spans onto packed document tokens (`-100` on specials/padding)."""
    bsz, seq_len = attn_mask.shape
    targets = torch.full((bsz, seq_len), -100, dtype=torch.long, device=device)
    for b, row in enumerate(rows):
        spans = row.get("spans", [])
        for t in range(seq_len):
            if int(attn_mask[b, t].item()) == 0:
                continue
            cs, ce = offsets_batch[b][t]
            if ce <= cs:
                continue
            lbl = 0  # KEEP
            for sp in spans:
                if cs < sp["end"] and ce > sp["start"]:
                    lbl = SPAN_TO_ID[sp["op"]]
                    break
            targets[b, t] = lbl
    return targets


def _prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-9, p + r)
    return p, r, f1


def evaluate_delta(model: SystemOneModel, rows: list[dict], batch_size: int, use_bf16: bool) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    tp = fp = fn = 0  # material change detection (non-unchanged classes)
    cal_probs: list[float] = []
    cal_labels: list[int] = []
    sev_errs: list[float] = []

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            outs = model.forward_delta_batch(batch, use_bf16=use_bf16)
            for row, out in zip(batch, outs):
                probs = out["label_probs"].detach().cpu()
                sev = out["severity"].detach().cpu()
                for idx, (lbl_name, gold_sev) in enumerate(zip(row["pair_labels"], row["pair_severities"])):
                    gold_id = DELTA_TO_ID[lbl_name]
                    sub = probs[idx][list(PAIRED_DELTA_INDICES)]
                    pred_id = PAIRED_DELTA_INDICES[int(torch.argmax(sub).item())]
                    total += 1
                    if pred_id == gold_id:
                        correct += 1
                    if pred_id != 0 and gold_id != 0 and pred_id == gold_id:
                        tp += 1
                    elif pred_id != 0 and pred_id != gold_id:
                        fp += 1
                    if gold_id != 0 and pred_id != gold_id:
                        fn += 1
                    for cls_idx in PAIRED_DELTA_INDICES:
                        cal_probs.append(float(probs[idx, cls_idx].item()))
                        cal_labels.append(1 if cls_idx == gold_id else 0)
                    sev_errs.append(abs(float(sev[idx].item()) - float(gold_sev)))

    _, _, mat_f1 = _prf1(tp, fp, fn)
    return {
        "acc": correct / max(1, total),
        "f1": mat_f1,
        "sev_mae": sum(sev_errs) / max(1, len(sev_errs)),
        "brier": compute_brier(cal_probs, cal_labels),
        "ece": compute_ece(cal_probs, cal_labels),
    }


def evaluate_span_ops(model: SystemOneModel, rows: list[dict], batch_size: int, use_bf16: bool) -> dict[str, float]:
    model.eval()
    tp = fp = fn = 0
    cal_probs: list[float] = []
    cal_labels: list[int] = []

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            _, probs, offsets, attn = model.forward_span_ops_batch(batch, use_bf16=use_bf16)
            targets = build_span_targets(offsets, attn, batch, probs.device)
            p_cpu = probs.detach().cpu()
            y_cpu = targets.detach().cpu()
            mask = y_cpu != -100
            valid_p = p_cpu[mask]
            valid_y = y_cpu[mask]
            preds = torch.argmax(valid_p, dim=-1)
            for pred_id, gold_id in zip(preds.tolist(), valid_y.tolist()):
                if pred_id != 0 and gold_id == pred_id:
                    tp += 1
                elif pred_id != 0 and pred_id != gold_id:
                    fp += 1
                if gold_id != 0 and pred_id != gold_id:
                    fn += 1
            max_p, _ = torch.max(valid_p, dim=-1)
            for mp, pr, gd in zip(max_p.tolist(), preds.tolist(), valid_y.tolist()):
                cal_probs.append(float(mp))
                cal_labels.append(1 if pr == gd else 0)

    p, r, f1 = _prf1(tp, fp, fn)
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "brier": compute_brier(cal_probs, cal_labels),
        "ece": compute_ece(cal_probs, cal_labels),
    }


def evaluate_cluster(model: SystemOneModel, rows: list[dict], batch_size: int, use_bf16: bool, threshold: float = 0.6) -> dict[str, float]:
    model.eval()
    tp = fp = fn = exact = 0
    cal_probs: list[float] = []
    cal_labels: list[int] = []

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            mats = model.forward_cluster_batch(batch, use_bf16=use_bf16)
            for row, mat_b in zip(batch, mats):
                mat = mat_b[0].detach().cpu()
                cids = row["cluster_ids"]
                n = len(cids)
                all_exact = True
                for i in range(n):
                    for j in range(i + 1, n):
                        p = float(mat[i, j].item())
                        gold = 1 if cids[i] == cids[j] else 0
                        pred = 1 if p >= threshold else 0
                        cal_probs.append(p)
                        cal_labels.append(gold)
                        if pred != gold:
                            all_exact = False
                        if pred == 1 and gold == 1:
                            tp += 1
                        elif pred == 1 and gold == 0:
                            fp += 1
                        elif pred == 0 and gold == 1:
                            fn += 1
                if all_exact:
                    exact += 1

    p, r, f1 = _prf1(tp, fp, fn)
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "exact_pairs": exact / max(1, len(rows)),
        "brier": compute_brier(cal_probs, cal_labels),
        "ece": compute_ece(cal_probs, cal_labels),
    }


def evaluate_graph(model: SystemOneModel, rows: list[dict], batch_size: int, use_bf16: bool, threshold: float = 0.55) -> dict[str, float]:
    model.eval()
    tp = fp = fn = exact = 0
    cal_probs: list[float] = []
    cal_labels: list[int] = []

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            mats = model.forward_graph_batch(batch, use_bf16=use_bf16)
            for row, mat_b in zip(batch, mats):
                probs = mat_b[0].detach().cpu()
                n = len(row["items"])
                gold_set = {(int(s), int(d), rel) for s, d, rel in row["edges"]}
                pred_set: set[tuple[int, int, str]] = set()
                for i in range(n):
                    for j in range(n):
                        if i == j:
                            continue
                        for r_idx, rel_name in enumerate(GRAPH_RELATIONS):
                            p = float(probs[i, j, r_idx].item())
                            is_pos = (i, j, rel_name) in gold_set
                            cal_probs.append(p)
                            cal_labels.append(1 if is_pos else 0)
                            if p >= threshold:
                                pred_set.add((i, j, rel_name))
                tp += len(pred_set & gold_set)
                fp += len(pred_set - gold_set)
                fn += len(gold_set - pred_set)
                if pred_set == gold_set:
                    exact += 1

    p, r, f1 = _prf1(tp, fp, fn)
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "exact_graph": exact / max(1, len(rows)),
        "brier": compute_brier(cal_probs, cal_labels),
        "ece": compute_ece(cal_probs, cal_labels),
    }


def _build_decide_targets(batch: list[dict], k_max: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tgt = torch.zeros((len(batch), k_max), dtype=torch.float32, device=device)
    is_score = torch.tensor([r.get("kind") == "score" for r in batch], dtype=torch.bool, device=device)
    for idx, r in enumerate(batch):
        vals = [max(0.0, float(x)) for x in r["target"][:k_max]]
        s = sum(vals) or 1.0
        for j, v in enumerate(vals):
            tgt[idx, j] = v / s
    return tgt, is_score


def evaluate_decide(
    model: SystemOneModel,
    rows: list[dict],
    batch_size: int,
    use_bf16: bool,
    max_tokens: int = 256,
) -> dict[str, float]:
    """Evaluate Tact Decide agreement (overall, by kind) + calibration."""
    model.eval()
    decisive_hits = 0
    decisive_total = 0
    by_kind_hits: dict[str, int] = {}
    by_kind_tot: dict[str, int] = {}
    tv_dists: list[float] = []
    cal_probs: list[float] = []
    cal_labels: list[int] = []

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            out, _ = model.forward_decide_batch(batch, use_bf16=use_bf16, max_tokens=max_tokens)
            probs_batch = out["probs"].detach().cpu()
            for idx, row in enumerate(batch):
                k_len = len(row["options"])
                probs = probs_batch[idx, :k_len].tolist()
                tgt_raw = [max(0.0, float(x)) for x in row["target"]]
                s = sum(tgt_raw) or 1.0
                tgt = [x / s for x in tgt_raw]
                pred_idx = max(range(k_len), key=lambda j: probs[j])
                gold_idx = max(range(k_len), key=lambda j: tgt[j])

                tv_dists.append(0.5 * sum(abs(p - t) for p, t in zip(probs, tgt)))
                if max(tgt) >= 0.55:
                    hit = int(pred_idx == gold_idx)
                    decisive_hits += hit
                    decisive_total += 1
                    kind = row.get("kind", "choice")
                    by_kind_hits[kind] = by_kind_hits.get(kind, 0) + hit
                    by_kind_tot[kind] = by_kind_tot.get(kind, 0) + 1
                    for k_idx, pv in enumerate(probs):
                        cal_probs.append(float(pv))
                        cal_labels.append(1 if k_idx == gold_idx else 0)

    agreement = decisive_hits / max(1, decisive_total)
    res: dict[str, float] = {
        "n": float(len(rows)),
        "n_decisive": float(decisive_total),
        "agreement": agreement,
        "mean_tv_distance": sum(tv_dists) / max(1, len(tv_dists)),
        "brier": compute_brier(cal_probs, cal_labels),
        "ece": compute_ece(cal_probs, cal_labels),
    }
    for k, tot in by_kind_tot.items():
        res[f"{k}_agreement"] = by_kind_hits.get(k, 0) / max(1, tot)
    return res


def evaluate_all(
    model: SystemOneModel,
    val_splits: dict[str, list[dict]],
    batch_size: int,
    use_bf16: bool,
    decide_batch_size: int = 64,
    decide_max_tokens: int = 256,
) -> dict[str, dict]:
    cluster_thr = float(model.thresholds.get("cluster", 0.6))
    graph_thr = float(model.thresholds.get("graph", 0.55))
    res: dict[str, dict] = {}
    scores: list[float] = []

    if "align" in val_splits:
        res["align"] = evaluate_align_rows(model, val_splits["align"], batch_size=batch_size, use_bf16=use_bf16)
        scores.append(float(res["align"]["f1"]))
    if "delta" in val_splits:
        res["delta"] = evaluate_delta(model, val_splits["delta"], batch_size=batch_size, use_bf16=use_bf16)
        scores.append(float(res["delta"]["f1"]))
    if "span_ops" in val_splits:
        res["span_ops"] = evaluate_span_ops(model, val_splits["span_ops"], batch_size=batch_size, use_bf16=use_bf16)
        scores.append(float(res["span_ops"]["f1"]))
    if "cluster" in val_splits:
        res["cluster"] = evaluate_cluster(model, val_splits["cluster"], batch_size=batch_size, use_bf16=use_bf16, threshold=cluster_thr)
        scores.append(float(res["cluster"]["f1"]))
    if "graph" in val_splits:
        res["graph"] = evaluate_graph(model, val_splits["graph"], batch_size=batch_size, use_bf16=use_bf16, threshold=graph_thr)
        scores.append(float(res["graph"]["f1"]))
    if "extract" in val_splits:
        res["extract"] = evaluate_extract(model, val_splits["extract"], batch_size=batch_size, use_bf16=use_bf16)
        scores.append(float(res["extract"]["score"]))
    if "decide" in val_splits:
        res["decide"] = evaluate_decide(
            model, val_splits["decide"], batch_size=decide_batch_size, use_bf16=use_bf16, max_tokens=decide_max_tokens
        )
        scores.append(float(res["decide"]["agreement"]))

    res["macro"] = {"f1": sum(scores) / max(1, len(scores))}
    return res


def calibrate_all_heads(
    model: SystemOneModel,
    val_splits: dict[str, list[dict]],
    batch_size: int,
    use_bf16: bool,
    brier_weight: float = 0.5,
    decide_batch_size: int = 64,
    decide_max_tokens: int = 256,
) -> dict[str, float]:
    """Post-hoc temperature calibration across all active heads without re-running the backbone."""
    orig_req = {name: p.requires_grad for name, p in model.named_parameters()}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    temps: dict[str, float] = {}

    if "align" in val_splits:
        a_embs = [
            (le.detach().clone(), re.detach().clone())
            for le, re in model.extract_align_embeddings(val_splits["align"], batch_size=batch_size, use_bf16=use_bf16)
        ]
        model.align_head.log_temp.requires_grad_(True)
        opt = torch.optim.Adam([model.align_head.log_temp], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            losses = [
                align_loss(
                    model.align_head(le, re, mode=r.get("mode", "one_to_one")),
                    [(int(a), int(b)) for a, b in r["matches"]],
                    len(r["left"]),
                    len(r["right"]),
                    mode=r.get("mode", "one_to_one"),
                    brier_weight=brier_weight,
                )
                for r, (le, re) in zip(val_splits["align"], a_embs)
            ]
            torch.stack(losses).mean().backward()
            opt.step()
        model.align_head.log_temp.requires_grad_(False)
        temps["align"] = float(model.align_head.temperature.item())

    if "delta" in val_splits:
        d_embs: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for start in range(0, len(val_splits["delta"]), batch_size):
                batch = val_splits["delta"][start : start + batch_size]
                for be, ae in model._encode_sets_batch([(r["before"], r["after"], r.get("domain")) for r in batch], use_bf16=use_bf16):
                    d_embs.append((be.detach().clone(), ae.detach().clone()))
        model.delta_head.log_temp.requires_grad_(True)
        opt = torch.optim.Adam([model.delta_head.log_temp], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            losses = []
            for r, (be, ae) in zip(val_splits["delta"], d_embs):
                pairs = [(int(a), int(b)) for a, b in r["pairs"]]
                out = model.delta_head(be, ae, pairs)
                losses.append(delta_loss(out, [DELTA_TO_ID[l] for l in r["pair_labels"]], r["pair_severities"], brier_weight=brier_weight))
            torch.stack(losses).mean().backward()
            opt.step()
        model.delta_head.log_temp.requires_grad_(False)
        temps["delta"] = float(model.delta_head.temperature.item())

    if "span_ops" in val_splits:
        sp_cached: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for start in range(0, len(val_splits["span_ops"]), batch_size):
                batch = val_splits["span_ops"][start : start + batch_size]
                packed = pack_documents_batch(model.tokenizer, [r["text"] for r in batch], max_tokens=1024, device=model.device)
                with model._amp_ctx(use_bf16):
                    hidden = model.backbone(packed.input_ids, packed.attention_mask)
                logits = model.span_ops_head.forward_logits(hidden, attention_mask=packed.attention_mask).detach().clone()
                targets = build_span_targets(packed.offsets, packed.attention_mask, batch, logits.device)
                sp_cached.append((logits, targets))
        model.span_ops_head.log_temp.requires_grad_(True)
        opt = torch.optim.Adam([model.span_ops_head.log_temp], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            losses = []
            for logits, targets in sp_cached:
                probs = F.softmax(logits / model.span_ops_head.temperature, dim=-1)
                losses.append(span_ops_loss(logits, probs, targets, brier_weight=brier_weight))
            torch.stack(losses).mean().backward()
            opt.step()
        model.span_ops_head.log_temp.requires_grad_(False)
        temps["span_ops"] = float(model.span_ops_head.temperature.item())

    thresholds: dict[str, float] = {"align": 0.5}

    if "cluster" in val_splits:
        c_embs = [emb.detach().clone() for emb in model.extract_items_embeddings(val_splits["cluster"], batch_size=batch_size, use_bf16=use_bf16)]
        model.cluster_head.log_temp.requires_grad_(True)
        opt = torch.optim.Adam([model.cluster_head.log_temp], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            losses = [
                cluster_loss(model.cluster_head(emb), r["cluster_ids"], brier_weight=brier_weight)
                for r, emb in zip(val_splits["cluster"], c_embs)
            ]
            torch.stack(losses).mean().backward()
            opt.step()
        model.cluster_head.log_temp.requires_grad_(False)
        temps["cluster"] = float(model.cluster_head.temperature.item())

        with torch.no_grad():
            c_mats = [model.cluster_head(emb)[0].detach().cpu() for emb in c_embs]
        best_c_thr, best_c_f1 = 0.6, -1.0
        for thr in (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            tp = fp = fn = 0
            for row, mat in zip(val_splits["cluster"], c_mats):
                cids = row["cluster_ids"]
                n = len(cids)
                for i in range(n):
                    for j in range(i + 1, n):
                        g = cids[i] == cids[j]
                        pr = float(mat[i, j].item()) >= thr
                        tp += int(pr and g)
                        fp += int(pr and not g)
                        fn += int((not pr) and g)
            _, _, f1 = _prf1(tp, fp, fn)
            if f1 > best_c_f1:
                best_c_f1, best_c_thr = f1, thr
        thresholds["cluster"] = best_c_thr

    if "graph" in val_splits:
        g_embs = [emb.detach().clone() for emb in model.extract_items_embeddings(val_splits["graph"], batch_size=batch_size, use_bf16=use_bf16)]
        model.graph_head.log_temp.requires_grad_(True)
        opt = torch.optim.Adam([model.graph_head.log_temp], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            losses = [
                graph_loss(
                    model.graph_head(emb),
                    [(int(s), int(d), rel) for s, d, rel in r["edges"]],
                    len(r["items"]),
                    brier_weight=brier_weight,
                )
                for r, emb in zip(val_splits["graph"], g_embs)
            ]
            torch.stack(losses).mean().backward()
            opt.step()
        model.graph_head.log_temp.requires_grad_(False)
        temps["graph"] = float(model.graph_head.temperature.item())

        with torch.no_grad():
            g_mats = [model.graph_head(emb)[0].detach().cpu() for emb in g_embs]
        best_g_thr, best_g_f1 = 0.55, -1.0
        for thr in (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75):
            tp = fp = fn = 0
            for row, probs in zip(val_splits["graph"], g_mats):
                n = len(row["items"])
                gold_set = {(int(s), int(d), rel) for s, d, rel in row["edges"]}
                pred_set = {
                    (i, j, rel_name)
                    for i in range(n)
                    for j in range(n)
                    if i != j
                    for r_idx, rel_name in enumerate(GRAPH_RELATIONS)
                    if float(probs[i, j, r_idx].item()) >= thr
                }
                tp += len(pred_set & gold_set)
                fp += len(pred_set - gold_set)
                fn += len(gold_set - pred_set)
            _, _, f1 = _prf1(tp, fp, fn)
            if f1 > best_g_f1:
                best_g_f1, best_g_thr = f1, thr
        thresholds["graph"] = best_g_thr

    if "extract" in val_splits:
        ex_cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for start in range(0, len(val_splits["extract"]), batch_size):
                batch = [r for r in val_splits["extract"][start : start + batch_size] if r["kind"] != "estimate"]
                if not batch:
                    continue
                queries = [(r["field_name"], r["kind"], r.get("instructions", ""), r["state"]) for r in batch]
                out, offsets, attn, st_starts = model.forward_extract_batch(queries, use_bf16=use_bf16)
                null_logits = (torch.logit(out["p_null"].clamp(1e-5, 1.0 - 1e-5)) * model.extract_head.temperature).detach().clone()
                bio_logits = out["bio_logits"].detach().clone()
                tgt_null = torch.tensor([1.0 if r.get("is_null") else 0.0 for r in batch], dtype=torch.float32, device=null_logits.device)
                tgt_bio = build_bio_targets(offsets, attn, st_starts, batch, null_logits.device)
                ex_cached.append((null_logits, bio_logits, tgt_null, tgt_bio))
        if ex_cached:
            model.extract_head.log_temp.requires_grad_(True)
            opt = torch.optim.Adam([model.extract_head.log_temp], lr=0.05)
            for _ in range(40):
                opt.zero_grad()
                losses = []
                for null_logits, bio_logits, tgt_null, tgt_bio in ex_cached:
                    p_null = torch.sigmoid(null_logits / model.extract_head.temperature)
                    bio_p = F.softmax(bio_logits / model.extract_head.temperature, dim=-1)
                    losses.append(extract_span_loss(p_null, bio_p, tgt_null, tgt_bio))
                torch.stack(losses).mean().backward()
                opt.step()
            model.extract_head.log_temp.requires_grad_(False)
        temps["extract"] = float(model.extract_head.temperature.item())

    if "decide" in val_splits:
        dec_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for start in range(0, len(val_splits["decide"]), decide_batch_size):
                batch = val_splits["decide"][start : start + decide_batch_size]
                queries = [
                    (r["state"], r["question"], r.get("kind", "choice"), list(r["options"]), r.get("domain"))
                    for r in batch
                ]
                embs = model._encode_decide_batch(queries, use_bf16=use_bf16, max_tokens=decide_max_tokens)
                bsz = len(embs)
                k_max = max(o.shape[1] for _, o in embs)
                d_m = embs[0][0].shape[-1]
                dev = embs[0][0].device
                dt = embs[0][0].dtype
                c_b = torch.cat([c for c, _ in embs], dim=0).detach().clone()
                o_b = torch.zeros((bsz, k_max, d_m), device=dev, dtype=dt)
                o_m = torch.zeros((bsz, k_max), dtype=torch.bool, device=dev)
                for idx, (_, o_e) in enumerate(embs):
                    o_b[idx, : o_e.shape[1], :] = o_e[0].detach().clone()
                    o_m[idx, : o_e.shape[1]] = True
                tgt, is_sc = _build_decide_targets(batch, k_max, dev)
                dec_batches.append((c_b, o_b, o_m, tgt, is_sc))
        model.decide_head.log_temp.requires_grad_(True)
        opt = torch.optim.Adam([model.decide_head.log_temp], lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            losses = [
                decide_loss_batch(
                    model.decide_head(c_b, o_b, opt_mask=o_m),
                    tgt,
                    o_m,
                    is_sc,
                    brier_weight=brier_weight,
                )
                for c_b, o_b, o_m, tgt, is_sc in dec_batches
            ]
            torch.stack(losses).mean().backward()
            opt.step()
        model.decide_head.log_temp.requires_grad_(False)
        temps["decide"] = float(model.decide_head.temperature.item())

    model.thresholds = thresholds

    for name, p in model.named_parameters():
        p.requires_grad_(orig_req[name])

    return temps


def _compute_batch_loss(
    model: SystemOneModel,
    task: str,
    batch: list[dict],
    use_bf16: bool,
    brier_weight: float,
    decide_max_tokens: int = 256,
) -> torch.Tensor:
    if task == "align":
        outs = model.forward_align_batch(batch, use_bf16=use_bf16)
        losses = [
            align_loss(
                out,
                [(int(a), int(b)) for a, b in r["matches"]],
                len(r["left"]),
                len(r["right"]),
                mode=r.get("mode", "one_to_one"),
                brier_weight=brier_weight,
                head=model.align_head,
                target_relations=r.get("match_relations"),
            )
            for r, out in zip(batch, outs)
        ]
        return torch.stack(losses).mean()

    if task == "delta":
        outs = model.forward_delta_with_align_batch(batch, use_bf16=use_bf16)
        losses = [
            delta_loss(d_out, [DELTA_TO_ID[l] for l in r["pair_labels"]], r["pair_severities"], brier_weight=brier_weight)
            + 0.5 * align_loss(
                a_out,
                [(int(a), int(b)) for a, b in r["pairs"]],
                len(r["before"]),
                len(r["after"]),
                mode="one_to_one",
                brier_weight=brier_weight,
            )
            for r, (d_out, a_out) in zip(batch, outs)
        ]
        return torch.stack(losses).mean()

    if task == "span_ops":
        logits, probs, offsets, attn = model.forward_span_ops_batch(batch, use_bf16=use_bf16)
        targets = build_span_targets(offsets, attn, batch, probs.device)
        return span_ops_loss(logits, probs, targets, brier_weight=brier_weight)

    if task == "cluster":
        mats = model.forward_cluster_batch(batch, use_bf16=use_bf16)
        losses = [cluster_loss(mat, r["cluster_ids"], brier_weight=brier_weight) for r, mat in zip(batch, mats)]
        return torch.stack(losses).mean()

    if task == "graph":
        mats = model.forward_graph_batch(batch, use_bf16=use_bf16)
        losses = [
            graph_loss(mat, [(int(s), int(d), rel) for s, d, rel in r["edges"]], len(r["items"]), brier_weight=brier_weight)
            for r, mat in zip(batch, mats)
        ]
        return torch.stack(losses).mean()

    if task == "extract":
        return _extract_batch_loss(model, batch, use_bf16=use_bf16)

    if task == "decide":
        out, opt_mask = model.forward_decide_batch(batch, use_bf16=use_bf16, max_tokens=decide_max_tokens)
        tgt, is_score = _build_decide_targets(batch, opt_mask.shape[1], opt_mask.device)
        return decide_loss_batch(out, tgt, opt_mask, is_score, brier_weight=brier_weight)

    raise ValueError(f"Unknown task: {task}")


def _resolve_tasks(data_dir: Path, tasks_arg: str) -> tuple[str, ...]:
    if tasks_arg.strip():
        chosen = tuple(t.strip() for t in tasks_arg.split(",") if t.strip())
        for t in chosen:
            if t not in ALL_TASKS:
                raise ValueError(f"Unsupported task {t!r}; expected one of {ALL_TASKS}")
        return chosen
    detected = tuple(t for t in ALL_TASKS if (data_dir / t / "train.jsonl").exists())
    if not detected:
        raise FileNotFoundError(f"No task train.jsonl splits found in {data_dir}")
    return detected


def _slice_epoch_rows(rows: list[dict], epoch: int, cap: int, rng: random.Random) -> list[dict]:
    if cap <= 0 or cap >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out
    start = ((epoch - 1) * cap) % len(rows)
    out = [rows[(start + i) % len(rows)] for i in range(cap)]
    rng.shuffle(out)
    return out


def _format_val_summary(metrics: dict[str, dict]) -> str:
    parts = [f"Macro={metrics['macro']['f1']:.3f}"]
    if "align" in metrics:
        parts.append(f"align={metrics['align']['f1']:.3f}")
    if "delta" in metrics:
        parts.append(f"delta={metrics['delta']['f1']:.3f}(acc={metrics['delta']['acc']:.3f})")
    if "span_ops" in metrics:
        parts.append(f"span={metrics['span_ops']['f1']:.3f}")
    if "cluster" in metrics:
        parts.append(f"cluster={metrics['cluster']['f1']:.3f}")
    if "graph" in metrics:
        parts.append(f"graph={metrics['graph']['f1']:.3f}")
    if "extract" in metrics:
        ex = metrics["extract"]
        parts.append(f"extract={ex['score']:.3f}(span={ex['span_exact_acc']:.3f},mae={ex['estimate_log_mae']:.3f})")
    if "decide" in metrics:
        dc = metrics["decide"]
        parts.append(
            f"decide={dc['agreement']:.3f}(noul={dc.get('noul_agreement', 0.0):.3f},"
            f"ch={dc.get('choice_agreement', 0.0):.3f},sc={dc.get('score_agreement', 0.0):.3f})"
        )
    return " | ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train unified multi-head Tact / System-One model.")
    ap.add_argument("--backbone", choices=["tiny", "hf", "hf_encoder"], default="tiny")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--init-checkpoint", default="", help="Optional prior checkpoint for warm-start.")
    ap.add_argument("--data-dir", default="data/multitask-smoke")
    ap.add_argument("--tasks", default="", help="Comma-separated tasks; auto-detects from data-dir if omitted.")
    ap.add_argument("--out-dir", default="checkpoints/system-one-tiny")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--decide-batch-size", type=int, default=64)
    ap.add_argument("--decide-max-tokens", type=int, default=256)
    ap.add_argument("--decide-per-epoch", type=int, default=0, help="Rotate through N decide rows per epoch (0 = all).")
    ap.add_argument("--lr", type=float, default=3e-4, help="LR for active heads.")
    ap.add_argument("--backbone-lr", type=float, default=1e-4, help="LR for backbone/LoRA parameters.")
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--brier-weight", type=float, default=0.5)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    tasks = _resolve_tasks(data_dir, args.tasks)
    print(f"Active Tact tasks ({len(tasks)}): {tasks}")
    train_splits = {t: load_jsonl(data_dir / t / "train.jsonl") for t in tasks}
    val_splits = {t: load_jsonl(data_dir / t / "val.jsonl") for t in tasks}

    device = torch.device("cuda" if torch.cuda.is_available() and args.backbone in ("hf", "hf_encoder") else "cpu")
    use_bf16 = args.bf16 or (args.backbone in ("hf", "hf_encoder") and device.type == "cuda")

    model = SystemOneModel(
        backbone_kind=args.backbone,
        model_name=args.base_model,
        gradient_checkpointing=args.grad_checkpointing,
    ).to(device)

    if args.init_checkpoint:
        model.load_partial_weights(args.init_checkpoint, map_location=device)
        with torch.no_grad():
            for h in (
                model.align_head,
                model.delta_head,
                model.span_ops_head,
                model.cluster_head,
                model.graph_head,
                model.extract_head,
                model.decide_head,
            ):
                if hasattr(h, "log_temp"):
                    h.log_temp.zero_()

    head_map = {
        "align": model.align_head,
        "delta": model.delta_head,
        "span_ops": model.span_ops_head,
        "cluster": model.cluster_head,
        "graph": model.graph_head,
        "extract": model.extract_head,
        "decide": model.decide_head,
    }
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for t in tasks for p in head_map[t].parameters() if p.requires_grad]
    all_trainable = bb_params + head_params
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-2,
    )

    batches_per_epoch = sum(
        math.ceil(
            (min(len(train_splits[t]), args.decide_per_epoch) if (t == "decide" and args.decide_per_epoch > 0) else len(train_splits[t]))
            / (args.decide_batch_size if t == "decide" else args.batch_size)
        )
        for t in tasks
    )
    optim_steps_per_epoch = max(1, math.ceil(batches_per_epoch / args.grad_accum))
    total_optim_steps = max(1, optim_steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_optim_steps * args.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_optim_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_macro = -1.0

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        rng = random.Random(args.seed + epoch)
        task_batches: list[tuple[str, list[dict]]] = []
        for t in tasks:
            if t == "decide":
                rows = _slice_epoch_rows(train_splits[t], epoch=epoch, cap=args.decide_per_epoch, rng=rng)
                # Length-bucketed batching with jitter cuts padding waste ~4x while keeping batch order random.
                rows.sort(key=lambda r: len(r["state"]) + len(r["question"]) + rng.randint(0, 64))
                bs = args.decide_batch_size
            else:
                rows = _slice_epoch_rows(train_splits[t], epoch=epoch, cap=0, rng=rng)
                bs = args.batch_size
            for start in range(0, len(rows), bs):
                task_batches.append((t, rows[start : start + bs]))
        rng.shuffle(task_batches)

        task_losses = {t: 0.0 for t in tasks}
        task_counts = {t: 0 for t in tasks}
        optimizer.zero_grad()

        for step, (task, batch) in enumerate(task_batches, 1):
            loss = _compute_batch_loss(
                model,
                task,
                batch,
                use_bf16=use_bf16,
                brier_weight=args.brier_weight,
                decide_max_tokens=args.decide_max_tokens,
            )
            (loss / args.grad_accum).backward()
            task_losses[task] += float(loss.item())
            task_counts[task] += 1

            if step % args.grad_accum == 0 or step == len(task_batches):
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if args.log_every > 0 and step % args.log_every == 0:
                avg_t = {t: task_losses[t] / max(1, task_counts[t]) for t in tasks}
                print(
                    f"  [epoch {epoch} step {step}/{len(task_batches)}] "
                    + " ".join(f"{t}={avg_t[t]:.3f}" for t in tasks)
                    + f" lr_head={scheduler.get_last_lr()[1]:.2e}"
                )

        metrics = evaluate_all(
            model,
            val_splits,
            batch_size=args.batch_size,
            use_bf16=use_bf16,
            decide_batch_size=args.decide_batch_size,
            decide_max_tokens=args.decide_max_tokens,
        )
        ep_sec = time.perf_counter() - t_ep
        macro_f1 = float(metrics["macro"]["f1"])
        print(f"Epoch {epoch}/{args.epochs} ({ep_sec:.1f}s) | {_format_val_summary(metrics)}")

        if macro_f1 >= best_macro:
            best_macro = macro_f1
            model.save_checkpoint(out_dir / "best.pt", metadata={"epoch": epoch, "tasks": list(tasks), "val": metrics})

    if args.calibrate:
        payload = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
        target_sd = model.state_dict()
        saved = {k: (v.to(target_sd[k].dtype) if k in target_sd else v) for k, v in payload["state_dict"].items()}
        model.load_state_dict(saved, strict=False)
        temps = calibrate_all_heads(
            model,
            val_splits,
            batch_size=args.batch_size,
            use_bf16=use_bf16,
            brier_weight=args.brier_weight,
            decide_batch_size=args.decide_batch_size,
            decide_max_tokens=args.decide_max_tokens,
        )
        cal_metrics = evaluate_all(
            model,
            val_splits,
            batch_size=args.batch_size,
            use_bf16=use_bf16,
            decide_batch_size=args.decide_batch_size,
            decide_max_tokens=args.decide_max_tokens,
        )
        print(
            f"Post-hoc calibration Temps={ {k: round(v, 3) for k, v in temps.items()} } "
            f"Thresholds={model.thresholds} | {_format_val_summary(cal_metrics)}"
        )
        model.save_checkpoint(
            out_dir / "best.pt",
            metadata={"calibrated_temps": temps, "thresholds": model.thresholds, "tasks": list(tasks), "val": cal_metrics},
        )


if __name__ == "__main__":
    main()
