"""Evaluate a System-One Align checkpoint (with per-domain/per-mode slices and optional OpenRouter baseline)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.heads import compute_brier, compute_ece
from system_one.model import SystemOneModel
from system_one.schemas import AlignRequest


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_predictions(rows: list[dict], preds: list[set[tuple[int, int]]]) -> dict[str, float]:
    tp = fp = fn = exact = 0
    for row, pred in zip(rows, preds):
        gold = {(int(a), int(b)) for a, b in row["matches"]}
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if pred == gold:
            exact += 1
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-9, p + r)
    return {"precision": p, "recall": r, "f1": f1, "exact": exact / max(1, len(rows))}


def compare_openrouter(rows: list[dict], llm_model: str, sample_n: int = 25) -> dict | None:
    key = os.getenv("OPENROUTER_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not key:
        print("Skipping --compare-openrouter (OPENROUTER_KEY / OPENROUTER_API_KEY not set)")
        return None

    sample = rows[:sample_n]
    preds: list[set[tuple[int, int]]] = []
    latencies: list[float] = []
    out_tokens = 0

    for row in sample:
        mode = row.get("mode", "one_to_one")
        rule = (
            "Match items from left to right (multiple left items may map to the same right item)."
            if mode == "many_to_one"
            else "Match items from left to right strictly 1-to-1."
        )
        prompt = (
            f"{rule} Omit unmatched items. Return JSON {{\"matches\": [[left_idx, right_idx], ...]}}.\n"
            f"domain={row.get('domain', 'general')}\n"
            f"left={json.dumps(row['left'])}\nright={json.dumps(row['right'])}"
        )
        t0 = time.perf_counter()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps({
                "model": llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0,
            }).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read())
        latencies.append((time.perf_counter() - t0) * 1000)
        out_tokens += body.get("usage", {}).get("completion_tokens", 0)
        parsed = json.loads(body["choices"][0]["message"]["content"])
        preds.append({(int(a), int(b)) for a, b in parsed.get("matches", [])})

    metrics = score_predictions(sample, preds)
    summary = {
        "model": llm_model,
        "n": len(sample),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "exact": metrics["exact"],
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "output_tokens": int(out_tokens),
    }
    print(
        f"\nOpenRouter baseline ({llm_model}, n={len(sample)}): "
        f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
        f"Exact={metrics['exact']:.3f} p50={summary['p50_ms']:.1f}ms out_tokens={out_tokens}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate System-One Align checkpoint on test.jsonl.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--compare-openrouter", default="")
    ap.add_argument("--compare-n", type=int, default=25)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SystemOneModel.load_checkpoint(args.checkpoint, map_location=device).to(device)
    rows = load_jsonl(Path(args.test_file))

    preds: list[set[tuple[int, int]]] = []
    latencies: list[float] = []
    cal_probs: list[float] = []
    cal_labels: list[int] = []
    unm_tp = unm_fp = unm_fn = 0
    by_domain: dict[str, list[tuple[dict, set[tuple[int, int]]]]] = collections.defaultdict(list)
    by_mode: dict[str, list[tuple[dict, set[tuple[int, int]]]]] = collections.defaultdict(list)

    for row in rows:
        mode = row.get("mode", "one_to_one")
        resp = model.run_align(
            AlignRequest(
                left=row["left"],
                right=row["right"],
                mode=mode,
                context=row.get("domain"),
                threshold=args.threshold,
                return_matrix=True,
            )
        )
        latencies.append(resp.latency_ms)
        pred = {(m.left, m.right) for m in resp.matches}
        preds.append(pred)
        by_domain[row.get("domain", "unknown")].append((row, pred))
        by_mode[mode].append((row, pred))

        gold = {(int(a), int(b)) for a, b in row["matches"]}
        gold_unm_l = {i for i in range(len(row["left"])) if all(i != a for a, _ in gold)}
        pred_unm_l = {u.index for u in resp.unmatched_left}
        unm_tp += len(pred_unm_l & gold_unm_l)
        unm_fp += len(pred_unm_l - gold_unm_l)
        unm_fn += len(gold_unm_l - pred_unm_l)

        if resp.matrix:
            for i, mrow in enumerate(resp.matrix):
                for j, pval in enumerate(mrow):
                    cal_probs.append(pval)
                    cal_labels.append(1 if (i, j) in gold else 0)

    overall = score_predictions(rows, preds)
    unm_p = unm_tp / max(1, unm_tp + unm_fp)
    unm_r = unm_tp / max(1, unm_tp + unm_fn)
    unm_f1 = 2 * unm_p * unm_r / max(1e-9, unm_p + unm_r)
    brier = compute_brier(cal_probs, cal_labels)
    ece = compute_ece(cal_probs, cal_labels)
    p50_ms = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0

    print("=== System-One Align Evaluation ===")
    print(
        f"Overall (n={len(rows)}): P={overall['precision']:.3f} R={overall['recall']:.3f} "
        f"F1={overall['f1']:.3f} Exact={overall['exact']:.3f} Unmatched-F1={unm_f1:.3f}"
    )
    print(
        f"Calibration: Brier={brier:.4f} ECE={ece:.4f} | "
        f"Latency: p50={p50_ms:.2f}ms p95={p95_ms:.2f}ms | output_tokens=0"
    )

    per_domain_report: dict[str, dict] = {}
    print("\nPer-domain:")
    for dom, items in sorted(by_domain.items()):
        dm = score_predictions([x[0] for x in items], [x[1] for x in items])
        per_domain_report[dom] = {"n": len(items), **dm}
        print(f"  {dom:16s} n={len(items):3d}  P={dm['precision']:.3f}  R={dm['recall']:.3f}  F1={dm['f1']:.3f}  Exact={dm['exact']:.3f}")

    per_mode_report: dict[str, dict] = {}
    print("\nPer-mode:")
    for mode, items in sorted(by_mode.items()):
        mm = score_predictions([x[0] for x in items], [x[1] for x in items])
        per_mode_report[mode] = {"n": len(items), **mm}
        print(f"  {mode:16s} n={len(items):3d}  P={mm['precision']:.3f}  R={mm['recall']:.3f}  F1={mm['f1']:.3f}  Exact={mm['exact']:.3f}")

    baseline_report = None
    if args.compare_openrouter:
        baseline_report = compare_openrouter(rows, args.compare_openrouter, sample_n=args.compare_n)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": args.checkpoint,
            "test_file": args.test_file,
            "n": len(rows),
            "overall": {**overall, "unmatched_f1": unm_f1, "brier": brier, "ece": ece},
            "latency_ms": {"p50": p50_ms, "p95": p95_ms},
            "output_tokens": 0,
            "per_domain": per_domain_report,
            "per_mode": per_mode_report,
            "openrouter_baseline": baseline_report,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
