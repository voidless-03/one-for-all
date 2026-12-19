"""Build stratified OFA Decide datasets from Apache-2.0 `jev-corpus-v3` or synthetic smoke rows."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable


def _normalize_row(raw: dict, default_source: str) -> dict | None:
    kind = str(raw.get("kind", "choice")).strip()
    if kind not in ("noul", "choice", "score"):
        return None
    state = str(raw.get("state", "")).strip()
    question = str(raw.get("question", "")).strip()
    options = [str(o) for o in (raw.get("options") or [])]
    target = [float(x) for x in (raw.get("target") or [])]
    if not state or not question or len(options) < 2 or len(options) != len(target):
        return None
    s = sum(max(0.0, x) for x in target)
    if s <= 0.0:
        return None
    norm_target = [round(max(0.0, x) / s, 6) for x in target]
    return {
        "kind": kind,
        "options": options,
        "target": norm_target,
        "state": state,
        "question": question,
        "domain": str(raw.get("domain") or "") or None,
        "source": str(raw.get("source") or default_source),
    }


def _reservoir_sample_stratified(
    path: Path,
    total_n: int,
    key_fn: Callable[[dict], str],
    default_source: str,
    rng: random.Random,
) -> list[dict]:
    """Stream JSONL once using per-stratum reservoir sampling, then balance up to `total_n` rows."""
    if total_n <= 0 or not path.exists():
        return []

    seen_counts: dict[str, int] = defaultdict(int)
    reservoirs: dict[str, list[dict]] = defaultdict(list)
    # Oversample per-bucket cap slightly so scarce strata don't leave total short
    bucket_cap = max(64, total_n)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = _normalize_row(raw, default_source=default_source)
            if row is None:
                continue
            k = key_fn(row)
            seen_counts[k] += 1
            c = seen_counts[k]
            res = reservoirs[k]
            if len(res) < bucket_cap:
                res.append(row)
            else:
                j = rng.randrange(c)
                if j < bucket_cap:
                    res[j] = row

    if not reservoirs:
        return []

    keys = sorted(reservoirs.keys())
    for k in keys:
        rng.shuffle(reservoirs[k])

    # Round-robin stratified take across all strata
    selected: list[dict] = []
    idx = 0
    while len(selected) < total_n:
        progressed = False
        for k in keys:
            if idx < len(reservoirs[k]):
                selected.append(reservoirs[k][idx])
                progressed = True
                if len(selected) >= total_n:
                    break
        if not progressed:
            break
        idx += 1

    return selected


def _gen_synthetic_decide(rng: random.Random, split: str) -> dict:
    """Self-contained synthetic decision rows for CI tests & smoke runs."""
    kind = rng.choice(["noul", "choice", "score"])
    if split == "train":
        vendors = [("Acme Cloud", "invoice"), ("Stripe Billing", "payout"), ("Kestrel DB", "alert")]
    elif split == "val":
        vendors = [("Boreal Net", "invoice"), ("Orion Pay", "payout")]
    else:
        vendors = [("Zephyr Ops", "alert"), ("Summit Ledger", "invoice")]

    name, tag = rng.choice(vendors)
    amount = rng.randint(25, 950)
    is_urgent = rng.random() < 0.5

    if kind == "noul":
        state = (
            f"Ticket from {name} ({tag}) for ${amount}. Status: "
            + ("URGENT payment past due by 14 days." if is_urgent else "Routine monthly informational digest.")
        )
        return {
            "kind": "noul",
            "options": ["false", "true"],
            "target": [0.05, 0.95] if is_urgent else [0.95, 0.05],
            "state": state,
            "question": "Does this item require immediate escalation?",
            "domain": "triage",
            "source": "synthetic",
        }
    if kind == "choice":
        state = f"Document from {name} classified as {tag}, reference amount ${amount}."
        opts = ["invoice", "payout", "alert"]
        tgt = [0.90 if o == tag else 0.05 for o in opts]
        return {
            "kind": "choice",
            "options": opts,
            "target": tgt,
            "state": state,
            "question": "Select the document category.",
            "domain": "classification",
            "source": "synthetic",
        }
    sev = rng.choice([1, 4])
    state = (
        f"Service {name} reported "
        + ("complete production outage across all regions." if sev == 4 else "minor cosmetic tooltip misalignment.")
    )
    tgt = [0.01] * 6
    tgt[sev] = 0.85
    tgt[min(5, sev + 1)] += 0.05
    tgt[max(0, sev - 1)] += 0.05
    s = sum(tgt)
    return {
        "kind": "score",
        "options": ["0", "1", "2", "3", "4", "5"],
        "target": [round(x / s, 6) for x in tgt],
        "state": state,
        "question": "Rate incident severity from 0 to 5.",
        "domain": "incident_triage",
        "source": "synthetic",
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build stratified OFA Decide splits (Apache-2.0 corpus).")
    ap.add_argument("--jev-dir", default=os.environ.get("OFA_DECIDE_CORPUS_DIR", "data/jev-corpus-v3"))
    ap.add_argument("--out-dir", default="data/ofa-decide")
    ap.add_argument("--jev-train", type=int, default=72000)
    ap.add_argument("--jev-val", type=int, default=600)
    ap.add_argument("--jev-test", type=int, default=1200)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    if args.synthetic_only:
        splits = {
            "train": [_gen_synthetic_decide(rng, "train") for _ in range(args.jev_train or 120)],
            "val": [_gen_synthetic_decide(rng, "val") for _ in range(args.jev_val or 30)],
            "test": [_gen_synthetic_decide(rng, "test") for _ in range(args.jev_test or 30)],
        }
    else:
        jev_dir = Path(args.jev_dir)
        jev_key = lambda r: f"{r['source']}/{r['kind']}"

        tr_jev = _reservoir_sample_stratified(jev_dir / "train.jsonl", args.jev_train, jev_key, "open_decide", rng)
        va_jev = _reservoir_sample_stratified(jev_dir / "validation.jsonl", args.jev_val, jev_key, "open_decide", rng)
        te_jev = _reservoir_sample_stratified(jev_dir / "test_set_30k.jsonl", args.jev_test, jev_key, "open_decide", rng)

        splits = {
            "train": tr_jev,
            "val": va_jev,
            "test": te_jev,
        }
        for sp in splits.values():
            rng.shuffle(sp)

    for sp_name, rows in splits.items():
        _write_jsonl(out_dir / f"{sp_name}.jsonl", rows)

    summary = {sp_name: {"total": len(rows)} for sp_name, rows in splits.items()}
    print(f"Generated OFA Decide splits in {out_dir}: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
