"""Train System-One Alignment (/v1/align) with batched forward, Sinkhorn OT, cosine LR, and calibration."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.heads import align_loss, compute_brier, compute_ece
from system_one.model import SystemOneModel


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def decode_matches(mat: torch.Tensor, mode: str, threshold: float) -> set[tuple[int, int]]:
    """Decode `(i, j)` pairs from match probability matrix consistently with SystemOneModel.run_align."""
    m, n = mat.shape
    pred: set[tuple[int, int]] = set()
    if mode == "one_to_one":
        candidates = sorted(((float(mat[i, j].item()), i, j) for i in range(m) for j in range(n)), reverse=True)
        used_l, used_r = set(), set()
        for p, i, j in candidates:
            if p < threshold:
                break
            if i not in used_l and j not in used_r:
                used_l.add(i)
                used_r.add(j)
                pred.add((i, j))
    elif mode == "many_to_one":
        for i in range(m):
            j = int(torch.argmax(mat[i]).item())
            if float(mat[i, j].item()) >= threshold:
                pred.add((i, j))
    else:  # one_to_many
        for j in range(n):
            i = int(torch.argmax(mat[:, j]).item())
            if float(mat[i, j].item()) >= threshold:
                pred.add((i, j))
    return pred


def evaluate_rows(
    model: SystemOneModel,
    rows: list[dict],
    threshold: float = 0.5,
    batch_size: int = 8,
    use_bf16: bool = False,
) -> dict[str, float]:
    model.eval()
    tp = fp = fn = 0
    exact_sets = 0
    cal_probs: list[float] = []
    cal_labels: list[int] = []

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            outs = model.forward_align_batch(batch, use_bf16=use_bf16)
            for row, out in zip(batch, outs):
                mat = out["match_probs"][0].detach().cpu()
                m, n = mat.shape
                gold = {(int(a), int(b)) for a, b in row["matches"]}
                for i in range(m):
                    for j in range(n):
                        cal_probs.append(float(mat[i, j].item()))
                        cal_labels.append(1 if (i, j) in gold else 0)

                pred = decode_matches(mat, row.get("mode", "one_to_one"), threshold)
                tp += len(pred & gold)
                fp += len(pred - gold)
                fn += len(gold - pred)
                if pred == gold:
                    exact_sets += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "exact_set": exact_sets / max(1, len(rows)),
        "brier": compute_brier(cal_probs, cal_labels),
        "ece": compute_ece(cal_probs, cal_labels),
    }


def calibrate_temperature(
    model: SystemOneModel,
    val_rows: list[dict],
    brier_weight: float = 0.5,
    batch_size: int = 8,
    use_bf16: bool = False,
) -> float:
    """Cache pooled validation embeddings once, then fit `align_head.log_temp` in float32."""
    orig_req = {name: p.requires_grad for name, p in model.named_parameters()}
    cached_embs = model.extract_align_embeddings(val_rows, batch_size=batch_size, use_bf16=use_bf16)

    for p in model.parameters():
        p.requires_grad_(False)
    model.align_head.log_temp.requires_grad_(True)
    model.eval()

    opt = torch.optim.Adam([model.align_head.log_temp], lr=0.05)
    for _ in range(50):
        opt.zero_grad()
        step_losses = []
        for row, (l_emb, r_emb) in zip(val_rows, cached_embs):
            mode = row.get("mode", "one_to_one")
            out = model.align_head(l_emb, r_emb, mode=mode)
            gold = [(int(a), int(b)) for a, b in row["matches"]]
            step_losses.append(align_loss(out, gold, len(row["left"]), len(row["right"]), mode=mode, brier_weight=brier_weight))
        total_loss = torch.stack(step_losses).mean()
        total_loss.backward()
        opt.step()

    for name, p in model.named_parameters():
        p.requires_grad_(orig_req[name])
    return float(model.align_head.temperature.item())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train System-One Align model.")
    ap.add_argument("--backbone", choices=["tiny", "hf"], default="tiny")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data-dir", default="data/align-disjoint")
    ap.add_argument("--out-dir", default="checkpoints/align-tiny-disjoint")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--brier-weight", type=float, default=0.5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    if args.max_val > 0:
        val_rows = val_rows[: args.max_val]

    device = torch.device("cuda" if torch.cuda.is_available() and args.backbone == "hf" else "cpu")
    use_bf16 = args.bf16 or (args.backbone == "hf" and device.type == "cuda")

    model = SystemOneModel(
        backbone_kind=args.backbone,
        model_name=args.base_model,
        gradient_checkpointing=args.grad_checkpointing,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)

    micro_batches_per_epoch = max(1, math.ceil(len(train_rows) / args.batch_size))
    optim_steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / args.grad_accum))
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
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        rng = random.Random(args.seed + epoch)
        shuffled = list(train_rows)
        rng.shuffle(shuffled)

        total_loss = 0.0
        n_examples = 0
        optimizer.zero_grad()

        batches = [shuffled[i : i + args.batch_size] for i in range(0, len(shuffled), args.batch_size)]
        for step, batch in enumerate(batches, 1):
            outs = model.forward_align_batch(batch, use_bf16=use_bf16)
            batch_losses = []
            for row, out in zip(batch, outs):
                gold = [(int(a), int(b)) for a, b in row["matches"]]
                batch_losses.append(
                    align_loss(
                        out,
                        gold,
                        len(row["left"]),
                        len(row["right"]),
                        mode=row.get("mode", "one_to_one"),
                        brier_weight=args.brier_weight,
                    )
                )
            loss = torch.stack(batch_losses).mean()
            (loss / args.grad_accum).backward()
            total_loss += float(loss.item()) * len(batch)
            n_examples += len(batch)

            if step % args.grad_accum == 0 or step == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    f"  [epoch {epoch} step {step}/{len(batches)}] "
                    f"running_loss={total_loss / max(1, n_examples):.4f} lr={scheduler.get_last_lr()[0]:.2e}"
                )

        avg_loss = total_loss / max(1, n_examples)
        metrics = evaluate_rows(model, val_rows, batch_size=args.batch_size, use_bf16=use_bf16)
        ep_sec = time.perf_counter() - t_ep
        print(
            f"Epoch {epoch}/{args.epochs} ({ep_sec:.1f}s) | loss={avg_loss:.4f} | "
            f"val P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
            f"Exact={metrics['exact_set']:.3f} Brier={metrics['brier']:.4f} ECE={metrics['ece']:.4f}"
        )

        if metrics["f1"] >= best_f1:
            best_f1 = metrics["f1"]
            model.save_checkpoint(out_dir / "best.pt", metadata={"epoch": epoch, "val": metrics})

    if args.calibrate:
        # Reload best weights in-place so a second 4B backbone copy is never allocated in VRAM.
        payload = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(payload["state_dict"], strict=False)
        temp = calibrate_temperature(
            model,
            val_rows,
            brier_weight=args.brier_weight,
            batch_size=args.batch_size,
            use_bf16=use_bf16,
        )
        cal_metrics = evaluate_rows(model, val_rows, batch_size=args.batch_size, use_bf16=use_bf16)
        print(
            f"Post-hoc calibration T={temp:.3f} | "
            f"val F1={cal_metrics['f1']:.3f} Brier={cal_metrics['brier']:.4f} ECE={cal_metrics['ece']:.4f}"
        )
        model.save_checkpoint(out_dir / "best.pt", metadata={"calibrated_temp": temp, "val": cal_metrics})


if __name__ == "__main__":
    main()
