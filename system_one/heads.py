"""All 5 System-One PyTorch heads + log-domain Sinkhorn optimal transport + Brier/ECE calibration."""

from __future__ import annotations

import math
from collections import deque
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ALIGN_RELATIONS = ("exact", "partial", "fx_match", "split_match", "conflict")
DELTA_LABELS = ("unchanged", "added", "removed", "modified", "contradicts", "weakened")
PAIRED_DELTA_INDICES = (0, 3, 4, 5)
SPAN_OP_LABELS = ("KEEP", "REDACT_PII", "STRIP_INJECTION", "DELETE_BOILERPLATE", "SPLIT_CHUNK", "FLAG_POLICY")
GRAPH_RELATIONS = ("before", "causes", "blocks", "contradicts")


def _make_bidir_encoder(d_model: int, num_layers: int = 2) -> nn.TransformerEncoder:
    """Create a symmetric bidirectional TransformerEncoder over projected item/set embeddings."""
    nhead = 8
    while d_model % nhead != 0 and nhead > 1:
        nhead -= 1
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=d_model * 2,
        dropout=0.1,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)


# ---------------------------------------------------------------------------
# Calibration & Optimal-Transport Utilities
# ---------------------------------------------------------------------------

def log_sinkhorn(log_alpha: torch.Tensor, n_iters: int = 20) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp normalization over an augmented (M+1)x(N+1) score matrix.

    The last row (index M) and last column (index N) act as dustbin slack buckets so
    arbitrary numbers of left or right items can stay unmatched while every real item
    retains strict <= 1.0 marginal probability mass.
    """
    bsz, m1, n1 = log_alpha.shape
    m, n = m1 - 1, n1 - 1
    device, dtype = log_alpha.device, log_alpha.dtype

    # SuperGlue dustbin marginals: total row sum = M + N, total col sum = N + M.
    log_mu = torch.zeros(bsz, m1, device=device, dtype=dtype)
    log_mu[:, m] = math.log(max(n, 1))
    log_nu = torch.zeros(bsz, n1, device=device, dtype=dtype)
    log_nu[:, n] = math.log(max(m, 1))

    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)
    for _ in range(n_iters):
        u = log_mu - torch.logsumexp(log_alpha + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(log_alpha + u.unsqueeze(2), dim=1)

    return log_alpha + u.unsqueeze(2) + v.unsqueeze(1)


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over binary predictions."""
    if not probs:
        return 0.0
    p_t = torch.tensor(probs, dtype=torch.float32)
    y_t = torch.tensor(labels, dtype=torch.float32)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p_t >= lo) & (p_t <= hi if b == n_bins - 1 else p_t < hi)
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(p_t[mask].mean().item()) - float(y_t[mask].mean().item()))
    return float(ece)


def compute_brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared probability error (Brier score; lower is better)."""
    if not probs:
        return 0.0
    p_t = torch.tensor(probs, dtype=torch.float32)
    y_t = torch.tensor(labels, dtype=torch.float32)
    return float(((p_t - y_t) ** 2).mean().item())


# ---------------------------------------------------------------------------
# 1. AlignHead — Set-to-Set Bipartite / Many-to-One Matching Head
# ---------------------------------------------------------------------------

class AlignHead(nn.Module):
    """Bilinear affinity + bidirectional cross-set attention + Sinkhorn OT + pair relation head."""

    def __init__(self, hidden_size: int, proj_dim: int = 256, sinkhorn_iters: int = 20, cross_layers: int = 2):
        super().__init__()
        self.proj_dim = proj_dim
        self.sinkhorn_iters = sinkhorn_iters
        self.cross_layers = cross_layers

        self.left_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.right_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.side_emb = nn.Embedding(2, proj_dim)
        if cross_layers > 0:
            nhead = 8
            while proj_dim % nhead != 0 and nhead > 1:
                nhead -= 1
            cross_layer = nn.TransformerEncoderLayer(
                d_model=proj_dim,
                nhead=nhead,
                dim_feedforward=proj_dim * 2,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.cross_set: nn.Module | None = nn.TransformerEncoder(
                cross_layer, num_layers=cross_layers, enable_nested_tensor=False
            )
        else:
            self.cross_set = None
        self.cross_norm = nn.LayerNorm(proj_dim)

        self.left_dustbin = nn.Linear(proj_dim, 1)
        self.right_dustbin = nn.Linear(proj_dim, 1)
        self.corner_dustbin = nn.Parameter(torch.tensor(0.0))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

        self.relation_head = nn.Sequential(
            nn.Linear(proj_dim * 4, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, len(ALIGN_RELATIONS)),
        )

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward(
        self,
        left_emb: torch.Tensor,
        right_emb: torch.Tensor,
        mode: str = "one_to_one",
    ) -> dict[str, torch.Tensor]:
        """Compute calibrated match probabilities between left [B, M, D] and right [B, N, D]."""
        left_emb = left_emb.float()
        right_emb = right_emb.float()
        bsz, m, _ = left_emb.shape
        n = right_emb.shape[1]

        l0 = self.left_proj(left_emb) + self.side_emb.weight[0]
        r0 = self.right_proj(right_emb) + self.side_emb.weight[1]
        if self.cross_set is not None:
            joint = self.cross_norm(self.cross_set(torch.cat([l0, r0], dim=1)))
            l_p = joint[:, :m, :] + l0
            r_p = joint[:, m:, :] + r0
        else:
            l_p = l0
            r_p = r0

        scale = math.sqrt(self.proj_dim) * self.temperature
        scores = torch.bmm(l_p, r_p.transpose(1, 2)) / scale

        l_dust = self.left_dustbin(l_p) / self.temperature
        r_dust = self.right_dustbin(r_p).transpose(1, 2) / self.temperature
        corner = self.corner_dustbin.view(1, 1, 1).expand(bsz, 1, 1)

        top = torch.cat([scores, l_dust], dim=2)
        bottom = torch.cat([r_dust, corner], dim=2)
        aug_logits = torch.cat([top, bottom], dim=1)

        if mode == "one_to_one":
            log_probs = log_sinkhorn(aug_logits, n_iters=self.sinkhorn_iters)
            probs = log_probs.exp().clamp(0.0, 1.0)
            match_probs = probs[:, :m, :n]
            unmatched_left = probs[:, :m, n]
            unmatched_right = probs[:, m, :n]
        elif mode == "many_to_one":
            row_log_p = F.log_softmax(top, dim=-1)
            row_p = row_log_p.exp()
            match_probs = row_p[:, :, :n]
            unmatched_left = row_p[:, :, n]
            unmatched_right = torch.clamp(1.0 - match_probs, min=1e-6).prod(dim=1)
            log_probs = aug_logits
        elif mode == "one_to_many":
            col_logits = torch.cat([scores, r_dust], dim=1)
            col_p = F.softmax(col_logits, dim=1)
            match_probs = col_p[:, :m, :]
            unmatched_right = col_p[:, m, :]
            unmatched_left = torch.clamp(1.0 - match_probs, min=1e-6).prod(dim=2)
            log_probs = aug_logits
        else:
            raise ValueError(f"Unsupported align mode: {mode}")

        return {
            "scores": scores,
            "aug_logits": aug_logits,
            "log_probs": log_probs,
            "match_probs": match_probs,
            "unmatched_left": unmatched_left,
            "unmatched_right": unmatched_right,
            "left_proj": l_p,
            "right_proj": r_p,
        }

    def classify_pairs_logits(
        self,
        left_proj: torch.Tensor,
        right_proj: torch.Tensor,
        pairs: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Predict raw relation logits [K, num_relations] for selected (i, j) pairs (batch 0)."""
        if not pairs:
            return torch.empty(0, len(ALIGN_RELATIONS), device=left_proj.device)
        li = torch.tensor([i for i, _ in pairs], device=left_proj.device)
        rj = torch.tensor([j for _, j in pairs], device=left_proj.device)
        l_sel = left_proj[0, li]
        r_sel = right_proj[0, rj]
        feat = torch.cat([l_sel, r_sel, l_sel * r_sel, (l_sel - r_sel).abs()], dim=-1)
        return self.relation_head(feat)

    def classify_pairs(
        self,
        left_proj: torch.Tensor,
        right_proj: torch.Tensor,
        pairs: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Predict relation probabilities [K, num_relations] for selected (i, j) pairs (batch 0)."""
        if not pairs:
            return torch.empty(0, len(ALIGN_RELATIONS), device=left_proj.device)
        return F.softmax(self.classify_pairs_logits(left_proj, right_proj, pairs) / self.temperature, dim=-1)


def align_loss(
    out: dict[str, torch.Tensor],
    target_matches: list[tuple[int, int]],
    m: int,
    n: int,
    mode: str = "one_to_one",
    brier_weight: float = 0.5,
    head: AlignHead | None = None,
    target_relations: Sequence[str] | None = None,
) -> torch.Tensor:
    """NLL + Brier calibration + optional pair relation cross-entropy loss on one alignment example."""
    device = out["match_probs"].device
    eps = 1e-6
    match_p = out["match_probs"][0]
    unm_l = out["unmatched_left"][0]
    unm_r = out["unmatched_right"][0]

    matched_l = {i for i, _ in target_matches}
    matched_r = {j for _, j in target_matches}

    nll_terms = []
    for i, j in target_matches:
        nll_terms.append(-torch.log(torch.clamp(match_p[i, j], min=eps)))
    for i in range(m):
        if i not in matched_l:
            nll_terms.append(-torch.log(torch.clamp(unm_l[i], min=eps)))
    if mode != "many_to_one":
        for j in range(n):
            if j not in matched_r:
                nll_terms.append(-torch.log(torch.clamp(unm_r[j], min=eps)))

    nll = torch.stack(nll_terms).mean() if nll_terms else match_p.sum() * 0.0

    y_mat = torch.zeros((m, n), device=device, dtype=match_p.dtype)
    for i, j in target_matches:
        y_mat[i, j] = 1.0
    y_ul = torch.tensor([0.0 if i in matched_l else 1.0 for i in range(m)], device=device, dtype=match_p.dtype)
    y_ur = torch.tensor([0.0 if j in matched_r else 1.0 for j in range(n)], device=device, dtype=match_p.dtype)

    brier = ((match_p - y_mat) ** 2).mean() + 0.5 * (((unm_l - y_ul) ** 2).mean() + ((unm_r - y_ur) ** 2).mean())
    loss = nll + brier_weight * brier

    if head is not None and target_relations and target_matches and len(target_relations) == len(target_matches):
        rel_map = {r: idx for idx, r in enumerate(ALIGN_RELATIONS)}
        valid_pairs: list[tuple[int, int]] = []
        valid_ids: list[int] = []
        for pair, rname in zip(target_matches, target_relations):
            if rname in rel_map:
                valid_pairs.append(pair)
                valid_ids.append(rel_map[rname])
        if valid_pairs:
            logits = head.classify_pairs_logits(out["left_proj"], out["right_proj"], valid_pairs)
            rel_t = torch.tensor(valid_ids, dtype=torch.long, device=device)
            loss = loss + 0.35 * F.cross_entropy(logits / head.temperature, rel_t)

    return loss


# ---------------------------------------------------------------------------
# 2. DeltaHead — Semantic Diff & Contradiction Head
# ---------------------------------------------------------------------------

class DeltaHead(nn.Module):
    """Classifies paired (before_i, after_j) segments into semantic change categories + severity."""

    def __init__(self, hidden_size: int, proj_dim: int = 256, cross_layers: int = 2):
        super().__init__()
        self.proj_dim = proj_dim
        self.proj = nn.Sequential(nn.Linear(hidden_size, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.side_emb = nn.Embedding(2, proj_dim)
        self.cross_set: nn.Module | None = _make_bidir_encoder(proj_dim, cross_layers) if cross_layers > 0 else None
        self.cross_norm = nn.LayerNorm(proj_dim)
        self.label_head = nn.Linear(proj_dim * 4, len(DELTA_LABELS))
        self.severity_head = nn.Linear(proj_dim * 4, 1)
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward(self, before_emb: torch.Tensor, after_emb: torch.Tensor, pairs: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
        """Return label logits, probabilities [K, num_labels], and severity [K] for paired indices."""
        if not pairs:
            empty = torch.empty(0, len(DELTA_LABELS), device=before_emb.device)
            return {"label_logits": empty, "label_probs": empty, "severity": torch.empty(0, device=before_emb.device)}
        m = before_emb.shape[1]
        b0 = self.proj(before_emb.float()) + self.side_emb.weight[0]
        a0 = self.proj(after_emb.float()) + self.side_emb.weight[1]
        if self.cross_set is not None:
            joint = self.cross_norm(self.cross_set(torch.cat([b0, a0], dim=1)))
            b_ctx = joint[:, :m, :] + b0
            a_ctx = joint[:, m:, :] + a0
        else:
            b_ctx, a_ctx = b0, a0

        bi = torch.tensor([i for i, _ in pairs], device=before_emb.device)
        aj = torch.tensor([j for _, j in pairs], device=after_emb.device)
        b_p = b_ctx[0, bi]
        a_p = a_ctx[0, aj]
        feat = torch.cat([b_p, a_p, b_p * a_p, (b_p - a_p).abs()], dim=-1)
        logits = self.label_head(feat)
        return {
            "label_logits": logits,
            "label_probs": F.softmax(logits / self.temperature, dim=-1),
            "severity": torch.sigmoid(self.severity_head(feat).squeeze(-1)),
        }


def delta_loss(
    out: dict[str, torch.Tensor],
    target_label_ids: Sequence[int],
    target_severities: Sequence[float],
    brier_weight: float = 0.5,
) -> torch.Tensor:
    """Calibrated cross-entropy + Brier + severity smooth-L1 loss on paired segments."""
    if not target_label_ids:
        return out["label_probs"].sum() * 0.0
    device = out["label_logits"].device
    temp = torch.clamp(out["label_logits"].shape[0] and out["label_probs"].sum() * 0.0 + 1.0, min=1.0)  # no-op anchor
    del temp
    y_cls = torch.tensor(target_label_ids, dtype=torch.long, device=device)
    y_sev = torch.tensor(target_severities, dtype=torch.float32, device=device)
    scaled_logits = torch.log(torch.clamp(out["label_probs"], min=1e-6))
    ce = F.nll_loss(scaled_logits, y_cls)
    one_hot = F.one_hot(y_cls, num_classes=len(DELTA_LABELS)).float()
    brier = ((out["label_probs"] - one_hot) ** 2).mean()
    sev_loss = F.smooth_l1_loss(out["severity"], y_sev)
    return ce + brier_weight * brier + 0.5 * sev_loss


# ---------------------------------------------------------------------------
# 3. SpanOpsHead — Zero-Hallucination Token-Span Edit / Redact Tagger
# ---------------------------------------------------------------------------

class SpanOpsHead(nn.Module):
    """Bidirectional contextual per-token operation tagger for deterministic patching."""

    def __init__(self, hidden_size: int, proj_dim: int = 256):
        super().__init__()
        if proj_dim % 2 != 0:
            proj_dim += 1
        self.proj_dim = proj_dim
        self.in_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, proj_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            proj_dim,
            proj_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.1,
        )
        self.out_norm = nn.LayerNorm(proj_dim)
        self.out_proj = nn.Linear(proj_dim, len(SPAN_OP_LABELS))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward_logits(self, token_hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return raw per-token logits [B, T, num_ops] while ignoring right-padded tokens in BiGRU."""
        x = self.in_proj(token_hidden.float())
        seq_len = x.shape[1]
        if attention_mask is not None and bool((attention_mask == 0).any()):
            lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            gru_out, _ = self.gru(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True, total_length=seq_len)
        else:
            h, _ = self.gru(x)
        h = self.out_norm(h + x)
        return self.out_proj(h)

    def forward(self, token_hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return calibrated op probabilities [B, T, num_ops]."""
        logits = self.forward_logits(token_hidden, attention_mask=attention_mask)
        return F.softmax(logits / self.temperature, dim=-1)


def span_ops_loss(
    logits: torch.Tensor,
    probs: torch.Tensor,
    target_ids: torch.Tensor,
    keep_weight: float = 0.35,
    brier_weight: float = 0.5,
) -> torch.Tensor:
    """Class-weighted cross-entropy + Brier calibration loss over non-ignored (`!= -100`) tokens."""
    mask = target_ids != -100
    if not bool(mask.any()):
        return probs.sum() * 0.0
    valid_probs = torch.clamp(probs[mask], min=1e-6)
    valid_targets = target_ids[mask]
    class_weights = torch.ones(len(SPAN_OP_LABELS), device=probs.device, dtype=torch.float32)
    class_weights[0] = keep_weight  # KEEP is much more frequent than edit ops
    nll = F.nll_loss(torch.log(valid_probs), valid_targets, weight=class_weights)
    one_hot = F.one_hot(valid_targets, num_classes=len(SPAN_OP_LABELS)).float()
    brier = ((valid_probs - one_hot) ** 2).mean()
    del logits
    return nll + brier_weight * brier


def apply_span_ops(
    text: str,
    ops: Sequence[dict],
    redaction_mask: str = "[REDACTED]",
) -> tuple[str, list[str]]:
    """Deterministically apply sorted/non-overlapping span edits without rewriting untouched text.

    Args:
        text: Original source string.
        ops: Sequence of dicts/objects with `start`, `end`, and `op`.
        redaction_mask: Replacement string for `REDACT_PII`.

    Returns:
        (sanitized_text, chunks): patched string and semantic chunks split on `SPLIT_CHUNK`.
    """
    normalized: list[tuple[int, int, str]] = []
    for item in ops:
        start = item["start"] if isinstance(item, dict) else item.start
        end = item["end"] if isinstance(item, dict) else item.end
        op = item["op"] if isinstance(item, dict) else item.op
        if op == "KEEP":
            continue
        start = max(0, min(len(text), int(start)))
        end = max(start, min(len(text), int(end)))
        normalized.append((start, end, op))

    normalized.sort(key=lambda x: (x[0], x[1]))

    # Resolve overlaps cleanly, keeping earliest/non-overlapping spans.
    clean_ops: list[tuple[int, int, str]] = []
    cursor = 0
    for start, end, op in normalized:
        if start < cursor:
            continue
        clean_ops.append((start, end, op))
        cursor = end

    out_parts: list[str] = []
    chunks: list[str] = []
    chunk_buf: list[str] = []
    pos = 0

    for start, end, op in clean_ops:
        if start > pos:
            seg = text[pos:start]
            out_parts.append(seg)
            chunk_buf.append(seg)

        if op == "REDACT_PII":
            out_parts.append(redaction_mask)
            chunk_buf.append(redaction_mask)
        elif op in ("STRIP_INJECTION", "DELETE_BOILERPLATE"):
            pass
        elif op == "SPLIT_CHUNK":
            seg = text[start:end]
            out_parts.append(seg)
            chunk_buf.append(seg)
            joined = "".join(chunk_buf).strip()
            if joined:
                chunks.append(joined)
            chunk_buf = []
        elif op == "FLAG_POLICY":
            seg = text[start:end]
            out_parts.append(seg)
            chunk_buf.append(seg)

        pos = end

    if pos < len(text):
        tail = text[pos:]
        out_parts.append(tail)
        chunk_buf.append(tail)

    last_chunk = "".join(chunk_buf).strip()
    if last_chunk:
        chunks.append(last_chunk)

    sanitized = "".join(out_parts)
    if not chunks and sanitized.strip():
        chunks = [sanitized.strip()]
    return sanitized, chunks


# ---------------------------------------------------------------------------
# 4. ClusterHead — Symmetric Pairwise Co-Clustering Head
# ---------------------------------------------------------------------------

class ClusterHead(nn.Module):
    """Symmetric bidirectional attention + pairwise affinity matrix for correlation clustering."""

    def __init__(self, hidden_size: int, proj_dim: int = 256, cross_layers: int = 2):
        super().__init__()
        self.proj_dim = proj_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.cross_set: nn.Module | None = _make_bidir_encoder(proj_dim, cross_layers) if cross_layers > 0 else None
        self.cross_norm = nn.LayerNorm(proj_dim)
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward(self, item_emb: torch.Tensor) -> torch.Tensor:
        """Return symmetric [B, N, N] calibrated same-cluster probabilities."""
        z0 = self.proj(item_emb.float())
        z = self.cross_norm(self.cross_set(z0)) + z0 if self.cross_set is not None else z0
        z_unit = F.normalize(z, p=2, dim=-1)
        sim = (6.0 * torch.bmm(z_unit, z_unit.transpose(1, 2))) / self.temperature + self.bias
        probs = torch.sigmoid(sim)
        eye = torch.eye(probs.shape[1], device=probs.device, dtype=torch.bool).unsqueeze(0)
        return probs.masked_fill(eye, 1.0)


def cluster_loss(probs: torch.Tensor, cluster_ids: Sequence[int], brier_weight: float = 0.5) -> torch.Tensor:
    """Pairwise BCE + Brier calibration loss over all off-diagonal item pairs."""
    mat = probs[0]
    n = mat.shape[0]
    if n <= 1:
        return mat.sum() * 0.0
    c_t = torch.tensor(cluster_ids, dtype=torch.long, device=mat.device)
    target = (c_t.unsqueeze(0) == c_t.unsqueeze(1)).float()
    off_diag = ~torch.eye(n, device=mat.device, dtype=torch.bool)
    p = torch.clamp(mat[off_diag], min=1e-5, max=1.0 - 1e-5)
    y = target[off_diag]
    bce = F.binary_cross_entropy(p, y)
    brier = ((p - y) ** 2).mean()
    return bce + brier_weight * brier


def solve_clusters(prob_matrix: torch.Tensor, threshold: float = 0.6) -> list[dict]:
    """Connected-components + centrality clustering over an [N, N] symmetric affinity matrix."""
    n = prob_matrix.shape[0]
    mat = 0.5 * (prob_matrix + prob_matrix.T)
    visited = [False] * n
    clusters: list[dict] = []

    for i in range(n):
        if visited[i]:
            continue
        comp: list[int] = []
        queue = deque([i])
        visited[i] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in range(n):
                if not visited[nxt] and float(mat[cur, nxt].item()) >= threshold:
                    visited[nxt] = True
                    queue.append(nxt)
        comp.sort()
        # Pick representative with highest average similarity to cluster members.
        rep = max(comp, key=lambda idx: sum(float(mat[idx, other].item()) for other in comp) / len(comp))
        if len(comp) == 1:
            cohesion = 1.0
        else:
            pair_vals = [float(mat[a, b].item()) for idx_a, a in enumerate(comp) for b in comp[idx_a + 1:]]
            cohesion = sum(pair_vals) / len(pair_vals)
        clusters.append({
            "cluster_id": len(clusters),
            "representative": rep,
            "members": comp,
            "cohesion": round(cohesion, 4),
        })

    return clusters


# ---------------------------------------------------------------------------
# 5. GraphHead — Directed Pairwise DAG / Causal / Contradiction Matrix Head
# ---------------------------------------------------------------------------

class GraphHead(nn.Module):
    """Bidirectional node context + directed relation probabilities [B, N, N, R]."""

    def __init__(self, hidden_size: int, proj_dim: int = 128, cross_layers: int = 2):
        super().__init__()
        self.proj_dim = proj_dim
        self.ctx_dim = max(proj_dim, 128)
        self.num_rel = len(GRAPH_RELATIONS)
        self.node_proj = nn.Sequential(nn.Linear(hidden_size, self.ctx_dim), nn.LayerNorm(self.ctx_dim), nn.GELU())
        self.cross_set: nn.Module | None = _make_bidir_encoder(self.ctx_dim, cross_layers) if cross_layers > 0 else None
        self.cross_norm = nn.LayerNorm(self.ctx_dim)
        self.src_proj = nn.Linear(self.ctx_dim, proj_dim * self.num_rel)
        self.dst_proj = nn.Linear(self.ctx_dim, proj_dim * self.num_rel)
        self.bias = nn.Parameter(torch.zeros(self.num_rel))
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward(self, item_emb: torch.Tensor) -> torch.Tensor:
        """Return directed relation probabilities [B, N, N, R] with zeroed self-loops."""
        bsz, n, _ = item_emb.shape
        h0 = self.node_proj(item_emb.float())
        h = self.cross_norm(self.cross_set(h0)) + h0 if self.cross_set is not None else h0
        src = F.normalize(self.src_proj(h).view(bsz, n, self.num_rel, self.proj_dim), p=2, dim=-1)
        dst = F.normalize(self.dst_proj(h).view(bsz, n, self.num_rel, self.proj_dim), p=2, dim=-1)
        logits = (6.0 * torch.einsum("bird,bjrd->bijr", src, dst)) / self.temperature + self.bias
        probs = torch.sigmoid(logits)
        eye = torch.eye(n, device=probs.device, dtype=torch.bool).view(1, n, n, 1)
        return probs.masked_fill(eye, 0.0)


def graph_loss(
    probs: torch.Tensor,
    target_edges: Sequence[tuple[int, int, str]],
    n: int,
    pos_weight: float = 2.5,
    brier_weight: float = 0.5,
) -> torch.Tensor:
    """Weighted binary log-loss + Brier calibration loss over directed off-diagonal edges."""
    mat = probs[0]  # [N, N, R]
    if n <= 1:
        return mat.sum() * 0.0
    rel_idx = {r: idx for idx, r in enumerate(GRAPH_RELATIONS)}
    target = torch.zeros_like(mat)
    for src, dst, rel in target_edges:
        if 0 <= src < n and 0 <= dst < n and src != dst and rel in rel_idx:
            target[src, dst, rel_idx[rel]] = 1.0
    off_diag = ~torch.eye(n, device=mat.device, dtype=torch.bool).unsqueeze(-1).expand_as(mat)
    p = torch.clamp(mat[off_diag], min=1e-5, max=1.0 - 1e-5)
    y = target[off_diag]
    bce = -(pos_weight * y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean()
    brier = ((p - y) ** 2).mean()
    return bce + brier_weight * brier


def _creates_cycle(adj: dict[int, set[int]], src: int, dst: int) -> bool:
    """Return True if adding src -> dst creates a cycle (i.e. dst already reaches src)."""
    if src == dst:
        return True
    seen = {dst}
    stack = [dst]
    while stack:
        cur = stack.pop()
        if cur == src:
            return True
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def solve_dag(edges: Sequence[dict], n: int) -> tuple[list[dict], list[int]]:
    """Keep ordering edges cycle-free by dropping lowest-confidence cycles, then return Kahn's order."""
    ordering_rels = {"before", "blocks", "causes"}
    sorted_edges = sorted(
        edges,
        key=lambda e: -(e["p"] if isinstance(e, dict) else e.p),
    )

    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    kept: list[dict] = []

    for edge in sorted_edges:
        e_dict = edge if isinstance(edge, dict) else edge.model_dump()
        src, dst, rel = e_dict["source"], e_dict["target"], e_dict["relation"]
        if rel in ordering_rels:
            if _creates_cycle(adj, src, dst):
                continue
            adj[src].add(dst)
        kept.append(e_dict)

    # Kahn's topological sort over kept ordering edges.
    in_deg = {i: 0 for i in range(n)}
    for u in range(n):
        for v in adj[u]:
            in_deg[v] += 1
    q = deque(sorted(i for i in range(n) if in_deg[i] == 0))
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(adj[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    return kept, order


# ---------------------------------------------------------------------------
# 6. ExtractHead — Tact Extract: Nullable Spans, Numbers & Calibrated Quantiles
# ---------------------------------------------------------------------------

EXTRACT_BIO_LABELS = ("O", "B-VAL", "I-VAL")


def encode_log_norm(val: float, min_val: float, max_val: float) -> float:
    """Map `val` cleanly into [0, 1] using log1p spacing over [min_val, max_val]."""
    span = max(max_val - min_val, 1e-6)
    clamped = max(min_val, min(max_val, float(val)))
    return math.log1p(clamped - min_val) / math.log1p(span)


def decode_log_norm(u: float, min_val: float, max_val: float) -> float:
    """Inverse of `encode_log_norm`: maps normalized [0, 1] back to physical units."""
    span = max(max_val - min_val, 1e-6)
    u_c = max(0.0, min(1.0, float(u)))
    return float(min_val + math.expm1(u_c * math.log1p(span)))


class ExtractHead(nn.Module):
    """Unified zero-token extraction + quantile distribution estimation head."""

    def __init__(self, hidden_size: int, proj_dim: int = 256):
        super().__init__()
        self.proj_dim = proj_dim
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, proj_dim),
            nn.GELU(),
        )
        self.null_head = nn.Linear(proj_dim, 1)
        self.quantile_head = nn.Linear(proj_dim, 4)  # [q10_base, d50, d90, mean_raw]
        self.span_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, len(EXTRACT_BIO_LABELS)),
        )
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward(
        self,
        token_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute null prob [B], monotonic quantiles [B, 3] (p10<=p50<=p90), mean [B], and BIO probs [B, T, 3]."""
        h = token_hidden.float()
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)

        z = self.pool_proj(pooled)
        p_null = torch.sigmoid(self.null_head(z).squeeze(-1) / self.temperature)

        q_raw = self.quantile_head(z)
        l0 = q_raw[:, 0]
        l1 = l0 + F.softplus(q_raw[:, 1]) + 1e-4
        l2 = l1 + F.softplus(q_raw[:, 2]) + 1e-4
        quantiles = torch.sigmoid(torch.stack([l0, l1, l2], dim=-1))  # strictly monotonic [p10, p50, p90]
        mean_norm = torch.sigmoid(q_raw[:, 3])

        bio_logits = self.span_head(h)
        bio_probs = F.softmax(bio_logits / self.temperature, dim=-1)
        return {
            "p_null": p_null,
            "quantiles": quantiles,
            "mean_norm": mean_norm,
            "bio_logits": bio_logits,
            "bio_probs": bio_probs,
        }


def extract_estimate_loss(
    quantiles: torch.Tensor,
    mean_norm: torch.Tensor,
    target_quantiles: torch.Tensor,
    target_mean: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pinball quantile loss for (p10, p50, p90) + smooth-L1 on normalized mean."""
    qs = torch.tensor([0.1, 0.5, 0.9], device=quantiles.device, dtype=quantiles.dtype).view(1, 3)
    diff = target_quantiles - quantiles
    pinball = torch.maximum(qs * diff, (qs - 1.0) * diff).mean(dim=-1)
    mean_err = F.smooth_l1_loss(mean_norm, target_mean, reduction="none")
    per_ex = pinball + 0.5 * mean_err
    if mask is not None:
        m = mask.float()
        return (per_ex * m).sum() / m.sum().clamp(min=1.0)
    return per_ex.mean()


def extract_span_loss(
    p_null: torch.Tensor,
    bio_probs: torch.Tensor,
    target_null: torch.Tensor,
    target_bio: torch.Tensor,
    mask: torch.Tensor | None = None,
    val_weight: float = 2.0,
) -> torch.Tensor:
    """Nullable BCE loss + BIO sequence tagging loss over non-ignored (`!= -100`) tokens."""
    p_null_c = torch.clamp(p_null, min=1e-5, max=1.0 - 1e-5)
    null_bce_vec = -(
        target_null * torch.log(p_null_c) + (1.0 - target_null) * torch.log(1.0 - p_null_c)
    )
    if mask is not None:
        m = mask.float()
        null_loss = (null_bce_vec * m).sum() / m.sum().clamp(min=1.0)
    else:
        null_loss = null_bce_vec.mean()

    if mask is not None:
        active_tok = (mask.unsqueeze(-1) & (target_bio != -100))
    else:
        active_tok = target_bio != -100

    if bool(active_tok.any()):
        vp = torch.clamp(bio_probs[active_tok], min=1e-6)
        vy = target_bio[active_tok]
        w = torch.tensor([1.0, val_weight, val_weight], device=vp.device, dtype=torch.float32)
        bio_nll = F.nll_loss(torch.log(vp), vy, weight=w)
    else:
        bio_nll = bio_probs.sum() * 0.0

    return null_loss + bio_nll


def decode_bio_spans(
    text: str,
    offsets: Sequence[tuple[int, int]],
    bio_probs_row: torch.Tensor,
) -> list[tuple[str, float]]:
    """Decode contiguous `B-VAL`/`I-VAL` spans from BIO probabilities -> list[(snippet, conf)]."""
    preds = torch.argmax(bio_probs_row, dim=-1).tolist()
    confs = torch.max(bio_probs_row, dim=-1).values.tolist()
    spans: list[tuple[int, int, list[float]]] = []
    cur_s, cur_e = -1, -1
    cur_ps: list[float] = []

    for tok_i, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            if cur_s >= 0:
                spans.append((cur_s, cur_e, cur_ps))
                cur_s, cur_e, cur_ps = -1, -1, []
            continue
        lbl = preds[tok_i]
        p = float(confs[tok_i])
        if lbl == 1 or (lbl == 2 and cur_s < 0):
            if cur_s >= 0:
                spans.append((cur_s, cur_e, cur_ps))
            cur_s, cur_e, cur_ps = cs, ce, [p]
        elif lbl == 2 and cur_s >= 0 and cs <= cur_e + 1:
            cur_e = max(cur_e, ce)
            cur_ps.append(p)
        else:
            if cur_s >= 0:
                spans.append((cur_s, cur_e, cur_ps))
                cur_s, cur_e, cur_ps = -1, -1, []

    if cur_s >= 0:
        spans.append((cur_s, cur_e, cur_ps))

    results: list[tuple[str, float]] = []
    for s, e, ps in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            results.append((text[s:e], sum(ps) / len(ps)))
    return results


# ---------------------------------------------------------------------------
# 7. DecideHead — Tact Decide: Calibrated Yes/No, Choice & Ordered Score
# ---------------------------------------------------------------------------


class DecideHead(nn.Module):
    """Cross-attentive context-to-option scorer for calibrated noul, choice, and score decisions."""

    def __init__(self, hidden_size: int, proj_dim: int = 256, cross_layers: int = 1):
        super().__init__()
        self.proj_dim = proj_dim
        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.opt_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.role_emb = nn.Embedding(2, proj_dim)
        self.cross_set: nn.Module | None = _make_bidir_encoder(proj_dim, cross_layers) if cross_layers > 0 else None
        self.cross_norm = nn.LayerNorm(proj_dim)
        self.score_mlp = nn.Sequential(
            nn.Linear(proj_dim * 4, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.clamp(self.log_temp.exp(), min=0.05, max=20.0)

    def forward(
        self,
        ctx_emb: torch.Tensor,
        opt_emb: torch.Tensor,
        opt_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute option logits `[B, K]` and calibrated probabilities `[B, K]` with optional padding mask."""
        c0 = self.ctx_proj(ctx_emb.float()) + self.role_emb.weight[0]
        o0 = self.opt_proj(opt_emb.float()) + self.role_emb.weight[1]
        if self.cross_set is not None:
            joint_in = torch.cat([c0, o0], dim=1)
            if opt_mask is not None:
                ctx_valid = torch.zeros((ctx_emb.shape[0], 1), dtype=torch.bool, device=opt_mask.device)
                src_pad_mask = torch.cat([ctx_valid, ~opt_mask.bool()], dim=1)
                joint = self.cross_norm(self.cross_set(joint_in, src_key_padding_mask=src_pad_mask))
            else:
                joint = self.cross_norm(self.cross_set(joint_in))
            c = joint[:, :1, :] + c0
            o = joint[:, 1:, :] + o0
        else:
            c, o = c0, o0

        c_exp = c.expand(-1, o.shape[1], -1)
        feat = torch.cat([o, c_exp, o * c_exp, (o - c_exp).abs()], dim=-1)
        logits = self.score_mlp(feat).squeeze(-1)
        if opt_mask is not None:
            valid = opt_mask.bool()
            logits = logits.masked_fill(~valid, -1e4)
            probs = F.softmax(logits / self.temperature, dim=-1) * valid.float()
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            probs = F.softmax(logits / self.temperature, dim=-1)
        return {"logits": logits, "probs": probs}


def decide_loss(
    out: dict[str, torch.Tensor],
    target_probs: Sequence[float] | torch.Tensor,
    kind: str = "choice",
    brier_weight: float = 0.5,
    rps_weight: float = 0.5,
    temp: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Calibrated soft cross-entropy + Brier + optional Ranked Probability Score (for `score` decisions)."""
    probs = out["probs"]
    logits = out["logits"]
    if probs.dim() == 2:
        probs = probs[0]
        logits = logits[0]

    tgt = (
        target_probs.to(device=probs.device, dtype=torch.float32)
        if isinstance(target_probs, torch.Tensor)
        else torch.tensor(target_probs, dtype=torch.float32, device=probs.device)
    )
    tgt = torch.clamp(tgt, min=0.0)
    tgt = tgt / torch.clamp(tgt.sum(), min=1e-6)

    # Note: out['probs'] already applied head temperature; allow explicit temp override only if caller passes a Tensor != 1
    log_p = F.log_softmax(logits / (temp if isinstance(temp, torch.Tensor) else 1.0), dim=-1)
    if not isinstance(temp, torch.Tensor):
        log_p = torch.log(torch.clamp(probs, min=1e-6))

    ce = -(tgt * log_p).sum()
    brier = ((probs - tgt) ** 2).mean()
    loss = ce + brier_weight * brier
    if kind == "score":
        rps = ((probs.cumsum(dim=-1) - tgt.cumsum(dim=-1)) ** 2).mean()
        loss = loss + rps_weight * rps
    return loss


def decide_loss_batch(
    out: dict[str, torch.Tensor],
    target_probs: torch.Tensor,
    opt_mask: torch.Tensor,
    is_score: torch.Tensor,
    brier_weight: float = 0.5,
    rps_weight: float = 0.5,
) -> torch.Tensor:
    """Vectorized batch soft-CE + Brier + optional RPS loss with variable-K padding mask."""
    probs = out["probs"].float()
    valid = opt_mask.bool()
    valid_f = valid.float()

    tgt = torch.clamp(target_probs.float(), min=0.0) * valid_f
    tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    log_p = torch.where(valid, torch.log(torch.clamp(probs, min=1e-7)), torch.zeros_like(probs))
    ce = -(tgt * log_p).sum(dim=-1).mean()
    k_counts = valid_f.sum(dim=-1).clamp(min=1.0)
    brier = (((probs - tgt) ** 2) * valid_f).sum(dim=-1) / k_counts

    loss = ce + brier_weight * brier.mean()
    if bool(is_score.any()):
        diff_cdf = probs.cumsum(dim=-1) - tgt.cumsum(dim=-1)
        rps_vec = (((diff_cdf ** 2) * valid_f).sum(dim=-1)) / k_counts
        sc_m = is_score.float()
        loss = loss + rps_weight * ((rps_vec * sc_m).sum() / sc_m.sum().clamp(min=1.0))
    return loss
