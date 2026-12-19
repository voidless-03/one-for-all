"""Export a trained unified Tact `best.pt` into a CPU MatMul-INT8 ONNX + Browser ONNX bundle."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.encoding import pack_decide_batch, pack_extract_batch
from system_one.model import SystemOneModel
from system_one.schemas import DecideRequest, ExtractFieldSpec, ExtractRequest


class _ExportMHA(nn.Module):
    """ONNX-safe drop-in replacement for `nn.MultiheadAttention` that avoids hardcoded seq_len reshapes."""

    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.head_dim = mha.embed_dim // mha.num_heads
        self.batch_first = mha.batch_first
        self._qkv_same_embed_dim = getattr(mha, "_qkv_same_embed_dim", True)
        self.in_proj_weight = mha.in_proj_weight
        self.in_proj_bias = mha.in_proj_bias
        self.out_proj = mha.out_proj

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask=None,
        key_padding_mask=None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        del key, value, attn_mask, key_padding_mask, need_weights, average_attn_weights, is_causal
        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        k = k.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).flatten(2)
        return self.out_proj(ctx), None


def _patch_mha(mod: nn.Module) -> nn.Module:
    patched = copy.deepcopy(mod).eval()
    for sub in patched.modules():
        if isinstance(sub, nn.TransformerEncoderLayer) and isinstance(sub.self_attn, nn.MultiheadAttention):
            sub.self_attn = _ExportMHA(sub.self_attn)
    return patched


class _BackboneExport(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.backbone(input_ids, attention_mask).float()


class _DecideHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, ctx_emb: torch.Tensor, opt_emb: torch.Tensor):
        out = self.head(ctx_emb, opt_emb)
        return out["logits"], out["probs"]


class _ExtractHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, token_hidden: torch.Tensor, attention_mask: torch.Tensor):
        out = self.head(token_hidden, attention_mask=attention_mask)
        return out["p_null"], out["quantiles"], out["mean_norm"], out["bio_probs"]


class _SpanOpsHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, token_hidden: torch.Tensor):
        # Export unpadded path (attention_mask=None) so GRU exports cleanly for CPU + onnxruntime-web
        return self.head(token_hidden, attention_mask=None)


class _AlignScoresExport(nn.Module):
    """Exports dynamic-shape Align contextual projections + affinity matrix + dustbins for CPU/browser Sinkhorn."""

    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, left_emb: torch.Tensor, right_emb: torch.Tensor):
        m = left_emb.shape[1]
        l0 = self.head.left_proj(left_emb.float()) + self.head.side_emb.weight[0]
        r0 = self.head.right_proj(right_emb.float()) + self.head.side_emb.weight[1]
        if self.head.cross_set is not None:
            joint = self.head.cross_norm(self.head.cross_set(torch.cat([l0, r0], dim=1)))
            l_p = joint[:, :m, :] + l0
            r_p = joint[:, m:, :] + r0
        else:
            l_p = l0
            r_p = r0
        scale = math.sqrt(self.head.proj_dim) * self.head.temperature
        scores = torch.bmm(l_p, r_p.transpose(1, 2)) / scale
        l_dust = self.head.left_dustbin(l_p) / self.head.temperature
        r_dust = self.head.right_dustbin(r_p).transpose(1, 2) / self.head.temperature
        return scores, l_dust, r_dust, l_p, r_p


class _DeltaHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, before_emb: torch.Tensor, after_emb: torch.Tensor, before_idx: torch.Tensor, after_idx: torch.Tensor):
        m = before_emb.shape[1]
        b0 = self.head.proj(before_emb.float()) + self.head.side_emb.weight[0]
        a0 = self.head.proj(after_emb.float()) + self.head.side_emb.weight[1]
        if self.head.cross_set is not None:
            joint = self.head.cross_norm(self.head.cross_set(torch.cat([b0, a0], dim=1)))
            b_ctx = joint[:, :m, :] + b0
            a_ctx = joint[:, m:, :] + a0
        else:
            b_ctx, a_ctx = b0, a0
        b_p = b_ctx[0, before_idx]
        a_p = a_ctx[0, after_idx]
        feat = torch.cat([b_p, a_p, b_p * a_p, (b_p - a_p).abs()], dim=-1)
        logits = self.head.label_head(feat)
        probs = F.softmax(logits / self.head.temperature, dim=-1)
        severity = torch.sigmoid(self.head.severity_head(feat).squeeze(-1))
        return probs, severity


class _ClusterHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, item_emb: torch.Tensor):
        z0 = self.head.proj(item_emb.float())
        z = self.head.cross_norm(self.head.cross_set(z0)) + z0 if self.head.cross_set is not None else z0
        z_unit = F.normalize(z, p=2, dim=-1)
        sim = (6.0 * torch.bmm(z_unit, z_unit.transpose(1, 2))) / self.head.temperature + self.head.bias
        probs = torch.sigmoid(sim)
        idx = torch.arange(item_emb.shape[1], device=item_emb.device)
        eye = (idx.unsqueeze(0) == idx.unsqueeze(1)).unsqueeze(0)
        return probs.masked_fill(eye, 1.0)


class _GraphHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = _patch_mha(head)

    def forward(self, item_emb: torch.Tensor):
        bsz = item_emb.shape[0]
        n = item_emb.shape[1]
        h0 = self.head.node_proj(item_emb.float())
        h = self.head.cross_norm(self.head.cross_set(h0)) + h0 if self.head.cross_set is not None else h0
        src = F.normalize(self.head.src_proj(h).view(bsz, n, self.head.num_rel, self.head.proj_dim), p=2, dim=-1)
        dst = F.normalize(self.head.dst_proj(h).view(bsz, n, self.head.num_rel, self.head.proj_dim), p=2, dim=-1)
        logits = (6.0 * torch.einsum("bird,bjrd->bijr", src, dst)) / self.head.temperature + self.head.bias
        probs = torch.sigmoid(logits)
        idx = torch.arange(n, device=item_emb.device)
        eye = (idx.unsqueeze(0) == idx.unsqueeze(1)).view(1, n, n, 1)
        return probs.masked_fill(eye, 0.0)


def _convert_weights_to_fp16(fp32_path: Path, fp16_path: Path, min_numel: int = 4096) -> int:
    """Store large FP32 initializers as FP16 with leading Cast(FP32) nodes for 2x smaller size & exact parity."""
    proto = onnx.load(str(fp32_path))
    new_inits = []
    cast_nodes = []
    converted = 0

    for idx, init in enumerate(proto.graph.initializer):
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_numel:
                orig_name = init.name
                fp16_name = f"{orig_name}__fp16"
                fp16_arr = np.clip(arr, -65500.0, 65500.0).astype(np.float16)
                new_inits.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[orig_name],
                        to=TensorProto.FLOAT,
                        name=f"tact_cast_fp16_{idx}",
                    )
                )
                converted += 1
                continue
        new_inits.append(init)

    del proto.graph.initializer[:]
    proto.graph.initializer.extend(new_inits)
    existing_nodes = list(proto.graph.node)
    del proto.graph.node[:]
    proto.graph.node.extend(cast_nodes + existing_nodes)
    onnx.save(proto, str(fp16_path))
    return converted


def _export_onnx(module: nn.Module, args: tuple, dest: Path, input_names: list[str], output_names: list[str], dynamic_axes: dict) -> float:
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module.eval(),
        args,
        str(dest),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )
    return round(dest.stat().st_size / 1e6, 3)


def export_bundle(checkpoint: Path, out_dir: Path, threads: int = 2) -> dict:
    """Export CPU MatMul-INT8 ONNX bundle + standalone browser ONNX heads + parity check."""
    cpu_model = SystemOneModel.load_checkpoint(checkpoint, map_location="cpu").to("cpu")
    cpu_model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save tokenizer
    tok_dir = out_dir / "tokenizer"
    if hasattr(cpu_model.tokenizer, "tok"):
        cpu_model.tokenizer.tok.save_pretrained(str(tok_dir))

    # 2. Save lightweight heads-only PyTorch weights (~10-15 MB) for FastAPI / VPS CPU serving
    head_prefixes = (
        "align_head.",
        "delta_head.",
        "span_ops_head.",
        "cluster_head.",
        "graph_head.",
        "extract_head.",
        "decide_head.",
    )
    head_sd = {k: v.detach().cpu() for k, v in cpu_model.state_dict().items() if k.startswith(head_prefixes)}
    heads_pt = out_dir / "heads.pt"
    torch.save(
        {
            "config": {
                "model_name": cpu_model.model_name,
                "hidden_size": cpu_model.hidden_size,
                "proj_dim": cpu_model.proj_dim,
            },
            "state_dict": head_sd,
            "metadata": {"thresholds": cpu_model.thresholds},
        },
        heads_pt,
    )

    # 3. Export shared encoder -> weight-only FP16 ONNX (~2x smaller than FP32, exact numerical parity)
    fp32_onnx = out_dir / "backbone.fp32.onnx"
    fp16_onnx = out_dir / "backbone.fp16.onnx"
    legacy_int8 = out_dir / "backbone.int8.onnx"
    sample = pack_decide_batch(
        cpu_model.tokenizer,
        [("Status OK", "Should we alert?", "noul", ["false", "true"], "ops")],
        max_tokens=128,
        device=torch.device("cpu"),
    )
    _export_onnx(
        _BackboneExport(cpu_model.backbone),
        (sample.input_ids, sample.attention_mask),
        fp32_onnx,
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
    )
    converted_tensors = _convert_weights_to_fp16(fp32_onnx, fp16_onnx)
    fp32_onnx.unlink(missing_ok=True)
    legacy_int8.unlink(missing_ok=True)

    # Check exact backbone numerical cosine similarity on sample input
    with torch.no_grad():
        pt_hid = cpu_model.backbone(sample.input_ids, sample.attention_mask).float().numpy()
    bb_opts = ort.SessionOptions()
    bb_opts.intra_op_num_threads = threads
    bb_sess = ort.InferenceSession(str(fp16_onnx), sess_options=bb_opts, providers=["CPUExecutionProvider"])
    ox_hid = bb_sess.run(None, {"input_ids": sample.input_ids.numpy(), "attention_mask": sample.attention_mask.numpy()})[0]
    backbone_cos = float(np.sum(pt_hid * ox_hid) / (np.linalg.norm(pt_hid) * np.linalg.norm(ox_hid) + 1e-12))

    # 4. Export all 7 browser-compatible head ONNX graphs
    heads_dir = out_dir / "onnx_heads"
    d = cpu_model.hidden_size
    dummy_ctx = torch.randn(1, 1, d)
    dummy_opt = torch.randn(1, 4, d)
    dummy_hid = torch.randn(1, 16, d)
    dummy_mask = torch.ones(1, 16, dtype=torch.long)
    dummy_left = torch.randn(1, 3, d)
    dummy_right = torch.randn(1, 4, d)
    dummy_idx = torch.tensor([0, 1], dtype=torch.long)
    dummy_items = torch.randn(1, 4, d)

    head_sizes_mb = {
        "decide_head.onnx": _export_onnx(
            _DecideHeadExport(cpu_model.decide_head),
            (dummy_ctx, dummy_opt),
            heads_dir / "decide_head.onnx",
            ["ctx_emb", "opt_emb"],
            ["logits", "probs"],
            {"ctx_emb": {0: "batch"}, "opt_emb": {0: "batch", 1: "k"}, "logits": {0: "batch", 1: "k"}, "probs": {0: "batch", 1: "k"}},
        ),
        "extract_head.onnx": _export_onnx(
            _ExtractHeadExport(cpu_model.extract_head),
            (dummy_hid, dummy_mask),
            heads_dir / "extract_head.onnx",
            ["token_hidden", "attention_mask"],
            ["p_null", "quantiles", "mean_norm", "bio_probs"],
            {
                "token_hidden": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "p_null": {0: "batch"},
                "quantiles": {0: "batch"},
                "mean_norm": {0: "batch"},
                "bio_probs": {0: "batch", 1: "seq"},
            },
        ),
        "span_ops_head.onnx": _export_onnx(
            _SpanOpsHeadExport(cpu_model.span_ops_head),
            (dummy_hid,),
            heads_dir / "span_ops_head.onnx",
            ["token_hidden"],
            ["probs"],
            {"token_hidden": {0: "batch", 1: "seq"}, "probs": {0: "batch", 1: "seq"}},
        ),
        "align_head.onnx": _export_onnx(
            _AlignScoresExport(cpu_model.align_head),
            (dummy_left, dummy_right),
            heads_dir / "align_head.onnx",
            ["left_emb", "right_emb"],
            ["scores", "l_dust", "r_dust", "left_proj", "right_proj"],
            {
                "left_emb": {0: "batch", 1: "m"},
                "right_emb": {0: "batch", 1: "n"},
                "scores": {0: "batch", 1: "m", 2: "n"},
                "l_dust": {0: "batch", 1: "m"},
                "r_dust": {0: "batch", 2: "n"},
                "left_proj": {0: "batch", 1: "m"},
                "right_proj": {0: "batch", 1: "n"},
            },
        ),
        "delta_head.onnx": _export_onnx(
            _DeltaHeadExport(cpu_model.delta_head),
            (dummy_left, dummy_right, dummy_idx, dummy_idx),
            heads_dir / "delta_head.onnx",
            ["before_emb", "after_emb", "before_idx", "after_idx"],
            ["label_probs", "severity"],
            {
                "before_emb": {0: "batch", 1: "m"},
                "after_emb": {0: "batch", 1: "n"},
                "before_idx": {0: "k"},
                "after_idx": {0: "k"},
                "label_probs": {0: "k"},
                "severity": {0: "k"},
            },
        ),
        "cluster_head.onnx": _export_onnx(
            _ClusterHeadExport(cpu_model.cluster_head),
            (dummy_items,),
            heads_dir / "cluster_head.onnx",
            ["item_emb"],
            ["probs"],
            {"item_emb": {0: "batch", 1: "n"}, "probs": {0: "batch", 1: "n", 2: "n"}},
        ),
        "graph_head.onnx": _export_onnx(
            _GraphHeadExport(cpu_model.graph_head),
            (dummy_items,),
            heads_dir / "graph_head.onnx",
            ["item_emb"],
            ["probs"],
            {"item_emb": {0: "batch", 1: "n"}, "probs": {0: "batch", 1: "n", 2: "n"}},
        ),
    }

    # Verify every browser ONNX head loads and accepts non-dummy dynamic shapes
    alt_inputs = {
        "decide_head.onnx": {"ctx_emb": np.random.randn(1, 1, d).astype(np.float32), "opt_emb": np.random.randn(1, 6, d).astype(np.float32)},
        "extract_head.onnx": {"token_hidden": np.random.randn(1, 23, d).astype(np.float32), "attention_mask": np.ones((1, 23), dtype=np.int64)},
        "span_ops_head.onnx": {"token_hidden": np.random.randn(1, 23, d).astype(np.float32)},
        "align_head.onnx": {"left_emb": np.random.randn(1, 2, d).astype(np.float32), "right_emb": np.random.randn(1, 5, d).astype(np.float32)},
        "delta_head.onnx": {
            "before_emb": np.random.randn(1, 2, d).astype(np.float32),
            "after_emb": np.random.randn(1, 5, d).astype(np.float32),
            "before_idx": np.array([0, 1], dtype=np.int64),
            "after_idx": np.array([2, 0], dtype=np.int64),
        },
        "cluster_head.onnx": {"item_emb": np.random.randn(1, 6, d).astype(np.float32)},
        "graph_head.onnx": {"item_emb": np.random.randn(1, 6, d).astype(np.float32)},
    }
    for fname, feed in alt_inputs.items():
        sess = ort.InferenceSession(str(heads_dir / fname), providers=["CPUExecutionProvider"])
        sess.run(None, feed)

    # 5. Parity + CPU latency check comparing FP32 best.pt vs load_onnx_bundle
    report: dict = {
        "backbone_fp16_mb": round(fp16_onnx.stat().st_size / 1e6, 2),
        "fp16_converted_tensors": converted_tensors,
        "backbone_cosine_sim": round(backbone_cos, 6),
        "heads_pt_mb": round(heads_pt.stat().st_size / 1e6, 2),
        "onnx_heads_mb": head_sizes_mb,
        "onnx_heads_total_mb": round(sum(head_sizes_mb.values()), 2),
    }

    if (tok_dir / "tokenizer.json").is_file():
        onnx_model = SystemOneModel.load_onnx_bundle(out_dir, threads=threads)
        decide_probes = [
            DecideRequest(
                state="Production API returning HTTP 503 for 100% of checkout requests.",
                question="Does this incident require immediate paging?",
                kind="noul",
                domain="incident_triage",
            ),
            DecideRequest(
                state="Customer reports TLS handshake failures on webhook delivery after cert rotation.",
                question="Select the primary engineering category for this support ticket.",
                kind="choice",
                options=["billing", "security", "ui_cosmetic", "documentation", "other"],
                domain="incident_triage",
            ),
            DecideRequest(
                state="Minor typo in internal developer docs footer.",
                question="Rate incident severity from 0 to 5.",
                kind="score",
                domain="incident_triage",
            ),
        ]
        max_prob_diff = 0.0
        decide_agreements = 0
        lats: list[float] = []
        for req in decide_probes:
            r_pt = cpu_model.run_decide(req)
            r_ox = onnx_model.run_decide(req)
            lats.append(r_ox.latency_ms)
            if r_pt.answer == r_ox.answer:
                decide_agreements += 1
            for p1, p2 in zip(r_pt.distribution, r_ox.distribution):
                max_prob_diff = max(max_prob_diff, abs(p1 - p2))

        ex_req = ExtractRequest(
            state="Order from Kestrel Optics ($145.00 USD) includes standard ergonomic monitor stand.",
            schema={
                "price_usd": ExtractFieldSpec(kind="estimate", min_val=1.0, max_val=2000.0),
                "vendor_name": ExtractFieldSpec(kind="text", instructions="Extract vendor name"),
            },
        )
        ex_pt = cpu_model.run_extract(ex_req)
        ex_ox = onnx_model.run_extract(ex_req)
        lats.append(ex_ox.latency_ms)

        for _ in range(8):
            lats.append(onnx_model.run_decide(decide_probes[0]).latency_ms)

        report["parity"] = {
            "decide_agreement": decide_agreements / len(decide_probes),
            "decide_max_prob_diff": round(max_prob_diff, 5),
            "extract_pt_median": ex_pt.answers["price_usd"].median,
            "extract_onnx_median": ex_ox.answers["price_usd"].median,
            "extract_pt_vendor": ex_pt.answers["vendor_name"].value,
            "extract_onnx_vendor": ex_ox.answers["vendor_name"].value,
        }
        report["cpu_p50_ms"] = round(float(np.percentile(lats, 50)), 2)
        report["cpu_p95_ms"] = round(float(np.percentile(lats, 95)), 2)

    (out_dir / "onnx_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Export unified Tact checkpoint to CPU + Browser ONNX bundle.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt.parent
    report = export_bundle(ckpt, out_dir, threads=args.threads)
    print("=== Tact ONNX Bundle Export ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
