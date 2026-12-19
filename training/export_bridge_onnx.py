"""Export `MultimodalBridge` sub-modules from `checkpoints/ofa-vision/vision_adapters.pt` to pure ONNX.

Outputs into `checkpoints/ofa-vision/onnx_bridge/`:
  - `text_proj.onnx`      : `text_emb [B, D]` -> `proj_emb [B, D]`
  - `decide_fusion.onnx`  : `(media_emb [B, D], q_emb [B, D])` -> `fused_ctx [B, 1, D]`
  - `noul_head.onnx`      : `(media_emb [B, D], q_emb [B, D])` -> `logits [B, 2]`
  - `delta_mlp.onnx`      : `(before_emb [P, D], after_emb [P, D])` -> `(logits [P, 6], severity [P])`
  - `frame_graph.onnx`    : `frames_emb [B, K, D]` -> `logits [B, K, K, 4]`
  - `bridge_params.json`  : scalar calibration params (`logit_scale`, `decide_alpha`, `pair_scale`, `pair_bias`, `align_dustbin`)
  - `bridge_report.json`  : sizes and PyTorch vs ONNX Runtime parity (`max_abs_diff`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.multimodal import MultimodalBridge


class _TextProjExport(nn.Module):
    def __init__(self, bridge: MultimodalBridge):
        super().__init__()
        self.bridge = bridge

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        return self.bridge.project_text(text_emb)


class _DecideFusionExport(nn.Module):
    def __init__(self, bridge: MultimodalBridge):
        super().__init__()
        self.bridge = bridge

    def forward(self, media_emb: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        return self.bridge.fuse_decide_context(media_emb, q_emb)


class _NoulHeadExport(nn.Module):
    def __init__(self, bridge: MultimodalBridge):
        super().__init__()
        self.bridge = bridge

    def forward(self, media_emb: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        return self.bridge.noul_logits(media_emb, q_emb)


class _DeltaMlpExport(nn.Module):
    def __init__(self, bridge: MultimodalBridge):
        super().__init__()
        self.bridge = bridge

    def forward(self, before_emb: torch.Tensor, after_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.bridge.predict_delta(before_emb, after_emb)


class _FrameGraphExport(nn.Module):
    def __init__(self, bridge: MultimodalBridge):
        super().__init__()
        self.bridge = bridge

    def forward(self, frames_emb: torch.Tensor) -> torch.Tensor:
        return self.bridge.predict_frame_graph(frames_emb)


def _export_and_verify(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    dest: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
) -> dict:
    module.eval()
    with torch.no_grad():
        ref = module(*args)
        ref_tuple = ref if isinstance(ref, tuple) else (ref,)
        ref_np = [t.detach().cpu().numpy() for t in ref_tuple]

    torch.onnx.export(
        module,
        args,
        str(dest),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    feed = {name: t.detach().cpu().numpy() for name, t in zip(input_names, args)}
    ort_outs = sess.run(output_names, feed)
    max_diff = max(float(np.max(np.abs(r - o))) for r, o in zip(ref_np, ort_outs))
    if max_diff >= 1e-4:
        raise RuntimeError(f"Parity failed for {dest.name}: max_abs_diff={max_diff}")
    return {
        "file": dest.name,
        "size_mb": round(dest.stat().st_size / (1024 * 1024), 4),
        "max_abs_diff": round(max_diff, 8),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters-path", default="checkpoints/ofa-vision/vision_adapters.pt")
    ap.add_argument("--out-dir", default="checkpoints/ofa-vision/onnx_bridge")
    args = ap.parse_args()

    torch.manual_seed(42)
    adapters_path = Path(args.adapters_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(adapters_path, map_location="cpu", weights_only=True)
    d = int(payload["config"]["hidden_size"])
    bridge = MultimodalBridge(hidden_size=d).eval()
    bridge.load_state_dict(payload["mm_bridge"])

    models_report = []
    models_report.append(
        _export_and_verify(
            _TextProjExport(bridge),
            (torch.randn(2, d),),
            out_dir / "text_proj.onnx",
            ["text_emb"],
            ["proj_emb"],
            {"text_emb": {0: "batch"}, "proj_emb": {0: "batch"}},
        )
    )
    models_report.append(
        _export_and_verify(
            _DecideFusionExport(bridge),
            (torch.randn(2, d), torch.randn(2, d)),
            out_dir / "decide_fusion.onnx",
            ["media_emb", "q_emb"],
            ["fused_ctx"],
            {"media_emb": {0: "batch"}, "q_emb": {0: "batch"}, "fused_ctx": {0: "batch"}},
        )
    )
    models_report.append(
        _export_and_verify(
            _NoulHeadExport(bridge),
            (torch.randn(2, d), torch.randn(2, d)),
            out_dir / "noul_head.onnx",
            ["media_emb", "q_emb"],
            ["logits"],
            {"media_emb": {0: "batch"}, "q_emb": {0: "batch"}, "logits": {0: "batch"}},
        )
    )
    models_report.append(
        _export_and_verify(
            _DeltaMlpExport(bridge),
            (torch.randn(3, d), torch.randn(3, d)),
            out_dir / "delta_mlp.onnx",
            ["before_emb", "after_emb"],
            ["logits", "severity"],
            {
                "before_emb": {0: "pairs"},
                "after_emb": {0: "pairs"},
                "logits": {0: "pairs"},
                "severity": {0: "pairs"},
            },
        )
    )
    models_report.append(
        _export_and_verify(
            _FrameGraphExport(bridge),
            (torch.randn(1, 4, d),),
            out_dir / "frame_graph.onnx",
            ["frames_emb"],
            ["logits"],
            {"frames_emb": {0: "batch", 1: "frames"}, "logits": {0: "batch", 1: "frames", 2: "frames"}},
        )
    )

    params = {
        "hidden_size": d,
        "logit_scale": float(bridge.logit_scale.detach().item()),
        "decide_alpha": float(bridge.decide_alpha.detach().item()),
        "pair_scale": float(bridge.pair_scale.detach().item()),
        "pair_bias": float(bridge.pair_bias.detach().item()),
        "align_dustbin": float(bridge.align_dustbin.detach().item()),
    }
    (out_dir / "bridge_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    report = {
        "source": str(adapters_path),
        "hidden_size": d,
        "total_size_mb": round(sum(m["size_mb"] for m in models_report), 3),
        "max_abs_diff_all": max(m["max_abs_diff"] for m in models_report),
        "models": models_report,
        "params": params,
    }
    (out_dir / "bridge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
