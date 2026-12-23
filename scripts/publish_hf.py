"""Upload clean Apache-2.0 One For All (OFA) ONNX bundles + MODEL_CARD to Hugging Face Hub.

Usage:
  HF_TOKEN=<write-token> python3 scripts/publish_hf.py --repo-id ergaton/one-for-all
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

UPLOAD_MANIFEST = {
    "ofa-core-150m": [
        "backbone.fp16.onnx",
        "heads.pt",
        "eval_report.json",
        "onnx_report.json",
        "onnx_heads",
        "tokenizer",
    ],
    "ofa-vision": [
        "vision_encoder.fp16.onnx",
        "video_pooler.onnx",
        "vision_adapters.pt",
        "eval_report.json",
        "onnx_report.json",
        "onnx_bridge",
    ],
    "ofa-audio": [
        "audio_encoder.fp16.onnx",
        "audio_adapters.pt",
        "eval_report.json",
        "onnx_report.json",
    ],
}

HF_FRONTMATTER = """---
license: apache-2.0
library_name: onnxruntime
pipeline_tag: feature-extraction
base_model:
  - jhu-clsp/ettin-encoder-150m
  - google/siglip-base-patch16-224
  - openai/whisper-tiny
tags:
  - multimodal
  - modernbert
  - siglip
  - whisper
  - onnx
  - onnxruntime-web
  - webgpu
  - mcp
  - zero-output-tokens
  - system-one
  - classification
  - extraction
  - pii-redaction
  - prompt-injection
  - audio
  - vision
  - video
---

"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Publish Apache-2.0 OFA ONNX bundles to Hugging Face Hub.")
    ap.add_argument("--repo-id", default="ergaton/one-for-all", help="Target HF model repository id.")
    ap.add_argument("--checkpoints-dir", default=str(ROOT / "checkpoints"), help="Directory containing ofa-* bundles.")
    ap.add_argument("--private", action="store_true", help="Create repository as private.")
    ap.add_argument("--card-only", action="store_true", help="Upload only README.md (model card) and LICENSE.")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable with a Hugging Face Write token.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    if not args.card_only:
        ckpt_root = Path(args.checkpoints_dir)
        for bundle_name, items in UPLOAD_MANIFEST.items():
            bdir = ckpt_root / bundle_name
            if not bdir.is_dir():
                raise FileNotFoundError(f"Missing bundle directory: {bdir}")
            for rel in items:
                src = bdir / rel
                path_in_repo = f"{bundle_name}/{rel}"
                if src.is_dir():
                    print(f"Uploading folder {path_in_repo}...")
                    api.upload_folder(
                        repo_id=args.repo_id,
                        repo_type="model",
                        folder_path=str(src),
                        path_in_repo=path_in_repo,
                    )
                elif src.is_file():
                    print(f"Uploading file   {path_in_repo}...")
                    api.upload_file(
                        repo_id=args.repo_id,
                        repo_type="model",
                        path_or_fileobj=str(src),
                        path_in_repo=path_in_repo,
                    )
                else:
                    raise FileNotFoundError(f"Missing expected artifact: {src}")

    lic = ROOT / "LICENSE"
    if lic.is_file():
        print("Uploading LICENSE...")
        api.upload_file(repo_id=args.repo_id, repo_type="model", path_or_fileobj=str(lic), path_in_repo="LICENSE")

    card_path = ROOT / "MODEL_CARD.md"
    if card_path.is_file():
        print("Uploading README.md (Hugging Face model card)...")
        content = HF_FRONTMATTER + card_path.read_text(encoding="utf-8")
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as tf:
            tf.write(content)
            tmp_card = Path(tf.name)
        try:
            api.upload_file(repo_id=args.repo_id, repo_type="model", path_or_fileobj=str(tmp_card), path_in_repo="README.md")
        finally:
            tmp_card.unlink(missing_ok=True)

    print(f"Published Apache-2.0 OFA weights to https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
