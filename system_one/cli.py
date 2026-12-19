"""Command-line interface (`ofa`) for One For All serving & quick inference."""

from __future__ import annotations

import argparse
import json
import os
import sys

from system_one.client import LocalOFA, OFAClient, encode_audio, encode_image


def _get_backend(args: argparse.Namespace) -> OFAClient | LocalOFA:
    if getattr(args, "bundle", None):
        return LocalOFA.from_bundles(
            args.bundle,
            vision_dir=getattr(args, "vision", None),
            audio_dir=getattr(args, "audio", None),
            threads=getattr(args, "threads", 2),
        )
    return OFAClient(base_url=getattr(args, "url", "http://127.0.0.1:8090"))


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2))


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.bundle:
        os.environ["S1_ONNX_BUNDLE"] = args.bundle
    if args.vision:
        os.environ["S1_VISION_BUNDLE"] = args.vision
    if args.audio:
        os.environ["S1_AUDIO_BUNDLE"] = args.audio
    os.environ["S1_ONNX_THREADS"] = str(args.threads)
    if args.serve_models:
        os.environ["OFA_SERVE_MODELS"] = "1"
    uvicorn.run("system_one.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_health(args: argparse.Namespace) -> int:
    _print_json(_get_backend(args).health())
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    media = None
    if args.image:
        media = encode_image(args.image)
    elif args.audio_file:
        media = encode_audio(args.audio_file)
    options = [o.strip() for o in args.options.split(",") if o.strip()] if args.options else None
    out = _get_backend(args).decide(
        args.question,
        state=args.state or "",
        media=media,
        kind=args.kind,
        options=options,
    )
    _print_json(out)
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    schema = json.loads(args.schema)
    _print_json(_get_backend(args).extract(args.state, schema, null_threshold=args.null_threshold))
    return 0


def cmd_span_ops(args: argparse.Namespace) -> int:
    _print_json(_get_backend(args).span_ops(args.text, threshold=args.threshold))
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    items: list = list(args.text or [])
    for img in args.image or []:
        items.append(encode_image(img))
    for aud in args.audio_file or []:
        items.append(encode_audio(aud))
    if not items:
        print("ERROR: provide at least one --text, --image, or --audio-file", file=sys.stderr)
        return 2
    _print_json(_get_backend(args).embed(items))
    return 0


def _add_conn_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", default=os.getenv("OFA_URL", "http://127.0.0.1:8090"), help="Remote OFA server URL.")
    p.add_argument("--bundle", default=None, help="Local ONNX bundle dir (runs in-process without server).")
    p.add_argument("--vision", default=None, help="Optional local `ofa-vision` directory.")
    p.add_argument("--audio", default=None, help="Optional local `ofa-audio` directory.")
    p.add_argument("--threads", type=int, default=2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ofa", description="One For All (OFA) zero-output-token CLI.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI OFA inference server.")
    p_serve.add_argument("--bundle", default=os.getenv("S1_ONNX_BUNDLE", ""), help="Path to `ofa-core-150m` ONNX bundle.")
    p_serve.add_argument("--vision", default=os.getenv("S1_VISION_BUNDLE", ""), help="Optional path to `ofa-vision` bundle.")
    p_serve.add_argument("--audio", default=os.getenv("S1_AUDIO_BUNDLE", ""), help="Optional path to `ofa-audio` bundle.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8090)
    p_serve.add_argument("--threads", type=int, default=2)
    p_serve.add_argument("--serve-models", action="store_true", help="Mount checkpoints/ at /models for browser WebGPU/WASM.")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_health = sub.add_parser("health", help="Check OFA server or local bundle health.")
    _add_conn_args(p_health)
    p_health.set_defaults(func=cmd_health)

    p_dec = sub.add_parser("decide", help="Run calibrated noul/choice/score decision.")
    _add_conn_args(p_dec)
    p_dec.add_argument("--state", default="")
    p_dec.add_argument("--image", default=None)
    p_dec.add_argument("--audio-file", default=None)
    p_dec.add_argument("--question", required=True)
    p_dec.add_argument("--kind", choices=["noul", "choice", "score"], default="choice")
    p_dec.add_argument("--options", default=None, help="Comma-separated options for choice.")
    p_dec.set_defaults(func=cmd_decide)

    p_ext = sub.add_parser("extract", help="Run zero-output-token schema extraction.")
    _add_conn_args(p_ext)
    p_ext.add_argument("--state", required=True)
    p_ext.add_argument("--schema", required=True, help="JSON schema object.")
    p_ext.add_argument("--null-threshold", type=float, default=0.5)
    p_ext.set_defaults(func=cmd_extract)

    p_sp = sub.add_parser("span-ops", help="Redact PII and strip prompt injections.")
    _add_conn_args(p_sp)
    p_sp.add_argument("--text", required=True)
    p_sp.add_argument("--threshold", type=float, default=0.5)
    p_sp.set_defaults(func=cmd_span_ops)

    p_emb = sub.add_parser("embed", help="Embed text/image/audio into shared 768-d space.")
    _add_conn_args(p_emb)
    p_emb.add_argument("--text", action="append")
    p_emb.add_argument("--image", action="append")
    p_emb.add_argument("--audio-file", action="append")
    p_emb.set_defaults(func=cmd_embed)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
