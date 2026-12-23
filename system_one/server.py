"""FastAPI inference server exposing all 7 One For All (OFA) heads + /v1/pipe."""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import httpx
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from system_one.keys import APIKeyStore
from system_one.model import SystemOneModel
from system_one.pipeline import PipelineRunner
from system_one.schemas import (
    AlignRequest,
    AlignResponse,
    ClusterRequest,
    ClusterResponse,
    DecideRequest,
    DecideResponse,
    DeltaRequest,
    DeltaResponse,
    EmbedRequest,
    EmbedResponse,
    ExtractRequest,
    ExtractResponse,
    GraphRequest,
    GraphResponse,
    PipeRequest,
    PipeResponse,
    SpanOpsRequest,
    SpanOpsResponse,
)

app = FastAPI(
    title="One For All (OFA)",
    version="0.5.0",
    description="Zero-output-token multimodal System-One engine: Decide, Extract, Align, Delta, Span-Ops, Cluster, Graph, Embed + Composer across CPU, Browser, and GPU.",
)

_cors_raw = os.getenv("OFA_CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEMO_DIR = _REPO_ROOT / "web" / "demo"
_DEMO_HTML = _DEMO_DIR / "index.html"
_FAVICON_SVG = _DEMO_DIR / "favicon.svg"
_OG_PNG = _DEMO_DIR / "og.png"
if os.getenv("OFA_SERVE_MODELS", "").strip() in ("1", "true", "yes"):
    _models_dir = Path(os.getenv("OFA_MODELS_DIR", str(_REPO_ROOT / "checkpoints")))
    if _models_dir.is_dir():
        app.mount("/models", StaticFiles(directory=str(_models_dir)), name="models")


_key_store_lock = threading.Lock()
_key_store_cache: dict[str, APIKeyStore] = {}
_demo_rl_lock = threading.Lock()
_demo_rl_hits: dict[str, deque[float]] = defaultdict(deque)


def _get_key_store() -> APIKeyStore | None:
    db_path = os.getenv("OFA_KEYS_DB", "").strip()
    if not db_path:
        return None
    with _key_store_lock:
        store = _key_store_cache.get(db_path)
        if store is None:
            store = APIKeyStore(db_path)
            _key_store_cache[db_path] = store
        return store


def _demo_enabled() -> bool:
    return os.getenv("OFA_DEMO_API_ENABLED", "1").strip().lower() not in ("0", "false", "no")


def _account_me_url() -> str:
    return os.getenv("OFA_ACCOUNT_ME_URL", "").strip()


def _configured_api_keys() -> list[str]:
    keys: list[str] = []
    single = os.getenv("OFA_API_KEY", "").strip()
    if single:
        keys.append(single)
    multi = os.getenv("OFA_API_KEYS", "").strip()
    if multi:
        keys.extend(k.strip() for k in multi.split(",") if k.strip())
    return keys


def require_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    allowed = _configured_api_keys()
    store = _get_key_store()
    if not allowed and store is None:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if any(hmac.compare_digest(token, k) for k in allowed):
        return
    if store is not None:
        ok, reason = store.verify_and_count(token)
        if ok:
            return
        if reason == "rate_limited":
            raise HTTPException(status_code=429, detail="Daily API key quota exceeded")
    raise HTTPException(
        status_code=401,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_demo_rate_limit(request: Request) -> None:
    if not _demo_enabled():
        raise HTTPException(status_code=403, detail="Public demo API is disabled")
    rpm = max(1, int(os.getenv("OFA_DEMO_RPM", "20")))
    ip = (
        request.headers.get("cf-connecting-ip")
        or request.headers.get("x-real-ip")
        or (request.client.host if request.client else "unknown")
    ).strip()
    now = time.monotonic()
    cutoff = now - 60.0
    with _demo_rl_lock:
        dq = _demo_rl_hits[ip]
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= rpm:
            raise HTTPException(status_code=429, detail=f"Demo rate limit reached ({rpm} req/min). Sign in for an API key.")
        dq.append(now)


def _current_account(request: Request) -> dict | None:
    me_url = _account_me_url()
    if not me_url:
        return None
    sess = request.cookies.get("hy_session", "").strip()
    if not sess:
        return None
    try:
        r = httpx.get(me_url, cookies={"hy_session": sess}, timeout=5.0)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, dict) and data.get("id"):
                return data
    except Exception:
        return None
    return None


@app.get("/v1/keys/config")
def keys_config() -> dict:
    return {
        "account_enabled": bool(_account_me_url() and _get_key_store() is not None),
        "login_url": "/account/login?next=/demo",
        "account_url": "/account/",
        "demo_enabled": _demo_enabled(),
    }


@app.get("/v1/keys")
def list_account_keys(request: Request) -> dict:
    store = _get_key_store()
    if store is None or not _account_me_url():
        raise HTTPException(status_code=404, detail="Self-serve API keys are not enabled")
    user = _current_account(request)
    if not user:
        raise HTTPException(status_code=401, detail="Sign in required")
    return {
        "user": {"email": user.get("email", ""), "name": user.get("name", "")},
        "keys": store.list_keys(str(user["id"])),
    }


@app.post("/v1/keys")
def create_account_key(request: Request, payload: dict = Body(default_factory=dict)) -> dict:
    store = _get_key_store()
    if store is None or not _account_me_url():
        raise HTTPException(status_code=404, detail="Self-serve API keys are not enabled")
    user = _current_account(request)
    if not user:
        raise HTTPException(status_code=401, detail="Sign in required")
    name = str((payload or {}).get("name") or "Default key")
    try:
        daily_limit = int(os.getenv("OFA_USER_DAILY_LIMIT", "500"))
        created = store.create_key(str(user["id"]), str(user.get("email") or ""), name, daily_limit=daily_limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return created


@app.delete("/v1/keys/{key_id}")
def revoke_account_key(key_id: str, request: Request) -> dict:
    store = _get_key_store()
    if store is None or not _account_me_url():
        raise HTTPException(status_code=404, detail="Self-serve API keys are not enabled")
    user = _current_account(request)
    if not user:
        raise HTTPException(status_code=401, detail="Sign in required")
    ok = store.revoke_key(str(user["id"]), key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"ok": True, "id": key_id}


def _public_base_url(request: Request) -> str:
    configured = os.getenv("OFA_PUBLIC_URL", "").strip().rstrip("/")
    if configured:
        return configured
    return str(request.base_url).rstrip("/")


def _analytics_snippet() -> str:
    key = os.getenv("OFA_POSTHOG_KEY", "").strip()
    if not key:
        return ""
    host = os.getenv("OFA_POSTHOG_HOST", "https://us.i.posthog.com").strip().rstrip("/") or "https://us.i.posthog.com"
    key_js = json.dumps(key)
    host_js = json.dumps(host)
    return (
        "<script>\n"
        '    !function(t,e){var o,n,p,r;e.__SV||(window.posthog=e,e._i=[],e.init=function(i,s,a){'
        'function g(t,e){var o=e.split(".");2==o.length&&(t=t[o[0]],e=o[1]),t[e]=function(){'
        't.push([e].concat(Array.prototype.slice.call(arguments,0)))}}(p=t.createElement("script")).type="text/javascript",'
        'p.crossOrigin="anonymous",p.async=!0,p.src=s.api_host.replace(".i.posthog.com","-assets.i.posthog.com")+"/static/array.js",'
        '(r=t.getElementsByTagName("script")[0]).parentNode.insertBefore(p,r);var u=e;for(void 0!==a?u=e[a]=[]:a="posthog",'
        'u.people=u.people||[],u.toString=function(t){var e="posthog";return"posthog"!==a&&(e+="."+a),t||(e+=" (stub)"),e},'
        'u.people.toString=function(){return u.toString(1)+".people (stub)"},'
        'o="init capture register register_once unregister opt_in_capturing opt_out_capturing has_opted_in_capturing has_opted_out_capturing clear_opt_in_out_capturing startSessionRecording stopSessionRecording identify reset".split(" "),'
        'n=0;n<o.length;n++)g(u,o[n]);e._i.push([i,s,a])},e.__SV=1)}(document,window.posthog||[]);\n'
        f'    posthog.init({key_js}, {{\n'
        f'      api_host: {host_js},\n'
        '      person_profiles: "identified_only",\n'
        '      capture_pageview: true,\n'
        '      capture_pageleave: true\n'
        '    });\n'
        "  </script>"
    )


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/demo", status_code=307)


@app.api_route("/demo", methods=["GET", "HEAD"], response_model=None)
def demo_page(request: Request):
    if _DEMO_HTML.is_file():
        base = _public_base_url(request)
        html = _DEMO_HTML.read_text(encoding="utf-8")
        html = html.replace("__OFA_CANONICAL_URL__", f"{base}/demo")
        html = html.replace("__OFA_OG_IMAGE_URL__", f"{base}/og.png")
        html = html.replace("<!-- __OFA_ANALYTICS__ -->", _analytics_snippet())
        return HTMLResponse(html)
    return JSONResponse({"error": "Demo HTML not found"}, status_code=404)


@app.api_route("/favicon.svg", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
def favicon():
    if _FAVICON_SVG.is_file():
        return FileResponse(
            str(_FAVICON_SVG),
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return JSONResponse({"error": "Favicon not found"}, status_code=404)


@app.api_route("/og.png", methods=["GET", "HEAD"], include_in_schema=False)
def og_image():
    if _OG_PNG.is_file():
        return FileResponse(
            str(_OG_PNG),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return JSONResponse({"error": "OG image not found"}, status_code=404)


@app.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
def robots_txt(request: Request):
    base = _public_base_url(request)
    return PlainTextResponse(f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n")


@app.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
def sitemap_xml(request: Request):
    base = _public_base_url(request)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{base}/demo</loc></url>\n"
        f"  <url><loc>{base}/docs</loc></url>\n"
        "</urlset>\n"
    )
    return PlainTextResponse(xml, media_type="application/xml")


def _is_onnx_bundle(bundle_dir: Path) -> bool:
    return bundle_dir.is_dir() and (bundle_dir / "heads.pt").is_file() and (
        (bundle_dir / "backbone.fp16.onnx").is_file() or (bundle_dir / "backbone.int8.onnx").is_file()
    )


def _resolve_optional_multimodal_dirs(core_bundle: Path | None) -> tuple[str | None, str | None]:
    vis = os.getenv("S1_VISION_BUNDLE", "").strip() or None
    aud = os.getenv("S1_AUDIO_BUNDLE", "").strip() or None
    if core_bundle is not None and core_bundle.is_dir():
        parent = core_bundle.parent
        if vis is None and (parent / "ofa-vision").is_dir():
            cand = parent / "ofa-vision"
            if (cand / "vision_encoder.fp16.onnx").is_file() or (cand / "best.pt").is_file():
                vis = str(cand)
        if aud is None and (parent / "ofa-audio").is_dir():
            cand = parent / "ofa-audio"
            if (cand / "audio_encoder.fp16.onnx").is_file() or (cand / "best.pt").is_file():
                aud = str(cand)
    return vis, aud


@lru_cache(maxsize=1)
def get_model() -> SystemOneModel:
    bundle = os.getenv("S1_ONNX_BUNDLE", "").strip()
    if bundle and _is_onnx_bundle(Path(bundle)):
        threads = int(os.getenv("S1_ONNX_THREADS", "2"))
        vis, aud = _resolve_optional_multimodal_dirs(Path(bundle))
        return SystemOneModel.load_onnx_bundle(bundle, threads=threads, vision_dir=vis, audio_dir=aud)

    ckpt = os.getenv("S1_CHECKPOINT", "").strip()
    if ckpt:
        ckpt_path = Path(ckpt)
        if _is_onnx_bundle(ckpt_path):
            threads = int(os.getenv("S1_ONNX_THREADS", "2"))
            vis, aud = _resolve_optional_multimodal_dirs(ckpt_path)
            return SystemOneModel.load_onnx_bundle(ckpt_path, threads=threads, vision_dir=vis, audio_dir=aud)
        if ckpt_path.is_file():
            device = os.getenv("S1_DEVICE", "cpu")
            model = SystemOneModel.load_checkpoint(ckpt_path, map_location=device)
            vis, aud = _resolve_optional_multimodal_dirs(ckpt_path.parent)
            if vis or aud:
                model.attach_multimodal(vision_dir=vis, audio_dir=aud, threads=int(os.getenv("S1_ONNX_THREADS", "2")))
            return model.to(device)

    backbone = os.getenv("S1_BACKBONE", "tiny").strip()
    model_name = os.getenv("S1_MODEL_NAME", "ofa-core-150m").strip()
    device = os.getenv("S1_DEVICE", "cpu")
    model = SystemOneModel(backbone_kind=backbone, model_name=model_name)  # type: ignore[arg-type]
    return model.to(device)


@app.get("/health")
def health() -> dict:
    model = get_model()
    return {
        "ok": True,
        "brand": "one-for-all",
        "backbone": model.backbone_kind,
        "model_name": model.model_name,
        "hidden_size": model.hidden_size,
        "modalities": model.active_modalities(),
        "heads": ["decide", "extract", "align", "delta", "span_ops", "cluster", "graph", "embed"],
        "output_tokens": 0,
    }


@app.post("/v1/align", response_model=AlignResponse, dependencies=[Depends(require_api_key)])
def align(req: AlignRequest) -> AlignResponse:
    return get_model().run_align(req)


@app.post("/v1/delta", response_model=DeltaResponse, dependencies=[Depends(require_api_key)])
def delta(req: DeltaRequest) -> DeltaResponse:
    return get_model().run_delta(req)


@app.post("/v1/span-ops", response_model=SpanOpsResponse, dependencies=[Depends(require_api_key)])
def span_ops(req: SpanOpsRequest) -> SpanOpsResponse:
    return get_model().run_span_ops(req)


@app.post("/v1/cluster", response_model=ClusterResponse, dependencies=[Depends(require_api_key)])
def cluster(req: ClusterRequest) -> ClusterResponse:
    return get_model().run_cluster(req)


@app.post("/v1/graph", response_model=GraphResponse, dependencies=[Depends(require_api_key)])
def graph(req: GraphRequest) -> GraphResponse:
    return get_model().run_graph(req)


@app.post("/v1/extract", response_model=ExtractResponse, dependencies=[Depends(require_api_key)])
def extract(req: ExtractRequest) -> ExtractResponse:
    return get_model().run_extract(req)


@app.post("/v1/decide", response_model=DecideResponse, dependencies=[Depends(require_api_key)])
def decide(req: DecideRequest) -> DecideResponse:
    return get_model().run_decide(req)


@app.post("/v1/embed", response_model=EmbedResponse, dependencies=[Depends(require_api_key)])
def embed(req: EmbedRequest) -> EmbedResponse:
    return get_model().run_embed(req)


@app.post("/v1/pipe", response_model=PipeResponse, dependencies=[Depends(require_api_key)])
def pipe(req: PipeRequest) -> PipeResponse:
    return PipelineRunner(get_model()).run(req)


# ---------------------------------------------------------------------------
# Keyless rate-limited playground routes (/demo/v1/*)
# ---------------------------------------------------------------------------

@app.post("/demo/v1/align", response_model=AlignResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_align(req: AlignRequest) -> AlignResponse:
    return get_model().run_align(req)


@app.post("/demo/v1/delta", response_model=DeltaResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_delta(req: DeltaRequest) -> DeltaResponse:
    return get_model().run_delta(req)


@app.post("/demo/v1/span-ops", response_model=SpanOpsResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_span_ops(req: SpanOpsRequest) -> SpanOpsResponse:
    return get_model().run_span_ops(req)


@app.post("/demo/v1/cluster", response_model=ClusterResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_cluster(req: ClusterRequest) -> ClusterResponse:
    return get_model().run_cluster(req)


@app.post("/demo/v1/graph", response_model=GraphResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_graph(req: GraphRequest) -> GraphResponse:
    return get_model().run_graph(req)


@app.post("/demo/v1/extract", response_model=ExtractResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_extract(req: ExtractRequest) -> ExtractResponse:
    return get_model().run_extract(req)


@app.post("/demo/v1/decide", response_model=DecideResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_decide(req: DecideRequest) -> DecideResponse:
    return get_model().run_decide(req)


@app.post("/demo/v1/embed", response_model=EmbedResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_embed(req: EmbedRequest) -> EmbedResponse:
    return get_model().run_embed(req)


@app.post("/demo/v1/pipe", response_model=PipeResponse, dependencies=[Depends(require_demo_rate_limit)])
def demo_pipe(req: PipeRequest) -> PipeResponse:
    return PipelineRunner(get_model()).run(req)
