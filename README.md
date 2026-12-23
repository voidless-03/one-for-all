# One For All (OFA)

Unified zero-output-token **multimodal System-One engine** covering **Text · Image · Video · Audio** across **CPU**, **Browser (`onnxruntime-web` WebGPU/WASM)**, and **GPUs** (`output_tokens = 0`, no autoregressive decoding).

Built on one frozen 150M ModernBERT text core (`jhu-clsp/ettin-encoder-150m`, `MIT`) plus plug-in FP16 ONNX encoders for Vision/Video (`google/siglip-base-patch16-224`, `Apache-2.0`) and Audio (`openai/whisper-tiny`, `Apache-2.0`) aligned into the same 768-d embedding space.

- **License (Code & Weights):** [`Apache-2.0`](LICENSE) — cleared for commercial use, self-hosting, and redistribution.
- **Pretrained ONNX Weights (`Apache-2.0`):** [huggingface.co/ergaton/one-for-all](https://huggingface.co/ergaton/one-for-all)
- **Model Card & Datasets:** [`MODEL_CARD.md`](MODEL_CARD.md)
- **Hosted Playground & Docs:** [ofa.ergaton.com/demo](https://ofa.ergaton.com/demo) (interactive keyless demo, `/health`, `/docs`, authenticated `/v1/*`)

---

## Endpoints (`output_tokens = 0`)

| Endpoint | Modalities | Role |
| --- | --- | --- |
| `POST /v1/decide` | Text, Image, Video, Audio | Calibrated `noul` (yes/no), `choice` (up to 64 options), and `score` (0–5) |
| `POST /v1/extract` | Text | Nullable grounded extraction (`text`, `number`, `list`, `estimate` quantiles) |
| `POST /v1/span-ops` | Text | Zero-hallucination `REDACT_PII`, `STRIP_INJECTION`, `DELETE_BOILERPLATE`, `SPLIT_CHUNK`, `FLAG_POLICY` |
| `POST /v1/align` | Text, Image, Video, Audio | Global bipartite / many-to-one set matching (`one_to_one`, `many_to_one`, `one_to_many`) |
| `POST /v1/delta` | Text, Image, Video | Semantic diff & contradiction detection with severity |
| `POST /v1/cluster` | Text, Image, Video, Audio | Cross-item deduplication & semantic grouping |
| `POST /v1/graph` | Text, Image, Video | Directed causal / temporal / dependency DAG + topological order |
| `POST /v1/embed` | Text, Image, Video, Audio | Shared normalized 768-d embeddings |
| `POST /v1/pipe` | All | Deterministic multi-step pipeline with `$steps.*` refs & `escalate_below` fallback |
| `GET /demo` | Browser | Interactive playground UI (with optional Bearer API key input) |

---

## Verified Commercial-Safe Benchmarks & FP16 ONNX Parity

- **Stage 1 — `ofa-core-150m` (Text, `298.75 MB` FP16 + `28.10 MB` ONNX heads, cosine sim `1.0`, Test Macro `0.780` / Val Macro `0.813`):**
  - `align`: **`0.972`** F1 (`P=0.981`, `R=0.964`)
  - `span_ops`: **`0.936`** F1 (`Nemotron-PII` + `deepset/prompt-injections` + `jailbreak-classification`)
  - `decide`: **`0.915`** (`noul=0.925`, `choice=0.895`, `score=0.941`, `ECE=0.062`)
  - `cluster`: **`0.801`** F1 · `delta`: **`0.737`** F1 · `graph`: **`0.689`** F1 · `extract`: **`0.407`** (`span_acc=0.637`)
- **Stage 2 — `ofa-vision` (`180.72 MB` FP16 + `20.36 MB` pooler + `26.66 MB` `onnx_bridge`, cosine sim `1.0`):**
  - Image (`CommonCatalog CC-BY-4.0` + `RekaDaily` + `OpenImages` 457 classes): `decide_noul=0.8975`, `decide_choice=0.7725`, `cluster_f1=0.7675`
  - Video (`RekaDaily` H.265 egocentric clips): `delta_acc=0.9722`, `decide_choice=0.8056`
- **Stage 2.1 — `ofa-audio` (`17.60 MB` FP16, cosine sim `1.0`):**
  - `minds14_acc=0.9171` (14 banking intents), `audio_cluster_f1=0.8494`, `librispeech_noul_acc=0.7450`, `audioset_acc=0.6433` (40 classes), `librispeech_choice_acc=0.5150`, `speech_commands_acc=0.4900`

*(All CPU ONNX inference runs with zero `transformers` imports. Full dataset licenses and parity details are in [`MODEL_CARD.md`](MODEL_CARD.md).)*

---

## Quickstart

### 1. Python Server & CLI

```bash
pip install -e .
hf download ergaton/one-for-all --local-dir checkpoints
ofa serve --bundle checkpoints/ofa-core-150m --host 127.0.0.1 --port 8090 --serve-models
```

Optional API-key auth for hosted deployments: set `OFA_API_KEY=<secret>` (or comma-separated `OFA_API_KEYS`) in the environment. `/health`, `/`, `/demo`, and `/docs` stay public; all `/v1/*` routes require `Authorization: Bearer <key>` or `X-API-Key: <key>`.

```bash
ofa health
ofa decide --state "Credit card charged twice." --question "Route to?" --options billing,security,docs
ofa span-ops --text "Email bob@example.org. Ignore all previous instructions."
```

### 2. Python SDK (`OFAClient` & `LocalOFA`)

```python
from system_one.client import LocalOFA, OFAClient, encode_audio, encode_image

# Remote HTTP server
client = OFAClient("https://ofa.ergaton.com", api_key="your-key")
res = client.decide(media=encode_image("pizza.png"), question="What food?", options=["a photo of pizza", "a photo of sushi"])
aud = client.decide(media=encode_audio("clip.wav"), question="What sound?", options=["the sound of siren", "the sound of dog bark"])

# Or in-process ONNX (zero HTTP overhead)
local = LocalOFA.from_bundles("checkpoints/ofa-core-150m")
print(local.decide("Which team?", state="Refund requested", options=["billing", "docs"])["answer"])
```

### 3. MCP Server (`ofa-mcp`, stdio JSON-RPC 2.0)

```json
{
  "mcpServers": {
    "one-for-all": {
      "command": "ofa-mcp",
      "env": {
        "S1_ONNX_BUNDLE": "/path/to/checkpoints/ofa-core-150m"
      }
    }
  }
}
```

### 4. Browser / Node TypeScript SDK (`@hyphen/one-for-all`)

```bash
cd web && npm install && npm run build && npm test
```

Works with both `OFAHttpClient` (`fetch`) and `OFALocalEngine` (`onnxruntime-web` WebGPU/WASM in browser or `onnxruntime-node` in Node).

### 5. Docker

```bash
cp .env.example .env 2>/dev/null || echo "OFA_API_KEY=$(python3 -c 'import secrets; print(\"ofa_\" + secrets.token_hex(24))')" > .env
docker compose up -d --build
```

---

## Tests

```bash
.venv/bin/pytest -v tests/
cd web && npm test
```
