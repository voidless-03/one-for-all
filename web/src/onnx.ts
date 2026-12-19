import { cosineSim, decodeLogNorm, l2Normalize, logSinkhorn, round4, round6, sigmoid, softmax, solveClusters, solveDag } from "./math.js";
import { decodeWav, whisperLogMel } from "./media.js";
import { OFATokenizer, type Span } from "./tokenizer.js";
import type {
  AlignRequest,
  AlignResponse,
  BridgeParams,
  ClusterRequest,
  ClusterResponse,
  DecideRequest,
  DecideResponse,
  DeltaLabel,
  DeltaRequest,
  DeltaResponse,
  EmbedRequest,
  EmbedResponse,
  ExtractFieldResult,
  ExtractRequest,
  ExtractResponse,
  GraphEdge,
  GraphRelation,
  GraphRequest,
  GraphResponse,
  ItemInput,
  MediaItem,
  ModalityType,
  SpanOp,
  SpanOpsRequest,
  SpanOpsResponse,
  SpanOpType,
} from "./types.js";

const SPAN_OP_LABELS: SpanOpType[] = [
  "KEEP",
  "REDACT_PII",
  "STRIP_INJECTION",
  "DELETE_BOILERPLATE",
  "SPLIT_CHUNK",
  "FLAG_POLICY",
];
const DELTA_LABELS: DeltaLabel[] = ["unchanged", "added", "removed", "modified", "contradicts", "weakened"];
const PAIRED_DELTA_INDICES = [0, 3, 4, 5];
const GRAPH_RELATIONS: GraphRelation[] = ["before", "causes", "blocks", "contradicts"];

export interface OrtTensor {
  data: Float32Array | BigInt64Array | Int32Array;
  dims: readonly number[];
}

export interface OrtSession {
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
}

export interface OrtModule {
  Tensor: new (type: string, data: Float32Array | BigInt64Array | Int32Array, dims: number[]) => OrtTensor;
  InferenceSession: {
    create(pathOrBuffer: string | ArrayBuffer | Uint8Array, options?: Record<string, unknown>): Promise<OrtSession>;
  };
}

export interface OFALocalEngineOptions {
  ort: OrtModule;
  coreBaseUrl: string;
  visionBaseUrl?: string;
  audioBaseUrl?: string;
  tokenizer: OFATokenizer;
  bridgeParams?: BridgeParams;
  executionProviders?: string[];
  loadJson?: (url: string) => Promise<unknown>;
}

function makeInt64(arr: number[]): BigInt64Array {
  const out = new BigInt64Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = BigInt(arr[i]);
  return out;
}

function poolSpans(hidden: Float32Array, dim: number, spans: Span[]): Float32Array {
  const out = new Float32Array(spans.length * dim);
  for (let i = 0; i < spans.length; i++) {
    const start = spans[i].start;
    const end = Math.max(spans[i].end, start + 1);
    const len = end - start;
    const dstBase = i * dim;
    for (let t = start; t < end; t++) {
      const srcBase = t * dim;
      for (let d = 0; d < dim; d++) out[dstBase + d] += hidden[srcBase + d];
    }
    for (let d = 0; d < dim; d++) out[dstBase + d] /= len;
  }
  return out;
}

function isPlainText(item: ItemInput): boolean {
  return typeof item === "string" || item.type === "text";
}

function asText(item: ItemInput): string {
  return typeof item === "string" ? item : item.text ?? "";
}

function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function joinPath(base: string, rel: string): string {
  return `${base.replace(/\/+$/, "")}/${rel.replace(/^\/+/, "")}`;
}

function base64ToBytes(dataOrUri: string): Uint8Array {
  const b64 = dataOrUri.includes(",") ? dataOrUri.split(",", 2)[1] : dataOrUri;
  if (typeof Buffer !== "undefined") {
    return new Uint8Array(Buffer.from(b64, "base64"));
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/**
 * Pure TypeScript ONNX engine running One For All directly in the Browser (WebGPU/WASM) or Node (`onnxruntime-node`).
 * All sessions load lazily on first use.
 */
export class OFALocalEngine {
  private readonly ort: OrtModule;
  private readonly coreBase: string;
  private readonly visionBase?: string;
  private readonly audioBase?: string;
  private readonly tokenizer: OFATokenizer;
  private readonly sessionOpts: Record<string, unknown>;
  private readonly sessions = new Map<string, Promise<OrtSession>>();
  private bridgeParams?: BridgeParams;
  private readonly loadJsonFn?: (url: string) => Promise<unknown>;
  private readonly dim = 768;

  /** Optional custom image decoder `(data: string) => Promise<Float32Array [3,224,224]>` for browser Canvas or Node. */
  public imageDecoder?: (data: string) => Promise<Float32Array>;

  constructor(opts: OFALocalEngineOptions) {
    this.ort = opts.ort;
    this.coreBase = opts.coreBaseUrl;
    this.visionBase = opts.visionBaseUrl;
    this.audioBase = opts.audioBaseUrl;
    this.tokenizer = opts.tokenizer;
    this.bridgeParams = opts.bridgeParams;
    this.loadJsonFn = opts.loadJson;
    this.sessionOpts = opts.executionProviders ? { executionProviders: opts.executionProviders } : {};
  }

  private getSession(key: string, path: string): Promise<OrtSession> {
    let p = this.sessions.get(key);
    if (!p) {
      p = this.ort.InferenceSession.create(path, this.sessionOpts);
      this.sessions.set(key, p);
    }
    return p;
  }

  private async getBridgeParams(): Promise<BridgeParams> {
    if (this.bridgeParams) return this.bridgeParams;
    if (!this.visionBase) throw new Error("visionBaseUrl required for multimodal bridge params");
    const url = joinPath(this.visionBase, "onnx_bridge/bridge_params.json");
    if (this.loadJsonFn) {
      this.bridgeParams = (await this.loadJsonFn(url)) as BridgeParams;
    } else {
      const r = await fetch(url);
      this.bridgeParams = (await r.json()) as BridgeParams;
    }
    return this.bridgeParams;
  }

  private async runBackbone(ids: number[], mask?: number[]): Promise<Float32Array> {
    const sess = await this.getSession("backbone", joinPath(this.coreBase, "backbone.fp16.onnx"));
    const seq = ids.length;
    const attn = mask ?? new Array<number>(seq).fill(1);
    const out = await sess.run({
      input_ids: new this.ort.Tensor("int64", makeInt64(ids), [1, seq]),
      attention_mask: new this.ort.Tensor("int64", makeInt64(attn), [1, seq]),
    });
    return out.last_hidden_state.data as Float32Array;
  }

  async encodeStandaloneText(texts: string[], project = true, maxTokens = 128): Promise<Float32Array[]> {
    const vecs: Float32Array[] = [];
    for (const t of texts) {
      const ids = this.tokenizer.encode(t).slice(0, maxTokens);
      const safeIds = ids.length ? ids : [this.tokenizer.padId];
      const hidden = await this.runBackbone(safeIds);
      const seq = safeIds.length;
      const pooled = new Float32Array(this.dim);
      for (let i = 0; i < seq; i++) {
        const base = i * this.dim;
        for (let d = 0; d < this.dim; d++) pooled[d] += hidden[base + d];
      }
      for (let d = 0; d < this.dim; d++) pooled[d] /= seq;
      vecs.push(pooled);
    }
    if (project && this.visionBase) {
      const tp = await this.getSession("text_proj", joinPath(this.visionBase, "onnx_bridge/text_proj.onnx"));
      const flat = new Float32Array(vecs.length * this.dim);
      vecs.forEach((v, i) => flat.set(v, i * this.dim));
      const out = await tp.run({ text_emb: new this.ort.Tensor("float32", flat, [vecs.length, this.dim]) });
      const data = out.proj_emb.data as Float32Array;
      return vecs.map((_, i) => data.slice(i * this.dim, (i + 1) * this.dim));
    }
    return vecs;
  }

  async encodeImageTensor(pixelValues: Float32Array): Promise<Float32Array> {
    if (!this.visionBase) throw new Error("visionBaseUrl not configured");
    const sess = await this.getSession("vision", joinPath(this.visionBase, "vision_encoder.fp16.onnx"));
    const out = await sess.run({
      pixel_values: new this.ort.Tensor("float32", pixelValues, [1, 3, 224, 224]),
    });
    return new Float32Array(out.embeddings.data as Float32Array);
  }

  async encodeVideoTensors(frames: Float32Array[]): Promise<Float32Array> {
    if (!this.visionBase) throw new Error("visionBaseUrl not configured");
    const k = frames.length;
    const flat = new Float32Array(k * this.dim);
    for (let i = 0; i < k; i++) {
      const e = await this.encodeImageTensor(frames[i]);
      flat.set(e, i * this.dim);
    }
    const pool = await this.getSession("video_pooler", joinPath(this.visionBase, "video_pooler.onnx"));
    const out = await pool.run({ frames_emb: new this.ort.Tensor("float32", flat, [1, k, this.dim]) });
    return new Float32Array(out.clip_emb.data as Float32Array);
  }

  async encodeAudioWaveform(waveform: Float32Array, sampleRate = 16000): Promise<Float32Array> {
    if (!this.audioBase) throw new Error("audioBaseUrl not configured");
    const { mel, frameMask } = whisperLogMel(waveform, sampleRate);
    return this.encodeAudioMel(mel, frameMask);
  }

  async encodeAudioMel(mel: Float32Array, frameMask: Float32Array): Promise<Float32Array> {
    if (!this.audioBase) throw new Error("audioBaseUrl not configured");
    const sess = await this.getSession("audio", joinPath(this.audioBase, "audio_encoder.fp16.onnx"));
    const out = await sess.run({
      mel: new this.ort.Tensor("float32", mel, [1, 80, 3000]),
      frame_mask: new this.ort.Tensor("float32", frameMask, [1, 1500]),
    });
    return new Float32Array(out.embeddings.data as Float32Array);
  }

  async encodeItem(item: ItemInput): Promise<Float32Array> {
    if (isPlainText(item)) {
      return (await this.encodeStandaloneText([asText(item)], Boolean(this.visionBase)))[0];
    }
    const m = item as MediaItem;
    if (m.type === "audio") {
      const wavBytes = base64ToBytes(m.data ?? "");
      const { waveform, sampleRate } = decodeWav(wavBytes);
      return this.encodeAudioWaveform(waveform, m.sample_rate ?? sampleRate);
    }
    if (m.type === "image") {
      if (!this.imageDecoder) throw new Error("Set engine.imageDecoder to decode image data URIs");
      return this.encodeImageTensor(await this.imageDecoder(m.data ?? ""));
    }
    if (m.type === "video") {
      if (!this.imageDecoder || !m.frames?.length) throw new Error("Video requires imageDecoder and frames[]");
      const tensors: Float32Array[] = [];
      for (const f of m.frames) tensors.push(await this.imageDecoder(f));
      return this.encodeVideoTensors(tensors);
    }
    throw new Error(`Unsupported modality: ${m.type}`);
  }

  async embed(req: EmbedRequest): Promise<EmbedResponse> {
    const t0 = nowMs();
    const modalities: ModalityType[] = req.items.map((it) => (isPlainText(it) ? "text" : (it as MediaItem).type));
    const vecs: Float32Array[] = [];
    for (const it of req.items) vecs.push(await this.encodeItem(it));
    const out = vecs.map((v) => {
      const nv = req.normalize === false ? v : l2Normalize(v);
      return Array.from(nv, (x) => round6(x));
    });
    return {
      model: req.model ?? "ofa-embed",
      dim: this.dim,
      embeddings: out,
      modalities,
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async decide(req: DecideRequest): Promise<DecideResponse> {
    const t0 = nowMs();
    const kind = req.kind ?? "choice";
    const rawOptions = req.options ?? (kind === "noul" ? ["false", "true"] : ["0", "1", "2", "3", "4", "5"]);
    const optLabels = rawOptions.map((o, i) =>
      typeof o === "string" ? o : o.type === "text" && o.text ? o.text : `${o.type}_${i}`,
    );
    const hasMedia = Boolean(req.media) || rawOptions.some((o) => !isPlainText(o));
    const decSess = await this.getSession("decide", joinPath(this.coreBase, "onnx_heads/decide_head.onnx"));
    let probsArr: number[];

    if (hasMedia) {
      const params = await this.getBridgeParams();
      const alpha = sigmoid(params.decide_alpha);
      const scale = Math.min(50.0, Math.exp(params.logit_scale));
      const mEmb = req.media
        ? await this.encodeItem(req.media)
        : (await this.encodeStandaloneText([req.state ?? ""], true))[0];
      const qText = req.state?.trim() ? `${req.state.trim()} ${req.question.trim()}` : req.question;
      const qEmb = (await this.encodeStandaloneText([qText], true))[0];
      const oVecs: Float32Array[] = [];
      for (const o of rawOptions) oVecs.push(await this.encodeItem(o));
      const oFlat = new Float32Array(oVecs.length * this.dim);
      oVecs.forEach((v, i) => oFlat.set(v, i * this.dim));

      const fuseSess = await this.getSession("decide_fusion", joinPath(this.visionBase!, "onnx_bridge/decide_fusion.onnx"));
      const fOut = await fuseSess.run({
        media_emb: new this.ort.Tensor("float32", mEmb, [1, this.dim]),
        q_emb: new this.ort.Tensor("float32", qEmb, [1, this.dim]),
      });
      const dOut = await decSess.run({
        ctx_emb: new this.ort.Tensor("float32", fOut.fused_ctx.data as Float32Array, [1, 1, this.dim]),
        opt_emb: new this.ort.Tensor("float32", oFlat, [1, oVecs.length, this.dim]),
      });
      const dLogits = dOut.logits.data as Float32Array;

      let baseLogits: number[];
      if (kind === "noul" && optLabels.map((s) => s.toLowerCase()).join(",") === "false,true") {
        const nlSess = await this.getSession("noul_head", joinPath(this.visionBase!, "onnx_bridge/noul_head.onnx"));
        const nlOut = await nlSess.run({
          media_emb: new this.ort.Tensor("float32", mEmb, [1, this.dim]),
          q_emb: new this.ort.Tensor("float32", qEmb, [1, this.dim]),
        });
        baseLogits = Array.from(nlOut.logits.data as Float32Array);
      } else {
        baseLogits = oVecs.map((ov) => scale * cosineSim(mEmb, ov));
      }
      const blended = baseLogits.map((b, i) => (1 - alpha) * b + alpha * dLogits[i]);
      probsArr = softmax(blended);
    } else {
      const packed = this.tokenizer.packDecide(req.state ?? "", req.question, kind, optLabels, req.domain);
      const hidden = await this.runBackbone(packed.ids);
      const ctxEmb = poolSpans(hidden, this.dim, [packed.ctxSpan]);
      const optEmb = poolSpans(hidden, this.dim, packed.optionSpans);
      const out = await decSess.run({
        ctx_emb: new this.ort.Tensor("float32", ctxEmb, [1, 1, this.dim]),
        opt_emb: new this.ort.Tensor("float32", optEmb, [1, optLabels.length, this.dim]),
      });
      probsArr = Array.from(out.probs.data as Float32Array);
    }

    let bestIdx = 0;
    for (let i = 1; i < probsArr.length; i++) if (probsArr[i] > probsArr[bestIdx]) bestIdx = i;
    const sorted = probsArr.slice().sort((a, b) => b - a);
    const conf = sorted[0];
    const margin = conf - (sorted[1] ?? 0);
    const probsMap: Record<string, number> = {};
    optLabels.forEach((lbl, i) => {
      probsMap[lbl] = round4(probsArr[i]);
    });
    let expectedScore: number | null = null;
    if (kind === "score") {
      expectedScore = round4(
        probsArr.reduce((acc, p, i) => {
          const num = Number(optLabels[i]);
          return acc + p * (Number.isFinite(num) ? num : i);
        }, 0),
      );
    }

    return {
      model: req.model ?? "ofa-decide",
      kind,
      answer: optLabels[bestIdx],
      probs: probsMap,
      distribution: probsArr.map((p) => round4(p)),
      confidence: round4(conf),
      margin: round4(margin),
      expected_score: expectedScore,
      needs_review: conf < (req.escalate_below ?? 0.7),
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async spanOps(req: SpanOpsRequest): Promise<SpanOpsResponse> {
    const t0 = nowMs();
    const packed = this.tokenizer.packDocument(req.text, 2048);
    const hidden = await this.runBackbone(packed.ids);
    const sess = await this.getSession("span_ops", joinPath(this.coreBase, "onnx_heads/span_ops_head.onnx"));
    const out = await sess.run({
      token_hidden: new this.ort.Tensor("float32", hidden, [1, packed.ids.length, this.dim]),
    });
    const probs = out.probs.data as Float32Array;
    const allowed = new Set(req.allowed_ops ?? SPAN_OP_LABELS.slice(1));
    const thr = req.threshold ?? 0.5;

    const rawSpans: Array<{ s: number; e: number; op: SpanOpType; ps: number[] }> = [];
    let cur: { s: number; e: number; op: SpanOpType; ps: number[] } | null = null;

    for (let i = 0; i < packed.ids.length; i++) {
      const [cs, ce] = packed.offsets[i];
      if (ce <= cs) continue;
      let bestIdx = 0;
      const base = i * SPAN_OP_LABELS.length;
      for (let c = 1; c < SPAN_OP_LABELS.length; c++) {
        if (probs[base + c] > probs[base + bestIdx]) bestIdx = c;
      }
      const opName = SPAN_OP_LABELS[bestIdx];
      const opP = probs[base + bestIdx];
      if (opName === "KEEP" || !allowed.has(opName) || opP < thr) {
        if (cur) {
          rawSpans.push(cur);
          cur = null;
        }
        continue;
      }
      if (cur && cur.op === opName && cs <= cur.e + 1) {
        cur.e = Math.max(cur.e, ce);
        cur.ps.push(opP);
      } else {
        if (cur) rawSpans.push(cur);
        cur = { s: cs, e: ce, op: opName, ps: [opP] };
      }
    }
    if (cur) rawSpans.push(cur);

    const ops: SpanOp[] = [];
    for (const r of rawSpans) {
      let { s, e } = r;
      if (r.op !== "SPLIT_CHUNK") {
        while (s < e && /\s/.test(req.text[s])) s++;
        while (e > s && /\s/.test(req.text[e - 1])) e--;
      }
      if (e > s) {
        const avg = r.ps.reduce((a, b) => a + b, 0) / r.ps.length;
        ops.push({ start: s, end: e, op: r.op, p: round4(avg), snippet: req.text.slice(s, e) });
      }
    }

    let sanitized: string | null = null;
    let chunks: string[] | null = null;
    if (req.apply_patch !== false) {
      const mask = req.redaction_mask ?? "[REDACTED]";
      let cursor = 0;
      let built = "";
      for (const op of ops) {
        if (op.start < cursor) continue;
        built += req.text.slice(cursor, op.start);
        if (op.op === "REDACT_PII") built += mask;
        else if (op.op === "STRIP_INJECTION" || op.op === "DELETE_BOILERPLATE") built += "";
        else built += req.text.slice(op.start, op.end);
        cursor = op.end;
      }
      built += req.text.slice(cursor);
      sanitized = built;
      chunks = built.trim() ? [built.trim()] : [];
    }

    return {
      model: req.model ?? "ofa-span",
      ops,
      sanitized_text: sanitized,
      chunks,
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async align(req: AlignRequest): Promise<AlignResponse> {
    const t0 = nowMs();
    const useMm = req.left.some((x) => !isPlainText(x)) || req.right.some((x) => !isPlainText(x));
    const m = req.left.length;
    const n = req.right.length;
    let scoreMat: number[][];
    let lDust: number[];
    let rDust: number[];

    if (useMm) {
      const p = await this.getBridgeParams();
      const lVecs = await Promise.all(req.left.map((x) => this.encodeItem(x)));
      const rVecs = await Promise.all(req.right.map((x) => this.encodeItem(x)));
      const scale = Math.min(40, Math.max(1, p.pair_scale));
      scoreMat = lVecs.map((lv) => rVecs.map((rv) => cosineSim(lv, rv) * scale + p.pair_bias));
      lDust = new Array(m).fill(p.align_dustbin);
      rDust = new Array(n).fill(p.align_dustbin);
    } else {
      const packed = this.tokenizer.packSets(req.left.map(asText), req.right.map(asText), req.context);
      const hidden = await this.runBackbone(packed.ids);
      const lEmb = poolSpans(hidden, this.dim, packed.leftSpans);
      const rEmb = poolSpans(hidden, this.dim, packed.rightSpans);
      const sess = await this.getSession("align", joinPath(this.coreBase, "onnx_heads/align_head.onnx"));
      const out = await sess.run({
        left_emb: new this.ort.Tensor("float32", lEmb, [1, m, this.dim]),
        right_emb: new this.ort.Tensor("float32", rEmb, [1, n, this.dim]),
      });
      const sc = out.scores.data as Float32Array;
      scoreMat = Array.from({ length: m }, (_, i) => Array.from({ length: n }, (_, j) => sc[i * n + j]));
      lDust = Array.from(out.l_dust.data as Float32Array);
      rDust = Array.from(out.r_dust.data as Float32Array);
    }

    const { matchProbs, unmatchedLeft, unmatchedRight } = logSinkhorn(scoreMat, lDust, rDust, 0, 12);
    const thr = req.threshold ?? 0.5;
    const esc = req.escalate_below ?? 0.8;
    const cands: Array<{ p: number; i: number; j: number }> = [];
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) cands.push({ p: matchProbs[i][j], i, j });
    }
    cands.sort((a, b) => b.p - a.p);
    const usedL = new Set<number>();
    const usedR = new Set<number>();
    const matches = [];
    for (const c of cands) {
      if (c.p < thr) break;
      if (!usedL.has(c.i) && !usedR.has(c.j)) {
        usedL.add(c.i);
        usedR.add(c.j);
        matches.push({
          left: c.i,
          right: c.j,
          p: round4(c.p),
          relation: (c.p >= 0.85 ? "exact" : "partial") as "exact" | "partial",
          relation_p: round4(c.p),
          needs_review: c.p < esc,
        });
      }
    }
    return {
      model: req.model ?? "ofa-align",
      mode: req.mode ?? "one_to_one",
      matches,
      unmatched_left: Array.from({ length: m }, (_, i) => i)
        .filter((i) => !usedL.has(i))
        .map((i) => ({ index: i, p: round4(unmatchedLeft[i]) })),
      unmatched_right: Array.from({ length: n }, (_, j) => j)
        .filter((j) => !usedR.has(j))
        .map((j) => ({ index: j, p: round4(unmatchedRight[j]) })),
      matrix: req.return_matrix ? matchProbs.map((row) => row.map(round4)) : null,
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async cluster(req: ClusterRequest): Promise<ClusterResponse> {
    const t0 = nowMs();
    const n = req.items.length;
    const useMm = req.items.some((x) => !isPlainText(x));
    let mat: number[][];
    if (useMm) {
      const p = await this.getBridgeParams();
      const vecs = await Promise.all(req.items.map((x) => this.encodeItem(x)));
      const scale = Math.min(40, Math.max(1, p.pair_scale));
      mat = vecs.map((a, i) =>
        vecs.map((b, j) => (i === j ? 1.0 : sigmoid(cosineSim(a, b) * scale + p.pair_bias))),
      );
    } else {
      const packed = this.tokenizer.packItems(req.items.map(asText), req.context);
      const hidden = await this.runBackbone(packed.ids);
      const emb = poolSpans(hidden, this.dim, packed.itemSpans);
      const sess = await this.getSession("cluster", joinPath(this.coreBase, "onnx_heads/cluster_head.onnx"));
      const out = await sess.run({ item_emb: new this.ort.Tensor("float32", emb, [1, n, this.dim]) });
      const data = out.probs.data as Float32Array;
      mat = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => data[i * n + j]));
    }
    return {
      model: req.model ?? "ofa-cluster",
      clusters: solveClusters(mat, req.threshold ?? 0.6),
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async graph(req: GraphRequest): Promise<GraphResponse> {
    const t0 = nowMs();
    const n = req.items.length;
    const useMm = req.items.some((x) => !isPlainText(x));
    let flatProbs: Float32Array;

    if (useMm) {
      const vecs = await Promise.all(req.items.map((x) => this.encodeItem(x)));
      const flat = new Float32Array(n * this.dim);
      vecs.forEach((v, i) => flat.set(v, i * this.dim));
      const sess = await this.getSession("frame_graph", joinPath(this.visionBase!, "onnx_bridge/frame_graph.onnx"));
      const out = await sess.run({ frames_emb: new this.ort.Tensor("float32", flat, [1, n, this.dim]) });
      const logits = out.logits.data as Float32Array;
      flatProbs = new Float32Array(logits.length);
      for (let i = 0; i < logits.length; i++) flatProbs[i] = sigmoid(logits[i]);
    } else {
      const packed = this.tokenizer.packItems(req.items.map(asText));
      const hidden = await this.runBackbone(packed.ids);
      const emb = poolSpans(hidden, this.dim, packed.itemSpans);
      const sess = await this.getSession("graph", joinPath(this.coreBase, "onnx_heads/graph_head.onnx"));
      const out = await sess.run({ item_emb: new this.ort.Tensor("float32", emb, [1, n, this.dim]) });
      flatProbs = out.probs.data as Float32Array;
    }

    const allowed = new Set(req.relations ?? GRAPH_RELATIONS);
    const thr = req.threshold ?? 0.55;
    let edges: GraphEdge[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const base = (i * n + j) * 4;
        for (let r = 0; r < 4; r++) {
          const rel = GRAPH_RELATIONS[r];
          if (!allowed.has(rel)) continue;
          const p = flatProbs[base + r];
          if (p >= thr) edges.push({ source: i, target: j, relation: rel, p: round4(p) });
        }
      }
    }
    let topo: number[] | null = null;
    if (req.enforce_dag !== false) {
      const res = solveDag(edges, n);
      edges = res.edges;
      topo = res.topo;
    }
    return {
      model: req.model ?? "ofa-graph",
      edges,
      topological_order: topo,
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async delta(req: DeltaRequest): Promise<DeltaResponse> {
    const t0 = nowMs();
    const useMm = req.before.some((x) => !isPlainText(x)) || req.after.some((x) => !isPlainText(x));
    const nPairs = Math.min(req.before.length, req.after.length);
    const deltas = [];
    let maxChangeP = 0;

    if (useMm) {
      const bVecs = await Promise.all(req.before.map((x) => this.encodeItem(x)));
      const aVecs = await Promise.all(req.after.map((x) => this.encodeItem(x)));
      const bFlat = new Float32Array(nPairs * this.dim);
      const aFlat = new Float32Array(nPairs * this.dim);
      for (let i = 0; i < nPairs; i++) {
        bFlat.set(bVecs[i], i * this.dim);
        aFlat.set(aVecs[i], i * this.dim);
      }
      const sess = await this.getSession("delta_mlp", joinPath(this.visionBase!, "onnx_bridge/delta_mlp.onnx"));
      const out = await sess.run({
        before_emb: new this.ort.Tensor("float32", bFlat, [nPairs, this.dim]),
        after_emb: new this.ort.Tensor("float32", aFlat, [nPairs, this.dim]),
      });
      const logits = out.logits.data as Float32Array;
      const sevs = out.severity.data as Float32Array;
      for (let i = 0; i < nPairs; i++) {
        const sub = PAIRED_DELTA_INDICES.map((idx) => logits[i * 6 + idx]);
        const probs = softmax(sub);
        let best = 0;
        for (let k = 1; k < probs.length; k++) if (probs[k] > probs[best]) best = k;
        const label = DELTA_LABELS[PAIRED_DELTA_INDICES[best]];
        if (label !== "unchanged") maxChangeP = Math.max(maxChangeP, probs[best]);
        deltas.push({ before_index: i, after_index: i, label, p: round4(probs[best]), severity: round4(sevs[i]) });
      }
    } else {
      const packed = this.tokenizer.packSets(req.before.map(asText), req.after.map(asText), req.context);
      const hidden = await this.runBackbone(packed.ids);
      const bEmb = poolSpans(hidden, this.dim, packed.leftSpans);
      const aEmb = poolSpans(hidden, this.dim, packed.rightSpans);
      const sess = await this.getSession("delta", joinPath(this.coreBase, "onnx_heads/delta_head.onnx"));
      const pairIdx = makeInt64(Array.from({ length: nPairs }, (_, i) => i));
      const out = await sess.run({
        before_emb: new this.ort.Tensor("float32", bEmb, [1, req.before.length, this.dim]),
        after_emb: new this.ort.Tensor("float32", aEmb, [1, req.after.length, this.dim]),
        before_idx: new this.ort.Tensor("int64", pairIdx, [nPairs]),
        after_idx: new this.ort.Tensor("int64", pairIdx, [nPairs]),
      });
      const probsAll = out.label_probs.data as Float32Array;
      const sevs = out.severity.data as Float32Array;
      for (let i = 0; i < nPairs; i++) {
        if (asText(req.before[i]).trim() === asText(req.after[i]).trim()) {
          deltas.push({ before_index: i, after_index: i, label: "unchanged" as DeltaLabel, p: 0.99, severity: 0 });
          continue;
        }
        const sub = PAIRED_DELTA_INDICES.map((idx) => probsAll[i * 6 + idx]);
        const sum = sub.reduce((a, b) => a + b, 0) || 1;
        const norm = sub.map((x) => x / sum);
        let best = 0;
        for (let k = 1; k < norm.length; k++) if (norm[k] > norm[best]) best = k;
        const label = DELTA_LABELS[PAIRED_DELTA_INDICES[best]];
        if (label !== "unchanged") maxChangeP = Math.max(maxChangeP, norm[best]);
        deltas.push({ before_index: i, after_index: i, label, p: round4(norm[best]), severity: round4(sevs[i]) });
      }
    }

    return {
      model: req.model ?? "ofa-delta",
      has_material_change: maxChangeP >= (req.threshold ?? 0.5),
      material_change_p: round4(maxChangeP),
      deltas,
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }

  async extract(req: ExtractRequest): Promise<ExtractResponse> {
    const t0 = nowMs();
    const sess = await this.getSession("extract", joinPath(this.coreBase, "onnx_heads/extract_head.onnx"));
    const answers: Record<string, ExtractFieldResult> = {};
    const nullThr = req.null_threshold ?? 0.5;

    for (const [fname, spec] of Object.entries(req.schema)) {
      const kind = spec.kind ?? "text";
      const packed = this.tokenizer.packExtract(fname, kind, spec.instructions ?? "", req.state, 512);
      const hidden = await this.runBackbone(packed.ids);
      const seq = packed.ids.length;
      const attn = new Array<number>(seq).fill(1);
      const out = await sess.run({
        token_hidden: new this.ort.Tensor("float32", hidden, [1, seq, this.dim]),
        attention_mask: new this.ort.Tensor("int64", makeInt64(attn), [1, seq]),
      });
      const pNull = (out.p_null.data as Float32Array)[0];

      if (kind === "estimate") {
        const lo = spec.min_val ?? 0;
        const hi = spec.max_val ?? 100;
        const qs = out.quantiles.data as Float32Array;
        const mn = (out.mean_norm.data as Float32Array)[0];
        const p10 = round4(decodeLogNorm(qs[0], lo, hi));
        const med = round4(decodeLogNorm(qs[1], lo, hi));
        const p90 = round4(decodeLogNorm(qs[2], lo, hi));
        answers[fname] = {
          kind,
          value: med,
          p_null: 0,
          confidence: round4(Math.max(0, 1 - (qs[2] - qs[0]))),
          mean: round4(decodeLogNorm(mn, lo, hi)),
          median: med,
          p10,
          p90,
        };
        continue;
      }

      if (pNull >= nullThr) {
        answers[fname] = { kind, value: null, p_null: round4(pNull), confidence: round4(pNull) };
        continue;
      }

      const bio = out.bio_probs.data as Float32Array;
      let spanStart = -1;
      let spanEnd = -1;
      let bestP = 0;
      for (let i = packed.stateStart; i < seq; i++) {
        const [cs, ce] = packed.offsets[i];
        if (ce <= cs) continue;
        const pO = bio[i * 3];
        const pB = bio[i * 3 + 1];
        const pI = bio[i * 3 + 2];
        if (pB >= pO && pB >= pI && pB > 0.3) {
          if (spanStart < 0) {
            spanStart = cs;
            spanEnd = ce;
            bestP = pB;
          } else {
            break;
          }
        } else if (spanStart >= 0 && pI >= pO) {
          spanEnd = ce;
          bestP = Math.max(bestP, pI);
        } else if (spanStart >= 0) {
          break;
        }
      }
      if (spanStart < 0) {
        answers[fname] = { kind, value: null, p_null: round4(pNull), confidence: round4(1 - pNull) };
      } else {
        const txt = req.state.slice(spanStart, spanEnd).trim();
        let val: unknown = txt;
        if (kind === "number") {
          const m = txt.replace(/,/g, "").match(/-?\d+(?:\.\d+)?/);
          val = m ? Number(m[0]) : null;
        }
        answers[fname] = { kind, value: val, p_null: round4(pNull), confidence: round4(bestP) };
      }
    }

    return {
      model: req.model ?? "ofa-extract",
      answers,
      output_tokens: 0,
      latency_ms: round4(nowMs() - t0),
    };
  }
}
