import type {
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
  HealthResponse,
  PipeResponse,
  PipeStep,
  SpanOpsRequest,
  SpanOpsResponse,
} from "./types.js";

export interface OFAHttpClientOptions {
  baseUrl?: string;
  apiKey?: string;
  headers?: Record<string, string>;
  fetchImpl?: typeof fetch;
}

/** Zero-dependency HTTP client for One For All (works in Browser, Edge Workers, and Node 18+). */
export class OFAHttpClient {
  private readonly baseUrl: string;
  private readonly headers: Record<string, string>;
  private readonly fetchFn: typeof fetch;

  constructor(options: OFAHttpClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8090").replace(/\/+$/, "");
    this.headers = {
      "Content-Type": "application/json",
      ...(options.apiKey ? { Authorization: `Bearer ${options.apiKey}` } : {}),
      ...(options.headers ?? {}),
    };
    this.fetchFn = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private async get<T>(path: string): Promise<T> {
    const res = await this.fetchFn(`${this.baseUrl}${path}`, { headers: this.headers });
    if (!res.ok) throw new Error(`OFA GET ${path} failed (${res.status}): ${await res.text()}`);
    return (await res.json()) as T;
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    const res = await this.fetchFn(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`OFA POST ${path} failed (${res.status}): ${await res.text()}`);
    return (await res.json()) as T;
  }

  health(): Promise<HealthResponse> {
    return this.get<HealthResponse>("/health");
  }
  decide(req: DecideRequest): Promise<DecideResponse> {
    return this.post<DecideResponse>("/v1/decide", req);
  }
  extract(req: ExtractRequest): Promise<ExtractResponse> {
    return this.post<ExtractResponse>("/v1/extract", req);
  }
  spanOps(req: SpanOpsRequest): Promise<SpanOpsResponse> {
    return this.post<SpanOpsResponse>("/v1/span-ops", req);
  }
  align(req: AlignRequest): Promise<AlignResponse> {
    return this.post<AlignResponse>("/v1/align", req);
  }
  delta(req: DeltaRequest): Promise<DeltaResponse> {
    return this.post<DeltaResponse>("/v1/delta", req);
  }
  cluster(req: ClusterRequest): Promise<ClusterResponse> {
    return this.post<ClusterResponse>("/v1/cluster", req);
  }
  graph(req: GraphRequest): Promise<GraphResponse> {
    return this.post<GraphResponse>("/v1/graph", req);
  }
  embed(req: EmbedRequest): Promise<EmbedResponse> {
    return this.post<EmbedResponse>("/v1/embed", req);
  }
  pipe(steps: PipeStep[]): Promise<PipeResponse> {
    return this.post<PipeResponse>("/v1/pipe", { steps });
  }
}
