export type ModalityType = "text" | "image" | "audio" | "video";

export interface MediaItem {
  type: ModalityType;
  text?: string;
  data?: string;
  frames?: string[];
  sample_rate?: number;
}

export type ItemInput = string | MediaItem;

export type DecideKind = "noul" | "choice" | "score";
export type AlignMode = "one_to_one" | "many_to_one" | "one_to_many";
export type AlignRelation = "exact" | "partial" | "fx_match" | "split_match" | "conflict";
export type DeltaLabel = "unchanged" | "added" | "removed" | "modified" | "contradicts" | "weakened";
export type SpanOpType =
  | "KEEP"
  | "REDACT_PII"
  | "STRIP_INJECTION"
  | "DELETE_BOILERPLATE"
  | "SPLIT_CHUNK"
  | "FLAG_POLICY";
export type GraphRelation = "before" | "causes" | "blocks" | "contradicts";
export type ExtractKind = "text" | "number" | "list" | "estimate";

export interface HealthResponse {
  ok: boolean;
  brand: string;
  backbone: string;
  model_name: string;
  hidden_size: number;
  modalities: ModalityType[];
  heads: string[];
  output_tokens: number;
}

export interface DecideRequest {
  model?: string;
  state?: string;
  media?: MediaItem;
  question: string;
  kind?: DecideKind;
  options?: ItemInput[];
  domain?: string;
  escalate_below?: number;
}

export interface DecideResponse {
  model: string;
  kind: DecideKind;
  answer: string;
  probs: Record<string, number>;
  distribution: number[];
  confidence: number;
  margin: number;
  expected_score: number | null;
  needs_review: boolean;
  output_tokens: number;
  latency_ms: number;
}

export interface ExtractFieldSpec {
  kind?: ExtractKind;
  instructions?: string;
  min_val?: number;
  max_val?: number;
  unit?: string;
}

export interface ExtractRequest {
  model?: string;
  state: string;
  schema: Record<string, ExtractFieldSpec>;
  null_threshold?: number;
}

export interface ExtractFieldResult {
  kind: ExtractKind;
  value: unknown;
  p_null: number;
  confidence: number;
  mean?: number | null;
  median?: number | null;
  p10?: number | null;
  p90?: number | null;
}

export interface ExtractResponse {
  model: string;
  answers: Record<string, ExtractFieldResult>;
  output_tokens: number;
  latency_ms: number;
}

export interface SpanOpsRequest {
  model?: string;
  text: string;
  allowed_ops?: SpanOpType[];
  threshold?: number;
  apply_patch?: boolean;
  redaction_mask?: string;
}

export interface SpanOp {
  start: number;
  end: number;
  op: SpanOpType;
  p: number;
  snippet: string;
}

export interface SpanOpsResponse {
  model: string;
  ops: SpanOp[];
  sanitized_text: string | null;
  chunks: string[] | null;
  output_tokens: number;
  latency_ms: number;
}

export interface AlignRequest {
  model?: string;
  mode?: AlignMode;
  left: ItemInput[];
  right: ItemInput[];
  context?: string;
  threshold?: number;
  escalate_below?: number;
  return_matrix?: boolean;
}

export interface AlignMatch {
  left: number;
  right: number;
  p: number;
  relation: AlignRelation;
  relation_p: number;
  needs_review: boolean;
}

export interface UnmatchedItem {
  index: number;
  p: number;
}

export interface AlignResponse {
  model: string;
  mode: AlignMode;
  matches: AlignMatch[];
  unmatched_left: UnmatchedItem[];
  unmatched_right: UnmatchedItem[];
  matrix: number[][] | null;
  output_tokens: number;
  latency_ms: number;
}

export interface DeltaRequest {
  model?: string;
  before: ItemInput[];
  after: ItemInput[];
  context?: string;
  threshold?: number;
}

export interface DeltaItem {
  before_index: number | null;
  after_index: number | null;
  label: DeltaLabel;
  p: number;
  severity: number;
}

export interface DeltaResponse {
  model: string;
  has_material_change: boolean;
  material_change_p: number;
  deltas: DeltaItem[];
  output_tokens: number;
  latency_ms: number;
}

export interface ClusterRequest {
  model?: string;
  items: ItemInput[];
  context?: string;
  threshold?: number;
}

export interface ClusterGroup {
  cluster_id: number;
  representative: number;
  members: number[];
  cohesion: number;
}

export interface ClusterResponse {
  model: string;
  clusters: ClusterGroup[];
  output_tokens: number;
  latency_ms: number;
}

export interface GraphRequest {
  model?: string;
  items: ItemInput[];
  relations?: GraphRelation[];
  threshold?: number;
  enforce_dag?: boolean;
}

export interface GraphEdge {
  source: number;
  target: number;
  relation: GraphRelation;
  p: number;
}

export interface GraphResponse {
  model: string;
  edges: GraphEdge[];
  topological_order: number[] | null;
  output_tokens: number;
  latency_ms: number;
}

export interface EmbedRequest {
  model?: string;
  items: ItemInput[];
  normalize?: boolean;
}

export interface EmbedResponse {
  model: string;
  dim: number;
  embeddings: number[][];
  modalities: ModalityType[];
  output_tokens: number;
  latency_ms: number;
}

export interface PipeStep {
  id: string;
  kind: "span_ops" | "align" | "delta" | "cluster" | "graph" | "extract" | "decide" | "embed";
  params: Record<string, unknown>;
  escalate_below?: number;
}

export interface PipeResponse {
  results: Record<string, unknown>;
  escalations: Array<{
    step_id: string;
    kind: string;
    confidence: number;
    reason: string;
    payload: Record<string, unknown>;
  }>;
  llm_calls_avoided: number;
  llm_escalations_needed: number;
  total_output_tokens: number;
  total_latency_ms: number;
}

export interface BridgeParams {
  hidden_size: number;
  logit_scale: number;
  decide_alpha: number;
  pair_scale: number;
  pair_bias: number;
  align_dustbin: number;
}
