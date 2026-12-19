import type { GraphEdge } from "./types.js";

export function softmax(logits: Float32Array | number[]): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps: number[] = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const denom = sum > 0 ? sum : 1;
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= denom;
  }
  return exps;
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function l2Normalize(vec: Float32Array): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq) + 1e-12;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

export function cosineSim(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

function logSumExp(arr: number[]): number {
  let maxVal = -Infinity;
  for (const x of arr) if (x > maxVal) maxVal = x;
  let s = 0;
  for (const x of arr) s += Math.exp(x - maxVal);
  return maxVal + Math.log(Math.max(s, 1e-30));
}

/** Log-space Sinkhorn-Knopp on augmented `(M+1) x (N+1)` matrix. */
export function logSinkhorn(
  scores: number[][],
  leftDust: number[],
  rightDust: number[],
  cornerDust = 0,
  nIters = 12,
): { matchProbs: number[][]; unmatchedLeft: number[]; unmatchedRight: number[] } {
  const m = scores.length;
  const n = scores[0]?.length ?? 0;
  const rows = m + 1;
  const cols = n + 1;
  const logAlpha: number[][] = Array.from({ length: rows }, (_, i) =>
    Array.from({ length: cols }, (_, j) => {
      if (i < m && j < n) return scores[i][j];
      if (i < m && j === n) return leftDust[i];
      if (i === m && j < n) return rightDust[j];
      return cornerDust;
    }),
  );

  for (let iter = 0; iter < nIters; iter++) {
    // Row normalization
    for (let i = 0; i < rows; i++) {
      const lse = logSumExp(logAlpha[i]);
      for (let j = 0; j < cols; j++) logAlpha[i][j] -= lse;
    }
    // Col normalization
    for (let j = 0; j < cols; j++) {
      const col: number[] = new Array(rows);
      for (let i = 0; i < rows; i++) col[i] = logAlpha[i][j];
      const lse = logSumExp(col);
      for (let i = 0; i < rows; i++) logAlpha[i][j] -= lse;
    }
  }

  const matchProbs: number[][] = Array.from({ length: m }, (_, i) =>
    Array.from({ length: n }, (_, j) => Math.min(1, Math.max(0, Math.exp(logAlpha[i][j])))),
  );
  const unmatchedLeft = Array.from({ length: m }, (_, i) =>
    Math.min(1, Math.max(0, Math.exp(logAlpha[i][n]))),
  );
  const unmatchedRight = Array.from({ length: n }, (_, j) =>
    Math.min(1, Math.max(0, Math.exp(logAlpha[m][j]))),
  );
  return { matchProbs, unmatchedLeft, unmatchedRight };
}

export function solveClusters(
  probs: number[][],
  threshold = 0.6,
): Array<{ cluster_id: number; representative: number; members: number[]; cohesion: number }> {
  const n = probs.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (probs[i][j] >= threshold) union(i, j);
    }
  }
  const groups = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r)!.push(i);
  }
  const result: Array<{ cluster_id: number; representative: number; members: number[]; cohesion: number }> = [];
  let cid = 0;
  for (const members of groups.values()) {
    let bestRep = members[0];
    let bestSum = -1;
    let pairSum = 0;
    let pairCount = 0;
    for (const i of members) {
      let s = 0;
      for (const j of members) {
        if (i !== j) {
          s += probs[i][j];
          if (i < j) {
            pairSum += probs[i][j];
            pairCount++;
          }
        }
      }
      if (s > bestSum) {
        bestSum = s;
        bestRep = i;
      }
    }
    result.push({
      cluster_id: cid++,
      representative: bestRep,
      members,
      cohesion: pairCount > 0 ? round4(pairSum / pairCount) : 1.0,
    });
  }
  return result;
}

function topoOrder(orderEdges: GraphEdge[], n: number): number[] | null {
  const indeg = new Array<number>(n).fill(0);
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (const e of orderEdges) {
    adj[e.source].push(e.target);
    indeg[e.target]++;
  }
  const q: number[] = [];
  for (let i = 0; i < n; i++) if (indeg[i] === 0) q.push(i);
  const out: number[] = [];
  while (q.length > 0) {
    const u = q.shift()!;
    out.push(u);
    for (const v of adj[u]) {
      indeg[v]--;
      if (indeg[v] === 0) q.push(v);
    }
  }
  return out.length === n ? out : null;
}

export function solveDag(edges: GraphEdge[], n: number): { edges: GraphEdge[]; topo: number[] } {
  const orderingRels = new Set(["before", "causes", "blocks"]);
  const otherEdges = edges.filter((e) => !orderingRels.has(e.relation));
  const ordEdges = edges
    .filter((e) => orderingRels.has(e.relation))
    .slice()
    .sort((a, b) => a.p - b.p);

  let topo = topoOrder(ordEdges, n);
  while (topo === null && ordEdges.length > 0) {
    ordEdges.shift();
    topo = topoOrder(ordEdges, n);
  }
  return {
    edges: [...ordEdges, ...otherEdges].sort((a, b) => b.p - a.p),
    topo: topo ?? Array.from({ length: n }, (_, i) => i),
  };
}

export function decodeLogNorm(normVal: number, lo: number, hi: number): number {
  const u = Math.min(1.5, Math.max(0.0, normVal));
  const lLo = Math.log1p(Math.max(0, lo));
  const lHi = Math.log1p(Math.max(lo + 1e-6, hi));
  return Math.expm1(lLo + u * (lHi - lLo));
}

export function round4(x: number): number {
  return Math.round(x * 10000) / 10000;
}

export function round6(x: number): number {
  return Math.round(x * 1000000) / 1000000;
}
