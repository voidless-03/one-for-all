/**
 * Pure TypeScript ByteLevel BPE tokenizer matching Hugging Face `tokenizer.json`
 * (`jhu-clsp/ettin-encoder-150m` / ModernBERT) + exact sequence packers matching `system_one/encoding.py`.
 */

interface AddedTokenEntry {
  id: number;
  content: string;
  special?: boolean;
}

interface HFTokenizerJson {
  added_tokens?: AddedTokenEntry[];
  model: {
    vocab: Record<string, number>;
    merges: Array<string | [string, string]>;
    unk_token?: string;
  };
}

// GPT-2 / ModernBERT ByteLevel regex (Unicode letters, numbers, contractions, punctuation, whitespace)
const BYTE_LEVEL_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function buildByteEncoder(): { toChar: string[]; toByte: Map<string, number> } {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const toChar = new Array<string>(256);
  const toByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    toChar[bs[i]] = ch;
    toByte.set(ch, bs[i]);
  }
  return { toChar, toByte };
}

const BYTE_ENC = buildByteEncoder();
const UTF8_ENC = new TextEncoder();

export interface Span {
  start: number;
  end: number;
}

export interface TokenizerMarkers {
  pad: number[];
  cls: number[];
  sep: number[];
  left: number[];
  right: number[];
  item: number[];
  ctx: number[];
  opt: number[];
}

export class OFATokenizer {
  private readonly vocab: Map<string, number>;
  private readonly bpeRanks: Map<string, number>;
  private readonly bpeCache = new Map<string, string[]>();
  private readonly specialTokens: AddedTokenEntry[];
  readonly padId: number;
  readonly clsId: number | null;
  readonly sepId: number | null;
  readonly unkId: number;
  private readonly cachedMarkers: TokenizerMarkers;

  constructor(json: HFTokenizerJson) {
    this.vocab = new Map(Object.entries(json.model.vocab));
    this.bpeRanks = new Map();
    const merges = json.model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(" ", "\u0000");
      this.bpeRanks.set(key, i);
    }

    this.specialTokens = (json.added_tokens || [])
      .filter((t) => t.special && t.content.length > 0)
      .sort((a, b) => b.content.length - a.content.length);

    for (const t of json.added_tokens || []) {
      if (!this.vocab.has(t.content)) this.vocab.set(t.content, t.id);
    }

    this.padId = this.vocab.get("[PAD]") ?? this.vocab.get("<|padding|>") ?? 0;
    this.clsId = this.vocab.get("[CLS]") ?? this.vocab.get("<s>") ?? null;
    this.sepId = this.vocab.get("[SEP]") ?? this.vocab.get("</s>") ?? null;
    this.unkId = this.vocab.get(json.model.unk_token ?? "[UNK]") ?? this.vocab.get("[UNK]") ?? 0;

    this.cachedMarkers = {
      pad: [this.padId],
      cls: this.clsId !== null ? [this.clsId] : [],
      sep: this.sepId !== null ? [this.sepId] : this.encode("\n---\n"),
      left: this.encode("\nL: "),
      right: this.encode("\nR: "),
      item: this.encode("\nI: "),
      ctx: this.encode("Domain: "),
      opt: this.encode("\nOpt: "),
    };
  }

  static fromJson(raw: string | object): OFATokenizer {
    const parsed = typeof raw === "string" ? (JSON.parse(raw) as HFTokenizerJson) : (raw as HFTokenizerJson);
    return new OFATokenizer(parsed);
  }

  markers(): TokenizerMarkers {
    return this.cachedMarkers;
  }

  private bpe(token: string): string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;
    if (token.length <= 1) return [token];

    let word = Array.from(token);
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPair = "";
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]}\u0000${word[i + 1]}`;
        const rank = this.bpeRanks.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = key;
        }
      }
      if (!bestPair) break;
      const [first, second] = bestPair.split("\u0000");
      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size < 20000) this.bpeCache.set(token, word);
    return word;
  }

  encodeWithOffsets(text: string): { ids: number[]; offsets: Array<[number, number]> } {
    const ids: number[] = [];
    const offsets: Array<[number, number]> = [];
    if (!text) return { ids, offsets };

    // Apply regex on NFC-normalized segments (preserving original offsets for ASCII/typical text)
    const norm = text.normalize("NFC");
    BYTE_LEVEL_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = BYTE_LEVEL_RE.exec(norm)) !== null) {
      const piece = m[0];
      const matchStart = m.index;
      const matchEnd = matchStart + piece.length;

      // Trim leading whitespace from span offsets when `trim_offsets: true`
      const trimStart = matchStart + (piece.length - piece.trimStart().length);
      const trimEnd = matchEnd - (piece.length - piece.trimEnd().length);
      const offStart = trimStart < trimEnd ? trimStart : matchStart;
      const offEnd = trimStart < trimEnd ? trimEnd : matchEnd;

      const bytes = UTF8_ENC.encode(piece);
      let mapped = "";
      for (let i = 0; i < bytes.length; i++) mapped += BYTE_ENC.toChar[bytes[i]];

      const bpeToks = this.bpe(mapped);
      let byteCursor = 0;
      for (const bt of bpeToks) {
        const tid = this.vocab.get(bt) ?? this.unkId;
        ids.push(tid);
        if (bpeToks.length === 1) {
          offsets.push([offStart, offEnd]);
        } else {
          // Approximate intra-word subword offset proportionally on characters
          const approxStart = Math.min(matchEnd, matchStart + Math.floor((byteCursor * piece.length) / Math.max(1, bytes.length)));
          const tokBytes = bt.length;
          const approxEnd = Math.min(matchEnd, Math.max(approxStart + 1, matchStart + Math.round(((byteCursor + tokBytes) * piece.length) / Math.max(1, bytes.length))));
          const cleanS = Math.max(offStart, approxStart);
          const cleanE = Math.min(offEnd, approxEnd);
          offsets.push(cleanS < cleanE ? [cleanS, cleanE] : [offStart, offEnd]);
          byteCursor += tokBytes;
        }
      }
    }
    return { ids, offsets };
  }

  encode(text: string): number[] {
    return this.encodeWithOffsets(text).ids;
  }

  packDocument(text: string, maxTokens = 2048): { ids: number[]; offsets: Array<[number, number]> } {
    const mk = this.markers();
    const sep = mk.sep.slice(0, 1);
    const enc = this.encodeWithOffsets(text);
    const budget = Math.max(1, maxTokens - mk.cls.length - sep.length);
    const toks = enc.ids.slice(0, budget);
    const offs = enc.offsets.slice(0, budget);
    const ids = [...mk.cls, ...toks, ...sep];
    const offsets: Array<[number, number]> = [
      ...mk.cls.map((): [number, number] => [0, 0]),
      ...offs,
      ...sep.map((): [number, number] => [0, 0]),
    ];
    return { ids, offsets };
  }

  packDecide(
    state: string,
    question: string,
    kind: string,
    options: string[],
    domain?: string,
    maxTokens = 512,
  ): { ids: number[]; ctxSpan: Span; optionSpans: Span[] } {
    const mk = this.markers();
    const sep = mk.sep.slice(0, 1);
    const prefix: number[] = [...mk.cls];
    if (domain) {
      prefix.push(...mk.ctx, ...this.encode(domain).slice(0, 24), ...sep);
    }
    const qToks = this.encode(`Question (${kind}): ${question}`).slice(0, 96);
    const stateHdr = this.encode("State: ");

    const optTokLists: number[][] = [];
    let optTotal = 0;
    for (const opt of options) {
      const ot = this.encode(opt).slice(0, 24);
      const list = ot.length ? ot : [mk.pad[0]];
      optTokLists.push(list);
      optTotal += mk.opt.length + list.length;
    }

    const fixedLen = prefix.length + qToks.length + sep.length + stateHdr.length + sep.length + optTotal + sep.length;
    const stateBudget = Math.max(32, maxTokens - fixedLen);
    const rawState = this.encode(state).slice(0, stateBudget);
    const sToks = rawState.length ? rawState : [mk.pad[0]];

    const seq: number[] = [...prefix, ...qToks];
    const ctxSpan: Span = { start: 0, end: Math.max(1, seq.length) };
    seq.push(...sep, ...stateHdr, ...sToks, ...sep);

    const optionSpans: Span[] = [];
    for (const ot of optTokLists) {
      seq.push(...mk.opt);
      const os = seq.length;
      seq.push(...ot);
      optionSpans.push({ start: os, end: seq.length });
    }
    seq.push(...sep);
    return { ids: seq, ctxSpan, optionSpans };
  }

  packSets(
    left: string[],
    right: string[],
    context?: string,
    maxTokensPerItem = 64,
  ): { ids: number[]; leftSpans: Span[]; rightSpans: Span[] } {
    const mk = this.markers();
    const seq: number[] = [...mk.cls];
    if (context) {
      seq.push(...mk.ctx, ...this.encode(context).slice(0, 32), ...mk.sep);
    }
    const leftSpans: Span[] = [];
    for (const item of left) {
      seq.push(...mk.left);
      const s = seq.length;
      const t = this.encode(item).slice(0, maxTokensPerItem);
      seq.push(...(t.length ? t : [mk.pad[0]]));
      leftSpans.push({ start: s, end: seq.length });
    }
    seq.push(...mk.sep);
    const rightSpans: Span[] = [];
    for (const item of right) {
      seq.push(...mk.right);
      const s = seq.length;
      const t = this.encode(item).slice(0, maxTokensPerItem);
      seq.push(...(t.length ? t : [mk.pad[0]]));
      rightSpans.push({ start: s, end: seq.length });
    }
    seq.push(...mk.sep);
    return { ids: seq, leftSpans, rightSpans };
  }

  packItems(
    items: string[],
    context?: string,
    maxTokensPerItem = 64,
  ): { ids: number[]; itemSpans: Span[] } {
    const mk = this.markers();
    const seq: number[] = [...mk.cls];
    if (context) {
      seq.push(...mk.ctx, ...this.encode(context).slice(0, 32), ...mk.sep);
    }
    const itemSpans: Span[] = [];
    for (const item of items) {
      seq.push(...mk.item);
      const s = seq.length;
      const t = this.encode(item).slice(0, maxTokensPerItem);
      seq.push(...(t.length ? t : [mk.pad[0]]));
      itemSpans.push({ start: s, end: seq.length });
    }
    seq.push(...mk.sep);
    return { ids: seq, itemSpans };
  }

  packExtract(
    fieldName: string,
    kind: string,
    instructions: string,
    state: string,
    maxTokens = 512,
  ): { ids: number[]; offsets: Array<[number, number]>; stateStart: number } {
    const mk = this.markers();
    const sep = mk.sep.slice(0, 1);
    const qStr = instructions ? `Field: ${fieldName} (${kind}) - ${instructions}` : `Field: ${fieldName} (${kind})`;
    const qToks = this.encode(qStr).slice(0, 96);
    const sEnc = this.encodeWithOffsets(state);
    const budget = Math.max(16, maxTokens - mk.cls.length - qToks.length - 2 * sep.length);
    const sToks = sEnc.ids.slice(0, budget);
    const sOffs = sEnc.offsets.slice(0, budget);
    const prefix = [...mk.cls, ...qToks, ...sep];
    const stateStart = prefix.length;
    const ids = [...prefix, ...sToks, ...sep];
    const offsets: Array<[number, number]> = [
      ...prefix.map((): [number, number] => [0, 0]),
      ...sOffs,
      ...sep.map((): [number, number] => [0, 0]),
    ];
    return { ids, offsets, stateStart };
  }
}
