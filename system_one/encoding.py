"""Tokenization and structured multi-item sequence packing for single-pass cross-attention."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol, Sequence

import torch

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

# Reserved special token IDs for SimpleHashTokenizer.
PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
LEFT_MARK_ID = 3
RIGHT_MARK_ID = 4
ITEM_MARK_ID = 5
CTX_MARK_ID = 6
OPT_MARK_ID = 7
RESERVED_TOKENS = 16


class TokenizerLike(Protocol):
    vocab_size: int

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]: ...
    def encode(self, text: str) -> list[int]: ...
    def special_ids(self) -> dict[str, int]: ...
    def markers(self) -> dict[str, list[int]]: ...


def _stable_hash(text: str, mod: int) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod


class SimpleHashTokenizer:
    """Fast, zero-download deterministic word + subword tokenizer for CPU dev & CI tests."""

    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = vocab_size
        self._bucket_size = vocab_size - RESERVED_TOKENS

    def special_ids(self) -> dict[str, int]:
        return {
            "pad": PAD_ID,
            "cls": CLS_ID,
            "sep": SEP_ID,
            "left": LEFT_MARK_ID,
            "right": RIGHT_MARK_ID,
            "item": ITEM_MARK_ID,
            "ctx": CTX_MARK_ID,
            "opt": OPT_MARK_ID,
        }

    def markers(self) -> dict[str, list[int]]:
        return {k: [v] for k, v in self.special_ids().items()}

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for match in _TOKEN_RE.finditer(text):
            raw = match.group(0)
            s, e = match.span()
            low = raw.lower()
            # Emit full lowercase token + short prefix/trigram hashes for fuzzy/typo robustness.
            tok_id = RESERVED_TOKENS + _stable_hash(f"w:{low}", self._bucket_size)
            ids.append(tok_id)
            offsets.append((s, e))
            if len(low) >= 4 and low.isalnum():
                # 3-char subword chunks mapped onto the same character span so SpanOps stays exact.
                for idx in range(0, min(len(low) - 2, 6)):
                    sub_id = RESERVED_TOKENS + _stable_hash(f"g:{low[idx:idx+3]}", self._bucket_size)
                    ids.append(sub_id)
                    offsets.append((s, e))
        if not ids:
            ids = [PAD_ID]
            offsets = [(0, 0)]
        return ids, offsets

    def encode(self, text: str) -> list[int]:
        ids, _ = self.encode_with_offsets(text)
        return ids


class HFTokenizerAdapter:
    """Adapter around Hugging Face `AutoTokenizer` for 4B Qwen/Gemma GPU backbones."""

    def __init__(self, model_name: str):
        from transformers import AutoTokenizer  # lazy import so CPU tests don't require transformers

        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.vocab_size = len(self.tok)

    def markers(self) -> dict[str, list[int]]:
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        bos = self.tok.cls_token_id if self.tok.cls_token_id is not None else self.tok.bos_token_id
        sep_tok = self.tok.sep_token_id
        eos = self.tok.eos_token_id
        return {
            "pad": [pad],
            "cls": [bos] if bos is not None else [],
            "sep": ([sep_tok] if sep_tok is not None else self.tok.encode("\n---\n", add_special_tokens=False)) or ([eos] if eos is not None else [pad]),
            "left": self.tok.encode("\nL: ", add_special_tokens=False),
            "right": self.tok.encode("\nR: ", add_special_tokens=False),
            "item": self.tok.encode("\nI: ", add_special_tokens=False),
            "ctx": self.tok.encode("Domain: ", add_special_tokens=False),
            "opt": self.tok.encode("\nOpt: ", add_special_tokens=False),
        }

    def special_ids(self) -> dict[str, int]:
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        return {k: (v[0] if v else pad) for k, v in self.markers().items()}

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        out = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(out["input_ids"]), [tuple(pair) for pair in out["offset_mapping"]]

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))


class FastTokenizerAdapter:
    """Zero-`transformers` tokenizer adapter backed by `tokenizers.Tokenizer` for VPS CPU ONNX serving."""

    def __init__(self, tokenizer_dir: str):
        import json
        from pathlib import Path
        from tokenizers import Tokenizer

        tok_dir = Path(tokenizer_dir)
        self.tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        self.vocab_size = self.tok.get_vocab_size()

        cfg: dict = {}
        cfg_path = tok_dir / "tokenizer_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        def _tok_name(val, default: str) -> str:
            if isinstance(val, dict):
                return str(val.get("content", default))
            return str(val) if val else default

        def _resolve_id(candidates: Sequence[str]) -> int | None:
            for name in candidates:
                if name:
                    tid = self.tok.token_to_id(name)
                    if tid is not None:
                        return int(tid)
            return None

        self.pad_id = _resolve_id([_tok_name(cfg.get("pad_token"), "[PAD]"), "[PAD]", "<|padding|>", "<pad>"])
        if self.pad_id is None:
            self.pad_id = 0
        self.cls_id = _resolve_id([_tok_name(cfg.get("cls_token"), "[CLS]"), _tok_name(cfg.get("bos_token"), ""), "[CLS]", "<s>"])
        self.sep_id = _resolve_id([_tok_name(cfg.get("sep_token"), "[SEP]"), "[SEP]", "</s>"])
        self.eos_id = _resolve_id([_tok_name(cfg.get("eos_token"), ""), "</s>", "<|endoftext|>"])

    def markers(self) -> dict[str, list[int]]:
        sep_seq = (
            [self.sep_id]
            if self.sep_id is not None
            else (self.encode("\n---\n") or ([self.eos_id] if self.eos_id is not None else [self.pad_id]))
        )
        return {
            "pad": [self.pad_id],
            "cls": [self.cls_id] if self.cls_id is not None else [],
            "sep": sep_seq,
            "left": self.encode("\nL: "),
            "right": self.encode("\nR: "),
            "item": self.encode("\nI: "),
            "ctx": self.encode("Domain: "),
            "opt": self.encode("\nOpt: "),
        }

    def special_ids(self) -> dict[str, int]:
        return {k: (v[0] if v else self.pad_id) for k, v in self.markers().items()}

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok.encode(text, add_special_tokens=False)
        return list(enc.ids), [tuple(pair) for pair in enc.offsets]

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)


@dataclass
class PackedSets:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    left_spans: list[tuple[int, int]]
    right_spans: list[tuple[int, int]]


@dataclass
class PackedSetsBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    left_spans: list[list[tuple[int, int]]]
    right_spans: list[list[tuple[int, int]]]


@dataclass
class PackedItems:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    item_spans: list[tuple[int, int]]


@dataclass
class PackedItemsBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    item_spans: list[list[tuple[int, int]]]


@dataclass
class PackedDocument:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    offsets: list[tuple[int, int]]


@dataclass
class PackedDocumentsBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    offsets: list[list[tuple[int, int]]]


def _encode_set_sequence(
    tokenizer: TokenizerLike,
    left: Sequence[str],
    right: Sequence[str],
    context: str | None = None,
    max_tokens_per_item: int = 64,
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]], int]:
    """Encode a single (left, right, context) instance into token IDs and item spans."""
    mk = tokenizer.markers()
    pad_id = mk["pad"][0] if mk["pad"] else 0
    seq: list[int] = list(mk["cls"])
    if context:
        seq.extend(mk["ctx"])
        seq.extend(tokenizer.encode(context)[:32])
        seq.extend(mk["sep"])

    left_spans: list[tuple[int, int]] = []
    for item in left:
        seq.extend(mk["left"])
        start = len(seq)
        toks = tokenizer.encode(item)[:max_tokens_per_item]
        seq.extend(toks or [pad_id])
        left_spans.append((start, len(seq)))

    seq.extend(mk["sep"])
    right_spans: list[tuple[int, int]] = []
    for item in right:
        seq.extend(mk["right"])
        start = len(seq)
        toks = tokenizer.encode(item)[:max_tokens_per_item]
        seq.extend(toks or [pad_id])
        right_spans.append((start, len(seq)))

    seq.extend(mk["sep"])
    return seq, left_spans, right_spans, pad_id


def pack_sets(
    tokenizer: TokenizerLike,
    left: Sequence[str],
    right: Sequence[str],
    context: str | None = None,
    max_tokens_per_item: int = 64,
    device: torch.device | None = None,
) -> PackedSets:
    """Pack left[] and right[] into one sequence so every item attends across both sets."""
    seq, left_spans, right_spans, _ = _encode_set_sequence(
        tokenizer, left, right, context=context, max_tokens_per_item=max_tokens_per_item
    )
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return PackedSets(input_ids=input_ids, attention_mask=attention_mask, left_spans=left_spans, right_spans=right_spans)


def _pad_sequences(
    seqs: Sequence[list[int]],
    pad_id: int,
    device: torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    max_len = max((len(s) for s in seqs), default=1)
    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    for seq in seqs:
        pad_n = max_len - len(seq)
        padded_ids.append(seq + [pad_id] * pad_n)
        attn_masks.append([1] * len(seq) + [0] * pad_n)
    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(attn_masks, dtype=torch.long, device=device),
        max_len,
    )


def pack_sets_batch(
    tokenizer: TokenizerLike,
    items_list: Sequence[tuple[Sequence[str], Sequence[str], str | None]],
    max_tokens_per_item: int = 64,
    device: torch.device | None = None,
) -> PackedSetsBatch:
    """Pack a batch of `(left, right, context)` examples and right-pad to batch max length."""
    seqs: list[list[int]] = []
    left_spans_batch: list[list[tuple[int, int]]] = []
    right_spans_batch: list[list[tuple[int, int]]] = []
    pad_id = 0

    for left, right, context in items_list:
        seq, l_sp, r_sp, p_id = _encode_set_sequence(
            tokenizer, left, right, context=context, max_tokens_per_item=max_tokens_per_item
        )
        pad_id = p_id
        seqs.append(seq)
        left_spans_batch.append(l_sp)
        right_spans_batch.append(r_sp)

    input_ids, attention_mask, _ = _pad_sequences(seqs, pad_id, device)
    return PackedSetsBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        left_spans=left_spans_batch,
        right_spans=right_spans_batch,
    )


def _encode_items_sequence(
    tokenizer: TokenizerLike,
    items: Sequence[str],
    context: str | None = None,
    max_tokens_per_item: int = 64,
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Encode N items into a packed token list and per-item spans."""
    mk = tokenizer.markers()
    pad_id = mk["pad"][0] if mk["pad"] else 0
    seq: list[int] = list(mk["cls"])
    if context:
        seq.extend(mk["ctx"])
        seq.extend(tokenizer.encode(context)[:32])
        seq.extend(mk["sep"])

    spans: list[tuple[int, int]] = []
    for item in items:
        seq.extend(mk["item"])
        start = len(seq)
        toks = tokenizer.encode(item)[:max_tokens_per_item]
        seq.extend(toks or [pad_id])
        spans.append((start, len(seq)))

    seq.extend(mk["sep"])
    return seq, spans, pad_id


def pack_items(
    tokenizer: TokenizerLike,
    items: Sequence[str],
    context: str | None = None,
    max_tokens_per_item: int = 64,
    device: torch.device | None = None,
) -> PackedItems:
    """Pack N items into one sequence for Cluster or Graph heads."""
    seq, spans, _ = _encode_items_sequence(tokenizer, items, context=context, max_tokens_per_item=max_tokens_per_item)
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return PackedItems(input_ids=input_ids, attention_mask=attention_mask, item_spans=spans)


def pack_items_batch(
    tokenizer: TokenizerLike,
    items_list: Sequence[tuple[Sequence[str], str | None]],
    max_tokens_per_item: int = 64,
    device: torch.device | None = None,
) -> PackedItemsBatch:
    """Pack a batch of `(items, context)` sequences for Cluster or Graph training."""
    seqs: list[list[int]] = []
    spans_batch: list[list[tuple[int, int]]] = []
    pad_id = 0
    for items, context in items_list:
        seq, spans, p_id = _encode_items_sequence(
            tokenizer, items, context=context, max_tokens_per_item=max_tokens_per_item
        )
        pad_id = p_id
        seqs.append(seq)
        spans_batch.append(spans)
    input_ids, attention_mask, _ = _pad_sequences(seqs, pad_id, device)
    return PackedItemsBatch(input_ids=input_ids, attention_mask=attention_mask, item_spans=spans_batch)


def _encode_document_sequence(
    tokenizer: TokenizerLike,
    text: str,
    max_tokens: int = 2048,
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Encode raw document text while preserving exact character offsets per token."""
    mk = tokenizer.markers()
    pad_id = mk["pad"][0] if mk["pad"] else 0
    cls_toks = list(mk["cls"])
    sep_toks = list(mk["sep"])[:1]
    toks, raw_offsets = tokenizer.encode_with_offsets(text)
    reserve = len(cls_toks) + len(sep_toks)
    toks = toks[: max(1, max_tokens - reserve)]
    raw_offsets = raw_offsets[: max(1, max_tokens - reserve)]
    seq = [*cls_toks, *toks, *sep_toks]
    offsets = [*([(0, 0)] * len(cls_toks)), *raw_offsets, *([(0, 0)] * len(sep_toks))]
    return seq, offsets, pad_id


def pack_document(
    tokenizer: TokenizerLike,
    text: str,
    max_tokens: int = 2048,
    device: torch.device | None = None,
) -> PackedDocument:
    """Encode raw document text while keeping exact character offsets per token."""
    seq, offsets, _ = _encode_document_sequence(tokenizer, text, max_tokens=max_tokens)
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return PackedDocument(input_ids=input_ids, attention_mask=attention_mask, offsets=offsets)


def pack_documents_batch(
    tokenizer: TokenizerLike,
    texts: Sequence[str],
    max_tokens: int = 1024,
    device: torch.device | None = None,
) -> PackedDocumentsBatch:
    """Pack and right-pad raw documents while preserving per-token character offsets."""
    seqs: list[list[int]] = []
    offsets_batch: list[list[tuple[int, int]]] = []
    pad_id = 0
    for text in texts:
        seq, offsets, p_id = _encode_document_sequence(tokenizer, text, max_tokens=max_tokens)
        pad_id = p_id
        seqs.append(seq)
        offsets_batch.append(offsets)
    input_ids, attention_mask, max_len = _pad_sequences(seqs, pad_id, device)
    padded_offsets = [off + [(0, 0)] * (max_len - len(off)) for off in offsets_batch]
    return PackedDocumentsBatch(input_ids=input_ids, attention_mask=attention_mask, offsets=padded_offsets)


@dataclass
class PackedExtractBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    offsets: list[list[tuple[int, int]]]
    state_start_indices: list[int]


def _encode_extract_sequence(
    tokenizer: TokenizerLike,
    field_name: str,
    kind: str,
    instructions: str,
    state: str,
    max_tokens: int = 512,
) -> tuple[list[int], list[tuple[int, int]], int, int]:
    """Encode `[CLS] Field: <name> (<kind>) <instructions> [SEP] <state> [SEP]` with state offsets."""
    mk = tokenizer.markers()
    pad_id = mk["pad"][0] if mk["pad"] else 0
    cls_toks = list(mk["cls"])
    sep_toks = list(mk["sep"])[:1]

    query_str = f"Field: {field_name} ({kind})"
    if instructions:
        query_str = f"{query_str} - {instructions}"
    q_toks = tokenizer.encode(query_str)[:96]
    s_toks, s_offsets = tokenizer.encode_with_offsets(state)

    budget = max(16, max_tokens - len(cls_toks) - len(q_toks) - 2 * len(sep_toks))
    s_toks = s_toks[:budget]
    s_offsets = s_offsets[:budget]

    prefix = [*cls_toks, *q_toks, *sep_toks]
    state_start = len(prefix)
    seq = [*prefix, *s_toks, *sep_toks]
    offsets = [*([(0, 0)] * state_start), *s_offsets, *([(0, 0)] * len(sep_toks))]
    return seq, offsets, state_start, pad_id


def pack_extract_batch(
    tokenizer: TokenizerLike,
    queries: Sequence[tuple[str, str, str, str]],
    max_tokens: int = 512,
    device: torch.device | None = None,
) -> PackedExtractBatch:
    """Pack `(field_name, kind, instructions, state)` queries for Tact Extract training or inference."""
    seqs: list[list[int]] = []
    offsets_batch: list[list[tuple[int, int]]] = []
    starts: list[int] = []
    pad_id = 0
    for field_name, kind, instructions, state in queries:
        seq, offsets, st_idx, p_id = _encode_extract_sequence(
            tokenizer, field_name, kind, instructions, state, max_tokens=max_tokens
        )
        pad_id = p_id
        seqs.append(seq)
        offsets_batch.append(offsets)
        starts.append(st_idx)
    input_ids, attention_mask, max_len = _pad_sequences(seqs, pad_id, device)
    padded_offsets = [off + [(0, 0)] * (max_len - len(off)) for off in offsets_batch]
    return PackedExtractBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        offsets=padded_offsets,
        state_start_indices=starts,
    )


@dataclass
class PackedDecideBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    ctx_spans: list[tuple[int, int]]
    option_spans: list[list[tuple[int, int]]]


def _encode_decide_sequence(
    tokenizer: TokenizerLike,
    state: str,
    question: str,
    kind: str,
    options: Sequence[str],
    domain: str | None = None,
    max_tokens: int = 512,
    max_question_tokens: int = 96,
    max_option_tokens: int = 24,
) -> tuple[list[int], tuple[int, int], list[tuple[int, int]], int]:
    """Encode decide query + state + candidate options while guaranteeing options are never truncated."""
    mk = tokenizer.markers()
    pad_id = mk["pad"][0] if mk["pad"] else 0
    cls_toks = list(mk["cls"])
    sep_toks = list(mk["sep"])[:1]
    opt_mk = list(mk["opt"])

    prefix_toks: list[int] = list(cls_toks)
    if domain:
        prefix_toks.extend(mk["ctx"])
        prefix_toks.extend(tokenizer.encode(domain)[:24])
        prefix_toks.extend(sep_toks)

    q_toks = tokenizer.encode(f"Question ({kind}): {question}")[:max_question_tokens]
    state_hdr = tokenizer.encode("State: ")

    opt_tok_lists: list[list[int]] = []
    opt_total_len = 0
    for opt in options:
        otoks = tokenizer.encode(opt)[:max_option_tokens] or [pad_id]
        opt_tok_lists.append(otoks)
        opt_total_len += len(opt_mk) + len(otoks)

    fixed_len = len(prefix_toks) + len(q_toks) + len(sep_toks) + len(state_hdr) + len(sep_toks) + opt_total_len + len(sep_toks)
    state_budget = max(32, max_tokens - fixed_len)
    s_toks = tokenizer.encode(state)[:state_budget] or [pad_id]

    seq: list[int] = list(prefix_toks)
    ctx_start = 0
    seq.extend(q_toks)
    ctx_end = max(1, len(seq))
    seq.extend(sep_toks)
    seq.extend(state_hdr)
    seq.extend(s_toks)
    seq.extend(sep_toks)

    option_spans: list[tuple[int, int]] = []
    for otoks in opt_tok_lists:
        seq.extend(opt_mk)
        os = len(seq)
        seq.extend(otoks)
        option_spans.append((os, len(seq)))
    seq.extend(sep_toks)

    return seq, (ctx_start, ctx_end), option_spans, pad_id


def pack_decide_batch(
    tokenizer: TokenizerLike,
    queries: Sequence[tuple[str, str, str, Sequence[str], str | None]],
    max_tokens: int = 512,
    device: torch.device | None = None,
) -> PackedDecideBatch:
    """Pack `(state, question, kind, options, domain)` queries for Tact Decide training or inference."""
    seqs: list[list[int]] = []
    ctx_spans: list[tuple[int, int]] = []
    option_spans_batch: list[list[tuple[int, int]]] = []
    pad_id = 0
    for state, question, kind, options, domain in queries:
        seq, c_span, o_spans, p_id = _encode_decide_sequence(
            tokenizer,
            state=state,
            question=question,
            kind=kind,
            options=options,
            domain=domain,
            max_tokens=max_tokens,
        )
        pad_id = p_id
        seqs.append(seq)
        ctx_spans.append(c_span)
        option_spans_batch.append(o_spans)
    input_ids, attention_mask, _ = _pad_sequences(seqs, pad_id, device)
    return PackedDecideBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        ctx_spans=ctx_spans,
        option_spans=option_spans_batch,
    )
