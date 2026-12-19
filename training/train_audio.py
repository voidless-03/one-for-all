"""Stage-2 Audio training for One For All (`ofa-audio`).

Fine-tunes `openai/whisper-tiny` encoder + `AudioAdapter` into the EXACT same frozen
`ofa-core-150m` + `MultimodalBridge` space calibrated by `ofa-vision` — enabling
Text <-> Audio, Image <-> Audio, and Video <-> Audio alignment with zero drift.

100% commercial-safe `CC-BY-4.0` open-domain Parquet HF datasets:
  - `agkphysics/AudioSet` (`balanced`, top-40 primary classes; sounds, speech, music, events)
  - `PolyAI/minds14` (en-US/en-GB/en-AU; 14 voice intents)
  - `pollen-robotics/speech-commands-v0.02` (35 spoken voice command classes)
  - `openslr/librispeech_asr` (`clean`, train.100 / validation / test; speech <-> transcript)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.heads import log_sinkhorn
from system_one.media import load_audio_mel, whisper_log_mel
from system_one.model import SystemOneModel
from system_one.multimodal import HFAudioEncoder, MultimodalBridge, TinyAudioEncoder


def _hash_bucket(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 100


def _cleanup_hf_cache_substr(substr: str) -> None:
    roots = [
        Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")),
        Path("/workspace/.cache/huggingface"),
    ]
    for root in roots:
        for sub in ("hub", "datasets"):
            base = root / sub
            if not base.is_dir():
                continue
            for p in base.iterdir():
                if substr in p.name.lower():
                    shutil.rmtree(p, ignore_errors=True)


def _pyav_decode_mono_16k(src: bytes | str) -> np.ndarray:
    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    bio = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
    container = av.open(bio)
    try:
        chunks: list[np.ndarray] = []
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1).astype(np.float32, copy=False))
        if not chunks:
            raise ValueError("PyAV decoded 0 audio samples")
        return np.concatenate(chunks, axis=0)
    finally:
        container.close()


def _decode_hf_audio_row(audio_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    raw_bytes = audio_dict.get("bytes")
    raw_path = audio_dict.get("path")
    if raw_bytes:
        try:
            mel, fmask = load_audio_mel(raw_bytes)
        except Exception:
            wav = _pyav_decode_mono_16k(raw_bytes)
            mel, fmask = whisper_log_mel(wav, sample_rate=16000)
    elif raw_path:
        try:
            mel, fmask = load_audio_mel(raw_path)
        except Exception:
            wav = _pyav_decode_mono_16k(raw_path)
            mel, fmask = whisper_log_mel(wav, sample_rate=16000)
    elif audio_dict.get("array") is not None:
        mel, fmask = whisper_log_mel(np.asarray(audio_dict["array"], dtype=np.float32), sample_rate=int(audio_dict.get("sampling_rate", 16000)))
    else:
        raise ValueError("HF audio row missing bytes/path/array")
    return mel.astype(np.float16, copy=False), fmask.astype(np.float32, copy=False)


def _load_real_audio_data(
    core: SystemOneModel,
    bridge: MultimodalBridge,
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict], list[dict], dict[str, torch.Tensor], dict[str, list[str]]]:
    from datasets import Audio, load_dataset

    rng = random.Random(args.seed)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []
    label_pools: dict[str, list[str]] = {}
    all_texts: list[str] = ["What sound is heard in this audio clip?"]

    # 1. agkphysics/AudioSet (`balanced`, CC-BY-4.0, streaming so zero disk bloat!)
    print("Loading agkphysics/AudioSet (balanced, CC-BY-4.0, streaming)...")
    hl_counts: Counter[str] = Counter()
    as_train_cap = args.audioset_train
    as_val_cap = args.audioset_val
    as_test_cap = args.audioset_test
    as_counts = {"train": 0, "val": 0, "test": 0}
    as_errs = 0
    as_prompts_set: set[str] = set()

    # Pass 1: stream train split, decode capped rows while keeping common labels
    as_tr_stream = load_dataset("agkphysics/AudioSet", "balanced", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    as_temp_train: list[dict] = []
    as_temp_val: list[dict] = []
    for idx, row in enumerate(as_tr_stream):
        if len(as_temp_train) >= as_train_cap and len(as_temp_val) >= as_val_cap:
            break
        hl = row.get("human_labels") or []
        if not hl:
            continue
        cls_name = str(hl[0]).strip().lower()
        if not cls_name:
            continue
        b = _hash_bucket(str(row.get("video_id") or idx))
        sp_dst = "val" if b < 12 else "train"
        if sp_dst == "val" and len(as_temp_val) >= as_val_cap:
            continue
        if sp_dst == "train" and len(as_temp_train) >= as_train_cap:
            continue
        try:
            mel, fmask = _decode_hf_audio_row(row["audio"])
        except Exception as exc:
            if as_errs < 3:
                print(f"  audioset decode error (train#{idx}): {exc}")
            as_errs += 1
            continue
        hl_counts[cls_name] += 1
        item = {
            "mel": mel,
            "mask": fmask,
            "text": f"the sound of {cls_name}",
            "label": f"as_{cls_name}",
            "source": "audioset",
            "_cls": cls_name,
        }
        if sp_dst == "val":
            as_temp_val.append(item)
        else:
            as_temp_train.append(item)

    top_as = {lbl for lbl, _ in hl_counts.most_common(40)}
    for item in as_temp_train:
        if item["_cls"] in top_as:
            item.pop("_cls")
            train_rows.append(item)
            as_counts["train"] += 1
    for item in as_temp_val:
        if item["_cls"] in top_as:
            item.pop("_cls")
            val_rows.append(item)
            as_counts["val"] += 1
    del as_temp_train, as_temp_val, as_tr_stream

    as_te_stream = load_dataset("agkphysics/AudioSet", "balanced", split="test", streaming=True).cast_column("audio", Audio(decode=False))
    for idx, row in enumerate(as_te_stream):
        if as_counts["test"] >= as_test_cap:
            break
        hl = row.get("human_labels") or []
        if not hl:
            continue
        cls_name = str(hl[0]).strip().lower()
        if cls_name not in top_as:
            continue
        try:
            mel, fmask = _decode_hf_audio_row(row["audio"])
        except Exception as exc:
            if as_errs < 3:
                print(f"  audioset decode error (test#{idx}): {exc}")
            as_errs += 1
            continue
        test_rows.append({
            "mel": mel,
            "mask": fmask,
            "text": f"the sound of {cls_name}",
            "label": f"as_{cls_name}",
            "source": "audioset",
        })
        as_counts["test"] += 1
    del as_te_stream
    as_prompts_set = {f"the sound of {lbl}" for lbl in top_as}
    as_prompts = sorted(as_prompts_set)
    label_pools["audioset"] = as_prompts
    all_texts.extend(as_prompts)
    if sum(as_counts.values()) == 0:
        raise RuntimeError(f"agkphysics/AudioSet decoded 0 audio rows (errors={as_errs}).")
    print(f"  audioset loaded={as_counts} errors={as_errs} classes={len(as_prompts)}")
    _cleanup_hf_cache_substr("audioset")

    # 2. PolyAI/minds14 (CC-BY-4.0; en-US, en-GB, en-AU)
    print("Loading PolyAI/minds14 (en-US, en-GB, en-AU)...")
    intent_names = None
    m14_prompts_set: set[str] = set()
    m14_decoded = 0
    m14_errs = 0
    for cfg in ("en-US", "en-GB", "en-AU"):
        try:
            ds = load_dataset("PolyAI/minds14", cfg, split="train").cast_column("audio", Audio(decode=False))
        except Exception as e:
            print(f"  skipping minds14 {cfg}: {e}")
            continue
        if intent_names is None:
            intent_names = [n.replace("_", " ") for n in ds.features["intent_class"].names]
        for idx, row in enumerate(ds):
            try:
                mel, fmask = _decode_hf_audio_row(row["audio"])
            except Exception as exc:
                if m14_errs < 3:
                    print(f"  minds14 decode error ({cfg}#{idx}): {exc}")
                m14_errs += 1
                continue
            intent = intent_names[int(row["intent_class"])]
            prompt = f"spoken customer banking request about {intent}"
            m14_prompts_set.add(prompt)
            all_texts.append(prompt)
            item = {
                "mel": mel,
                "mask": fmask,
                "text": prompt,
                "label": f"m14_{intent}",
                "source": "minds14",
            }
            b = _hash_bucket(f"{cfg}:{idx}:{row.get('path', '')}")
            if b < 80:
                train_rows.append(item)
            elif b < 90:
                val_rows.append(item)
            else:
                test_rows.append(item)
            m14_decoded += 1
    if m14_decoded == 0:
        raise RuntimeError(f"PolyAI/minds14 decoded 0 audio rows (errors={m14_errs}); aborting instead of silently skipping.")
    label_pools["minds14"] = sorted(m14_prompts_set)
    print(f"  minds14 loaded={m14_decoded} errors={m14_errs} intents={len(label_pools['minds14'])}")
    _cleanup_hf_cache_substr("minds14")

    # 3. pollen-robotics/speech-commands-v0.02 (CC-BY-4.0, streaming 35 spoken voice commands)
    print("Loading pollen-robotics/speech-commands-v0.02 (CC-BY-4.0, streaming)...")
    sc_prompts_set: set[str] = set()
    sc_counts = {"train": 0, "val": 0, "test": 0}
    sc_errs = 0
    for dst_key, hf_split, cap, target_list in (
        ("train", "train", args.sc_train, train_rows),
        ("val", "validation", args.sc_val, val_rows),
        ("test", "test", args.sc_test, test_rows),
    ):
        part = load_dataset("pollen-robotics/speech-commands-v0.02", split=hf_split, streaming=True).cast_column("audio", Audio(decode=False))
        part = part.shuffle(seed=args.seed, buffer_size=5000)
        lbl_names: list[str] = []
        try:
            lf = part.features.get("label")
            if hasattr(lf, "names"):
                lbl_names = list(lf.names)
        except Exception:
            lbl_names = []
        for idx, row in enumerate(part):
            if sc_counts[dst_key] >= cap:
                break
            raw_lbl = row.get("label")
            if isinstance(raw_lbl, int) and 0 <= raw_lbl < len(lbl_names):
                lbl_str = str(lbl_names[raw_lbl]).replace("_", " ").lower()
            else:
                lbl_str = str(raw_lbl or "").replace("_", " ").lower()
            if not lbl_str:
                continue
            try:
                mel, fmask = _decode_hf_audio_row(row["audio"])
            except Exception as exc:
                if sc_errs < 3:
                    print(f"  speech_commands decode error ({hf_split}#{idx}): {exc}")
                sc_errs += 1
                continue
            prompt = f"spoken voice command {lbl_str}"
            sc_prompts_set.add(prompt)
            all_texts.append(prompt)
            target_list.append({
                "mel": mel,
                "mask": fmask,
                "text": prompt,
                "label": f"sc_{lbl_str}",
                "source": "speech_commands",
            })
            sc_counts[dst_key] += 1
    if sum(sc_counts.values()) == 0:
        raise RuntimeError(f"pollen-robotics/speech-commands-v0.02 decoded 0 audio rows (errors={sc_errs}).")
    label_pools["speech_commands"] = sorted(sc_prompts_set)
    print(f"  speech_commands loaded={sc_counts} errors={sc_errs} classes={len(label_pools['speech_commands'])}")
    _cleanup_hf_cache_substr("speech-commands")

    # 4. LibriSpeech ASR (streamed official disjoint splits: train.100 / validation / test)
    print("Loading openslr/librispeech_asr (streaming clean train.100, validation, test)...")
    ls_errs = 0
    ls_counts = {"train": 0, "val": 0, "test": 0}
    for dst_key, hf_split, cap, target_list, lbl_prefix in (
        ("train", "train.100", args.libri_train, train_rows, "ls_tr"),
        ("val", "validation", args.libri_val, val_rows, "ls_va"),
        ("test", "test", args.libri_test, test_rows, "ls_te"),
    ):
        ls_ds = load_dataset("openslr/librispeech_asr", "clean", split=hf_split, streaming=True).cast_column("audio", Audio(decode=False))
        for i, row in enumerate(ls_ds):
            if ls_counts[dst_key] >= cap:
                break
            try:
                mel, fmask = _decode_hf_audio_row(row["audio"])
            except Exception as exc:
                if ls_errs < 3:
                    print(f"  librispeech decode error ({hf_split}#{i}): {exc}")
                ls_errs += 1
                continue
            txt = str(row.get("text") or "").strip().lower()
            if not txt:
                continue
            all_texts.append(txt)
            target_list.append({"mel": mel, "mask": fmask, "text": txt, "label": f"{lbl_prefix}_{i}", "source": "librispeech"})
            ls_counts[dst_key] += 1
    print(f"  librispeech loaded={ls_counts} errors={ls_errs}")

    rng.shuffle(train_rows)
    print(f"Total audio rows: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    # Pre-cache aligned (projected!) text embeddings using frozen core + frozen vision MultimodalBridge
    uniq = sorted({t.strip() for t in all_texts if t and t.strip()})
    print(f"Caching {len(uniq)} aligned frozen text embeddings...")
    text_cache: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for start in range(0, len(uniq), 128):
            batch = uniq[start : start + 128]
            raw_e = core.encode_standalone_text(batch, project=False, max_tokens=96)
            proj_e = bridge.project_text(raw_e).detach().float().cpu()
            for t, e in zip(batch, proj_e):
                text_cache[t] = e

    return train_rows, val_rows, test_rows, text_cache, label_pools


def _build_synthetic_audio_data(dim: int, seed: int) -> tuple[list[dict], list[dict], list[dict], dict[str, torch.Tensor], dict[str, list[str]]]:
    rng = np.random.default_rng(seed)
    classes = ["siren", "dog bark", "drilling", "jazz music"]
    prompts = [f"the sound of {c}" for c in classes]
    text_cache = {p: torch.from_numpy(rng.standard_normal(dim).astype(np.float32)) for p in prompts}
    text_cache["What sound is heard in this audio clip?"] = torch.from_numpy(rng.standard_normal(dim).astype(np.float32))

    def _make(n: int):
        rows = []
        for i in range(n):
            c = i % len(classes)
            mel = np.zeros((80, 3000), dtype=np.float32)
            mel[c * 16 : (c + 1) * 16, :200] = 1.0 + 0.1 * rng.standard_normal((16, 200)).astype(np.float32)
            mask = np.zeros((1500,), dtype=np.float32)
            mask[:100] = 1.0
            rows.append({"mel": mel, "mask": mask, "text": prompts[c], "label": f"us_{classes[c]}", "source": "urbansound"})
        return rows

    return _make(32), _make(12), _make(12), text_cache, {"urbansound": prompts}


@torch.no_grad()
def evaluate_audio(
    rows: list[dict],
    text_cache: dict[str, torch.Tensor],
    label_pools: dict[str, list[str]],
    encoder: nn.Module,
    bridge: MultimodalBridge,
    decide_head: nn.Module,
    device: torch.device,
    batch_size: int = 32,
    seed: int = 123,
) -> dict:
    encoder.eval()
    bridge.eval()
    rng = random.Random(seed)
    if not rows:
        return {"macro_score": 0.0}

    embs_list: list[torch.Tensor] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        mel_t = torch.from_numpy(np.stack([r["mel"] for r in chunk], axis=0)).to(device=device, dtype=torch.float32)
        mask_t = torch.from_numpy(np.stack([r["mask"] for r in chunk], axis=0)).to(device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
            e = encoder(mel_t, mask_t)
        embs_list.append(e.float())
    all_emb = torch.cat(embs_list, dim=0)
    q_aud = text_cache["What sound is heard in this audio clip?"].unsqueeze(0).to(device)
    alpha = torch.sigmoid(bridge.decide_alpha)

    by_src_ok: dict[str, int] = defaultdict(int)
    by_src_n: dict[str, int] = defaultdict(int)
    libri_noul_ok = libri_noul_n = 0
    libri_ch_ok = libri_ch_n = 0
    libri_indices = [i for i, r in enumerate(rows) if r["source"] == "librispeech"]

    for idx, r in enumerate(rows):
        src = r["source"]
        gt = r["text"]
        m_e = all_emb[idx : idx + 1]
        if src == "librispeech":
            is_pos = rng.random() < 0.5
            cand = gt
            if not is_pos and len(libri_indices) >= 2:
                neg_j = rng.choice([j for j in libri_indices if j != idx])
                cand = rows[neg_j]["text"]
            qt = text_cache[cand].unsqueeze(0).to(device)
            pred = int(torch.argmax(bridge.noul_logits(m_e, qt), dim=-1).item())
            if pred == (1 if (cand == gt) else 0):
                libri_noul_ok += 1
            libri_noul_n += 1

            if len(libri_indices) >= 6:
                negs_j = rng.sample([j for j in libri_indices if j != idx], 5)
                opts = [gt] + [rows[j]["text"] for j in negs_j]
                rng.shuffle(opts)
                o_emb = torch.stack([text_cache[o] for o in opts], dim=0).to(device).unsqueeze(0)
                cos_l = bridge.cosine_logits(m_e, o_emb)
                fused = bridge.fuse_decide_context(m_e, q_aud)
                d_l = decide_head(fused, o_emb)["logits"]
                if int(torch.argmax((1.0 - alpha) * cos_l + alpha * d_l, dim=-1).item()) == opts.index(gt):
                    libri_ch_ok += 1
                libri_ch_n += 1
            continue

        pool = label_pools.get(src, [])
        if len(pool) < 2:
            continue
        negs = [p for p in pool if p != gt]
        opts = [gt] + rng.sample(negs, min(5, len(negs)))
        rng.shuffle(opts)
        o_emb = torch.stack([text_cache[o] for o in opts], dim=0).to(device).unsqueeze(0)
        cos_l = bridge.cosine_logits(m_e, o_emb)
        fused = bridge.fuse_decide_context(m_e, q_aud)
        d_l = decide_head(fused, o_emb)["logits"]
        if int(torch.argmax((1.0 - alpha) * cos_l + alpha * d_l, dim=-1).item()) == opts.index(gt):
            by_src_ok[src] += 1
        by_src_n[src] += 1

    metrics: dict[str, float] = {}
    for src, n in sorted(by_src_n.items()):
        metrics[f"{src}_acc"] = round(by_src_ok[src] / max(1, n), 4)
    if libri_noul_n:
        metrics["librispeech_noul_acc"] = round(libri_noul_ok / libri_noul_n, 4)
    if libri_ch_n:
        metrics["librispeech_choice_acc"] = round(libri_ch_ok / libri_ch_n, 4)

    # Audio <-> Text Align F1 (4x4 Sinkhorn)
    tp = fp = fn = 0
    for _ in range(min(80, len(rows) // 4)):
        chosen = rng.sample(range(len(rows)), 4)
        if len({rows[i]["label"] for i in chosen}) < 4:
            continue
        l_e = all_emb[chosen].unsqueeze(0)
        perm = list(range(4))
        rng.shuffle(perm)
        r_e = torch.stack([text_cache[rows[chosen[j]]["text"]] for j in perm], dim=0).to(device).unsqueeze(0)
        scores = bridge.pair_logits(l_e, r_e)
        dust = bridge.align_dustbin.view(1, 1, 1).expand(1, 4, 1)
        aug = torch.cat([torch.cat([scores, dust], dim=2), torch.cat([dust.transpose(1, 2), torch.zeros(1, 1, 1, device=device)], dim=2)], dim=1)
        probs = log_sinkhorn(aug, n_iters=10).exp()[0, :4, :4]
        gt_pairs = {(i, perm.index(i)) for i in range(4)}
        pred_pairs = set()
        for i in range(4):
            j = int(torch.argmax(probs[i]).item())
            if float(probs[i, j].item()) >= 0.5:
                pred_pairs.add((i, j))
        tp += len(gt_pairs & pred_pairs)
        fp += len(pred_pairs - gt_pairs)
        fn += len(gt_pairs - pred_pairs)
    if tp + fp + fn > 0:
        metrics["audio_align_f1"] = round((2 * tp) / max(1, 2 * tp + fp + fn), 4)

    # Audio Cluster F1
    by_lbl: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_lbl[r["label"]].append(i)
    multi = [l for l, idxs in by_lbl.items() if len(idxs) >= 2]
    if len(multi) >= 2:
        tp = fp = fn = 0
        for _ in range(60):
            ls = rng.sample(multi, 2)
            grp = rng.sample(by_lbl[ls[0]], 2) + rng.sample(by_lbl[ls[1]], 2)
            e = all_emb[grp].unsqueeze(0)
            pm = torch.sigmoid(bridge.pair_logits(e, e))[0]
            for i in range(4):
                for j in range(i + 1, 4):
                    gt = rows[grp[i]]["label"] == rows[grp[j]]["label"]
                    pred = float(pm[i, j].item()) >= 0.5
                    if gt and pred:
                        tp += 1
                    elif pred and not gt:
                        fp += 1
                    elif gt and not pred:
                        fn += 1
        metrics["audio_cluster_f1"] = round((2 * tp) / max(1, 2 * tp + fp + fn), 4)

    vals = list(metrics.values())
    metrics["macro_score"] = round(sum(vals) / max(1, len(vals)), 4)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-checkpoint", default="checkpoints/ofa-core-150m/best.pt")
    ap.add_argument("--vision-checkpoint", default="checkpoints/ofa-vision/best.pt")
    ap.add_argument("--audio-model", default="openai/whisper-tiny")
    ap.add_argument("--out-dir", default="checkpoints/ofa-audio")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-encoder", type=float, default=8e-5)
    ap.add_argument("--lr-adapter", type=float, default=3e-4)
    ap.add_argument("--audioset-train", type=int, default=7000)
    ap.add_argument("--audioset-val", type=int, default=800)
    ap.add_argument("--audioset-test", type=int, default=1500)
    ap.add_argument("--sc-train", type=int, default=5000)
    ap.add_argument("--sc-val", type=int, default=600)
    ap.add_argument("--sc-test", type=int, default=800)
    ap.add_argument("--libri-train", type=int, default=1600)
    ap.add_argument("--libri-val", type=int, default=300)
    ap.add_argument("--libri-test", type=int, default=400)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.synthetic_only else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_only:
        core = SystemOneModel(backbone_kind="tiny", hidden_size=64, proj_dim=32).to(device)
        d_model = 64
        bridge = MultimodalBridge(hidden_size=d_model).to(device)
        encoder: nn.Module = TinyAudioEncoder(out_dim=d_model, d_model=32).to(device)
        train_rows, val_rows, test_rows, text_cache, label_pools = _build_synthetic_audio_data(d_model, args.seed)
        audio_model_name = "tiny-audio-synthetic"
        opt = torch.optim.AdamW(encoder.parameters(), lr=args.lr_adapter, weight_decay=1e-2)
    else:
        print(f"Loading frozen Stage-1 core from {args.core_checkpoint}...")
        core = SystemOneModel.load_checkpoint(args.core_checkpoint, map_location=device).to(device)
        core.eval()
        for p in core.parameters():
            p.requires_grad = False
        d_model = core.hidden_size

        # Load frozen MultimodalBridge from Stage-2 vision so image/video/audio share ONE aligned space
        bridge = MultimodalBridge(hidden_size=d_model).to(device)
        vis_ckpt = Path(args.vision_checkpoint)
        if vis_ckpt.is_file():
            vp = torch.load(vis_ckpt, map_location=device, weights_only=True)
            bridge.load_state_dict(vp["mm_bridge"])
            print(f"Loaded shared frozen MultimodalBridge from {vis_ckpt}")
        bridge.eval()
        for p in bridge.parameters():
            p.requires_grad = False

        print(f"Loading {args.audio_model} encoder + AudioAdapter...")
        encoder = HFAudioEncoder(model_name=args.audio_model, out_dim=d_model, freeze_backbone=False).to(device)
        train_rows, val_rows, test_rows, text_cache, label_pools = _load_real_audio_data(core, bridge, args)
        audio_model_name = args.audio_model
        opt = torch.optim.AdamW(
            [
                {"params": encoder.encoder.parameters(), "lr": args.lr_encoder},
                {"params": encoder.adapter.parameters(), "lr": args.lr_adapter},
            ],
            weight_decay=1e-2,
        )

    for p in bridge.parameters():
        p.requires_grad = False
    bridge.eval()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)

    q_aud_raw = text_cache["What sound is heard in this audio clip?"].unsqueeze(0).to(device)
    alpha = torch.sigmoid(bridge.decide_alpha).detach()
    rng = random.Random(args.seed)
    best_score = -1.0
    best_path = out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        encoder.train()
        rng.shuffle(train_rows)
        tot_loss = 0.0
        steps = 0

        for start in range(0, len(train_rows), args.batch_size):
            chunk = train_rows[start : start + args.batch_size]
            if len(chunk) < 4:
                continue
            mel_t = torch.from_numpy(np.stack([r["mel"] for r in chunk], axis=0)).to(device=device, dtype=torch.float32)
            mask_t = torch.from_numpy(np.stack([r["mask"] for r in chunk], axis=0)).to(device=device, dtype=torch.float32)
            txt_t = torch.stack([text_cache[r["text"]] for r in chunk], dim=0).to(device)

            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb_a = encoder(mel_t, mask_t)
            else:
                emb_a = encoder(mel_t, mask_t)

            emb_a = emb_a.float()
            # 1. Symmetric InfoNCE into frozen vision/text space
            scale = bridge.logit_scale.exp().clamp(max=50.0)
            an = F.normalize(emb_a, dim=-1)
            tn = F.normalize(txt_t, dim=-1)
            logits = scale * (an @ tn.T)
            labels = torch.arange(len(chunk), device=device)
            loss_con = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            # 2. Cosine-similarity attraction to exact target + margin
            loss_cos = (1.0 - (an * tn).sum(dim=-1)).mean()

            # 3. Binary noul verification (half pos, half neg)
            half = len(chunk) // 2
            neg_perm = [(k + rng.randint(1, len(chunk) - 1)) % len(chunk) for k in range(len(chunk))]
            qt = torch.cat([txt_t[:half], txt_t[neg_perm[half:]]], dim=0)
            y_nl = torch.cat([torch.ones(half, dtype=torch.long), torch.zeros(len(chunk) - half, dtype=torch.long)], dim=0).to(device)
            loss_noul = F.cross_entropy(bridge.noul_logits(emb_a, qt), y_nl)

            # 4. Pairwise cluster/align calibration
            p_logits = bridge.pair_logits(emb_a.unsqueeze(0), txt_t.unsqueeze(0))[0]
            p_lbls = torch.tensor(
                [[1.0 if chunk[r]["label"] == chunk[c]["label"] else 0.0 for c in range(len(chunk))] for r in range(len(chunk))],
                device=device,
            )
            loss_pair = F.binary_cross_entropy_with_logits(p_logits, p_lbls)

            # 5. Small DecideHead consistency signal on in-batch choice
            loss_dec = loss_con * 0.0
            k_opt = min(4, len(chunk))
            if k_opt >= 2:
                m_sub = emb_a[:8]
                terms = []
                for si in range(m_sub.shape[0]):
                    negs = [j for j in range(len(chunk)) if chunk[j]["label"] != chunk[si]["label"]]
                    if len(negs) < k_opt - 1:
                        continue
                    opts = [si] + rng.sample(negs, k_opt - 1)
                    rng.shuffle(opts)
                    o_e = txt_t[opts].unsqueeze(0)
                    me = m_sub[si : si + 1]
                    cos_l = bridge.cosine_logits(me, o_e)
                    fused = bridge.fuse_decide_context(me, q_aud_raw)
                    d_l = core.decide_head(fused, o_e)["logits"]
                    terms.append(F.cross_entropy((1.0 - alpha) * cos_l + alpha * d_l, torch.tensor([opts.index(si)], device=device)))
                if terms:
                    loss_dec = torch.stack(terms).mean()

            loss = loss_con + 0.5 * loss_cos + 0.4 * loss_noul + 0.4 * loss_pair + 0.3 * loss_dec
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1

        sched.step()
        val_m = evaluate_audio(val_rows, text_cache, label_pools, encoder, bridge, core.decide_head, device, batch_size=args.batch_size)
        dt = time.perf_counter() - t0
        print(f"Epoch {epoch}/{args.epochs} ({dt:.1f}s) | loss={tot_loss / max(1, steps):.4f} | val={json.dumps(val_m)}")
        if val_m["macro_score"] >= best_score:
            best_score = val_m["macro_score"]
            torch.save(
                {
                    "config": {
                        "audio_model": audio_model_name,
                        "hidden_size": d_model,
                    },
                    "state_dict": encoder.state_dict(),
                    "mm_bridge": bridge.state_dict(),
                    "val_metrics": val_m,
                },
                best_path,
            )

    best_payload = torch.load(best_path, map_location=device, weights_only=True)
    encoder.load_state_dict(best_payload["state_dict"])
    test_m = evaluate_audio(test_rows, text_cache, label_pools, encoder, bridge, core.decide_head, device, batch_size=args.batch_size)
    report = {
        "audio_model": audio_model_name,
        "core_checkpoint": args.core_checkpoint,
        "vision_checkpoint": args.vision_checkpoint,
        "hidden_size": d_model,
        "val_metrics": best_payload["val_metrics"],
        "test_metrics": test_m,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== OFA Audio Test Report ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
