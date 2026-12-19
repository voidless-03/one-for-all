"""Stage-2 Vision/Video training for One For All (`ofa-vision`).

Aligns `google/siglip-base-patch16-224` (frozen vision tower) + `VisionAdapter` +
`VideoTemporalPooler` + `MultimodalBridge` into frozen Stage-1 `ofa-core-150m`.

100% commercial-safe open-domain HF datasets (`CC-BY-4.0` / `Apache-2.0`):
  - `common-canvas/commoncatalog-cc-by` (`CC-BY-4.0`; image <-> caption alignment & verification)
  - `RekaAI/RekaDaily-10k-processed` `browse` (`Apache-2.0`; real-world activity stills + dense text)
  - `finedet/openimages` (`CC-BY-4.0`; 600 everyday object categories, official disjoint splits)
  - `RekaAI/RekaDaily-10k-processed` WebDataset video shards (`Apache-2.0`; streamed H.265 clips for
    action decide, temporal frame ordering `graph`, and frame `delta`)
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
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one.heads import DELTA_LABELS, GRAPH_RELATIONS, log_sinkhorn
from system_one.media import pil_to_siglip_tensor
from system_one.model import SystemOneModel
from system_one.multimodal import HFVisionEncoder, MultimodalBridge, VideoTemporalPooler, VisionAdapter


def _hash_bucket(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 100


def _uniform_pick(seq: list, k: int) -> list:
    if len(seq) <= k:
        return list(seq)
    if k == 1:
        return [seq[0]]
    return [seq[int(round(i * (len(seq) - 1) / (k - 1)))] for i in range(k)]


@torch.no_grad()
def _extract_siglip_features(
    vision_model: nn.Module,
    pil_images: list,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for start in range(0, len(pil_images), batch_size):
        chunk = pil_images[start : start + batch_size]
        arr = np.stack([pil_to_siglip_tensor(im) for im in chunk], axis=0)
        x = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
            out = vision_model(pixel_values=x)
        f = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state.mean(dim=1)
        feats.append(f.detach().float().cpu())
    return torch.cat(feats, dim=0) if feats else torch.empty(0, 768)


@torch.no_grad()
def _cache_text_embeddings(
    core: SystemOneModel,
    texts: list[str],
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    uniq = sorted({t.strip() for t in texts if t and t.strip()})
    cache: dict[str, torch.Tensor] = {}
    for start in range(0, len(uniq), batch_size):
        batch = uniq[start : start + batch_size]
        embs = core.encode_standalone_text(batch, project=False, max_tokens=96).detach().float().cpu()
        for t, e in zip(batch, embs):
            cache[t] = e
    return cache


def _cleanup_hf_cache_substr(substr: str) -> None:
    """Remove downloaded HF dataset cache folders matching `substr` to stay inside pod disk quota."""
    roots = [
        Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")),
        Path("/workspace/.cache/huggingface"),
    ]
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for sub in ("hub", "datasets"):
            base = root / sub
            if not base.is_dir():
                continue
            for p in base.iterdir():
                if substr in p.name.lower() and p not in seen:
                    seen.add(p)
                    shutil.rmtree(p, ignore_errors=True)


def _decode_mp4_frames_pil(mp4_bytes: bytes, n_frames: int = 4) -> list:
    import av

    container = av.open(io.BytesIO(mp4_bytes))
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        all_frames = []
        for frame in container.decode(stream):
            all_frames.append(frame)
            if len(all_frames) >= 240:
                break
        if len(all_frames) < n_frames:
            return []
        picked = _uniform_pick(all_frames, n_frames)
        return [f.to_image().convert("RGB") for f in picked]
    finally:
        container.close()


def _extract_reka_activity(meta: dict) -> str:
    acts = meta.get("activities")
    if isinstance(acts, list) and acts:
        first = str(acts[0]).strip()
        if first:
            return first.replace("_", " ").lower()
    if isinstance(acts, str) and acts.strip():
        return acts.strip().replace("_", " ").lower()
    sub = str(meta.get("subset") or "daily activity").strip()
    return sub.replace("_", " ").lower()


def _load_real_vision_data(
    core: SystemOneModel,
    vision_model: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict, dict, dict, dict[str, torch.Tensor], dict[str, list[str]]]:
    from datasets import load_dataset
    from PIL import Image

    rng = random.Random(args.seed)
    splits: dict[str, dict[str, list]] = {
        "train": {"img_feats": [], "img_texts": [], "img_labels": [], "img_src": [], "vid_feats": [], "vid_labels": []},
        "val": {"img_feats": [], "img_texts": [], "img_labels": [], "img_src": [], "vid_feats": [], "vid_labels": []},
        "test": {"img_feats": [], "img_texts": [], "img_labels": [], "img_src": [], "vid_feats": [], "vid_labels": []},
    }
    label_pools: dict[str, list[str]] = {}
    all_texts: list[str] = ["false", "true", "What is shown in this image?", "What action is happening in this video?"]

    def _pil_rgb(obj):
        if obj is None:
            return None
        if isinstance(obj, Image.Image):
            return obj.convert("RGB")
        if isinstance(obj, dict):
            if obj.get("bytes"):
                return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
            if obj.get("path"):
                return Image.open(obj["path"]).convert("RGB")
        return None

    def _flush_img_buf(sp_dst: str, img_buf: list, text_buf: list[str], lbl_buf: list[str], src_tag: str) -> int:
        if not img_buf:
            return 0
        feats = _extract_siglip_features(vision_model, img_buf, args.extract_batch_size, device)
        n = len(img_buf)
        splits[sp_dst]["img_feats"].extend(feats)
        splits[sp_dst]["img_texts"].extend(text_buf)
        splits[sp_dst]["img_labels"].extend(lbl_buf)
        splits[sp_dst]["img_src"].extend([src_tag] * n)
        img_buf.clear()
        text_buf.clear()
        lbl_buf.clear()
        return n

    # 1. common-canvas/commoncatalog-cc-by (CC-BY-4.0, streaming mini-batch extraction)
    print("Loading common-canvas/commoncatalog-cc-by (CC-BY-4.0, streaming)...")
    cc_caps = {"train": args.cc_train, "val": args.cc_val, "test": args.cc_test}
    cc_counts = {"train": 0, "val": 0, "test": 0}
    cc_buf: dict[str, tuple[list, list[str], list[str]]] = {
        "train": ([], [], []),
        "val": ([], [], []),
        "test": ([], [], []),
    }
    cc_ds = load_dataset("common-canvas/commoncatalog-cc-by", split="train", streaming=True)
    for idx, row in enumerate(cc_ds):
        if all(cc_counts[sp] >= cc_caps[sp] for sp in cc_caps):
            break
        cap = str(row.get("blip2_caption") or row.get("caption") or "").strip()
        if not cap or len(cap) < 5:
            continue
        key = str(row.get("uid") or row.get("photoid") or idx)
        b = _hash_bucket(key)
        sp_dst = "train" if b < 80 else ("val" if b < 90 else "test")
        if cc_counts[sp_dst] >= cc_caps[sp_dst]:
            continue
        try:
            im = _pil_rgb(row.get("jpg"))
        except Exception:
            continue
        if im is None:
            continue
        cc_buf[sp_dst][0].append(im.resize((224, 224), Image.BICUBIC))
        cc_buf[sp_dst][1].append(cap)
        cc_buf[sp_dst][2].append(f"cc_{sp_dst}_{idx}")
        cc_counts[sp_dst] += 1
        all_texts.append(cap)
        all_texts.append(f"Does this image match: {cap}")
        if len(cc_buf[sp_dst][0]) >= args.extract_batch_size:
            _flush_img_buf(sp_dst, *cc_buf[sp_dst], "commoncatalog")
    for sp_dst in ("train", "val", "test"):
        _flush_img_buf(sp_dst, *cc_buf[sp_dst], "commoncatalog")
        print(f"  commoncatalog {sp_dst}: {cc_counts[sp_dst]} images")
    if sum(cc_counts.values()) == 0:
        raise RuntimeError("common-canvas/commoncatalog-cc-by decoded 0 images.")
    del cc_buf, cc_ds
    _cleanup_hf_cache_substr("commoncatalog")

    # 2. RekaAI/RekaDaily-10k-processed (`browse` config, Apache-2.0, metadata-first + streaming flush)
    print("Loading RekaAI/RekaDaily-10k-processed (browse stills, Apache-2.0)...")
    reka_caps = {"train": args.reka_img_train, "val": args.reka_img_val, "test": args.reka_img_test}
    rk_ds = load_dataset("RekaAI/RekaDaily-10k-processed", "browse", split="train")
    rk_meta = rk_ds.remove_columns(["thumbnail"])
    act_counts: Counter[str] = Counter()
    rk_idx_acts: list[tuple[int, str, str]] = []
    for idx, (acts_val, vid_val) in enumerate(zip(rk_meta["activities"], rk_meta["video_id"])):
        act = _extract_reka_activity({"activities": acts_val})
        act_counts[act] += 1
        rk_idx_acts.append((idx, act, str(vid_val or idx)))
    del rk_meta
    top_acts = {a for a, c in act_counts.most_common(40) if c >= 20}
    rk_selected: dict[str, list[tuple[int, str]]] = {"train": [], "val": [], "test": []}
    rng.shuffle(rk_idx_acts)
    for idx, act, vid_key in rk_idx_acts:
        if all(len(rk_selected[sp]) >= reka_caps[sp] for sp in reka_caps):
            break
        if top_acts and act not in top_acts:
            continue
        b = _hash_bucket(vid_key)
        sp_dst = "train" if b < 80 else ("val" if b < 90 else "test")
        if len(rk_selected[sp_dst]) < reka_caps[sp_dst]:
            rk_selected[sp_dst].append((idx, act))
    del rk_idx_acts

    rk_prompts_set: set[str] = set()
    rk_counts = {"train": 0, "val": 0, "test": 0}
    for sp_dst in ("train", "val", "test"):
        img_buf, txt_buf, lbl_buf = [], [], []
        for idx, act in rk_selected[sp_dst]:
            try:
                im = _pil_rgb(rk_ds[int(idx)].get("thumbnail"))
            except Exception:
                continue
            if im is None:
                continue
            prompt = f"a photo of {act}"
            rk_prompts_set.add(prompt)
            img_buf.append(im.resize((224, 224), Image.BICUBIC))
            txt_buf.append(prompt)
            lbl_buf.append(f"reka_img_{act}")
            rk_counts[sp_dst] += 1
            if len(img_buf) >= args.extract_batch_size:
                _flush_img_buf(sp_dst, img_buf, txt_buf, lbl_buf, "rekadaily_img")
        _flush_img_buf(sp_dst, img_buf, txt_buf, lbl_buf, "rekadaily_img")
        print(f"  rekadaily_img {sp_dst}: {rk_counts[sp_dst]} images ({len(rk_prompts_set)} classes)")
    if sum(rk_counts.values()) == 0:
        raise RuntimeError("RekaAI/RekaDaily-10k-processed (browse) decoded 0 stills.")
    label_pools["rekadaily_img"] = sorted(rk_prompts_set)
    all_texts.extend(label_pools["rekadaily_img"])
    all_texts.extend([f"Does this image show {p.removeprefix('a photo of ')}?" for p in label_pools["rekadaily_img"]])
    del rk_ds, rk_selected
    _cleanup_hf_cache_substr("rekadaily")

    # 3. finedet/openimages (CC-BY-4.0, official disjoint train/validation/test, streaming flush)
    print("Loading finedet/openimages (CC-BY-4.0, streaming 600 object categories)...")
    oi_caps = {"train": args.oi_train, "val": args.oi_val, "test": args.oi_test}
    oi_prompts_set: set[str] = set()
    oi_counts = {"train": 0, "val": 0, "test": 0}
    for sp_dst, hf_split in (("train", "train"), ("val", "validation"), ("test", "test")):
        cap = oi_caps[sp_dst]
        ds_stream = load_dataset("finedet/openimages", split=hf_split, streaming=True)
        cat_names: list[str] = []
        try:
            obj_feat = ds_stream.features.get("objects")
            cat_feat = obj_feat.feature["category"] if hasattr(obj_feat, "feature") else (obj_feat["category"] if isinstance(obj_feat, dict) else None)
            if hasattr(cat_feat, "feature") and hasattr(cat_feat.feature, "names"):
                cat_names = list(cat_feat.feature.names)
            elif hasattr(cat_feat, "names"):
                cat_names = list(cat_feat.names)
            elif isinstance(cat_feat, list) and cat_feat and hasattr(cat_feat[0], "names"):
                cat_names = list(cat_feat[0].names)
        except Exception:
            cat_names = []
        img_buf, txt_buf, lbl_buf = [], [], []
        for idx, row in enumerate(ds_stream):
            if oi_counts[sp_dst] >= cap:
                break
            objs = row.get("objects") or {}
            cats = objs.get("category") or []
            bboxes = objs.get("bbox") or []
            if not cats:
                continue
            best_i = 0
            best_area = -1.0
            for i, b in enumerate(bboxes[: len(cats)]):
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    area = max(0.0, float(b[2])) * max(0.0, float(b[3]))
                    if area > best_area:
                        best_area = area
                        best_i = i
            raw_cat = cats[best_i]
            if isinstance(raw_cat, int) and 0 <= raw_cat < len(cat_names):
                cls_name = str(cat_names[raw_cat]).strip().lower()
            else:
                cls_name = str(raw_cat).strip().lower()
            if not cls_name:
                continue
            try:
                im = _pil_rgb(row.get("image"))
            except Exception:
                continue
            if im is None:
                continue
            prompt = f"a photo of a {cls_name}"
            oi_prompts_set.add(prompt)
            img_buf.append(im.resize((224, 224), Image.BICUBIC))
            txt_buf.append(prompt)
            lbl_buf.append(f"oi_{cls_name}")
            oi_counts[sp_dst] += 1
            if len(img_buf) >= args.extract_batch_size:
                _flush_img_buf(sp_dst, img_buf, txt_buf, lbl_buf, "openimages")
        _flush_img_buf(sp_dst, img_buf, txt_buf, lbl_buf, "openimages")
        print(f"  openimages {sp_dst}: {oi_counts[sp_dst]} images (classes={len(oi_prompts_set)})")
    if sum(oi_counts.values()) == 0:
        raise RuntimeError("finedet/openimages decoded 0 images.")
    label_pools["openimages"] = sorted(oi_prompts_set)
    all_texts.extend(label_pools["openimages"])
    all_texts.extend([f"Does this image show a {p.removeprefix('a photo of a ')}?" for p in label_pools["openimages"]])
    _cleanup_hf_cache_substr("openimages")

    # 4. RekaAI/RekaDaily-10k-processed WebDataset video shards (Apache-2.0, streamed + per-video cap!)
    print("Streaming RekaAI/RekaDaily-10k-processed video shards (Apache-2.0, PyAV H.265)...")
    shard_urls = [
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/daily_activities/shard-00000.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/daily_activities/shard-00001.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/procedural_tasks/shard-00000.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/procedural_tasks/shard-00001.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/egocentric_commercial_environments/shard-00000.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/egocentric_commercial_environments/shard-00001.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/video_capture_activities/shard-00000.tar",
        "https://huggingface.co/datasets/RekaAI/RekaDaily-10k-processed/resolve/main/data/video_capture_activities/shard-00001.tar",
    ]
    vid_caps = {"train": args.reka_vid_train, "val": args.reka_vid_val, "test": args.reka_vid_test}
    per_shard_cap = {sp: max(1, (cap + len(shard_urls) - 1) // len(shard_urls)) for sp, cap in vid_caps.items()}
    vid_counts = {"train": 0, "val": 0, "test": 0}
    seen_per_video: Counter[str] = Counter()
    present_prompts: set[str] = set()
    vid_decode_errs = 0

    def _flush_vid_buf(sp_dst: str, f_imgs: list, f_cnts: list[int], f_lbls: list[str]) -> None:
        if not f_imgs:
            return
        all_f = _extract_siglip_features(vision_model, f_imgs, args.extract_batch_size, device)
        off = 0
        for cnt in f_cnts:
            splits[sp_dst]["vid_feats"].append(all_f[off : off + cnt])
            off += cnt
        splits[sp_dst]["vid_labels"].extend(f_lbls)
        f_imgs.clear()
        f_cnts.clear()
        f_lbls.clear()

    for s_idx, url in enumerate(shard_urls):
        if all(vid_counts[sp] >= vid_caps[sp] for sp in vid_caps):
            break
        shard_got = {"train": 0, "val": 0, "test": 0}
        pending_mp4: dict[str, bytes] = {}
        pending_json: dict[str, dict] = {}
        flat_buf: dict[str, tuple[list, list[int], list[str]]] = {
            "train": ([], [], []),
            "val": ([], [], []),
            "test": ([], [], []),
        }
        print(f"  Streaming shard {s_idx + 1}/{len(shard_urls)}: {url.split('/')[-2]}/{url.split('/')[-1]}")
        req = urllib.request.Request(url, headers={"User-Agent": "one-for-all-trainer/1.0"})
        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if hf_tok:
            req.add_header("Authorization", f"Bearer {hf_tok}")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                with tarfile.open(fileobj=resp, mode="r|") as tf:
                    for member in tf:
                        if all(shard_got[sp] >= per_shard_cap[sp] or vid_counts[sp] >= vid_caps[sp] for sp in vid_caps):
                            break
                        if not member.isfile():
                            continue
                        name = member.name
                        if "." not in name:
                            continue
                        stem, ext = name.rsplit(".", 1)
                        ext = ext.lower()
                        if ext not in ("mp4", "json"):
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        if ext == "mp4":
                            pending_mp4[stem] = raw
                        else:
                            try:
                                pending_json[stem] = json.loads(raw.decode("utf-8"))
                            except Exception:
                                continue
                        if stem in pending_mp4 and stem in pending_json:
                            mp4_bytes = pending_mp4.pop(stem)
                            meta = pending_json.pop(stem)
                            vid_id = str(meta.get("video_id") or stem)
                            if seen_per_video[vid_id] >= 6:
                                continue
                            b = _hash_bucket(vid_id)
                            sp_dst = "train" if b < 75 else ("val" if b < 87 else "test")
                            if shard_got[sp_dst] >= per_shard_cap[sp_dst] or vid_counts[sp_dst] >= vid_caps[sp_dst]:
                                continue
                            try:
                                frames = _decode_mp4_frames_pil(mp4_bytes, n_frames=args.video_frames)
                            except Exception as exc:
                                if vid_decode_errs < 3:
                                    print(f"    video decode err ({stem}): {exc}")
                                vid_decode_errs += 1
                                continue
                            if len(frames) != args.video_frames:
                                continue
                            seen_per_video[vid_id] += 1
                            act = _extract_reka_activity(meta)
                            p_lbl = f"a video of {act}"
                            flat_buf[sp_dst][0].extend([fr.resize((224, 224), Image.BICUBIC) for fr in frames])
                            flat_buf[sp_dst][1].append(len(frames))
                            flat_buf[sp_dst][2].append(p_lbl)
                            present_prompts.add(p_lbl)
                            shard_got[sp_dst] += 1
                            vid_counts[sp_dst] += 1
                            if len(flat_buf[sp_dst][0]) >= args.extract_batch_size:
                                _flush_vid_buf(sp_dst, *flat_buf[sp_dst])
                        if len(pending_mp4) > 16:
                            pending_mp4.pop(next(iter(pending_mp4)))
                        if len(pending_json) > 16:
                            pending_json.pop(next(iter(pending_json)))
        except Exception as err:
            print(f"  WARNING: shard {s_idx + 1} stopped early ({err}); kept shard_got={shard_got}")

        for sp_dst in ("train", "val", "test"):
            _flush_vid_buf(sp_dst, *flat_buf[sp_dst])
        print(f"    shard {s_idx + 1} extracted: {shard_got} (totals={vid_counts})")

    total_vids = sum(len(splits[sp]["vid_feats"]) for sp in vid_caps)
    if total_vids == 0:
        raise RuntimeError(f"RekaDaily video shards decoded 0 clips (errors={vid_decode_errs}).")
    label_pools["video"] = sorted(present_prompts)
    all_texts.extend(label_pools["video"])
    print(f"  rekadaily video classes={len(label_pools['video'])} clips: train={len(splits['train']['vid_feats'])} val={len(splits['val']['vid_feats'])} test={len(splits['test']['vid_feats'])}")

    print(f"Caching {len(set(all_texts))} unique frozen ofa-core-150m text embeddings...")
    text_cache = _cache_text_embeddings(core, all_texts, batch_size=128)
    return splits["train"], splits["val"], splits["test"], text_cache, label_pools


def _build_synthetic_vision_data(dim: int, seed: int) -> tuple[dict, dict, dict, dict[str, torch.Tensor], dict[str, list[str]]]:
    rng = np.random.default_rng(seed)
    classes = [f"object class {i}" for i in range(6)]
    prompts = [f"a photo of {c}" for c in classes]
    vprompts = [f"a video of {c}" for c in classes]
    base_vecs = {p: torch.from_numpy(rng.standard_normal(dim).astype(np.float32)) for p in prompts + vprompts}
    text_cache = dict(base_vecs)
    text_cache["false"] = torch.from_numpy(rng.standard_normal(dim).astype(np.float32))
    text_cache["true"] = torch.from_numpy(rng.standard_normal(dim).astype(np.float32))
    text_cache["What is shown in this image?"] = torch.from_numpy(rng.standard_normal(dim).astype(np.float32))
    text_cache["What action is happening in this video?"] = torch.from_numpy(rng.standard_normal(dim).astype(np.float32))
    for p in prompts:
        text_cache[f"Does this image match: {p}"] = base_vecs[p] * 0.9 + 0.1 * text_cache["true"]

    def _make_split(n_img: int, n_vid: int):
        img_feats, img_texts, img_labels, img_src = [], [], [], []
        for i in range(n_img):
            c = i % len(classes)
            p = prompts[c]
            img_feats.append(F.normalize(base_vecs[p], dim=0) + 0.15 * torch.from_numpy(rng.standard_normal(dim).astype(np.float32)))
            img_texts.append(p)
            img_labels.append(f"syn_{c}")
            img_src.append("openimages")
        vid_feats, vid_labels = [], []
        for i in range(n_vid):
            c = i % len(classes)
            vp = vprompts[c]
            frames = []
            for t in range(4):
                drift = torch.full((dim,), float(t) * 0.25)
                frames.append(F.normalize(base_vecs[vp], dim=0) + drift + 0.1 * torch.from_numpy(rng.standard_normal(dim).astype(np.float32)))
            vid_feats.append(torch.stack(frames, dim=0))
            vid_labels.append(vp)
        return {
            "img_feats": img_feats,
            "img_texts": img_texts,
            "img_labels": img_labels,
            "img_src": img_src,
            "vid_feats": vid_feats,
            "vid_labels": vid_labels,
        }

    return (
        _make_split(60, 24),
        _make_split(24, 12),
        _make_split(24, 12),
        text_cache,
        {"openimages": prompts, "video": vprompts},
    )


def _infonce_loss(a: torch.Tensor, b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    scale = logit_scale.exp().clamp(max=50.0)
    a_n = F.normalize(a.float(), dim=-1)
    b_n = F.normalize(b.float(), dim=-1)
    logits = scale * (a_n @ b_n.T)
    labels = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def evaluate_vision(
    split: dict,
    text_cache: dict[str, torch.Tensor],
    label_pools: dict[str, list[str]],
    adapter: VisionAdapter,
    pooler: VideoTemporalPooler,
    bridge: MultimodalBridge,
    decide_head: nn.Module,
    device: torch.device,
    seed: int = 123,
) -> dict:
    adapter.eval()
    pooler.eval()
    bridge.eval()
    rng = random.Random(seed)
    metrics: dict[str, float] = {}

    if split["img_feats"]:
        raw_img = torch.stack(split["img_feats"], dim=0).to(device)
        img_emb = adapter(raw_img)
        raw_txt = torch.stack([text_cache[t] for t in split["img_texts"]], dim=0).to(device)
        txt_emb = bridge.project_text(raw_txt)
        q_img = bridge.project_text(text_cache["What is shown in this image?"].unsqueeze(0).to(device))

        # 1. Image Decide Choice (1 of 6)
        correct_ch = 0
        total_ch = min(len(split["img_feats"]), 400)
        cand_indices = list(range(len(split["img_feats"])))
        rng.shuffle(cand_indices)
        cand_indices = cand_indices[:total_ch]
        for idx in cand_indices:
            src = split["img_src"][idx]
            gt_txt = split["img_texts"][idx]
            if src in label_pools and len(label_pools[src]) >= 6:
                negs = [p for p in label_pools[src] if p != gt_txt]
                opts = [gt_txt] + rng.sample(negs, 5)
            else:
                negs = [split["img_texts"][j] for j in range(len(split["img_texts"])) if split["img_labels"][j] != split["img_labels"][idx]]
                opts = [gt_txt] + rng.sample(negs, min(5, len(negs)))
            rng.shuffle(opts)
            gt_pos = opts.index(gt_txt)
            o_raw = torch.stack([text_cache[o] for o in opts], dim=0).to(device)
            o_emb = bridge.project_text(o_raw).unsqueeze(0)
            m_e = img_emb[idx : idx + 1]
            cos_l = bridge.cosine_logits(m_e, o_emb)
            fused = bridge.fuse_decide_context(m_e, q_img)
            d_l = decide_head(fused, o_emb)["logits"]
            alpha = torch.sigmoid(bridge.decide_alpha)
            pred = int(torch.argmax((1.0 - alpha) * cos_l + alpha * d_l, dim=-1).item())
            if pred == gt_pos:
                correct_ch += 1
        metrics["image_decide_choice"] = round(correct_ch / max(1, total_ch), 4)

        # 2. Image Decide Noul (yes/no matching)
        correct_nl = 0
        total_nl = min(len(split["img_feats"]), 400)
        for idx in cand_indices[:total_nl]:
            is_pos = rng.random() < 0.5
            if is_pos:
                cand_txt = split["img_texts"][idx]
            else:
                neg_j = rng.randrange(len(split["img_texts"]))
                while split["img_labels"][neg_j] == split["img_labels"][idx]:
                    neg_j = rng.randrange(len(split["img_texts"]))
                cand_txt = split["img_texts"][neg_j]
            m_e = img_emb[idx : idx + 1]
            qt = bridge.project_text(text_cache[cand_txt].unsqueeze(0).to(device))
            nl = bridge.noul_logits(m_e, qt)
            pred = int(torch.argmax(nl, dim=-1).item())
            if pred == (1 if is_pos else 0):
                correct_nl += 1
        metrics["image_decide_noul"] = round(correct_nl / max(1, total_nl), 4)

        # 3. Image <-> Text Align F1 (4x4 Sinkhorn)
        tp = fp = fn = 0
        n_align = min(100, len(split["img_feats"]) // 4)
        for _ in range(n_align):
            chosen = rng.sample(range(len(split["img_feats"])), 4)
            # Ensure distinct texts
            if len({split["img_labels"][i] for i in chosen}) < 4:
                continue
            l_e = img_emb[chosen].unsqueeze(0)
            perm = list(range(4))
            rng.shuffle(perm)
            r_e = txt_emb[[chosen[j] for j in perm]].unsqueeze(0)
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
        metrics["image_align_f1"] = round((2 * tp) / max(1, 2 * tp + fp + fn), 4)

        # 4. Image Cluster F1 (pairwise same-class)
        by_lbl: dict[str, list[int]] = defaultdict(list)
        for i, l in enumerate(split["img_labels"]):
            by_lbl[l].append(i)
        multi_lbls = [l for l, idxs in by_lbl.items() if len(idxs) >= 2]
        if len(multi_lbls) >= 2:
            tp = fp = fn = 0
            for _ in range(80):
                ls = rng.sample(multi_lbls, 2)
                grp = rng.sample(by_lbl[ls[0]], 2) + rng.sample(by_lbl[ls[1]], 2)
                e = img_emb[grp].unsqueeze(0)
                pm = torch.sigmoid(bridge.pair_logits(e, e))[0]
                for i in range(4):
                    for j in range(i + 1, 4):
                        gt = split["img_labels"][grp[i]] == split["img_labels"][grp[j]]
                        pred = float(pm[i, j].item()) >= 0.5
                        if gt and pred:
                            tp += 1
                        elif pred and not gt:
                            fp += 1
                        elif gt and not pred:
                            fn += 1
            metrics["image_cluster_f1"] = round((2 * tp) / max(1, 2 * tp + fp + fn), 4)

    if split["vid_feats"]:
        # 5. Video Decide Choice, Temporal Graph `before` F1, and Frame Delta Acc
        q_vid = bridge.project_text(text_cache["What action is happening in this video?"].unsqueeze(0).to(device))
        vpool = label_pools.get("video", sorted(set(split["vid_labels"])))
        v_ok = 0
        g_tp = g_fp = g_fn = 0
        d_ok = d_tot = 0
        for ci, raw_clip in enumerate(split["vid_feats"]):
            f_raw = raw_clip.to(device)
            f_emb = adapter(f_raw).unsqueeze(0)  # [1, K, D]
            v_emb = pooler(f_emb)  # [1, D]
            gt = split["vid_labels"][ci]
            negs = [p for p in vpool if p != gt]
            opts = [gt] + rng.sample(negs, min(5, len(negs)))
            rng.shuffle(opts)
            o_emb = bridge.project_text(torch.stack([text_cache[o] for o in opts], dim=0).to(device)).unsqueeze(0)
            cos_l = bridge.cosine_logits(v_emb, o_emb)
            fused = bridge.fuse_decide_context(v_emb, q_vid)
            d_l = decide_head(fused, o_emb)["logits"]
            alpha = torch.sigmoid(bridge.decide_alpha)
            if int(torch.argmax((1.0 - alpha) * cos_l + alpha * d_l, dim=-1).item()) == opts.index(gt):
                v_ok += 1

            # Graph: shuffle frames and predict pairwise `before` (index 0)
            k = f_emb.shape[1]
            if k >= 3:
                order = list(range(k))
                rng.shuffle(order)
                shuf = f_emb[:, order, :]
                g_probs = torch.sigmoid(bridge.predict_frame_graph(shuf))[0, :, :, 0]
                for i in range(k):
                    for j in range(k):
                        if i == j:
                            continue
                        gt_before = order[i] < order[j]
                        pred_before = float(g_probs[i, j].item()) >= 0.5
                        if gt_before and pred_before:
                            g_tp += 1
                        elif pred_before and not gt_before:
                            g_fp += 1
                        elif gt_before and not pred_before:
                            g_fn += 1

            # Delta: unchanged (same frame) vs modified (different frame)
            same_logits, _ = bridge.predict_delta(f_emb[0, :1], f_emb[0, :1])
            diff_logits, _ = bridge.predict_delta(f_emb[0, :1], f_emb[0, -1:])
            if int(torch.argmax(same_logits[0]).item()) == 0:
                d_ok += 1
            if int(torch.argmax(diff_logits[0]).item()) != 0:
                d_ok += 1
            d_tot += 2

        metrics["video_decide_choice"] = round(v_ok / max(1, len(split["vid_feats"])), 4)
        metrics["video_graph_f1"] = round((2 * g_tp) / max(1, 2 * g_tp + g_fp + g_fn), 4)
        metrics["video_delta_acc"] = round(d_ok / max(1, d_tot), 4)

    vals = list(metrics.values())
    metrics["macro_score"] = round(sum(vals) / max(1, len(vals)), 4)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-checkpoint", default="checkpoints/ofa-core-150m/best.pt")
    ap.add_argument("--vision-model", default="google/siglip-base-patch16-224")
    ap.add_argument("--out-dir", default="checkpoints/ofa-vision")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--extract-batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--video-frames", type=int, default=4)
    ap.add_argument("--cc-train", type=int, default=6000)
    ap.add_argument("--cc-val", type=int, default=600)
    ap.add_argument("--cc-test", type=int, default=600)
    ap.add_argument("--reka-img-train", type=int, default=8000)
    ap.add_argument("--reka-img-val", type=int, default=800)
    ap.add_argument("--reka-img-test", type=int, default=800)
    ap.add_argument("--oi-train", type=int, default=8000)
    ap.add_argument("--oi-val", type=int, default=800)
    ap.add_argument("--oi-test", type=int, default=800)
    ap.add_argument("--reka-vid-train", type=int, default=1400)
    ap.add_argument("--reka-vid-val", type=int, default=250)
    ap.add_argument("--reka-vid-test", type=int, default=300)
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
        train_sp, val_sp, test_sp, text_cache, label_pools = _build_synthetic_vision_data(d_model, args.seed)
        in_dim = d_model
        vision_model_name = "tiny-synthetic"
    else:
        print(f"Loading frozen Stage-1 core from {args.core_checkpoint}...")
        core = SystemOneModel.load_checkpoint(args.core_checkpoint, map_location=device).to(device)
        core.eval()
        for p in core.parameters():
            p.requires_grad = False
        d_model = core.hidden_size
        print(f"Loading frozen vision tower {args.vision_model}...")
        vis_wrap = HFVisionEncoder(model_name=args.vision_model, out_dim=d_model, freeze_backbone=True).to(device)
        in_dim = int(vis_wrap.vision_model.config.hidden_size)
        train_sp, val_sp, test_sp, text_cache, label_pools = _load_real_vision_data(core, vis_wrap.vision_model, device, args)
        vision_model_name = args.vision_model
        # Free vision tower VRAM during cached-feature adapter training
        del vis_wrap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for p in core.decide_head.parameters():
        p.requires_grad = False
    core.decide_head.eval()

    adapter = VisionAdapter(in_dim=in_dim, out_dim=d_model).to(device)
    pooler = VideoTemporalPooler(dim=d_model).to(device)
    bridge = MultimodalBridge(hidden_size=d_model).to(device)

    params = list(adapter.parameters()) + list(pooler.parameters()) + list(bridge.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    img_x = torch.stack(train_sp["img_feats"], dim=0).to(device)
    img_t = torch.stack([text_cache[t] for t in train_sp["img_texts"]], dim=0).to(device)
    img_lbls = train_sp["img_labels"]
    q_img_raw = text_cache["What is shown in this image?"].unsqueeze(0).to(device)
    q_vid_raw = text_cache["What action is happening in this video?"].unsqueeze(0).to(device)
    by_lbl_tr: dict[str, list[int]] = defaultdict(list)
    for i, l in enumerate(img_lbls):
        by_lbl_tr[l].append(i)
    multi_lbls_tr = [l for l, idxs in by_lbl_tr.items() if len(idxs) >= 2]

    vid_clips = [c.to(device) for c in train_sp["vid_feats"]]
    vid_t = torch.stack([text_cache[t] for t in train_sp["vid_labels"]], dim=0).to(device) if train_sp["vid_labels"] else None

    rng = random.Random(args.seed)
    best_score = -1.0
    best_path = out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        adapter.train()
        pooler.train()
        bridge.train()

        order = list(range(len(img_x)))
        rng.shuffle(order)
        tot_loss = 0.0
        steps = 0

        for start in range(0, len(order), args.batch_size):
            idxs = order[start : start + args.batch_size]
            if len(idxs) < 4:
                continue
            bx = img_x[idxs]
            bt = img_t[idxs]
            emb_i = adapter(bx)
            emb_t = bridge.project_text(bt)

            # 1. Symmetric contrastive InfoNCE
            loss_con = _infonce_loss(emb_i, emb_t, bridge.logit_scale)

            # 2. Noul binary verification (half positive, half mismatched)
            half = len(idxs) // 2
            neg_perm = [(k + rng.randint(1, len(idxs) - 1)) % len(idxs) for k in range(len(idxs))]
            qt = torch.cat([emb_t[:half], emb_t[neg_perm[half:]]], dim=0)
            y_nl = torch.cat([torch.ones(half, dtype=torch.long), torch.zeros(len(idxs) - half, dtype=torch.long)], dim=0).to(device)
            loss_noul = F.cross_entropy(bridge.noul_logits(emb_i, qt), y_nl)

            # 3. Multimodal Decide Choice (fused DecideHead + cosine) over in-batch 6 candidates
            k_opt = min(6, len(idxs))
            sel_i = list(range(min(16, len(idxs))))
            loss_dec_terms = []
            q_im = bridge.project_text(q_img_raw)
            alpha = torch.sigmoid(bridge.decide_alpha)
            for si in sel_i:
                negs = [j for j in range(len(idxs)) if img_lbls[idxs[j]] != img_lbls[idxs[si]]]
                if len(negs) < k_opt - 1:
                    continue
                opts = [si] + rng.sample(negs, k_opt - 1)
                rng.shuffle(opts)
                tgt = opts.index(si)
                o_e = emb_t[opts].unsqueeze(0)
                m_e = emb_i[si : si + 1]
                cos_l = bridge.cosine_logits(m_e, o_e)
                fused = bridge.fuse_decide_context(m_e, q_im)
                d_l = core.decide_head(fused, o_e)["logits"]
                loss_dec_terms.append(F.cross_entropy((1.0 - alpha) * cos_l + alpha * d_l, torch.tensor([tgt], device=device)))
            loss_dec = torch.stack(loss_dec_terms).mean() if loss_dec_terms else loss_con * 0.0

            # 4. Pairwise cluster / align calibration
            p_logits = bridge.pair_logits(emb_i[:32].unsqueeze(0), emb_t[:32].unsqueeze(0))[0]
            p_labels = torch.tensor(
                [[1.0 if img_lbls[idxs[r]] == img_lbls[idxs[c]] else 0.0 for c in range(min(32, len(idxs)))] for r in range(min(32, len(idxs)))],
                device=device,
            )
            loss_pair = F.binary_cross_entropy_with_logits(p_logits, p_labels)

            # 5. Same vs different image delta
            same_l, _ = bridge.predict_delta(emb_i[:16], emb_i[:16])
            diff_l, _ = bridge.predict_delta(emb_i[:16], emb_i.roll(1, dims=0)[:16])
            y_same = torch.zeros(min(16, len(idxs)), dtype=torch.long, device=device)
            y_diff = torch.full((min(16, len(idxs)),), 3, dtype=torch.long, device=device)  # "modified"
            loss_delta = 0.5 * (F.cross_entropy(same_l, y_same) + F.cross_entropy(diff_l, y_diff))

            loss = loss_con + 0.5 * loss_noul + 0.5 * loss_dec + 0.4 * loss_pair + 0.3 * loss_delta

            # 6. Video temporal pooling + frame ordering graph (every step when clips exist)
            if vid_clips and vid_t is not None:
                vn = min(16, len(vid_clips))
                vidxs = rng.sample(range(len(vid_clips)), vn)
                f_batch = torch.stack([adapter(vid_clips[vi]) for vi in vidxs], dim=0)  # [V, K, D]
                v_emb = pooler(f_batch)
                vt_emb = bridge.project_text(vid_t[vidxs])
                loss_vcon = _infonce_loss(v_emb, vt_emb, bridge.logit_scale)

                k_f = f_batch.shape[1]
                loss_graph = loss_vcon * 0.0
                if k_f >= 3:
                    perm = list(range(k_f))
                    rng.shuffle(perm)
                    shuf = f_batch[:, perm, :]
                    g_logits = bridge.predict_frame_graph(shuf)[:, :, :, 0]  # `before` edge
                    gt_mat = torch.zeros((vn, k_f, k_f), device=device)
                    for r in range(k_f):
                        for c in range(k_f):
                            if perm[r] < perm[c]:
                                gt_mat[:, r, c] = 1.0
                    loss_graph = F.binary_cross_entropy_with_logits(g_logits, gt_mat)
                # Video frame delta (frame 0 vs frame 0 = unchanged, frame 0 vs last = modified)
                vs_l, _ = bridge.predict_delta(f_batch[:, 0, :], f_batch[:, 0, :])
                vd_l, _ = bridge.predict_delta(f_batch[:, 0, :], f_batch[:, -1, :])
                loss_vdelta = 0.5 * (
                    F.cross_entropy(vs_l, torch.zeros(vn, dtype=torch.long, device=device))
                    + F.cross_entropy(vd_l, torch.full((vn,), 3, dtype=torch.long, device=device))
                )
                loss = loss + 0.6 * loss_vcon + 0.5 * loss_graph + 0.3 * loss_vdelta

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1

        sched.step()
        val_m = evaluate_vision(val_sp, text_cache, label_pools, adapter, pooler, bridge, core.decide_head, device)
        dt = time.perf_counter() - t0
        print(f"Epoch {epoch}/{args.epochs} ({dt:.1f}s) | loss={tot_loss / max(1, steps):.4f} | val={json.dumps(val_m)}")
        if val_m["macro_score"] >= best_score:
            best_score = val_m["macro_score"]
            torch.save(
                {
                    "config": {
                        "vision_model": vision_model_name,
                        "in_dim": in_dim,
                        "hidden_size": d_model,
                    },
                    "adapter": adapter.state_dict(),
                    "video_pooler": pooler.state_dict(),
                    "mm_bridge": bridge.state_dict(),
                    "val_metrics": val_m,
                },
                best_path,
            )

    best_payload = torch.load(best_path, map_location=device, weights_only=True)
    adapter.load_state_dict(best_payload["adapter"])
    pooler.load_state_dict(best_payload["video_pooler"])
    bridge.load_state_dict(best_payload["mm_bridge"])
    test_m = evaluate_vision(test_sp, text_cache, label_pools, adapter, pooler, bridge, core.decide_head, device)
    report = {
        "vision_model": vision_model_name,
        "core_checkpoint": args.core_checkpoint,
        "hidden_size": d_model,
        "val_metrics": best_payload["val_metrics"],
        "test_metrics": test_m,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== OFA Vision/Video Test Report ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
