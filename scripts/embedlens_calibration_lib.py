#!/usr/bin/env python3
"""Shared helpers for paper-style EmbedLens token calibration."""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EMBEDLENS_ROOT = Path(os.environ.get("EMBEDLENS_ROOT", ROOT / "third_party" / "EmbedLens")).expanduser().resolve()
if str(EMBEDLENS_ROOT) not in sys.path:
    sys.path.insert(0, str(EMBEDLENS_ROOT))

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX  # noqa: E402
from llava.conversation import conv_templates  # noqa: E402
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token  # noqa: E402
from llava.model.builder import load_pretrained_model  # noqa: E402
from llava.utils import disable_torch_init  # noqa: E402


DEFAULT_MANIFEST = ROOT / "data/coco2017/manifests/coco2017_train2017_seed260300510_10000.jsonl"
DEFAULT_MODEL = "liuhaotian/llava-v1.5-7b"


def now_id():
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def read_jsonl(path: Path, limit: int = 0):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def load_image(row):
    return Image.open(row["image_path"]).convert("RGB")


def load_llava(model_path, model_base=None, device="cuda", load_8bit=False, load_4bit=False):
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path,
        model_base,
        model_name,
        load_8bit,
        load_4bit,
        device=device,
    )
    model.eval()
    return tokenizer, model, image_processor, context_len


def image_tensor_for_model(image, image_processor, model, device):
    images = process_images([image], image_processor, model.config)
    if isinstance(images, list):
        return [x.to(device=device, dtype=torch.float16) for x in images]
    return images.to(device=device, dtype=torch.float16)


@torch.no_grad()
def projected_visual_embeddings(model, image_processor, image, device):
    images = image_tensor_for_model(image, image_processor, model, device)
    tower = model.get_model().get_vision_tower()
    feats = tower(images)
    if isinstance(feats, list):
        feats = feats[0]
    projected = model.get_model().mm_projector(feats)
    return projected[0].float().cpu()


@torch.no_grad()
def projected_visual_embeddings_and_vit_hidden(model, image_processor, image, device):
    images = image_tensor_for_model(image, image_processor, model, device)
    tower = model.get_model().get_vision_tower()
    if hasattr(tower, "vision_tower") and hasattr(tower, "feature_select"):
        outs = tower.vision_tower(
            images.to(device=tower.device, dtype=tower.dtype),
            output_hidden_states=True,
        )
        feats = tower.feature_select(outs).to(images.dtype)
        final_hidden = outs.hidden_states[-1]
        if getattr(tower, "select_feature", "patch") == "patch":
            final_hidden = final_hidden[:, 1:]
        vit_hidden = final_hidden[0].float().cpu()
    else:
        feats = tower(images)
        if isinstance(feats, list):
            feats = feats[0]
        vit_hidden = feats[0].float().cpu()
    projected = model.get_model().mm_projector(feats)
    return projected[0].float().cpu(), vit_hidden


def llava_image_only_prompt():
    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


@torch.no_grad()
def llm_visual_hidden_after_layers(tokenizer, model, image_processor, image, device, after_layers=2):
    input_ids = tokenizer_image_token(
        llava_image_only_prompt(),
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    )
    image_pos = torch.where(input_ids == IMAGE_TOKEN_INDEX)[0]
    if image_pos.numel() != 1:
        raise ValueError(f"Expected exactly one image token, found {image_pos.numel()}")
    image_start = int(image_pos.item())
    input_ids = input_ids.unsqueeze(0).to(device)
    images = image_tensor_for_model(image, image_processor, model, device)
    outputs = model(
        input_ids=input_ids,
        images=images,
        image_sizes=[image.size],
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    hidden_states = outputs.hidden_states
    if not hidden_states:
        raise RuntimeError("Model did not return hidden states")
    layer_idx = min(max(int(after_layers), 0), len(hidden_states) - 1)
    states = hidden_states[layer_idx][0].float().cpu()
    num_patches = model.get_model().get_vision_tower().num_patches
    return states[image_start : image_start + num_patches], states[0]


@torch.no_grad()
def top_anchor_cluster(embeddings, tau=0.9):
    x = F.normalize(embeddings.float(), dim=-1)
    sim = x @ x.T
    counts = (sim >= tau).sum(dim=1)
    anchor_idx = int(torch.argmax(counts).item())
    members = torch.where(sim[anchor_idx] >= tau)[0]
    centroid = F.normalize(x[members].mean(dim=0), dim=0)
    return {
        "anchor_token_index": anchor_idx,
        "members": members.cpu().tolist(),
        "count": int(members.numel()),
        "fraction": float(members.numel() / max(1, x.shape[0])),
        "centroid": centroid.cpu(),
        "member_embeddings": embeddings[members].cpu(),
    }


def normalized_centroid(vectors):
    if not vectors:
        raise RuntimeError("No vectors were collected")
    return F.normalize(torch.stack(vectors, dim=0).float().mean(dim=0), dim=0)


@torch.no_grad()
def cross_similarity_stats(vectors, batch_size=512, exclude_diagonal=True):
    x = F.normalize(torch.stack(vectors, dim=0).float(), dim=-1)
    n = x.shape[0]
    total = 0.0
    total_sq = 0.0
    count = 0
    min_sim = None
    max_sim = None
    for start in range(0, n, batch_size):
        sims = x[start : start + batch_size] @ x.T
        if exclude_diagonal:
            row_ids = torch.arange(start, min(start + batch_size, n))
            sims[torch.arange(row_ids.numel()), row_ids] = float("nan")
        valid = sims[~torch.isnan(sims)]
        if valid.numel() == 0:
            continue
        total += float(valid.sum().item())
        total_sq += float((valid * valid).sum().item())
        count += int(valid.numel())
        local_min = float(valid.min().item())
        local_max = float(valid.max().item())
        min_sim = local_min if min_sim is None else min(min_sim, local_min)
        max_sim = local_max if max_sim is None else max(max_sim, local_max)
    mean = total / max(1, count)
    variance = total_sq / max(1, count) - mean * mean
    return {
        "num_vectors": int(n),
        "num_pairs": int(count),
        "exclude_diagonal": bool(exclude_diagonal),
        "mean": float(mean),
        "variance": float(max(0.0, variance)),
        "min": float(min_sim if min_sim is not None else 0.0),
        "max": float(max_sim if max_sim is not None else 0.0),
    }


@torch.no_grad()
def top_vocab_for_vectors(model, tokenizer, vectors, top_k, batch_size, device):
    table = F.normalize(model.get_input_embeddings().weight.detach().float().to(device), dim=-1)
    x = F.normalize(torch.stack(vectors, dim=0).float().to(device), dim=-1)
    rows = []
    for start in range(0, x.shape[0], batch_size):
        sims = x[start : start + batch_size] @ table.T
        vals, ids = sims.topk(top_k, dim=-1)
        for row_vals, row_ids in zip(vals.cpu(), ids.cpu()):
            rows.append(
                [
                    {
                        "token_id": int(token_id),
                        "token": tokenizer.decode([int(token_id)]),
                        "similarity": float(sim),
                    }
                    for token_id, sim in zip(row_ids.tolist(), row_vals.tolist())
                ]
            )
    return rows


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_progress(prefix, i, n, errors, start_time, log_every):
    if (i + 1) % log_every == 0 or i + 1 == n:
        elapsed = time.time() - start_time
        print(f"[{prefix}] images={i + 1}/{n} errors={len(errors)} elapsed={elapsed:.1f}s", flush=True)
