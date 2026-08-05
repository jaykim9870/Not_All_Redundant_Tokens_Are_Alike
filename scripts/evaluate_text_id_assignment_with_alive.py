#!/usr/bin/env python3
"""Evaluate text-ID-based assignment with an additional alive reference ID."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from embedlens_calibration_lib import DEFAULT_MODEL, ROOT, load_llava, write_json
from token_role_assignment_lib import ROLE_NAMES, compute_metrics, load_gt, load_top1_target_ids


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=Path, default=ROOT / "outputs/token_role_gt")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "outputs/calibration")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/text_id_assignment_with_alive")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--token_batch_size", type=int, default=2048)
    return parser.parse_args()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_target_ids_with_alive(results_dir):
    target_ids = load_top1_target_ids(results_dir)
    alive_path = results_dir / "alive" / "nearest_text_tokens.json"
    data = read_json(alive_path)
    target_ids["alive"] = int(data["alive_centroid"][0]["token_id"])
    return target_ids


def labels_from_text_ids(ids, target_ids):
    labels = []
    inverse = {int(v): k for k, v in target_ids.items()}
    for token_id in ids.tolist():
        labels.append(inverse.get(int(token_id), "alive"))
    return labels


@torch.no_grad()
def top1_vocab_ids(embeds, vocab, batch_size, device):
    x = F.normalize(embeds.float().to(device), dim=-1)
    table = F.normalize(vocab.to(device), dim=-1)
    ids = []
    for start in range(0, x.shape[0], batch_size):
        ids.append((x[start : start + batch_size] @ table.T).argmax(dim=-1).cpu())
    return torch.cat(ids, dim=0)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roles, shards = load_gt(args.gt_dir)
    target_ids = load_target_ids_with_alive(args.results_dir)
    tokenizer, model, _, _ = load_llava(args.model_path, args.model_base, args.device)
    vocab = model.get_input_embeddings().weight.detach().float().cpu()

    all_pred_labels = []
    all_gt_roles = []
    offset = 0
    for shard in shards:
        embeds = torch.load(shard["path"], map_location="cpu")
        n_img, n_tok, dim = embeds.shape
        flat = embeds.reshape(n_img * n_tok, dim)
        gt_flat = roles[offset : offset + n_img].reshape(n_img * n_tok, len(ROLE_NAMES))
        top_ids = top1_vocab_ids(flat, vocab, args.token_batch_size, args.device)
        all_pred_labels.extend(labels_from_text_ids(top_ids, target_ids))
        all_gt_roles.append(gt_flat)
        offset += n_img

    metrics = compute_metrics(torch.cat(all_gt_roles, dim=0), all_pred_labels)
    write_json(
        args.output_dir / "metrics.json",
        {
            "assignment_method": "text-ID-based token role assignment with an alive reference ID",
            "target_ids": target_ids,
            "rule": "Predict dead/vit_sink/llm_sink/alive when nearest vocab id matches the corresponding calibrated text id; otherwise default to alive.",
            "metrics": metrics,
        },
    )
    print(f"[done] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
