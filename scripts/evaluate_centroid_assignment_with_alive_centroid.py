#!/usr/bin/env python3
"""Evaluate centroid-based token role assignment with an alive centroid."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from embedlens_calibration_lib import DEFAULT_MODEL, ROOT, load_llava, write_json
from token_role_assignment_lib import ROLE_NAMES, compute_metrics, load_gt


CENTROID_ROLES = ["dead", "vit_sink", "llm_sink", "alive"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=Path, default=ROOT / "outputs/token_role_gt")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "outputs/calibration")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/centroid_assignment_with_alive_centroid")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--token_batch_size", type=int, default=2048)
    return parser.parse_args()


def load_centroids_with_alive(results_dir):
    return {
        role: torch.load(results_dir / role / "dataset_centroid.pt", map_location="cpu").float()
        for role in CENTROID_ROLES
    }


@torch.no_grad()
def predict_labels(embeds, vocab, centroid_table, batch_size, device):
    x = F.normalize(embeds.float().to(device), dim=-1)
    table = F.normalize(torch.cat([vocab, centroid_table], dim=0).to(device), dim=-1)
    vocab_size = vocab.shape[0]
    labels = []
    for start in range(0, x.shape[0], batch_size):
        top_ids = (x[start : start + batch_size] @ table.T).argmax(dim=-1).cpu()
        for top_id in top_ids.tolist():
            if top_id < vocab_size:
                labels.append("alive")
            else:
                labels.append(CENTROID_ROLES[int(top_id - vocab_size)])
    return labels


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roles, shards = load_gt(args.gt_dir)
    centroids = load_centroids_with_alive(args.results_dir)
    centroid_table = torch.stack([centroids[name] for name in CENTROID_ROLES], dim=0)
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
        all_pred_labels.extend(predict_labels(flat, vocab, centroid_table, args.token_batch_size, args.device))
        all_gt_roles.append(gt_flat)
        offset += n_img

    metrics = compute_metrics(torch.cat(all_gt_roles, dim=0), all_pred_labels)
    write_json(
        args.output_dir / "metrics.json",
        {
            "assignment_method": "centroid-based token role assignment with an alive centroid",
            "centroid_order": CENTROID_ROLES,
            "rule": "Compare each visual token against vocab plus dead/vit_sink/llm_sink/alive dataset centroids. If a centroid is nearest, predict its role; if vocab is nearest, predict alive.",
            "metrics": metrics,
        },
    )
    print(f"[done] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
