#!/usr/bin/env python3
"""Evaluate centroid-based token role assignment against cluster-derived roles."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from embedlens_calibration_lib import DEFAULT_MODEL, ROOT, load_llava, write_json
from token_role_assignment_lib import (
    ROLE_NAMES,
    compute_metrics,
    gt_display_labels,
    load_dataset_centroids,
    load_gt,
    load_top1_target_ids,
    pred_labels_from_augmented_indices,
    run_tsne_and_plots,
    sample_indices_by_label,
    sample_vocab_embeddings,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=Path, default=ROOT / "outputs/token_role_gt")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "outputs/calibration")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/centroid_assignment")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--token_batch_size", type=int, default=2048)
    parser.add_argument("--max_tsne_visual_tokens", type=int, default=50000)
    parser.add_argument("--max_tsne_text_tokens", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=260300510)
    parser.add_argument("--skip_tsne", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def top1_augmented_ids(embeds, vocab, centroid_table, batch_size, device):
    x = F.normalize(embeds.float().to(device), dim=-1)
    table = F.normalize(torch.cat([vocab, centroid_table], dim=0).to(device), dim=-1)
    ids = []
    for start in range(0, x.shape[0], batch_size):
        sims = x[start : start + batch_size] @ table.T
        ids.append(sims.argmax(dim=-1).cpu())
    return torch.cat(ids, dim=0)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roles, shards = load_gt(args.gt_dir)
    centroids = load_dataset_centroids(args.results_dir)
    centroid_table = torch.stack([centroids[name] for name in ROLE_NAMES], dim=0).float()
    tokenizer, model, _, _ = load_llava(args.model_path, args.model_base, args.device)
    vocab = model.get_input_embeddings().weight.detach().float().cpu()

    all_pred_labels = []
    all_gt_roles = []
    visual_for_tsne = []
    gt_for_tsne = []
    pred_for_tsne = []
    offset = 0

    for shard in shards:
        embeds = torch.load(shard["path"], map_location="cpu")
        n_img, n_tok, dim = embeds.shape
        flat = embeds.reshape(n_img * n_tok, dim)
        gt_flat = roles[offset : offset + n_img].reshape(n_img * n_tok, len(ROLE_NAMES))
        top_ids = top1_augmented_ids(flat, vocab, centroid_table, args.token_batch_size, args.device)
        pred_labels = pred_labels_from_augmented_indices(top_ids, vocab.shape[0])
        all_pred_labels.extend(pred_labels)
        all_gt_roles.append(gt_flat)

        if not args.skip_tsne:
            gt_labels = gt_display_labels(gt_flat)
            selected = sample_indices_by_label(gt_labels, args.max_tsne_visual_tokens // max(1, len(shards)), args.seed + offset)
            if selected:
                visual_for_tsne.append(flat[selected].cpu())
                gt_for_tsne.extend([gt_labels[i] for i in selected])
                pred_for_tsne.extend([pred_labels[i] for i in selected])
        offset += n_img

    gt_all = torch.cat(all_gt_roles, dim=0)
    metrics = compute_metrics(gt_all, all_pred_labels)
    write_json(
        args.output_dir / "metrics.json",
        {
            "assignment_method": "centroid-based token role assignment",
            "centroid_order": ROLE_NAMES,
            "metrics": metrics,
        },
    )

    if not args.skip_tsne and visual_for_tsne:
        target_ids = load_top1_target_ids(args.results_dir)
        text_embeds, text_ids = sample_vocab_embeddings(model, target_ids.values(), args.max_tsne_text_tokens, args.seed)
        tsne_summary = run_tsne_and_plots(
            args.output_dir,
            torch.cat(visual_for_tsne, dim=0),
            gt_for_tsne,
            pred_for_tsne,
            text_embeds,
            text_ids,
            centroids,
            args.seed,
        )
        write_json(args.output_dir / "tsne_summary.json", tsne_summary)

    print(f"[done] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
