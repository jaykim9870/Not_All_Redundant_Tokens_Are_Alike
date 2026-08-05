#!/usr/bin/env python3
"""Create t-SNE plots for the token role assignment strategies in Sec. 3.3."""

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "32")
os.environ.setdefault("OMP_NUM_THREADS", "32")
os.environ.setdefault("MKL_NUM_THREADS", "32")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "32")

import torch
import torch.nn.functional as F

from embedlens_calibration_lib import DEFAULT_MODEL, ROOT, load_llava, write_json
from token_role_assignment_lib import (
    ROLE_NAMES,
    PRED_NAMES,
    gt_display_labels,
    load_dataset_centroids,
    load_gt,
    load_top1_target_ids,
    pred_labels_from_augmented_indices,
    pred_labels_from_ids,
    sample_vocab_embeddings,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=Path, default=ROOT / "outputs/token_role_gt")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "outputs/calibration")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/token_role_assignment_tsne")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_visual_tokens", type=int, default=20000)
    parser.add_argument("--max_text_tokens", type=int, default=3000)
    parser.add_argument("--token_batch_size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=260300510)
    return parser.parse_args()


def balanced_global_sample(roles, max_visual_tokens, seed):
    labels = gt_display_labels(roles.reshape(-1, roles.shape[-1]))
    by_label = {}
    for idx, label in enumerate(labels):
        by_label.setdefault(label, []).append(idx)
    rng = random.Random(seed)
    selected = []
    per_label = max(1, max_visual_tokens // max(1, len(by_label)))
    for _, idxs in by_label.items():
        if len(idxs) > per_label:
            idxs = rng.sample(idxs, per_label)
        selected.extend(idxs)
    if len(selected) > max_visual_tokens:
        selected = rng.sample(selected, max_visual_tokens)
    selected.sort()
    return selected


def load_selected_visual_embeddings(shards, selected_global, tokens_per_image):
    selected_set = set(selected_global)
    embeds = []
    current_image = 0
    for shard in shards:
        x = torch.load(shard["path"], map_location="cpu")
        n_img, n_tok, dim = x.shape
        start = current_image * tokens_per_image
        end = start + n_img * n_tok
        local = [idx for idx in selected_global if start <= idx < end]
        if local:
            flat = x.reshape(n_img * n_tok, dim)
            local_idx = torch.tensor([idx - start for idx in local], dtype=torch.long)
            embeds.append(flat[local_idx].float())
        current_image += n_img
    if not embeds:
        raise RuntimeError("No selected visual embeddings were loaded")
    return torch.cat(embeds, dim=0)


@torch.no_grad()
def top1_vocab_ids(embeds, vocab, batch_size, device):
    x = F.normalize(embeds.float().to(device), dim=-1)
    table = F.normalize(vocab.to(device), dim=-1)
    ids = []
    for start in range(0, x.shape[0], batch_size):
        ids.append((x[start : start + batch_size] @ table.T).argmax(dim=-1).cpu())
    return torch.cat(ids, dim=0)


@torch.no_grad()
def top1_augmented_ids(embeds, vocab, centroids, batch_size, device):
    table = torch.cat([vocab, centroids], dim=0)
    return top1_vocab_ids(embeds, table, batch_size, device)


def maybe_load_alive_target_id(results_dir):
    path = results_dir / "alive" / "nearest_text_tokens.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return int(data["alive_centroid"][0]["token_id"])


def maybe_load_alive_centroid(results_dir):
    path = results_dir / "alive" / "dataset_centroid.pt"
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu").float()


def labels_from_target_ids(ids, target_ids):
    inverse = {int(v): k for k, v in target_ids.items()}
    return [inverse.get(int(token_id), "alive") for token_id in ids.tolist()]


def labels_from_augmented_indices(indices, vocab_size, centroid_names):
    labels = []
    for idx in indices.tolist():
        if idx < vocab_size:
            labels.append("alive")
        else:
            labels.append(centroid_names[int(idx - vocab_size)])
    return labels


def plot_tsne(
    out_dir,
    visual_xy,
    text_xy,
    centroid_xy,
    labels,
    centroid_names,
    title,
    filename,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {
        "dead": "#7f7f7f",
        "vit_sink": "#1f77b4",
        "llm_sink": "#001f5b",
        "alive": "#2ca02c",
        "text": "#d62728",
    }
    fig, ax = plt.subplots(figsize=(12, 8), dpi=180)
    ax.scatter(text_xy[:, 0], text_xy[:, 1], s=4, c=palette["text"], alpha=0.35, label="text", linewidths=0)
    for label in PRED_NAMES:
        idxs = [i for i, x in enumerate(labels) if x == label]
        if idxs:
            pts = visual_xy[idxs]
            ax.scatter(pts[:, 0], pts[:, 1], s=5, c=palette[label], alpha=0.65, label=label, linewidths=0)
    for i, name in enumerate(centroid_names):
        ax.scatter(
            centroid_xy[i, 0],
            centroid_xy[i, 1],
            marker="*",
            s=190,
            c=palette[name],
            edgecolors="black",
            linewidths=0.7,
            label=f"{name} centroid",
        )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=9,
        frameon=True,
        borderpad=1.0,
        labelspacing=0.95,
        handletextpad=0.7,
        handleheight=1.2,
        markerscale=0.95,
    )
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(out_dir / filename)
    plt.close(fig)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roles, shards = load_gt(args.gt_dir)
    tokens_per_image = int(roles.shape[1])
    selected = balanced_global_sample(roles, args.max_visual_tokens, args.seed)
    selected_roles = roles.reshape(-1, roles.shape[-1])[selected]
    gt_labels = gt_display_labels(selected_roles)
    visual_embeds = load_selected_visual_embeddings(shards, selected, tokens_per_image)

    tokenizer, model, _, _ = load_llava(args.model_path, args.model_base, args.device)
    vocab = model.get_input_embeddings().weight.detach().float().cpu()
    target_ids = load_top1_target_ids(args.results_dir)
    centroids = load_dataset_centroids(args.results_dir)
    alive_target_id = maybe_load_alive_target_id(args.results_dir)
    alive_centroid = maybe_load_alive_centroid(args.results_dir)
    target_ids_w_alive = dict(target_ids)
    if alive_target_id is not None:
        target_ids_w_alive["alive"] = alive_target_id
    if alive_centroid is not None:
        centroids["alive"] = alive_centroid
    centroid_names = ROLE_NAMES + (["alive"] if alive_centroid is not None else [])
    centroid_tensor = torch.stack([centroids[name] for name in centroid_names], dim=0).float()

    text_ids_for_sample = list(target_ids_w_alive.values())
    text_embeds, text_ids = sample_vocab_embeddings(model, text_ids_for_sample, args.max_text_tokens, args.seed)

    text_top_ids = top1_vocab_ids(visual_embeds, vocab, args.token_batch_size, args.device)
    text_pred_labels = pred_labels_from_ids(text_top_ids, target_ids)
    text_w_alive_pred_labels = labels_from_target_ids(text_top_ids, target_ids_w_alive)
    centroid_top_ids = top1_augmented_ids(visual_embeds, vocab, centroid_tensor, args.token_batch_size, args.device)
    centroid_w_alive_pred_labels = labels_from_augmented_indices(centroid_top_ids, vocab.shape[0], centroid_names)
    base_centroid_names = ROLE_NAMES
    base_centroid_tensor = torch.stack([centroids[name] for name in base_centroid_names], dim=0).float()
    base_centroid_top_ids = top1_augmented_ids(visual_embeds, vocab, base_centroid_tensor, args.token_batch_size, args.device)
    centroid_pred_labels = pred_labels_from_augmented_indices(base_centroid_top_ids, vocab.shape[0])

    from sklearn.manifold import TSNE

    all_x = torch.cat([visual_embeds.float(), text_embeds.float(), centroid_tensor.float()], dim=0)
    all_x = F.normalize(all_x, dim=-1).numpy()
    xy = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30, random_state=args.seed).fit_transform(all_x)
    n_visual = visual_embeds.shape[0]
    n_text = text_embeds.shape[0]
    visual_xy = xy[:n_visual]
    text_xy = xy[n_visual : n_visual + n_text]
    centroid_xy = xy[n_visual + n_text :]
    base_centroid_xy = centroid_xy[: len(ROLE_NAMES)]

    torch.save(
        {
            "xy": torch.tensor(xy),
            "selected_global_token_indices": selected,
            "gt_labels": gt_labels,
            "text_id_pred_labels": text_pred_labels,
            "text_id_w_alive_pred_labels": text_w_alive_pred_labels,
            "centroid_pred_labels": centroid_pred_labels,
            "centroid_w_alive_pred_labels": centroid_w_alive_pred_labels,
            "text_token_ids": text_ids,
            "centroid_names": centroid_names,
        },
        args.output_dir / "tsne_coordinates.pt",
    )

    plot_tsne(args.output_dir, visual_xy, text_xy, base_centroid_xy, gt_labels, ROLE_NAMES, "Cluster-derived token role assignment", "tsne_gt_roles.png")
    plot_tsne(
        args.output_dir,
        visual_xy,
        text_xy,
        base_centroid_xy,
        text_pred_labels,
        ROLE_NAMES,
        "Text-ID-based token role assignment",
        "tsne_text_id_predictions.png",
    )
    if alive_target_id is not None:
        plot_tsne(
            args.output_dir,
            visual_xy,
            text_xy,
            centroid_xy,
            text_w_alive_pred_labels,
            centroid_names,
            "Text-ID-based token role assignment with an alive reference ID",
            "tsne_text_id_w_alive_predictions.png",
        )
    plot_tsne(
        args.output_dir,
        visual_xy,
        text_xy,
        base_centroid_xy,
        centroid_pred_labels,
        ROLE_NAMES,
        "Centroid-based token role assignment",
        "tsne_centroid_predictions.png",
    )
    if alive_centroid is not None:
        plot_tsne(
            args.output_dir,
            visual_xy,
            text_xy,
            centroid_xy,
            centroid_w_alive_pred_labels,
            centroid_names,
            "Centroid-based token role assignment with an alive centroid",
            "tsne_centroid_w_alive_predictions.png",
        )
    output_files = [
        "tsne_coordinates.pt",
        "tsne_gt_roles.png",
        "tsne_text_id_predictions.png",
        "tsne_centroid_predictions.png",
        "tsne_summary.json",
    ]
    if alive_target_id is not None:
        output_files.insert(3, "tsne_text_id_w_alive_predictions.png")
    if alive_centroid is not None:
        output_files.insert(-1, "tsne_centroid_w_alive_predictions.png")
    write_json(
        args.output_dir / "tsne_summary.json",
        {
            "num_visual_tokens": len(selected),
            "num_text_tokens": len(text_ids),
            "num_centroids": len(centroid_names),
            "files": output_files,
        },
    )
    print(f"[done] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
