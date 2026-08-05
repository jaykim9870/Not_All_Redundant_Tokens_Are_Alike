#!/usr/bin/env python3
"""Helpers for comparing token role assignment strategies and plotting t-SNE."""

import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from embedlens_calibration_lib import ROOT, write_json


ROLE_NAMES = ["dead", "vit_sink", "llm_sink"]
PRED_NAMES = ["dead", "vit_sink", "llm_sink", "alive"]
TEXT_LABEL = "text"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def role_index(name):
    return ROLE_NAMES.index(name)


def load_gt(gt_dir: Path):
    roles = torch.load(gt_dir / "token_roles.pt", map_location="cpu").bool()
    shards = read_json(gt_dir / "embedding_shards.json")
    for shard in shards:
        path = Path(shard["path"])
        shard["path"] = str(path if path.is_absolute() else gt_dir / path)
    return roles, shards


def load_top1_target_ids(results_dir: Path):
    mapping = {
        "dead": ("dead", "global_dead_token_centroid"),
        "vit_sink": ("vit_sink", "vit_sink_centroid"),
        "llm_sink": ("llm_sink", "llm_sink_centroid"),
    }
    out = {}
    for role, (folder, key) in mapping.items():
        data = read_json(results_dir / folder / "nearest_text_tokens.json")
        out[role] = int(data[key][0]["token_id"])
    return out


def load_dataset_centroids(results_dir: Path):
    return {
        "dead": torch.load(results_dir / "dead" / "dataset_centroid.pt", map_location="cpu").float(),
        "vit_sink": torch.load(results_dir / "vit_sink" / "dataset_centroid.pt", map_location="cpu").float(),
        "llm_sink": torch.load(results_dir / "llm_sink" / "dataset_centroid.pt", map_location="cpu").float(),
    }


def gt_display_labels(roles_flat):
    labels = []
    for row in roles_flat.bool():
        if row[0]:
            labels.append("dead")
        elif row[1]:
            labels.append("vit_sink")
        elif row[2]:
            labels.append("llm_sink")
        else:
            labels.append("alive")
    return labels


def pred_labels_from_ids(ids, target_ids):
    labels = []
    for token_id in ids.tolist():
        label = "alive"
        for role, target_id in target_ids.items():
            if int(token_id) == int(target_id):
                label = role
                break
        labels.append(label)
    return labels


def pred_labels_from_augmented_indices(indices, vocab_size):
    labels = []
    for idx in indices.tolist():
        if idx < vocab_size:
            labels.append("alive")
        else:
            labels.append(ROLE_NAMES[int(idx - vocab_size)])
    return labels


def compute_metrics(roles_flat, pred_labels):
    pred_role = torch.full((len(pred_labels),), -1, dtype=torch.long)
    for i, label in enumerate(pred_labels):
        if label in ROLE_NAMES:
            pred_role[i] = role_index(label)
    gt_any = roles_flat.bool().any(dim=-1)
    correct = torch.zeros((len(pred_labels),), dtype=torch.bool)
    for i, pred in enumerate(pred_role.tolist()):
        if pred == -1:
            correct[i] = not bool(gt_any[i])
        else:
            correct[i] = bool(roles_flat[i, pred])

    out = {
        "overall_accuracy_membership": float(correct.float().mean().item()),
        "num_tokens": int(len(pred_labels)),
        "gt_counts": {},
        "pred_counts": {name: int(sum(1 for x in pred_labels if x == name)) for name in PRED_NAMES},
        "per_role": {},
    }
    for role in ROLE_NAMES:
        idx = role_index(role)
        gt = roles_flat[:, idx].bool()
        pred = pred_role == idx
        tp = int((gt & pred).sum().item())
        fp = int((~gt & pred).sum().item())
        fn = int((gt & ~pred).sum().item())
        tn = int((~gt & ~pred).sum().item())
        out["gt_counts"][role] = int(gt.sum().item())
        out["per_role"][role] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "binary_accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
        }
    alive_gt = ~gt_any
    alive_pred = pred_role == -1
    out["gt_counts"]["alive"] = int(alive_gt.sum().item())
    out["per_role"]["alive"] = {
        "tp": int((alive_gt & alive_pred).sum().item()),
        "fp": int((~alive_gt & alive_pred).sum().item()),
        "fn": int((alive_gt & ~alive_pred).sum().item()),
        "binary_accuracy": float(((alive_gt == alive_pred).float().mean().item())),
    }
    return out


def sample_indices_by_label(labels, max_points, seed):
    rng = random.Random(seed)
    by_label = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    selected = []
    per_label = max(1, max_points // max(1, len(by_label)))
    for label, idxs in by_label.items():
        if len(idxs) > per_label:
            idxs = rng.sample(idxs, per_label)
        selected.extend(idxs)
    if len(selected) > max_points:
        selected = rng.sample(selected, max_points)
    selected.sort()
    return selected


def run_tsne_and_plots(out_dir, visual_embeds, gt_labels, pred_labels, text_embeds, text_token_ids, centroids, seed):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    centroid_names = list(centroids.keys())
    centroid_tensor = torch.stack([centroids[k].float() for k in centroid_names], dim=0)
    all_x = torch.cat([visual_embeds.float(), text_embeds.float(), centroid_tensor.float()], dim=0)
    all_x = F.normalize(all_x, dim=-1).numpy()
    emb2 = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30, random_state=seed).fit_transform(all_x)

    n_visual = visual_embeds.shape[0]
    n_text = text_embeds.shape[0]
    visual_xy = emb2[:n_visual]
    text_xy = emb2[n_visual : n_visual + n_text]
    centroid_xy = emb2[n_visual + n_text :]

    torch.save(
        {
            "xy": torch.tensor(emb2),
            "num_visual": n_visual,
            "num_text": n_text,
            "text_token_ids": text_token_ids,
            "centroid_names": centroid_names,
        },
        out_dir / "tsne_coordinates.pt",
    )

    palette = {
        "dead": "#7f7f7f",
        "vit_sink": "#1f77b4",
        "llm_sink": "#001f5b",
        "alive": "#2ca02c",
        "text": "#d62728",
    }

    def plot(labels, title, filename):
        fig, ax = plt.subplots(figsize=(10, 8), dpi=180)
        ax.scatter(text_xy[:, 0], text_xy[:, 1], s=4, c=palette["text"], alpha=0.35, label="text", linewidths=0)
        for label in PRED_NAMES:
            mask = [i for i, x in enumerate(labels) if x == label]
            if mask:
                pts = visual_xy[mask]
                ax.scatter(pts[:, 0], pts[:, 1], s=5, c=palette[label], alpha=0.65, label=label, linewidths=0)
        for i, name in enumerate(centroid_names):
            ax.scatter(
                centroid_xy[i, 0],
                centroid_xy[i, 1],
                marker="*",
                s=260,
                c=palette[name],
                edgecolors="black",
                linewidths=0.8,
                label=f"{name} centroid",
            )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=8, frameon=True)
        fig.tight_layout()
        fig.savefig(out_dir / filename)
        plt.close(fig)

    plot(gt_labels, "Cluster-derived token role assignment", "tsne_gt_roles.png")
    plot(pred_labels, "Predicted token role assignment", "tsne_predictions.png")
    return {
        "num_visual_points": int(n_visual),
        "num_text_points": int(n_text),
        "num_centroids": len(centroid_names),
        "files": ["tsne_coordinates.pt", "tsne_gt_roles.png", "tsne_predictions.png"],
    }


def sample_vocab_embeddings(model, include_ids, max_text_tokens, seed):
    vocab = model.get_input_embeddings().weight.detach().float().cpu()
    rng = random.Random(seed)
    include = sorted({int(x) for x in include_ids if 0 <= int(x) < vocab.shape[0]})
    remaining = [i for i in range(vocab.shape[0]) if i not in set(include)]
    sample_n = max(0, min(max_text_tokens - len(include), len(remaining)))
    sampled = rng.sample(remaining, sample_n) if sample_n else []
    ids = include + sampled
    return vocab[ids], ids
