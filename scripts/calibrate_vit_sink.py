#!/usr/bin/env python3
"""Calibrate EmbedLens ViT-sink candidates from CLIP final-layer norms."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from embedlens_calibration_lib import (
    DEFAULT_MANIFEST,
    DEFAULT_MODEL,
    ROOT,
    cross_similarity_stats,
    load_image,
    load_llava,
    log_progress,
    normalized_centroid,
    now_id,
    projected_visual_embeddings_and_vit_hidden,
    read_jsonl,
    top_vocab_for_vectors,
    write_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/calibration/vit_sink")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--norm_p", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=75.0)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--load_8bit", action="store_true")
    parser.add_argument("--load_4bit", action="store_true")
    return parser.parse_args()


def select_vit_sinks(norms, threshold):
    selected = torch.where(norms >= threshold)[0]
    if selected.numel() == 0:
        raise ValueError(f"No ViT sink tokens selected with L2 norm threshold {threshold}")
    return selected


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.manifest, args.limit)
    tokenizer, model, image_processor, _ = load_llava(
        args.model_path,
        args.model_base,
        args.device,
        args.load_8bit,
        args.load_4bit,
    )

    per_image = []
    centroids = []
    errors = []
    start = time.time()
    for i, row in enumerate(rows):
        try:
            image = load_image(row)
            projected, vit_hidden = projected_visual_embeddings_and_vit_hidden(model, image_processor, image, args.device)
            norms = vit_hidden.float().norm(p=args.norm_p, dim=-1)
            sink_indices = select_vit_sinks(norms, args.threshold)
            centroid = F.normalize(projected[sink_indices].float().mean(dim=0), dim=0).cpu()
            centroids.append(centroid)
            per_image.append(
                {
                    "sample_index": i,
                    "image_id": row.get("image_id"),
                    "file_name": row.get("file_name"),
                    "sink_token_indices": sink_indices.cpu().tolist(),
                    "count": int(sink_indices.numel()),
                    "fraction": float(sink_indices.numel() / max(1, projected.shape[0])),
                    "mean_vit_norm": float(norms[sink_indices].mean().item()),
                    "max_vit_norm": float(norms[sink_indices].max().item()),
                }
            )
        except Exception as exc:
            errors.append({"sample_index": i, "row": row, "error": f"{type(exc).__name__}: {exc}"})
        log_progress("vit_sink", i, len(rows), errors, start, args.log_every)

    if not centroids:
        raise RuntimeError("No ViT-sink centroids were collected")

    vit_sink_centroid = normalized_centroid(centroids)
    cross_stats = cross_similarity_stats(centroids, batch_size=args.batch_size)
    global_vocab = top_vocab_for_vectors(model, tokenizer, [vit_sink_centroid], args.top_k, args.batch_size, args.device)[0]

    torch.save(torch.stack(centroids, dim=0).half(), args.output_dir / "per_image_centroids.pt")
    torch.save(vit_sink_centroid.half(), args.output_dir / "dataset_centroid.pt")
    write_jsonl(args.output_dir / "per_image_metadata.jsonl", per_image)
    write_json(args.output_dir / "cross_similarity.json", cross_stats)
    write_json(args.output_dir / "nearest_text_tokens.json", {"vit_sink_centroid": global_vocab})
    write_json(
        args.output_dir / "run_metadata.json",
        {
            "created_at": now_id(),
            "kind": "vit_sink",
            "paper_basis": "Sec. 4.1 ViT sinks from CLIP final-layer hidden-state L2 norm exceeding tau=75.",
            "manifest": str(args.manifest),
            "model_path": args.model_path,
            "norm_p": args.norm_p,
            "threshold": args.threshold,
            "top_k": args.top_k,
            "num_images_requested": len(rows),
            "num_images_completed": len(per_image),
            "num_errors": len(errors),
            "errors": errors,
            "output_files": [
                "per_image_centroids.pt",
                "dataset_centroid.pt",
                "per_image_metadata.jsonl",
                "cross_similarity.json",
                "nearest_text_tokens.json",
                "run_metadata.json",
            ],
        },
    )
    print(f"[done] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
