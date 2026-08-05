#!/usr/bin/env python3
"""Calibrate EmbedLens dead-token candidates from top-1 anchor clusters."""

import argparse
import time
from pathlib import Path

import torch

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
    projected_visual_embeddings,
    read_jsonl,
    top_anchor_cluster,
    top_vocab_for_vectors,
    write_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/calibration/dead")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--load_8bit", action="store_true")
    parser.add_argument("--load_4bit", action="store_true")
    return parser.parse_args()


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
    member_embeddings = []
    errors = []
    start = time.time()
    for i, row in enumerate(rows):
        try:
            image = load_image(row)
            visual = projected_visual_embeddings(model, image_processor, image, args.device)
            cluster = top_anchor_cluster(visual, tau=args.tau)
            centroids.append(cluster["centroid"])
            member_embeddings.append(cluster["member_embeddings"].half())
            per_image.append(
                {
                    "sample_index": i,
                    "image_id": row.get("image_id"),
                    "file_name": row.get("file_name"),
                    "anchor_token_index": cluster["anchor_token_index"],
                    "member_token_indices": cluster["members"],
                    "count": cluster["count"],
                    "fraction": cluster["fraction"],
                }
            )
        except Exception as exc:
            errors.append({"sample_index": i, "row": row, "error": f"{type(exc).__name__}: {exc}"})
        log_progress("dead", i, len(rows), errors, start, args.log_every)

    if not centroids:
        raise RuntimeError("No dead-token centroids were collected")

    dead_centroid = normalized_centroid(centroids)
    cross_stats = cross_similarity_stats(centroids, batch_size=args.batch_size)
    per_image_vocab = top_vocab_for_vectors(model, tokenizer, centroids, args.top_k, args.batch_size, args.device)
    global_vocab = top_vocab_for_vectors(model, tokenizer, [dead_centroid], args.top_k, args.batch_size, args.device)[0]

    torch.save(torch.stack(centroids, dim=0).half(), args.output_dir / "per_image_centroids.pt")
    torch.save(dead_centroid.half(), args.output_dir / "dataset_centroid.pt")
    torch.save(member_embeddings, args.output_dir / "per_image_c0_member_embeddings.pt")
    write_jsonl(args.output_dir / "per_image_metadata.jsonl", per_image)
    write_json(args.output_dir / "cross_similarity.json", cross_stats)
    write_json(
        args.output_dir / "nearest_text_tokens.json",
        {
            "global_dead_token_centroid": global_vocab,
            "per_image_c0_centroids": [
                {**meta, "nearest_text_tokens": vocab} for meta, vocab in zip(per_image, per_image_vocab)
            ],
        },
    )
    write_json(
        args.output_dir / "run_metadata.json",
        {
            "created_at": now_id(),
            "kind": "dead",
            "paper_basis": "Appendix B anchor-based clustering over normalized post-projection visual embeddings; top-1 cluster C0.",
            "manifest": str(args.manifest),
            "model_path": args.model_path,
            "tau": args.tau,
            "top_k": args.top_k,
            "num_images_requested": len(rows),
            "num_images_completed": len(per_image),
            "num_errors": len(errors),
            "errors": errors,
            "output_files": [
                "per_image_centroids.pt",
                "dataset_centroid.pt",
                "per_image_c0_member_embeddings.pt",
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
