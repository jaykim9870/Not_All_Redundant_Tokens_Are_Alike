#!/usr/bin/env python3
"""Calibrate EmbedLens alive-token centroids from non-dead/non-sink tokens."""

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
    llm_visual_hidden_after_layers,
    load_image,
    load_llava,
    log_progress,
    normalized_centroid,
    now_id,
    projected_visual_embeddings_and_vit_hidden,
    read_jsonl,
    top_anchor_cluster,
    top_vocab_for_vectors,
    write_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/calibration/alive")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dead_tau", type=float, default=0.9)
    parser.add_argument("--vit_norm_threshold", type=float, default=75.0)
    parser.add_argument("--llm_after_layers", type=int, default=2)
    parser.add_argument("--llm_sink_dims", type=int, nargs="+", default=[1415, 2533])
    parser.add_argument("--llm_threshold", type=float, default=20.0)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--load_8bit", action="store_true")
    parser.add_argument("--load_4bit", action="store_true")
    return parser.parse_args()


def sink_dimension_values(hidden, sink_dims):
    dims = torch.tensor(sink_dims, dtype=torch.long)
    rms = torch.sqrt(hidden.float().pow(2).mean(dim=-1)).clamp_min(1e-12)
    return hidden[:, dims].float().max(dim=-1).values / rms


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
            n_tokens = projected.shape[0]
            alive_mask = torch.ones(n_tokens, dtype=torch.bool)

            dead_cluster = top_anchor_cluster(projected, tau=args.dead_tau)
            alive_mask[torch.tensor(dead_cluster["members"], dtype=torch.long)] = False

            vit_norms = vit_hidden.float().norm(p=2, dim=-1)
            vit_indices = torch.where(vit_norms >= args.vit_norm_threshold)[0]
            alive_mask[vit_indices] = False

            llm_hidden, _ = llm_visual_hidden_after_layers(
                tokenizer,
                model,
                image_processor,
                image,
                args.device,
                after_layers=args.llm_after_layers,
            )
            llm_values = sink_dimension_values(llm_hidden, args.llm_sink_dims)
            llm_indices = torch.where(llm_values >= args.llm_threshold)[0]
            alive_mask[llm_indices] = False

            alive_indices = torch.where(alive_mask)[0]
            if alive_indices.numel() == 0:
                raise ValueError("No alive tokens remained after excluding dead/ViT-sink/LLM-sink indices")
            centroid = F.normalize(projected[alive_indices].float().mean(dim=0), dim=0).cpu()
            centroids.append(centroid)
            per_image.append(
                {
                    "sample_index": i,
                    "image_id": row.get("image_id"),
                    "file_name": row.get("file_name"),
                    "alive_token_indices": alive_indices.cpu().tolist(),
                    "alive_count": int(alive_indices.numel()),
                    "alive_fraction": float(alive_indices.numel() / max(1, n_tokens)),
                    "dead_count": int(dead_cluster["count"]),
                    "vit_sink_count": int(vit_indices.numel()),
                    "llm_sink_count": int(llm_indices.numel()),
                }
            )
        except Exception as exc:
            errors.append({"sample_index": i, "row": row, "error": f"{type(exc).__name__}: {exc}"})
        log_progress("alive", i, len(rows), errors, start, args.log_every)

    if not centroids:
        raise RuntimeError("No alive-token centroids were collected")

    alive_centroid = normalized_centroid(centroids)
    cross_stats = cross_similarity_stats(centroids, batch_size=args.batch_size)
    global_vocab = top_vocab_for_vectors(model, tokenizer, [alive_centroid], args.top_k, args.batch_size, args.device)[0]

    torch.save(torch.stack(centroids, dim=0).half(), args.output_dir / "per_image_centroids.pt")
    torch.save(alive_centroid.half(), args.output_dir / "dataset_centroid.pt")
    write_jsonl(args.output_dir / "per_image_metadata.jsonl", per_image)
    write_json(args.output_dir / "cross_similarity.json", cross_stats)
    write_json(args.output_dir / "nearest_text_tokens.json", {"alive_centroid": global_vocab})
    write_json(
        args.output_dir / "run_metadata.json",
        {
            "created_at": now_id(),
            "kind": "alive",
            "paper_basis": "Alive tokens are the complement of dead C0, ViT-sink, and LLM-sink token indices; centroids are computed in projected visual-token/input-embedding space.",
            "manifest": str(args.manifest),
            "model_path": args.model_path,
            "dead_tau": args.dead_tau,
            "vit_norm_threshold": args.vit_norm_threshold,
            "llm_after_layers": args.llm_after_layers,
            "llm_sink_dims": args.llm_sink_dims,
            "llm_threshold": args.llm_threshold,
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
