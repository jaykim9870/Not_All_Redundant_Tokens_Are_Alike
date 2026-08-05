#!/usr/bin/env python3
"""Calibrate EmbedLens LLM-sink candidates from sink-dimension values."""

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
    read_jsonl,
    top_vocab_for_vectors,
    write_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/calibration/llm_sink")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--after_layers", type=int, default=2)
    parser.add_argument("--sink_dims", type=int, nargs="+", default=[1415, 2533])
    parser.add_argument("--threshold", type=float, default=20.0)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--load_8bit", action="store_true")
    parser.add_argument("--load_4bit", action="store_true")
    return parser.parse_args()


def sink_dimension_values(hidden, sink_dims):
    dims = torch.tensor(sink_dims, dtype=torch.long)
    rms = torch.sqrt(hidden.float().pow(2).mean(dim=-1)).clamp_min(1e-12)
    sink_max = hidden[:, dims].float().max(dim=-1).values
    return sink_max / rms


def select_llm_sinks(values, threshold):
    selected = torch.where(values >= threshold)[0]
    if selected.numel() == 0:
        raise ValueError(f"No LLM sink tokens selected with sink-dimension threshold {threshold}")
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
            visual_hidden, bos_hidden = llm_visual_hidden_after_layers(
                tokenizer,
                model,
                image_processor,
                image,
                args.device,
                after_layers=args.after_layers,
            )
            values = sink_dimension_values(visual_hidden, args.sink_dims)
            sink_indices = select_llm_sinks(values, args.threshold)
            centroid = F.normalize(visual_hidden[sink_indices].float().mean(dim=0), dim=0).cpu()
            bos_cosine = F.cosine_similarity(
                F.normalize(visual_hidden[sink_indices].float(), dim=-1),
                F.normalize(bos_hidden.float(), dim=0).unsqueeze(0),
                dim=-1,
            )
            centroids.append(centroid)
            per_image.append(
                {
                    "sample_index": i,
                    "image_id": row.get("image_id"),
                    "file_name": row.get("file_name"),
                    "sink_token_indices": sink_indices.cpu().tolist(),
                    "count": int(sink_indices.numel()),
                    "fraction": float(sink_indices.numel() / max(1, visual_hidden.shape[0])),
                    "mean_sink_dimension_value": float(values[sink_indices].mean().item()),
                    "max_sink_dimension_value": float(values[sink_indices].max().item()),
                    "mean_bos_cosine": float(bos_cosine.mean().item()),
                    "max_bos_cosine": float(bos_cosine.max().item()),
                }
            )
        except Exception as exc:
            errors.append({"sample_index": i, "row": row, "error": f"{type(exc).__name__}: {exc}"})
        log_progress("llm_sink", i, len(rows), errors, start, args.log_every)

    if not centroids:
        raise RuntimeError("No LLM-sink centroids were collected")

    llm_sink_centroid = normalized_centroid(centroids)
    cross_stats = cross_similarity_stats(centroids, batch_size=args.batch_size)
    global_vocab = top_vocab_for_vectors(model, tokenizer, [llm_sink_centroid], args.top_k, args.batch_size, args.device)[0]

    torch.save(torch.stack(centroids, dim=0).half(), args.output_dir / "per_image_centroids.pt")
    torch.save(llm_sink_centroid.half(), args.output_dir / "dataset_centroid.pt")
    write_jsonl(args.output_dir / "per_image_metadata.jsonl", per_image)
    write_json(args.output_dir / "cross_similarity.json", cross_stats)
    write_json(args.output_dir / "nearest_text_tokens.json", {"llm_sink_centroid": global_vocab})
    write_json(
        args.output_dir / "run_metadata.json",
        {
            "created_at": now_id(),
            "kind": "llm_sink",
            "paper_basis": "EmbedLens Sec. 4.2 plus See What You Are Told: visual sink tokens selected by max sink-dimension value divided by RMS.",
            "manifest": str(args.manifest),
            "model_path": args.model_path,
            "after_layers": args.after_layers,
            "sink_dims": args.sink_dims,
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
