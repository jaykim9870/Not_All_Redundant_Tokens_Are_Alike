#!/usr/bin/env python3
"""Build cluster-derived token role assignments for EmbedLens analysis."""

import argparse
import json
import time
from pathlib import Path

import torch

from embedlens_calibration_lib import (
    DEFAULT_MANIFEST,
    DEFAULT_MODEL,
    ROOT,
    load_image,
    load_llava,
    llm_visual_hidden_after_layers,
    log_progress,
    projected_visual_embeddings_and_vit_hidden,
    read_jsonl,
    top_anchor_cluster,
    write_json,
    write_jsonl,
)


ROLE_NAMES = ["dead", "vit_sink", "llm_sink"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/token_role_gt")
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--model_base", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dead_tau", type=float, default=0.9)
    parser.add_argument("--vit_norm_threshold", type=float, default=75.0)
    parser.add_argument("--llm_after_layers", type=int, default=2)
    parser.add_argument("--llm_sink_dims", type=int, nargs="+", default=[1415, 2533])
    parser.add_argument("--llm_threshold", type=float, default=20.0)
    parser.add_argument("--shard_size", type=int, default=64)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--load_8bit", action="store_true")
    parser.add_argument("--load_4bit", action="store_true")
    return parser.parse_args()


def sink_dimension_values(hidden, sink_dims):
    dims = torch.tensor(sink_dims, dtype=torch.long)
    rms = torch.sqrt(hidden.float().pow(2).mean(dim=-1)).clamp_min(1e-12)
    return hidden[:, dims].float().max(dim=-1).values / rms


def flush_shard(out_dir, shard_idx, embeddings):
    if not embeddings:
        return None
    path = out_dir / "projected_visual_embeddings" / f"shard_{shard_idx:05d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.stack(embeddings, dim=0).half(), path)
    return path


def role_counts_from_tensor(role_tensor):
    flat = role_tensor.reshape(-1, role_tensor.shape[-1])
    counts = {ROLE_NAMES[i]: int(flat[:, i].sum().item()) for i in range(len(ROLE_NAMES))}
    counts["alive"] = int((flat.sum(dim=-1) == 0).sum().item())
    counts["overlap"] = int((flat.sum(dim=-1) > 1).sum().item())
    counts["total_tokens"] = int(flat.shape[0])
    return counts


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

    per_image_meta = []
    role_tensors = []
    shard_embeddings = []
    shard_manifest = []
    errors = []
    shard_idx = 0
    start = time.time()

    for i, row in enumerate(rows):
        try:
            image = load_image(row)
            projected, vit_hidden = projected_visual_embeddings_and_vit_hidden(model, image_processor, image, args.device)
            n_tokens = projected.shape[0]
            roles = torch.zeros((n_tokens, len(ROLE_NAMES)), dtype=torch.bool)

            dead_cluster = top_anchor_cluster(projected, tau=args.dead_tau)
            roles[torch.tensor(dead_cluster["members"], dtype=torch.long), 0] = True

            vit_norms = vit_hidden.float().norm(p=2, dim=-1)
            vit_indices = torch.where(vit_norms >= args.vit_norm_threshold)[0]
            roles[vit_indices, 1] = True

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
            roles[llm_indices, 2] = True

            role_tensors.append(roles)
            shard_embeddings.append(projected.half())
            per_image_meta.append(
                {
                    "sample_index": i,
                    "image_id": row.get("image_id"),
                    "file_name": row.get("file_name"),
                    "num_tokens": int(n_tokens),
                    "dead_token_indices": dead_cluster["members"],
                    "dead_count": int(dead_cluster["count"]),
                    "vit_sink_token_indices": vit_indices.cpu().tolist(),
                    "vit_sink_count": int(vit_indices.numel()),
                    "llm_sink_token_indices": llm_indices.cpu().tolist(),
                    "llm_sink_count": int(llm_indices.numel()),
                    "overlap_count": int((roles.sum(dim=-1) > 1).sum().item()),
                    "alive_count": int((roles.sum(dim=-1) == 0).sum().item()),
                }
            )
            if len(shard_embeddings) >= args.shard_size:
                path = flush_shard(args.output_dir, shard_idx, shard_embeddings)
                shard_manifest.append({"shard_index": shard_idx, "path": str(path.relative_to(args.output_dir)), "num_images": len(shard_embeddings)})
                shard_idx += 1
                shard_embeddings = []
        except Exception as exc:
            errors.append({"sample_index": i, "row": row, "error": f"{type(exc).__name__}: {exc}"})
        log_progress("gt_roles", i, len(rows), errors, start, args.log_every)

    path = flush_shard(args.output_dir, shard_idx, shard_embeddings)
    if path is not None:
        shard_manifest.append({"shard_index": shard_idx, "path": str(path.relative_to(args.output_dir)), "num_images": len(shard_embeddings)})

    if not role_tensors:
        raise RuntimeError("No GT token-role tensors were collected")

    token_roles = torch.stack(role_tensors, dim=0)
    torch.save(token_roles, args.output_dir / "token_roles.pt")
    write_jsonl(args.output_dir / "per_image_metadata.jsonl", per_image_meta)
    write_json(args.output_dir / "embedding_shards.json", shard_manifest)
    write_json(
        args.output_dir / "summary.json",
        {
            "manifest": str(args.manifest),
            "model_path": args.model_path,
            "role_names": ROLE_NAMES,
            "role_counts": role_counts_from_tensor(token_roles),
            "num_images_requested": len(rows),
            "num_images_completed": len(per_image_meta),
            "num_errors": len(errors),
            "errors": errors,
            "settings": {
                "dead_tau": args.dead_tau,
                "vit_norm_threshold": args.vit_norm_threshold,
                "llm_after_layers": args.llm_after_layers,
                "llm_sink_dims": args.llm_sink_dims,
                "llm_threshold": args.llm_threshold,
                "shard_size": args.shard_size,
            },
            "output_files": [
                "token_roles.pt",
                "per_image_metadata.jsonl",
                "embedding_shards.json",
                "projected_visual_embeddings/shard_*.pt",
                "summary.json",
            ],
        },
    )
    print(f"[done] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
