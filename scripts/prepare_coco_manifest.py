#!/usr/bin/env python3
"""Prepare COCO manifests for reproducing EmbedLens cluster/id discovery.

The paper states that the clustering observations are derived from 10K COCO
samples and that semantic label-token matching uses MS COCO 2017 annotations.
This script makes those inputs explicit and deterministic.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def image_path(coco_root: Path, split: str, file_name: str) -> Path:
    return coco_root / "images" / split / file_name


def build_image_rows(coco_root: Path, split: str):
    ann_path = coco_root / "annotations" / f"instances_{split}.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing COCO annotation file: {ann_path}")
    data = load_json(ann_path)
    rows = []
    for image in data["images"]:
        path = image_path(coco_root, split, image["file_name"])
        rows.append(
            {
                "image_id": image["id"],
                "file_name": image["file_name"],
                "split": split,
                "image_path": str(path),
                "width": image.get("width"),
                "height": image.get("height"),
            }
        )
    return rows, data


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_coco10k(coco_root: Path, out_dir: Path, seed: int, count: int, source_split: str):
    rows, _ = build_image_rows(coco_root, source_split)
    existing = [row for row in rows if Path(row["image_path"]).exists()]
    if len(existing) < count:
        raise RuntimeError(
            f"Need {count} existing images from {source_split}, found {len(existing)}. "
            "Download/extract train2017 for a paper-scale 10K calibration set."
        )
    rng = random.Random(seed)
    selected = rng.sample(existing, count)
    selected.sort(key=lambda x: x["image_id"])
    out_path = out_dir / f"coco2017_{source_split}_seed{seed}_{count}.jsonl"
    write_jsonl(out_path, selected)
    return out_path, len(selected)


def make_semantic_grounding(coco_root: Path, out_dir: Path, split: str):
    rows, data = build_image_rows(coco_root, split)
    categories = {cat["id"]: cat["name"] for cat in data["categories"]}
    anns_by_image = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(
            {
                "annotation_id": ann["id"],
                "category_id": ann["category_id"],
                "category": categories.get(ann["category_id"], str(ann["category_id"])),
                "bbox": ann["bbox"],
                "area": ann.get("area"),
                "iscrowd": ann.get("iscrowd", 0),
            }
        )
    manifest = []
    for row in rows:
        anns = anns_by_image.get(row["image_id"], [])
        if not anns:
            continue
        item = dict(row)
        item["annotations"] = anns
        item["categories"] = sorted({ann["category"] for ann in anns})
        manifest.append(item)
    out_path = out_dir / f"coco2017_{split}_semantic_grounding.jsonl"
    write_jsonl(out_path, manifest)
    return out_path, len(manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco_root", type=Path, required=True, help="Path to an extracted COCO 2017 directory")
    parser.add_argument("--out_dir", type=Path, default=Path("data/coco2017/manifests"))
    parser.add_argument("--seed", type=int, default=260300510)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--cluster_split", default="train2017")
    parser.add_argument("--semantic_split", default="val2017")
    args = parser.parse_args()

    coco_root = Path(args.coco_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cluster_path, cluster_n = make_coco10k(
        coco_root=coco_root,
        out_dir=out_dir,
        seed=args.seed,
        count=args.count,
        source_split=args.cluster_split,
    )
    semantic_path, semantic_n = make_semantic_grounding(
        coco_root=coco_root,
        out_dir=out_dir,
        split=args.semantic_split,
    )

    summary = {
        "paper": "arXiv:2603.00510",
        "cluster_observation_source": "10K samples from COCO dataset",
        "semantic_identification_source": "MS COCO 2017 annotated object labels",
        "cluster_manifest": str(cluster_path),
        "cluster_rows": cluster_n,
        "cluster_seed": args.seed,
        "semantic_manifest": str(semantic_path),
        "semantic_rows": semantic_n,
        "note": "The paper does not publish exact 10K image ids; this manifest is a deterministic COCO-2017 train sample.",
    }
    summary_path = out_dir / "embedlens_coco_manifest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    local_ready = out_dir / "coco2017_embedlens.ready"
    local_ready.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    ready = coco_root / "../manifests/coco2017_embedlens.ready"
    try:
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    except PermissionError as exc:
        print(f"warning: could not write shared ready marker {ready}: {exc}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
