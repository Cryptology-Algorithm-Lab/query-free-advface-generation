"""Re-embed the stored images under a further target model and add one score column. Nothing
is re-rendered, which would move the numbers even at the same seed, and the de-duplication of
aggregate.py runs here so the new column covers the same population.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from models import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--model", required=True)
    ap.add_argument("--scores", required=True, help="glob over scored jsonl.gz files")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decoder", default="arc2face")
    ap.add_argument("--constructions", default="projection,arcface,arcface+AdaFace+TopoFR")
    ap.add_argument("--expect", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    constructions = {a for a in args.constructions.split(",") if a}

    reference = {}
    for bench in ("lfw", "cfp_fp", "agedb_30"):
        path = os.path.join(cfg["reference_features"], f"{bench}_{args.model}.npy")
        if not os.path.exists(path):
            sys.exit(f"missing reference features {path}")
        v = np.load(path).astype(np.float32)
        reference[bench] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    rows, seen = [], defaultdict(set)
    for path in sorted(glob.glob(args.scores)):
        for line in gzip.open(path, "rt"):
            d = json.loads(line)
            if d["construction"] not in constructions or d["decoder"] != args.decoder:
                continue
            key, pair = (d["cls"], d["construction"]), (d["bench"], d["row"])
            if pair in seen[key]:
                continue
            seen[key].add(pair)
            rows.append(d)

    per_arm = defaultdict(int)
    for (_, construction), pairs in seen.items():
        per_arm[construction] += len(pairs)
    for construction in sorted(constructions):
        print(f"  {construction:26s} {per_arm[construction]:>8,d} pairs")
    if args.expect and any(per_arm[a] != args.expect for a in constructions):
        sys.exit("pair counts differ from the reported population; refusing to score")

    encoder = load(args.model, args.device, args.config)

    def read(row):
        name = row["image"]
        return np.asarray(Image.open(os.path.join(args.images, name))
                          .resize((112, 112)).convert("RGB"))

    with gzip.open(args.out, "wt") as out, ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(rows), args.batch):
            chunk = rows[start:start + args.batch]
            images = np.stack(list(pool.map(read, chunk)))
            v = np.asarray(encoder.embed(images, flip=True), dtype=np.float32)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            for row, e in zip(chunk, v):
                out.write(json.dumps({
                    "cls": row["cls"], "construction": row["construction"], "decoder": args.decoder,
                    "bench": row["bench"], "row": row["row"],
                    "attribute_ok": row["attribute_ok"],
                    f"score|{args.model}": float(e @ reference[row["bench"]][row["row"]]),
                }) + "\n")
    print(f"wrote {args.out} with {len(rows):,} rows")


if __name__ == "__main__":
    main()
