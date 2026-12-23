"""Verification thresholds at low false match rate. The benchmark bins cannot reach them: LFW
carries 3,000 impostor pairs, so 1e-5 rests on a fraction of one pair. This scores every
cross-identity pair over one image per identity of CASIA-WebFace, which keeps the pairs
independent and is outside the MS1M lineage several of these models are trained on.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import records
from models import load

RATES = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]


def sample_images(labels, per_identity, seed):
    """Up to per_identity images of each identity, so repetitions can differ."""
    rng = np.random.default_rng(seed)
    identities = np.unique(labels)
    order = np.argsort(labels, kind="stable")
    bounds = np.append(np.searchsorted(labels[order], identities), len(order))
    rows, owner = [], []
    for j in range(len(identities)):
        segment = order[bounds[j]:bounds[j + 1]]
        take = (segment if len(segment) <= per_identity
                else rng.choice(segment, per_identity, replace=False))
        rows.append(np.sort(take))
        owner.append(np.full(len(take), j))
    return np.concatenate(rows), np.concatenate(owner), len(identities)


def embed(model, reader, rows, device, batch):
    encoder = load(model, device)
    out = np.empty((len(rows), 512), dtype=np.float32)
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        images = np.stack([reader.image(int(r)) for r in chunk])
        v = np.asarray(encoder.embed(images, flip=True), dtype=np.float32)
        out[start:start + len(chunk)] = v / np.maximum(
            np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    del encoder
    torch.cuda.empty_cache()
    return out


def thresholds(embeddings, owner, n_identities, n_draw, repetitions, device, seed):
    by_identity = [np.flatnonzero(owner == j) for j in range(n_identities)]
    n_pairs = n_draw * (n_draw - 1) // 2
    rank = {r: max(1, int(round(r * n_pairs))) for r in RATES}
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(embeddings).to(device)
    upper = torch.triu_indices(n_draw, n_draw, offset=1, device=device)
    seen = {r: [] for r in RATES}
    for _ in range(repetitions):
        chosen = rng.choice(n_identities, n_draw, replace=False)
        rows = np.array([by_identity[j][rng.integers(len(by_identity[j]))] for j in chosen])
        v = x[torch.from_numpy(rows).to(device)]
        similarity = (v @ v.T)[upper[0], upper[1]]
        top = torch.topk(similarity, max(rank.values())).values
        for r in RATES:
            seen[r].append(float(top[rank[r] - 1]))
        del v, similarity, top
    return {f"{r:g}": {"mean": float(np.mean(seen[r])), "sd": float(np.std(seen[r])),
                       "lo": float(np.quantile(seen[r], 0.025)),
                       "hi": float(np.quantile(seen[r], 0.975))} for r in RATES}, n_pairs, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--models", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-identity", type=int, default=10)
    ap.add_argument("--identities", type=int, default=0,
                    help="identities drawn per repetition; 0 uses all of them")
    ap.add_argument("--repetitions", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    models = [m for m in args.models.split(",") if m] or cfg["surrogates"] + cfg["held_out"]
    root = cfg["calibration_set"]

    reader = records.RecReader(os.path.join(root, "train.rec"),
                               records.load_index(os.path.join(root, "train.idx")))
    labels = records.labels(root)
    rows, owner, n_identities = sample_images(labels, args.per_identity, args.seed)
    n_draw = args.identities or n_identities
    print(f"{len(labels)} images, {n_identities} identities, "
          f"{n_draw} drawn per repetition")

    table = {}
    for model in models:
        embeddings = embed(model, reader, rows, args.device, args.batch)
        table[model], n_pairs, rank = thresholds(
            embeddings, owner, n_identities, n_draw, args.repetitions,
            args.device, args.seed + 1)
        print(f"  {model:14s} " + "  ".join(
            f"{r:g}:{table[model][f'{r:g}']['mean']:.4f}" for r in RATES))

    json.dump({"protocol": {"pairs_per_repetition": n_pairs, "rank_per_rate": rank,
                            "identities": n_identities, "images": len(rows),
                            "repetitions": args.repetitions},
               "thresholds": table},
              open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
