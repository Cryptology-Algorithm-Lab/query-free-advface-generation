"""Verification accuracy on LFW, CFP-FP and AgeDB-30, ten-fold cross-validated, with the true
match rate beside it because accuracy saturates. Writes the flip-averaged normalized features
per benchmark and model, in the order of the packaged set, so later stages need no encoder.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import records
from models import load

SETS = {"lfw": "lfw.bin", "cfp_fp": "cfp_fp.bin", "agedb_30": "agedb_30.bin"}


def kfold_accuracy(scores, same, folds=10):
    parts = np.array_split(np.arange(len(scores)), folds)
    grid = np.arange(-1.0, 1.0, 0.001)
    accuracies = []
    for k in range(folds):
        test = parts[k]
        train = np.concatenate([parts[j] for j in range(folds) if j != k])
        best = grid[int(np.argmax([((scores[train] > t) == same[train]).mean()
                                   for t in grid]))]
        accuracies.append(float(((scores[test] > best) == same[test]).mean()))
    return float(np.mean(accuracies)), float(np.std(accuracies))


def true_match_rate(scores, same, rate):
    impostor = np.sort(scores[~same])[::-1]
    k = max(1, int(round(rate * len(impostor))))
    return float((scores[same] > impostor[k - 1]).mean()), float(impostor[k - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--models", default="")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--features", required=True, help="where to write the features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    models = [m for m in args.models.split(",") if m] or cfg["surrogates"] + cfg["held_out"]
    os.makedirs(args.features, exist_ok=True)

    data = {}
    for name in args.sets.split(","):
        raw, same = records.load_verification_set(
            os.path.join(cfg["verification_sets"], SETS[name]))
        data[name] = (np.stack([records.decode_image(x) for x in raw]), same)
        print(f"{name}: {len(same)} pairs, {int(same.sum())} genuine")

    report = {}
    for model in models:
        encoder = load(model, args.device, args.config)
        for name in args.sets.split(","):
            images, same = data[name]
            features = encoder.embed(images, flip=True, batch=args.batch).astype(np.float32)
            np.save(os.path.join(args.features, f"{name}_{model}.npy"), features)
            score = (features[0::2] * features[1::2]).sum(1).astype(np.float64)
            accuracy, deviation = kfold_accuracy(score, same)
            tmr3, _ = true_match_rate(score, same, 1e-3)
            tmr4, threshold = true_match_rate(score, same, 1e-4)
            report.setdefault(model, {})[name] = {
                "accuracy": accuracy, "deviation": deviation,
                "tmr_at_1e-3": tmr3, "tmr_at_1e-4": tmr4, "threshold_at_1e-4": threshold,
                "genuine_mean": float(score[same].mean()),
                "impostor_mean": float(score[~same].mean()),
                "pairs": int(len(same))}
            print(f"  {model:14s}{name:10s}{100 * accuracy:8.2f}  tmr@1e-4 {tmr4:.4f}")
        del encoder
        torch.cuda.empty_cache()

    json.dump(report, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {args.out}, features in {args.features}")


if __name__ == "__main__":
    main()
