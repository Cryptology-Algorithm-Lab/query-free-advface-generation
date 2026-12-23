"""Average the selected gallery representations and normalize. Reads a selection written by
neighbors.py and stops at the unit representation an inverse model takes as input.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import torch

from neighbors import GENDER, GENDER_CLASSES, RACE, construction_name, gated_rows


def unit(a, axis=-1):
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def class_basis(gallery, rows, k, device, chunk=262144):
    """Top-k eigenvectors of the second moment over the rows the gate admits."""
    moment = torch.zeros(512, 512, dtype=torch.float64, device=device)
    for start in range(0, len(rows), chunk):
        block = np.asarray(gallery[rows[start:start + chunk]], dtype=np.float32)
        y = torch.from_numpy(block).to(device)
        y /= y.norm(dim=1, keepdim=True).clamp_min(1e-12)
        moment += y.double().T @ y.double()
        del y
    moment /= len(rows)
    values, vectors = torch.linalg.eigh(moment)
    order = torch.argsort(values, descending=True)[:k]
    return vectors[:, order].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--cls", required=True)
    ap.add_argument("--selection", required=True, help="npz written by neighbors.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ell", type=int, default=0, help="0 takes the config value")
    ap.add_argument("--k", type=int, default=0, help="projection baseline; 0 takes the config")
    ap.add_argument("--constructions", default="", help="comma separated, default all")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    ell = args.ell or cfg["neighborhood_size"]
    k = args.k or cfg["projection_dimension"]
    attribute = "gender" if args.cls in GENDER_CLASSES else "race"
    wanted = [a for a in args.constructions.split(",") if a]
    surrogates = cfg["surrogates"]
    subsets = [s for r in range(1, len(surrogates) + 1)
               for s in itertools.combinations(surrogates, r)]

    selection = np.load(args.selection)
    bench, row = selection["pair_bench"], selection["pair_row"]

    reference = np.stack([
        np.load(os.path.join(cfg["reference_features"], f"{b}_arcface.npy"))[r]
        for b, r in zip(bench, row)
    ]).astype(np.float32)
    reference = unit(reference)

    gallery = np.load(cfg["gallery_features"].format(model="arcface"), mmap_mode="r")
    composed = {}

    for subset in subsets:
        name = construction_name(subset)
        if (wanted and name not in wanted) or f"idx|{name}" not in selection.files:
            continue
        index = selection[f"idx|{name}"][:, :ell]
        acc = np.empty((len(index), 512), dtype=np.float32)
        for i, r in enumerate(index):
            acc[i] = np.asarray(gallery[np.sort(r)], dtype=np.float32).mean(0)
        composed[name] = unit(acc)

    if not wanted or "projection" in wanted:
        classes = GENDER if attribute == "gender" else RACE
        rows = gated_rows(cfg["attribute_scores"].format(attribute=attribute),
                          args.cls, classes, cfg["purity_gate"])
        basis = class_basis(gallery, rows, k, args.device)
        composed["projection"] = unit((reference @ basis) @ basis.T)

    np.savez(args.out, pair_bench=bench, pair_row=row,
             **{f"z|{k}": v for k, v in composed.items()})
    print(f"{args.cls}: {len(bench)} references, constructions {sorted(composed)} -> {args.out}")


if __name__ == "__main__":
    main()
