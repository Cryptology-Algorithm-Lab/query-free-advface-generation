"""Select the l gallery images nearest each reference, inside one gated class gallery. One
surrogate ranks by cosine, several by the mean of their percentile ranks. Percentiles are
resolved exactly in the upper tail: the gallery sits in a narrow cosine range, so a binned
CDF puts thousands of members in the bin straddling the top-l boundary.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import torch

GENDER_CLASSES = {"Male", "Female"}
RACE = ["White", "Black", "Asian", "Indian"]
GENDER = ["Male", "Female"]


def construction_name(subset):
    return "+".join(m.replace("TopoFR_R100", "TopoFR") for m in subset)


def gated_rows(attribute_scores, cls, classes, tau, block=1_000_000):
    """Rows whose argmax is this class and whose confidence exceeds the gate."""
    scores = np.load(attribute_scores, mmap_mode="r")
    column = classes.index(cls)
    keep = []
    for start in range(0, scores.shape[0], block):
        a = np.asarray(scores[start:start + block], dtype=np.float32)
        hit = (a.argmax(1) == column) & (a.max(1) > tau)
        keep.append(start + np.flatnonzero(hit))
    return np.concatenate(keep)


def upper_tails(reference, gallery_rows, features, k, chunk, device):
    """Exact top-k gallery rows and cosines per reference, one surrogate at a time."""
    n = next(iter(reference.values())).shape[0]
    value = {m: torch.full((n, k), -2.0, device=device) for m in reference}
    index = {m: torch.zeros(n, k, dtype=torch.int32, device=device) for m in reference}
    for start in range(0, len(gallery_rows), chunk):
        rows = gallery_rows[start:start + chunk]
        ids = torch.from_numpy(rows.astype(np.int32)).to(device)
        for m, x in reference.items():
            y = torch.from_numpy(np.asarray(features[m][rows], dtype=np.float32)).to(device)
            y /= y.norm(dim=1, keepdim=True).clamp_min(1e-12)
            merged, order = torch.cat([value[m], x @ y.T], 1).topk(k, dim=1)
            index[m] = torch.where(order < k,
                                   index[m].gather(1, order.clamp(max=k - 1)),
                                   ids[(order - k).clamp(min=0)])
            value[m] = merged
            del y, merged, order
    return index, value


def consensus(index, subset, k, n_gallery, ell, device):
    """Mean percentile rank over a subset, on the union of their tails."""
    batch = index[subset[0]].shape[0]
    rank = 1.0 - torch.arange(k, device=device, dtype=torch.float32) / (n_gallery - 1)
    floor = 1.0 - k / (n_gallery - 1)
    candidate = torch.cat([index[m] for m in subset], 1)
    total = torch.zeros_like(candidate, dtype=torch.float32)
    for m in subset:
        ordered, order = torch.sort(index[m], dim=1)
        position = torch.searchsorted(ordered, candidate).clamp(max=k - 1)
        present = ordered.gather(1, position) == candidate
        total += torch.where(present,
                             rank.expand(batch, -1).gather(1, order.gather(1, position)),
                             torch.full_like(total, floor))
    total /= len(subset)
    value, order = total.topk(min(ell * 4, total.shape[1]), dim=1)
    return candidate.gather(1, order).cpu().numpy(), value.cpu().numpy(), floor


def deduplicate(ids, values, ell):
    """Members in two tails appear twice; keep the first, which scores highest."""
    out_i = np.zeros((len(ids), ell), dtype=np.int32)
    out_v = np.zeros((len(ids), ell), dtype=np.float32)
    for r, (row_i, row_v) in enumerate(zip(ids, values)):
        _, keep = np.unique(row_i, return_index=True)
        keep.sort()
        if len(keep) < ell:
            raise RuntimeError("tail too small: raise --topk")
        out_i[r], out_v[r] = row_i[keep[:ell]], row_v[keep[:ell]]
    return out_i, out_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--cls", required=True)
    ap.add_argument("--pairs", required=True, help="reference list, fields bench and row")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ell", type=int, default=0, help="0 takes the config value")
    ap.add_argument("--topk", type=int, default=65536)
    ap.add_argument("--tail-fraction", type=int, default=128)
    ap.add_argument("--gallery-chunk", type=int, default=131072)
    ap.add_argument("--reference-tile", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    ell = args.ell or cfg["neighborhood_size"]
    device = torch.device(args.device)
    surrogates = cfg["surrogates"]
    subsets = [s for r in range(1, len(surrogates) + 1)
               for s in itertools.combinations(surrogates, r)]
    attribute = "gender" if args.cls in GENDER_CLASSES else "race"
    classes = GENDER if attribute == "gender" else RACE

    pairs = np.load(args.pairs)
    pairs = pairs[pairs["cls"] == args.cls]
    bench, row = pairs["bench"], pairs["row"]

    reference = {}
    for m in surrogates:
        per_bench = {b: np.load(os.path.join(cfg["reference_features"], f"{b}_{m}.npy"))
                     for b in np.unique(bench)}
        v = np.stack([per_bench[b][r] for b, r in zip(bench, row)]).astype(np.float32)
        reference[m] = torch.from_numpy(
            v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))

    rows = gated_rows(cfg["attribute_scores"].format(attribute=attribute),
                      args.cls, classes, cfg["purity_gate"])
    n_gallery = len(rows)
    # The out-of-tail ceiling is 1 - k/G, so k scales with the gallery.
    k = min(max(args.topk, n_gallery // args.tail_fraction), n_gallery)
    features = {m: np.load(cfg["gallery_features"].format(model=m), mmap_mode="r")
                for m in surrogates}
    print(f"{args.cls}: {len(pairs)} references, {n_gallery} gallery, k={k}")

    selected = {construction_name(s): np.zeros((len(pairs), ell), dtype=np.int32)
                for s in subsets}
    for start in range(0, len(pairs), args.reference_tile):
        stop = min(start + args.reference_tile, len(pairs))
        tile = {m: reference[m][start:stop].to(device) for m in surrogates}
        index, value = upper_tails(tile, rows, features, k, args.gallery_chunk, device)
        for subset in subsets:
            ids, values, floor = consensus(index, subset, k, n_gallery, ell, device)
            ids, values = deduplicate(ids, values, ell)
            if values[:, -1].min() <= floor:
                raise RuntimeError("selection reaches the out-of-tail floor")
            selected[construction_name(subset)][start:stop] = ids
        del index, value
        torch.cuda.empty_cache()

    np.savez(args.out, pair_bench=bench, pair_row=row,
             **{f"idx|{k}": v for k, v in selected.items()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
