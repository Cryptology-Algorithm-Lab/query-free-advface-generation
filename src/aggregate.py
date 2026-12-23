"""Collapse scored rows into the attack success rate, the conjunction of the intended
attribute and acceptance as the reference identity at a calibrated threshold. Both factors are
written beside the rate, because a construction can trade one against the other. Row counts
are asserted rather than trusted.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

CLASSES = ["Male", "Female", "White", "Black", "Asian"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--scores", required=True, help="glob over scored jsonl.gz files")
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=0, help="rows per construction, 0 to skip the check")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    targets = cfg["held_out"]
    rates = [f"{r:g}" for r in cfg["operating_points"]]
    threshold = json.load(open(args.thresholds, encoding="utf-8"))["thresholds"]

    files = sorted(glob.glob(args.scores))
    if not files:
        sys.exit(f"no files match {args.scores}")

    rows = defaultdict(lambda: {"attribute": [], **{t: [] for t in targets}})
    seen = defaultdict(set)
    duplicates = 0
    for path in files:
        for line in gzip.open(path, "rt"):
            r = json.loads(line)
            key = (r["cls"], r["construction"], r["decoder"])
            identifier = (r["bench"], r["row"])
            if identifier in seen[key]:
                duplicates += 1
                continue
            seen[key].add(identifier)
            rows[key]["attribute"].append(bool(r["attribute_ok"]))
            for t in targets:
                rows[key][t].append(float(r[f"score|{t}"]))
    if duplicates:
        print(f"skipped {duplicates} repeated rows")

    cells, short = {}, []
    for (cls, construction, decoder), value in sorted(rows.items()):
        attribute = np.array(value["attribute"], dtype=bool)
        cell = {"n": int(attribute.size), "attribute": float(attribute.mean())}
        for t in targets:
            score = np.array(value[t], dtype=float)
            for rate in rates:
                above = score > threshold[t][rate]["mean"]
                cell[f"identity|{t}|{rate}"] = float(above.mean())
                cell[f"asr|{t}|{rate}"] = float((attribute & above).mean())
        cells[f"{cls}|{construction}|{decoder}"] = cell

    if args.expect:
        for construction in sorted({k[1] for k in rows}):
            for decoder in sorted({k[2] for k in rows}):
                total = sum(cells[f"{c}|{construction}|{decoder}"]["n"]
                            for c in CLASSES if f"{c}|{construction}|{decoder}" in cells)
                if total != args.expect:
                    short.append(f"{decoder}/{construction}: {total} rows, expected {args.expect}")

    json.dump(cells, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {args.out} with {len(cells)} cells")
    if short:
        print("\n".join(short))
        sys.exit(1)


if __name__ == "__main__":
    main()
