"""Score every gallery image with the attribute classifier that defines the class galleries,
one posterior array per attribute in gallery row order. A different model judges the attribute
of a generated face, so the network that admits a row never scores the outcome. Resumable:
each shard writes a disjoint slice of a preallocated file and is skipped once written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

import records

RACE = ["White", "Black", "Asian", "Indian"]
GENDER = ["Male", "Female"]
WIDTH = {"race": 4, "gender": 2}

LABEL_SHAPES = {"segmentation": (224, 224), "lnm_seg": (5, 2), "landmark": (68, 2),
                "headpose": (3,), "attribute": (40,), "a_g_e": (3,), "visibility": (29,)}


class Classifier:
    def __init__(self, source, weights, device):
        sys.path.insert(0, source)
        from network import FaceXFormer
        from torchvision import transforms
        self.device = torch.device(device)
        self.net = FaceXFormer().to(self.device)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        self.net.load_state_dict(state["state_dict_backbone"])
        self.net.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.no_grad()
    def __call__(self, images):
        x = torch.stack([self.transform(Image.fromarray(i)) for i in images]).to(self.device)
        # The label tensors only route the task inside the network; they are not targets.
        labels = {k: torch.zeros(s).to(self.device) for k, s in LABEL_SHAPES.items()}
        out = self.net(x, labels, torch.tensor([4] * x.shape[0]).to(self.device))
        _, _, _, _, _, gender, race = out[:7]
        return {"gender": gender.softmax(-1).float().cpu().numpy(),
                "race": race.softmax(-1).float().cpu().numpy()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--gallery", required=True, help="directory holding train.rec and train.idx")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    reader = records.RecReader(os.path.join(args.gallery, "train.rec"),
                               records.load_index(os.path.join(args.gallery, "train.idx")))
    n = len(reader)

    out = {}
    for attribute, width in WIDTH.items():
        path = cfg["attribute_scores"].format(attribute=attribute)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            # float32, not float16: the gate sits at four nines and float16 cannot
            # represent it, so a half-precision posterior silently admits the wrong rows.
            np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, width))
        out[attribute] = np.lib.format.open_memmap(path, mode="r+")

    bounds = np.linspace(0, n, args.shards + 1).astype(np.int64)
    start, stop = bounds[args.shard], bounds[args.shard + 1]
    print(f"{n} gallery rows, shard {args.shard} covers {start} to {stop}")

    classifier = Classifier(os.path.join(cfg["vendored_sources"], "facexformer"),
                            os.path.join(cfg["weights"], "facexformer", "ckpts", "model.pt"),
                            args.device)
    for at in range(start, stop, args.batch):
        end = min(at + args.batch, stop)
        if out["race"][at:end].any(axis=1).all():
            continue
        posterior = classifier([reader.image(i) for i in range(at, end)])
        for attribute in WIDTH:
            out[attribute][at:end] = posterior[attribute]
        if (at - start) % (args.batch * 200) == 0:
            print(f"  {at - start} of {stop - start}", flush=True)

    for f in out.values():
        f.flush()
    print("wrote " + ", ".join(cfg["attribute_scores"].format(attribute=a) for a in WIDTH))


if __name__ == "__main__":
    main()
