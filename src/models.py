"""One interface over the five recognition models, each taking RGB uint8 images already
warped to the 112x112 template. Features are normalize(f(x) + f(mirror(x))): without the
mirror term a checkpoint reproduces stored features only to about 0.99.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import sys

import numpy as np
import torch

SPECS = {
    "arcface": {"kind": "onnx", "file": "arc2face/arcface.onnx"},
    "AdaFace": {"kind": "cvlface", "repo": "cvlface_adaface_ir101_webface12m"},
    "ViT-KPRPE": {"kind": "cvlface", "repo": "cvlface_adaface_vit_base_kprpe_webface12m",
                  "landmarks": True},
    "TopoFR_R100": {"kind": "backbone", "source": "TopoFR", "arch": "r100",
                    "file": "fr/TopoFR_R100_ms1mv2_dagger.pt"},
    "TransFace-L": {"kind": "backbone", "source": "TransFace", "arch": "vit_l",
                    "file": "fr/TransFace_L_ms1mv2.pt"},
}


def to_chw(images, bgr):
    a = np.asarray(images)
    if bgr:
        a = a[:, :, :, ::-1]
    return np.ascontiguousarray(((a.astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2))


class Embedder:
    def embed(self, images, flip=True, batch=128):
        out = []
        for start in range(0, len(images), batch):
            chunk = np.asarray(images[start:start + batch])
            v = self.forward(chunk)
            if flip:
                v = v + self.forward(np.ascontiguousarray(chunk[:, :, ::-1, :]))
            out.append(v)
        v = np.concatenate(out).astype(np.float64)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class Onnx(Embedder):
    """Converted to torch for the GPU; the two graphs agree to within float noise."""

    def __init__(self, path, device):
        from onnx2torch import convert
        self.device = torch.device(device)
        self.net = convert(path).eval().to(self.device)

    @torch.inference_mode()
    def forward(self, images):
        x = torch.from_numpy(to_chw(images, bgr=False)).to(self.device)
        return self.net(x).float().cpu().numpy().astype(np.float64)


@contextlib.contextmanager
def _repo(path, packages):
    """Two of these repositories both define a package called `backbones`, so whichever
    loads first would otherwise satisfy the other's import."""
    cwd, saved_path = os.getcwd(), list(sys.path)
    saved = {k: v for k, v in sys.modules.items()
             if any(k == p or k.startswith(p + ".") for p in packages)}
    for k in saved:
        del sys.modules[k]
    try:
        os.chdir(path)
        sys.path.insert(0, path)
        yield
    finally:
        os.chdir(cwd)
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if any(k == p or k.startswith(p + ".") for p in packages):
                del sys.modules[k]
        sys.modules.update(saved)


class CVLFace(Embedder):
    """Carries its own model definition and config. KP-RPE also takes five landmarks, which
    the bundled aligner supplies; the image is template-aligned already."""

    def __init__(self, root, repo, device, landmarks=False,
                 aligner="cvlface_DFA_mobilenet"):
        self.device = torch.device(device)
        self.net = self._load(os.path.join(root, repo), "model").to(self.device)
        self.aligner = (self._load(os.path.join(root, aligner), "aligner").to(self.device)
                        if landmarks else None)

    @staticmethod
    def _load(path, kind):
        import yaml
        from omegaconf import OmegaConf
        with _repo(path, ("models", "aligners")):
            conf = OmegaConf.create(dict(yaml.safe_load(open("pretrained_model/model.yaml"))))
            if kind == "model":
                from models import get_model
                net = get_model(conf)
            else:
                from aligners import get_aligner
                net = get_aligner(conf)
            net.load_state_dict_from_path(os.path.join(path, "pretrained_model", "model.pt"))
        return net.eval()

    @torch.inference_mode()
    def forward(self, images):
        x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(0.5).div_(0.5)
        with torch.autocast("cuda", dtype=torch.float16):
            if self.aligner is None:
                f = self.net(x)
            else:
                _, points, *_ = self.aligner(x)
                f = self.net(x, points.reshape(x.shape[0], 5, 2).to(x.dtype))
        return f.float().cpu().numpy().astype(np.float64)


class Backbone(Embedder):
    """A plain module over a 112x112 tensor in [-1, 1], from a vendored repository."""

    def __init__(self, sources, weights, source, arch, file, device):
        with _repo(os.path.join(sources, source), ("backbones",)):
            get_model = importlib.import_module("backbones").get_model
            state = torch.load(os.path.join(weights, file), map_location="cpu",
                               weights_only=False)
            # One builds a head sized by num_classes; the checkpoint carries it, so its
            # shape is the value.
            extra = {}
            head = state.get("weight")
            if isinstance(head, torch.Tensor) and head.ndim == 2:
                extra["num_classes"] = int(head.shape[0])
            try:
                net = get_model(arch, fp16=False, **extra)
            except TypeError:
                net = get_model(arch, fp16=False)
            net.load_state_dict(state, strict=False)
        self.device = torch.device(device)
        self.net = net.eval().to(self.device)

    @torch.inference_mode()
    def forward(self, images):
        x = torch.from_numpy(to_chw(images, bgr=False)).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            # One forward defaults to a training phase that returns logits too.
            try:
                f = self.net(x, phase="infer")
            except TypeError:
                f = self.net(x)
        if isinstance(f, (tuple, list)):
            candidates = [t for t in f if t.ndim == 2 and t.shape[1] == 512]
            if len(candidates) != 1:
                raise RuntimeError("cannot tell which output is the embedding")
            f = candidates[0]
        return f.float().cpu().numpy().astype(np.float64)


def load(name, device="cuda:0", config="configs/default.json"):
    cfg = json.load(open(config, encoding="utf-8"))
    spec = SPECS[name]
    weights, sources = cfg["weights"], cfg["vendored_sources"]
    if spec["kind"] == "onnx":
        return Onnx(os.path.join(weights, spec["file"]), device)
    if spec["kind"] == "cvlface":
        return CVLFace(os.path.join(weights, "cvlface"), spec["repo"], device,
                       spec.get("landmarks", False))
    return Backbone(sources, weights, spec["source"], spec["arch"], spec["file"], device)
