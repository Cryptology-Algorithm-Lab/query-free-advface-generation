"""A smoke test, not a result. Builds a small random gallery and a few random references,
gates, selects, composes, and asserts the properties the real run depends on. It says the
stages fit together and the rules behave as described; it says nothing about attack success.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")

GALLERY = 20000
REFERENCES = 8
ELL = 64
SURROGATES = ["arcface", "AdaFace", "TopoFR_R100"]


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def build(root, rng):
    """A gallery whose classes are separable, so the gate keeps a definite subset."""
    os.makedirs(os.path.join(root, "gallery"), exist_ok=True)
    os.makedirs(os.path.join(root, "references"), exist_ok=True)

    centre = unit(rng.normal(size=(4, 512)))
    member = rng.integers(0, 4, size=GALLERY)
    base = unit(centre[member] + 0.35 * rng.normal(size=(GALLERY, 512)))
    for model in SURROGATES:
        # Each model sees the same gallery through a different small rotation, which is
        # what makes the orderings agree without being identical.
        noise = 0.12 if model != "arcface" else 0.0
        np.save(os.path.join(root, "gallery", f"{model}.npy"),
                unit(base + noise * rng.normal(size=base.shape)).astype(np.float32))

    posterior = np.full((GALLERY, 4), 1e-6, dtype=np.float32)
    posterior[np.arange(GALLERY), member] = 1.0 - 3e-6
    np.save(os.path.join(root, "gallery", "attributes_race.npy"), posterior)

    rows = rng.integers(0, 1000, size=REFERENCES)
    for model in SURROGATES:
        features = unit(rng.normal(size=(1000, 512))).astype(np.float32)
        np.save(os.path.join(root, "references", f"lfw_{model}.npy"), features)
    pairs = np.array([("lfw", int(r), "White") for r in rows],
                     dtype=[("bench", "U8"), ("row", "i8"), ("cls", "U8")])
    np.save(os.path.join(root, "pairs.npy"), pairs)

    config = {
        "gallery_features": os.path.join(root, "gallery", "{model}.npy"),
        "attribute_scores": os.path.join(root, "gallery", "attributes_{attribute}.npy"),
        "reference_features": os.path.join(root, "references"),
        "purity_gate": 0.99,
        "neighborhood_size": ELL,
        "projection_dimension": 8,
        "surrogates": SURROGATES,
        "held_out": [],
    }
    path = os.path.join(root, "config.json")
    json.dump(config, open(path, "w"), indent=1)
    return path


def run(script, *args):
    result = subprocess.run([sys.executable, os.path.join(SRC, script), *args],
                            capture_output=True, text=True)
    if result.returncode:
        sys.exit(result.stdout + result.stderr)
    return result.stdout


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as root:
        config = build(root, rng)
        near = os.path.join(root, "near.npz")
        composed = os.path.join(root, "z.npz")

        print(run("neighbors.py", "--config", config, "--cls", "White",
                  "--pairs", os.path.join(root, "pairs.npy"), "--out", near,
                  "--ell", str(ELL), "--topk", "2048", "--device", "cpu").strip())
        print(run("compose.py", "--config", config, "--cls", "White",
                  "--selection", near, "--out", composed, "--ell", str(ELL),
                  "--constructions", "arcface,arcface+AdaFace+TopoFR", "--device", "cpu").strip())

        selection, z = np.load(near), np.load(composed)
        single = selection["idx|arcface"]
        assert single.shape == (REFERENCES, ELL), single.shape
        assert all(len(set(row.tolist())) == ELL for row in single), "selection repeats a row"

        gallery = np.load(os.path.join(root, "gallery", "arcface.npy"))
        posterior = np.load(os.path.join(root, "gallery", "attributes_race.npy"))
        assert (posterior[single.ravel()].argmax(1) == 0).all(), "gate admitted another class"

        for name in ("arcface", "arcface+AdaFace+TopoFR"):
            v = z[f"z|{name}"]
            assert v.shape == (REFERENCES, 512), v.shape
            assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5), "not unit norm"

        mean = unit(gallery[single].mean(1))
        assert np.allclose(mean, z["z|arcface"], atol=1e-5), "composition is not the mean"

        overlap = np.mean([len(set(a) & set(b)) / ELL for a, b in
                           zip(single, selection["idx|arcface+AdaFace+TopoFR"])])
        print(f"single and three-surrogate selections overlap {overlap:.2f}")
        assert 0.0 < overlap < 1.0, "consensus either changed nothing or everything"

    print("ok")


if __name__ == "__main__":
    main()
