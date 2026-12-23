# Environment and layout

## Software

Python 3.12.3, CUDA 13.0, one NVIDIA GPU with 48 GB. `requirements.txt` carries the versions
this was run with.

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt

## Vendored model code

Three of the recognition models load their architecture from the authors' own repositories
rather than from a package. Clone them next to each other and point `vendored_sources` at
the directory that holds them.

    third_party/
      TopoFR/       github.com/DanJun6737/TopoFR
      TransFace/    github.com/DanJun6737/TransFace
      Arc2Face/     github.com/foivospar/Arc2Face

## Where the data goes

`configs/default.json` names every path, and the defaults assume this layout. Nothing here
is created by the code; `DATA.md` says where each piece comes from.

    data/
      gallery/
        arcface.npy              gallery features, one file per recognition model
        AdaFace.npy
        TopoFR_R100.npy
        attributes_race.npy      class scores from the attribute classifier, one per attribute
        attributes_gender.npy
      references/
        lfw_arcface.npy          reference features, written by benchmarks.py
        ...
      benchmarks/
        lfw.bin                  the packaged verification sets
        cfp_fp.bin
        agedb_30.bin
      casia/
        train.rec                for threshold calibration
        train.idx
    weights/                     model weights, laid out as DATA.md describes
    third_party/                 the repositories above

Gallery features are one array per model over the same rows, so row `i` is the same image in
every file. The attribute arrays are over those same rows, one column per class.

## File formats

Two files are produced outside this repository and have to match what the code expects.

**The reference list**, passed to `neighbors.py --pairs`. A numpy structured array with one row
per reference and intended class:

    dtype([("bench", "U8"), ("row", "i8"), ("cls", "U8")])

`bench` names the benchmark the reference comes from, `row` is its position in that benchmark's
feature file, and `cls` is the class the construction is asked to produce. A reference is
eligible for a class only when the attribute evaluator does not already assign that class to it.

**The scored rows**, passed to `aggregate.py --scores`, one gzipped JSON object per line. These
are written after the step this repository does not carry: decoding a composed representation
into an image and scoring that image against its reference under a target model.

    {"cls": "White", "construction": "arcface", "decoder": "arc2face",
     "bench": "lfw", "row": 13,
     "attribute_ok": true,
     "score|TransFace-L": 0.41, "score|ViT-KPRPE": 0.38}

`construction` is `projection` for the baseline and the surrogate subset otherwise, written as
in the selection file. `attribute_ok` is the attribute evaluator's decision on the
generated image. One `score|<model>` field is expected for each model named in `held_out`.
`aggregate.py` counts a pair once per class, construction and decoder, so a row repeated across
shards is dropped rather than counted twice.

Generated images are compared at the size the recognition models take, 112 by 112. The
inverse models emit larger images and the decoding step is responsible for bringing them down.
