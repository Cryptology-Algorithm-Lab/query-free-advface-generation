<div align="center">

<h1>Query-Free Adversarial Face Generation<br>via Reference-Conditioned Composition</h1>

**[Chanwoo Hwang](https://chan-woo-h.github.io/)** · **[Seunghun Paik](https://sites.google.com/view/seunghunpaik/home)** · **Changjin Kim** · **[Jae Hong Seo](https://sites.google.com/site/jhsbhs/home)**<sup>\*</sup>

Department of Mathematics & Research Institute for Natural Sciences, Hanyang University
<br>[Cryptology & Algorithm Lab](https://cryptology-algorithm-lab.github.io/)
<br><sup>\*</sup>Corresponding author

[![ICLR 2027](https://img.shields.io/badge/ICLR_2027-Accepted-4b44ce?style=flat-square)](https://openreview.net/forum?id=R6MMnCCP8T)
[![Project Page](https://img.shields.io/badge/Project-Page-1a73e8?style=flat-square)](https://cryptology-algorithm-lab.github.io/query-free-advface-generation/)
[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-8c1b13?style=flat-square)](https://openreview.net/forum?id=R6MMnCCP8T)
[![arXiv](https://img.shields.io/badge/arXiv-2612.38662-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.38662)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

<img src="figures/teaser.png" width="100%" alt="Five reference photographs above, and below each the face generated for the attribute named above the column">

*Top: reference photographs.<br>Bottom: faces generated to match each person and the column's attribute.*

</div>

<br>

## News

- **Dec 2026** &nbsp; The paper is on [arXiv](https://arxiv.org/abs/2612.38662).
- **Dec 2026** &nbsp; The paper is accepted to ICLR 2027.

## TL;DR

Face recognition models encode race and gender alongside identity, though verification never uses them.\
We set out to find whether this leftover information is a security weakness, and report that it is.

- **The weakness.** An attacker who never queries the target system can generate a face that the
  system accepts as a chosen person, while an attribute classifier assigns it a race or gender the
  attacker picked.
- **The construction.** Average the gallery representations of the chosen class that lie nearest
  the victim's reference, and decode the result into an image.
- **The evidence.** We confirm the attack against both open-source recognition models and
  commercial face verification services, at default and strict operating points.

> [!IMPORTANT]
> **Why we release this.**
> This work began as an effort to locate a weakness in face recognition and report it, not to
> build a tool for misuse.
> Our evaluation used only public benchmark images and research datasets, attacked no deployed
> system, and involved no person outside those datasets.
> The findings were shared with the commercial providers we evaluated before this release.
> We release this code so that the weakness can be reproduced, measured on other models, and
> addressed by those who build and deploy face recognition.
>
> This repository covers the open-source evaluation only. It contains no code for querying
> commercial services, and it redistributes no dataset, gallery, or model weight.

## Threat model

The attacker is given one reference photograph of a victim and picks a race or gender class.
The goal is a face that the target system verifies as the victim and that an attribute classifier
assigns to the chosen class. The attacker holds open-source surrogate models and an inverse model,
but never accesses or queries the target.

<p align="center">
  <img src="figures/overview.png" width="62%" alt="Threat model">
</p>

## How it works

<p align="center">
  <img src="figures/construction.png" width="80%" alt="Reference-conditioned selection versus global projection">
</p>
<p align="center"><i>Select chosen-class gallery points near the reference instead of projecting onto a global subspace.</i></p>

1. **Select.** Rank the gallery of the chosen class by similarity to the reference and keep the
   `l = 1024` nearest. **Ours** ranks with one surrogate; **Ours-C** averages the rankings of three
   (ArcFace, AdaFace, TopoFR-R100).
2. **Compose.** Average the selected representations uniformly.
3. **Decode.** Turn the composed representation into a face with an off-the-shelf inverse model
   (Arc2Face by default).

This work builds on our earlier attack [NAFG (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/359242d225d2fba218a85e147803f8b7-Abstract-Conference.html), which projects onto a global attribute subspace.\
That projection discards the local structure around the reference; our selection keeps it.

## Results

Attack success rate (%) against two open-source target models that the construction never
touches. An attempt succeeds only if **both** hold: the target accepts the generated face as the
reference identity at the given false match rate (FMR), and FairFace assigns it the chosen class.
[NAFG](https://proceedings.neurips.cc/paper_files/paper/2025/hash/359242d225d2fba218a85e147803f8b7-Abstract-Conference.html) is the global-projection baseline.

<div align="center">

| Chosen class | Method | TransFace-L<br>FMR 1e-4 | TransFace-L<br>FMR 1e-5 | ViT-KPRPE<br>FMR 1e-4 | ViT-KPRPE<br>FMR 1e-5 |
|:--|:--|--:|--:|--:|--:|
| Male   | NAFG   | 78.3 | 51.0 | 77.1 | 42.3 |
|        | Ours-C | **95.0** | **91.0** | **96.2** | **94.6** |
| Female | NAFG   | 62.8 | 32.0 | 71.1 | 35.6 |
|        | Ours-C | **95.6** | **87.0** | **98.4** | **93.6** |
| White  | NAFG   | 73.4 | 47.7 | 73.1 | 45.5 |
|        | Ours-C | **89.2** | **85.4** | **90.2** | **88.4** |
| Black  | NAFG   | 53.6 | 24.7 | 53.1 | 21.3 |
|        | Ours-C | **85.6** | **65.7** | **91.2** | **73.0** |
| Asian  | NAFG   | 50.3 | 21.2 | 58.4 | 24.6 |
|        | Ours-C | **86.4** | **66.8** | **92.7** | **74.2** |

</div>

The full table, including **Ours**, FMR 1e-6, and the commercial evaluation, is Table 1 of the
paper.

## Getting started

### Installation

```bash
git clone https://github.com/Cryptology-Algorithm-Lab/query-free-advface-generation.git
cd query-free-advface-generation
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12.3, CUDA 13.0, and one 48 GB GPU. Three recognition models load their
architecture from the authors' repositories; [`ENVIRONMENT.md`](ENVIRONMENT.md) says where to
clone them.

### Quick start

```bash
python examples/smoke.py
```

Runs the construction end to end on a synthetic gallery and checks that the stages fit together.
It needs only `requirements.txt`, and its output is not a result.

## Reproducing the paper

The full run needs the datasets and weights listed in [`DATA.md`](DATA.md), laid out as
[`ENVIRONMENT.md`](ENVIRONMENT.md) shows.

```bash
# 1. Prepare: attribute posteriors, reference features, thresholds
python src/partition_gallery.py --gallery data/gallery
python src/benchmarks.py --features data/references --out out/benchmarks.json
python src/calibrate_thresholds.py --out out/thresholds.json

# 2. Construct: select and compose, per chosen class
python src/neighbors.py --cls White --pairs pairs.npy --out out/near_White.npz
python src/compose.py   --cls White --selection out/near_White.npz --out out/z_White.npz

# 3. Decode out/z_White.npz with an inverse model, then score the images with score_target.py

# 4. Evaluate
python src/aggregate.py --scores 'out/scored_*.jsonl.gz' \
    --thresholds configs/thresholds.json --out out/cells.json
```

`configs/default.json` holds every fixed setting, and `configs/thresholds.json` the calibrated
thresholds, so `aggregate.py` runs without the calibration set.

<details>
<summary><b>Pipeline diagram</b></summary>

```mermaid
flowchart TD
    GAL[gallery images] --> PART[partition_gallery.py]
    PART --> POST[attribute posteriors]
    BENCH[benchmark sets] --> BM[benchmarks.py]
    BM --> REF[reference features]
    CAS[calibration set] --> CAL[calibrate_thresholds.py]
    CAL --> THR[thresholds]

    POST --> NEAR[neighbors.py]
    REF --> NEAR
    GAL --> NEAR
    NEAR --> SEL[the l nearest, per construction]
    SEL --> COMP[compose.py]
    COMP --> Z[composed representations]

    Z -.-> INV[inverse model, not in this repository]
    INV -.-> IMG[generated faces]

    IMG --> SCORE[score_target.py]
    REF --> SCORE
    SCORE --> ROWS[scored rows]
    ROWS --> AGG[aggregate.py]
    THR --> AGG
    AGG --> OUT[ASR]
```

Dashed edges need a third-party inverse model; [`DATA.md`](DATA.md) lists where to obtain each one.

</details>

<details>
<summary><b>What each script does</b></summary>

| file | reads | writes |
|---|---|---|
| `partition_gallery.py` | the gallery | one attribute posterior per row, which the gate is applied to |
| `benchmarks.py` | the packaged verification sets | verification accuracy, and the reference features everything later reads |
| `calibrate_thresholds.py` | the calibration set | a threshold per model and operating point |
| `neighbors.py` | gallery features, posteriors, reference features | the `l` nearest class images for each reference, per surrogate subset |
| `compose.py` | that selection | one unit representation per reference and construction |
| `score_target.py` | generated faces | their similarity to the reference under a target model |
| `aggregate.py` | scored rows and thresholds | ASR at each operating point, and the two factors it is the product of |
| `models.py`, `records.py` | | the five recognition models and the dataset readers the others import |

</details>

## Citation

```bibtex
@inproceedings{hwang2027queryfree,
  title     = {Query-Free Adversarial Face Generation via Reference-Conditioned Composition},
  author    = {Hwang, Chanwoo and Paik, Seunghun and Kim, Changjin and Seo, Jae Hong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgments

This work was supported in part by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (No. RS-2026-25617428), and in part by the Culture, Sports and Tourism Research and Development Program through the Korea Creative Content Agency grant funded by the Ministry of Culture, Sports and Tourism (No. RS-2024-00332210).

## License

The code is released under the [MIT License](LICENSE). Datasets, model weights, and inverse models
are obtained from their own sources under their own terms; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
