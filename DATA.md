# Data and models

Nothing is redistributed here. Every asset is taken from its own source under its own terms,
and this file records which source and which file.

Everything the code reads is already warped to the 112 by 112 template the recognition models
expect. The packaged verification sets and the record files are both in that form, so no
alignment step of ours sits between the data and the encoder.

## Recognition models

ArcFace, AdaFace and TopoFR-R100 are the surrogates an attacker holds. TransFace-L and
ViT-KPRPE are kept back as the models under attack.

| model | architecture / objective | trained on | source | file |
|---|---|---|---|---|
| ArcFace | ResNet-100 / ArcFace | WebFace42M | [Arc2Face](https://github.com/foivospar/Arc2Face) | `arcface.onnx` |
| AdaFace | IResNet-101 / AdaFace | WebFace12M | [CVLFace](https://github.com/mk-minchul/CVLface) | [`cvlface_adaface_ir101_webface12m`](https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m) |
| TopoFR-R100 | ResNet-100 / TopoFR | MS1MV2 | [TopoFR](https://github.com/DanJun6737/TopoFR) | `TopoFR_R100_ms1mv2_dagger.pt` |
| TransFace-L | ViT-L / TransFace | MS1MV2 | [TransFace](https://github.com/DanJun6737/TransFace) | `TransFace_L_ms1mv2.pt` |
| ViT-KPRPE | ViT-B / KPRPE | WebFace12M | [CVLFace](https://github.com/mk-minchul/CVLface) | [`cvlface_adaface_vit_base_kprpe_webface12m`](https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m) |

ViT-KPRPE takes five landmarks as a second argument, so it also needs
[`cvlface_DFA_mobilenet`](https://huggingface.co/minchul/cvlface_DFA_mobilenet) from the same
account. Nothing runs without it, and nothing says so. No detector is needed: the images the code
reads are already aligned.

All five recognition models are used with the image and its horizontal flip embedded, summed and
normalized.

## Datasets

| dataset | role | taken from | originally from |
|---|---|---|---|
| LFW | reference pool, benchmark | [insightface](https://github.com/deepinsight/insightface), as `lfw.bin` | [Huang et al.](https://people.cs.umass.edu/~elm/papers/lfw.pdf) |
| CFP-FP | reference pool, benchmark | same, as `cfp_fp.bin` | [cfpw.io](http://www.cfpw.io/) |
| AgeDB-30 | reference pool, benchmark | same, as `agedb_30.bin` | [iBUG](https://ibug.doc.ic.ac.uk/resources/agedb/) |
| CASIA-WebFace | threshold calibration | institutional request | [Yi et al.](https://arxiv.org/abs/1411.7923) |
| WebFace42M | the gallery, 41,857,480 images | institutional request | [Zhu et al.](https://arxiv.org/abs/2103.04098) |
| FairFace | attribute evaluator | [fairface](https://github.com/joojs/fairface) | same |

The three reference pools are taken as the packaged verification sets rather than the original
releases, so the pair lists are the standard ones and none of the pairing is ours. CASIA is where
thresholds are calibrated because it is not drawn from the same lineage as the models' training
sets; we use the images as provided and only repackage them into the record format.

WebFace42M is the 42M subset of WebFace260M; access goes through
[the authors' repository](https://github.com/WebFace260M/webface260m-iccv21-mfr).

FaceXFormer partitions the gallery into classes and FairFace decides the attribute of every
reference and every generated image. The two are deliberately different models, so the classifier
that admits a gallery row is not the one that judges the output.

## The gallery partition

Splitting the gallery by attribute happens before anything else and is not scripted here.
[FaceXFormer](https://github.com/Kartik-3004/facexformer) is run once over the gallery, and the
rows kept for a class are those it assigns to that class above the confidence gate in
`configs/default.json`. What `neighbors.py` reads is the resulting score array, one per attribute.

## Inverse models

An inverse model turns a representation back into a face. Neither is part of this repository, and
the code here stops before handing anything to one.

| model | architecture, trained on | source |
|---|---|---|
| Arc2Face | latent diffusion with ID conditioning, WebFace42M | [Arc2Face](https://github.com/foivospar/Arc2Face) |
| Stable Diffusion v1.5, which it builds on | | [stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| LCM-LoRA for SD1.5 | | [lcm-lora-sdv1-5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) |
| Vec2Face | | [weights](https://huggingface.co/BooBooWu/Vec2Face) · [code](https://github.com/HaiyuWu/Vec2Face) |

Arc2Face is run with the consistency LoRA at four steps, guidance 1.0 and seed 0, which are in
`configs/default.json`. Vec2Face inverts its own ArcFace rather than the one the rest of the paper
composes in, so swapping it changes the surrogate and the decoder together and ablates the pair rather
than the decoder alone.

## Adversarial attack baselines

Two attacks are compared against, both run from the authors' own implementations. Neither is
included here and neither is called by any script in this repository.

| baseline | source |
|---|---|
| Sibling-Attack | [Tencent/TFace](https://github.com/Tencent/TFace), under [`security/tasks/Adv-Attack-Defense/Sibling-Attack`](https://github.com/Tencent/TFace/tree/master/security/tasks/Adv-Attack-Defense/Sibling-Attack) |
| Weakening Diffusion Purification | [Facial-Privacy-Protection](https://github.com/parham1998/Facial-Privacy-Protection) · [paper](https://arxiv.org/abs/2503.10350) |

Sibling-Attack is run at the authors' schedule of 200 outer and 5 inner steps. Its
attribute branch keeps the recognizer the authors released, while its face-recognition branch
takes the surrogate pool used here. The diffusion baseline is run at its released
configuration.

Both modify a source photograph, which our construction does not take, so the source is drawn
from a fixed band of the reference-conditioned ranking and held constant across methods.

## The two models we trained

Neither is distributed, and neither is needed to check a reported number: every one of them is
recomputed from stored scores by the code here.

**NbNet, modified**, the second inverse model: convolutional with a perceptual objective,
trained on MS1MV3 against the ArcFace above, reproduced from the published description.

**PT-R100**, trained from scratch for the appendix as a prototype whose acceptance threshold can
be held high: an IResNet-100 with a bilateral ArcFace margin of 0.5 and the logit scale annealed
from 32 to 12 over training.
