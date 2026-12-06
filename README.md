<h1 align="center">Rice Variety Classification</h1>

<p align="center">
  <strong>Telling eleven rice varieties apart from a photograph of the grain.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="Keras" src="https://img.shields.io/badge/Keras-InceptionResNetV2-D00000?logo=keras&logoColor=white">
  <img alt="F1" src="https://img.shields.io/badge/weighted%20F1-0.98-3FB950">
  <img alt="Classes" src="https://img.shields.io/badge/varieties-11-8957E5">
  <img alt="Images" src="https://img.shields.io/badge/images-72,765-58A6FF">
  <img alt="Licence: all rights reserved" src="https://img.shields.io/badge/Licence-All%20rights%20reserved-A371F7">
</p>

<p align="center">
  <img src="docs/demo.gif" alt="Grain image through InceptionResNetV2 to one of eleven varieties" width="100%">
</p>

## The problem

Rice is graded and priced by variety, and varieties are routinely
adulterated: cheap grain mixed into an expensive sack is hard to spot and
profitable to hide. Basmati in particular carries a large premium over
visually similar long-grain varieties.

Varietal identification is normally done by eye by a trained grader, or in a
laboratory by DNA test. The first is subjective and does not scale to a
loading bay; the second is accurate but far too slow and expensive for
routine checks. A camera and a classifier sit in the useful gap between
them.

Several of these varieties are genuinely hard to separate visually. Basmati,
Jasmine and Super are all long, slender and pale; the differences are in
proportion and surface texture rather than anything a person could describe
as a rule.

## How it works

```mermaid
flowchart LR
    A[Grain photograph] --> B[Rescale to 224×224<br/>normalise to 0–1]
    B --> C[InceptionResNetV2<br/>ImageNet weights, frozen]
    C --> D[1536-d feature vector<br/>global average pooled]
    D --> E[Dense head<br/>trained on features]
    E --> F[One of 11 varieties]

    style C fill:#1f3046,stroke:#58a6ff,color:#e6edf3
    style F fill:#193a26,stroke:#3fb950,color:#e6edf3
```

Transfer learning with a frozen backbone, which is the right shape for this
problem: 72,765 images is a lot for a dense head and not much for a network
of this depth trained from scratch.

The backbone is run **once** over the dataset and the resulting feature
vectors are cached to disk. Only the small dense head is trained, against
those cached vectors. That turns each training run from hours into minutes
and makes it cheap to try different head architectures, because the expensive part
never repeats.

Varieties covered: Arborio, Ari, Basmati, Ipsala, Jasmine, Kachi, Kachi
Kainat, Karacadag, Seela, Sufaid, Super.

## Results

**0.98 weighted F1** across the eleven varieties on the held-out test split.

Run `src/inception-resnet-v2-rice-classification.ipynb` to reproduce; the
notebook prints a full `classification_report` and plots the confusion
matrix, accuracy and loss curves.

Worth reading the per-class numbers rather than the headline: the varieties
that are visually distinctive are close to perfect, and what little error
there is concentrates between the long, pale varieties, which is what you
would expect and what a human grader finds hard too.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env
```

Arrange the dataset as one folder per variety, split into `training/`,
`validation/` and `test/`, then point `RICE_DATA_DIR` at it:

```
$RICE_DATA_DIR/
  training/
    Arborio/   Ari/   Basmati/   ...
  validation/
  test/
```

Open `src/inception-resnet-v2-rice-classification.ipynb` and run it top to
bottom. The first pass caches bottleneck features; later runs reuse them.
Nothing in the notebook hard-codes a path.

## Project layout

```
src/
  inception-resnet-v2-rice-classification.ipynb
      feature extraction, head training, evaluation, confusion matrix
docs/      README media
```

The dataset is not committed.

## What this does not do

- **Single grains, controlled conditions.** The images are individual grains
  photographed against a clean background with even lighting. A phone
  photograph of a handful of rice in a market is a different and much harder
  problem, and this model should not be expected to transfer to it.
- **No adulteration estimate.** It classifies one image as one variety. It
  does not estimate what percentage of a mixed sample is adulterant, which
  is the question a buyer actually has.
- **No rejection class.** Shown something that is not one of these eleven
  varieties, it will still confidently return one of the eleven. A
  production version needs a confidence threshold and an "unknown" outcome.
- **The split is not provenance-aware.** If multiple photographs of the same
  physical grain exist in the dataset, they could land in different folds
  and inflate the score. Worth checking before quoting 0.98 anywhere it
  matters.

## Stack

Python, TensorFlow/Keras, InceptionResNetV2, scikit-learn, NumPy, pandas,
Matplotlib.

## Licence

All rights reserved, see [LICENSE](LICENSE). The code is published to
be read and evaluated; it is not licensed for reuse.
