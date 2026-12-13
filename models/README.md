# Train or prepare a model

`models/train.py` is the single entry point for all four models: it downloads or
checks the data, trains, quantizes to INT8, and writes the checkpoints the
[compiler](../compiler/README.md) consumes. Run it from the folder that holds the
top-level README.

Install the training dependencies once:

```sh
python -m pip install -r requirements-training.txt
```

Run `python models/train.py` with no arguments to list the choices. Use a fresh
output folder each run, and append `--prepare` (with a separate output folder) to
check the inputs without training. Cup and Word Search ship with their
preparation inputs; Cats vs. Dogs and Face need the full datasets described
below. The linked notebooks are historical records, saved with their outputs and
with environment-specific paths.

| Model | Saved files the compiler uses |
| --- | --- |
| Cats vs. Dogs | [FP32 and INT8 nearest-neighbor checkpoints](catsdogs/) |
| Object Presence (Cup) | [FP32 and INT8 checkpoints](cup/) |
| Face Verification | [FP32 and QAT checkpoints and training code](face/) |
| Word Search | [fitted manifest, kernels, thresholds](wordsearch/artifacts/fixed_codebook127/) and [canonical pages](wordsearch/artifacts/canonical_600x800/) |

## Cats vs. Dogs

```sh
python models/train.py catsdogs --download --output-dir evaluation_outputs/training/catsdogs
```

`--download` fetches Microsoft's Dogs vs. Cats archive into the dataset
directory. For an existing copy, pass `--data-dir` pointing to a `PetImages`
directory with `Cat/` and `Dog/`, and omit `--download`. The output folder gets
`catsdogs_fp32_nearest.pth`, `catsdogs_int8_nearest.pth`, and `report.json`.

**How we trained it.** The [training script](catsdogs/train_full.py) trains for
10 epochs, calibrates the INT8 model on 640 held-out images, and tests both
versions on the other 4,360. The
[saved notebook](catsdogs/KittenStealingGeneric.ipynb) shows the original
training and calibration.

## Object Presence (Cup)

The 606 [training and validation images](cup/data/everyday-object-catalog/) come
from the [Everyday Object Catalog](https://www.kaggle.com/datasets/arpitatomar04/everyday-object-catalog).

```sh
python models/train.py cup --output-dir evaluation_outputs/training/cup
```

The output folder gets `cup_detector_fp32.pth` and `cup_detector_int8.pth`.

**How we trained it.** The [training script](cup/train_cup_detector.py) weights
cups more heavily and samples lookalikes such as water bottles more often, picks
the checkpoint with the best validation F1, and calibrates INT8 on training
images. The [saved notebook](cup/KittenStealing_CupDetector_Eval.ipynb) shows the
evaluation.

## Face Verification

The public artifact ships the checkpoints and the recorded numerical results.
Face inputs and enrollment material are subject to the dataset terms; see the
[data notices](../THIRD_PARTY_NOTICES/README.md). To re-run the Face end-to-end
experiments from the withheld probe inputs, see
[FACE_RESTRICTED_DATA.md](../FACE_RESTRICTED_DATA.md); the training below is
independent of that drop.

For local training and evaluation, obtain the aligned images and the standard
train/validation/test partition from the
[official CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), and
request the identity annotations from the maintainers as described under
*Agreement*. Use a local copy under the dataset's terms, in this layout:

    models/datasets/local/celeba/
      img_align_celeba/
      identity_CelebA.txt
      list_eval_partition.txt

Then train:

```sh
python models/train.py face --output-dir evaluation_outputs/training/face
```

Use `siamese_celeba_arcface_aug_best.pth` and `siamese_celeba_qat_best.pth` from
the output folder for compilation; the run also writes `report.json`. Follow the
[Face export instructions](../compiler/README.md#face-verification) to build
enrollment heads and thresholds for the new checkpoints.

**How we trained it.** The [training script](face/train_full.py) splits CelebA by
person and learns to tell identities apart: 15 epochs, then 25 of fine-tuning
with image augmentations, then 5 of quantization-aware training. See the
[saved training notebook](face/FirstModelTraining.ipynb) and the
[saved face-pair evaluation](face/face_verification_eval_100.ipynb).

## Word Search

The page images and detector inputs are included. Check them first:

```sh
python models/train.py wordsearch --prepare
```

`--prepare` prints the input audit and exits before creating outputs. To rebuild
the detector:

```sh
python models/train.py wordsearch --output-dir evaluation_outputs/training/wordsearch
```

The [reconstruction script](wordsearch/_build/reconstruct_full.py) rebuilds the
detector from frozen inputs. Open `reconstruction_report.json` and confirm
`official_manifest_exact_match: true`. The folder also holds `manifest.json`,
`split7x9_kernels.json`, `per_word_thresholds.json`, and seven
`bit_*_filter.svg` files.

## Layout

    train.py            one entry point for all four models
    catsdogs/           classifier training script, checkpoints, notebook
    cup/                detector training script, checkpoints, notebook, images
    face/               Face training code and checkpoints (image data withheld)
    wordsearch/         detector inputs and the reconstruction pipeline
      artifacts/        fitted manifest, kernels, thresholds, canonical pages
      _build/           rebuilds the detector from frozen inputs
