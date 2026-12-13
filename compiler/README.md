# Compile a model to an SVG filter graph

The compiler turns a trained, quantized vision model into a graph of native SVG
filter primitives — `feImage` weights evaluated by `feConvolveMatrix`,
`feColorMatrix`, and `feComposite` — that the browser runs with no script inside
the graph. `compile.py` uses the models bundled with the repository;
`export_model.py` takes checkpoints you prepared yourself.

Run every command from the repository root. Install the compiler dependencies
once:

```sh
python -m pip install -r compiler/requirements.txt
```

For the Word Search standalone viewer alone, `requirements-replay.txt` is enough:

```sh
python -m pip install -r requirements-replay.txt
```

## 1. Compile a bundled model

These presets compile the checkpoints that ship with the repository — the fastest
way to load a model and watch it run in the browser. The first three need no
training and no extra data. Face ships its checkpoints too, but compiling it also
needs the withheld probe image and enrollment protocol, which you rebuild from
your own CelebA copy as
[section 2](#2-compile-a-model-you-prepared-yourself) describes.

| Model | Command | What you should see |
| --- | --- | --- |
| Word Search | `python compiler/compile.py --model wordsearch --out evaluation_outputs/svg/wordsearch` | seven stacked stripes reading `0 1 1 1 1 1 0` (code 62) |
| Cats vs. Dogs | `python compiler/compile.py --model catsdogs --out evaluation_outputs/svg/catsdogs` | two numeric output tiles per page |
| Object Presence (Cup) | `python compiler/compile.py --model cup --out evaluation_outputs/svg/cup` | two numeric output tiles per page |
| Face Verification | `python compiler/compile.py --model face --out evaluation_outputs/svg/face` | two score tiles vs. the enrolled threshold — first supply the withheld probe and enrollment ([section 2](#2-compile-a-model-you-prepared-yourself)) |

Open the `index.html` each command writes. `--model all` exports every bundled
preset into its own subfolder. Use a fresh output folder each time.

**Word Search.** Use a browser window large enough to show the full 600 × 800
raster. Read the seven stripes top to bottom, least significant bit first, with
black = 0 and white = 1. The same folder holds the filter graph (`filters.svg`)
and the export record (`compile.json`).

**CNN pages.** Each page shows two numeric output tiles; the `class_names` field
in `compile.json` gives their order. The Face page shows the two score tiles the
verification head compares against the enrolled threshold.

## 2. Compile a model you prepared yourself

Follow the [model preparation commands](../models/README.md) first, then hand the
saved files to `export_model.py`. Put new exports under `evaluation_outputs/`.

**Word Search.** Pass the folder the detector rebuild produced. It must contain
`manifest.json`, `split7x9_kernels.json`, and `per_word_thresholds.json`. To use
your own page in the viewer, add `--input path/to/page.png` — a 600 × 800 raster
with the font and layout the detector was fitted for.

```sh
python compiler/export_model.py --model wordsearch --model-dir evaluation_outputs/training/wordsearch --out evaluation_outputs/svg/wordsearch_custom
```

**Object Presence (Cup).** Pass the two checkpoints. Cup expects a 96 × 96
raster, and accepts `--input` for your own image.

```sh
python compiler/export_model.py --model cup --fp32 evaluation_outputs/training/cup/cup_detector_fp32.pth --int8 evaluation_outputs/training/cup/cup_detector_int8.pth --out evaluation_outputs/svg/cup_trained
```

**Cats vs. Dogs.** Use the nearest-neighbor pair. The bundled pair is
`85%_18K_nearest.pth` and `85%_18K_nearest_int8.pth` in
[models/catsdogs](../models/catsdogs/). The model input is 64 × 64, it accepts
`--input` for your own image, and it can compile a resize stage for a larger
source.

```sh
python compiler/export_model.py --model catsdogs --fp32 evaluation_outputs/training/catsdogs/catsdogs_fp32_nearest.pth --int8 evaluation_outputs/training/catsdogs/catsdogs_int8_nearest.pth --out evaluation_outputs/svg/catsdogs_trained
```

**Face Verification.** Build enrollment heads and thresholds for your exact
checkpoint pair, then export. The protocol records the checkpoint hashes.

```sh
python models/face/build_protocol.py --data-dir models/datasets/local/celeba --fp32 evaluation_outputs/training/face/siamese_celeba_arcface_aug_best.pth --qat evaluation_outputs/training/face/siamese_celeba_qat_best.pth --out evaluation_outputs/training/face_protocol
python compiler/export_model.py --model face --fp32 evaluation_outputs/training/face/siamese_celeba_arcface_aug_best.pth --qat evaluation_outputs/training/face/siamese_celeba_qat_best.pth --protocol evaluation_outputs/training/face_protocol/face_fixed_fpr_protocol.json --out evaluation_outputs/svg/face_trained
```

The release ships the [Face checkpoints](../models/face/) and omits the original
enrollment archive; see the [data notices](../THIRD_PARTY_NOTICES/README.md).
Run `python compiler/export_model.py --help` for every option.

## Layout

    compile.py            selects and compiles the bundled models
    export_model.py       compiles the checkpoints you pass; writes the SVG and HTML
    backends/             translates CNN layers into filter primitives
    wordsearch_graph.py   builds the Word Search filter graph
