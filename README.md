# From Pixel Stealing to Kitten Stealing: Recovering Semantics from Cross-Origin Content

**Ron Magen** and **Yossi Oren**  
Ben-Gurion University of the Negev · Beer-Sheva, Israel  
[ronmag@post.bgu.ac.il](mailto:ronmag@post.bgu.ac.il) · [yos@bgu.ac.il](mailto:yos@bgu.ac.il)

Research artifact for **USENIX Security '27**. The paper will be listed on the
[Oren Lab publications page](https://orenlab.cis.bgu.ac.il/Publications.html).

The lighter artifact submitted anonymously for the Cycle 1 review — browser
demos and a single end-to-end notebook — is extracted here under [demo/](demo/)
for a no-setup browser walkthrough, remains at
[anonymous.4open.science](https://anonymous.4open.science/r/KittenStealing-F3FB/),
and is also bundled as `KittenStealing-F3FB.zip`.

## What this is

A browser enforces the same-origin policy to stop one site from reading another
site's pixels. This paper asks what a browser side channel can still reveal about
that content, and calls the recovery of a compact prediction about an image
*function stealing*. The evaluation covers Cats vs. Dogs, Object Presence, Face
Verification, and Word Search, and examines what browser restrictions mean for
cross-origin inference.

## Try it in the browser (no setup)

The quickest way to see the attack is the browser demo. With nothing to download
at all, open the hosted copy and click the buttons:

**<https://euphonious-gumdrop-0709d6.netlify.app/>**

To run the same demo locally instead, it is bundled under [demo/](demo/) and needs
nothing installed beyond Python's standard library:

```sh
python demo/serve.py
```

Open http://127.0.0.1:8000/ and click through the scenarios: the same-origin
demos read pixels back from a canvas and check them against the reference, the
cross-origin demo times a frame it cannot read, and the end-to-end demo runs the
full chain against a real third-party page. This is the anonymized Cycle 1
submission (see the note at the top).

## How the repository fits together

Three folders form one pipeline, each with its own guide. In one line: a **model**
is the thing being stolen, the **compiler** is the attack, and the **experiments**
measure how well it works.

1. **[models/](models/README.md)** — the four small vision networks: how they were
   trained, their checkpoints, and the data notes. Their predictions are the
   baseline the browser attack is compared against.
2. **[compiler/](compiler/README.md)** — turns a trained network into a graph of
   native SVG filter primitives (`feConvolveMatrix`, `feColorMatrix`,
   `feComposite`) that the browser runs with *no script inside the graph*. This is
   the attack: the network is rebuilt out of image filters.
3. **[experiments/](experiments/README.md)** — runs that pipeline end to end and
   reproduces every number in the paper, from classification accuracy and ROC to
   cross-origin timing and the full end-to-end recovery.

You do not need to train or compile anything to check the paper: the results are
recorded, and the experiment guide replays them.

## Start here

Run from the repository root with Python 3.11. The checker uses only the standard
library and the recorded measurements:

```sh
python -B review_results.py
```

It recomputes classification accuracy, inference and trial timings, end-to-end
correctness, and the Face Verification ROC. A successful run takes about 5 seconds
(measured on Windows x86-64 with Python 3.11.9) and ends with
`PASS: Archived results checks completed.` The unpacked repository is about
471 MiB.

Then go wherever you need:

- to **verify the paper**, open the [experiment guide](experiments/README.md) — it
  links each table and figure to the command that reproduces it;
- to **run a shipped model in the browser** without training anything, open the
  [compiler guide](compiler/README.md) — section 1 compiles the bundled
  checkpoints and shows them classifying in Chrome;
- to **train or prepare a model from scratch**, open the
  [model guide](models/README.md).

The [results workbook](paper_results.xlsx) collects every reported value.

## Data availability

The numerical replay above needs none of the withheld data. The
[CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html#agreement)
restricts redistribution of the original data, so Face photographs, identity
mappings, enrollment embeddings, and captured face imagery are omitted from this release.

Reproducing Face beyond the replay needs that withheld data. To **train or
evaluate** the model locally, obtain CelebA yourself and follow the
[Face Verification setup](models/README.md#face-verification). To **re-run the
Face end-to-end experiments**, see [FACE_RESTRICTED_DATA.md](FACE_RESTRICTED_DATA.md).
For access to the withheld research data, contact
[Ron Magen](mailto:ronmag@post.bgu.ac.il), subject to the dataset terms.

See the [model guide](models/README.md) for model provenance and the
[data notices](THIRD_PARTY_NOTICES/README.md) for sources and licenses.

## Repository layout

    README.md                 this file
    review_results.py         one command that checks every paper number
    paper_results.xlsx        the reported value for every table and figure
    requirements*.txt         dependencies for replay, training, and live runs
    compiler/                 compile a trained model to an SVG filter graph
    models/                   the four models: training, checkpoints, data notes
    experiments/              reproduce each paper result (01-11, plus _shared)
    demo/                     no-setup browser demo (click through the attack)
    evaluation_outputs/       everything the commands generate lands here
    THIRD_PARTY_NOTICES/      data sources and licenses
    FACE_RESTRICTED_DATA.md   re-run the Face end-to-end from withheld inputs
    KittenStealing-F3FB.zip   the anonymized artifact submitted for Cycle 1

The `compiler/`, `models/`, and `experiments/` folders each carry their own
README, linked above.
