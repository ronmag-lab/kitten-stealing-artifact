# Function Stealing with SVG Filters

Artifact for the paper. 

The artifact has two halves. The **demos** are browser pages a reviewer can open and run. The
**notebook** walks the whole pipeline for one model, from dataset to compiled filter graph.


A quantized convolutional network is compiled into a graph of native
SVG filter primitives and executed by the browser's own rendering pipeline. No script runs
inside the graph: the weights are `feImage` data URIs and the arithmetic is
`feConvolveMatrix`, `feColorMatrix`, `feComposite` and `feDisplacementMap`.


## Quick start

Live, no install needed: **https://euphonious-gumdrop-0709d6.netlify.app/**

Open it and use the three buttons.

To run it locally instead:

    python serve.py

This serves the artifact on `http://127.0.0.1:8000` and prints the URL for each demo.

Nothing needs to be installed to run the demos: they are static pages and a static server.

Only the same-origin demos read anything from this repository, because they need real `<img>`
elements the page owns in order to read pixels back. The cross-origin and end-to-end demos
fetch their victim from a separate origin over the network, which is what makes them
cross-origin, so they need a network connection and nothing on disk.

## The three configurations

| Scenario | What the attacker can do | What it yields |
|---|---|---|
| Same origin | owns the pixels, reads them back from a canvas | the network's output, verifiable against the reference implementation |
| Cross origin | applies the graph over a frame it cannot read | rendering time only |
| End to end | the full chain against saved snapshots of a real site | a class decision per frame |

## Demos

| Demo | Path | What you should see |
|---|---|---|
| Cats vs dogs | `demos/same-origin/catsdogs/` | 10 photographs, 10/10 correct against the filename labels |
| Cup detection | `demos/same-origin/cup/` | 10 images, every verdict matching the quantized reference |
| Face verification | `demos/same-origin/face/` | 10 probes of one enrolled identity, 5 correct and 5 incorrect, scored against that identity's single enrolled head and threshold at a fixed false-accept rate |
| Word identification | `demos/same-origin/text/` | a scrolling document and 8 word detectors, one bit each, checked against ground truth |
| Cross-origin inference | `demos/cross-origin/` | the inference time for a frame the page cannot read |
| End-to-end attack | `demos/e2e/` | a class decision per frame against a real third-party page |

Each same-origin demo reports both correctness against ground truth and agreement with the
quantized reference. These are different questions. Agreement is compilation fidelity: does
the browser evaluate the graph the way the reference implementation evaluates the network.
Correctness also carries the model's own error and, for face, its operating point. A face
pair that the reference itself rejects is a property of the model at a 0.1 false-accept rate,
not a compilation failure.

### Face verification

Ten probes against one enrolled identity: 5 correct (that identity's own held-out photos) and
5 incorrect (other identities' photos). The reference image shows who is enrolled; the head
itself is built from that identity's enrollment centroid, not from the displayed image. Each
probe is run through the same filter chain, the two score tiles are read back, and the score is
compared against that identity's single threshold. The operating point is a 0.1 false-accept
rate, at which the protocol reports 86% true accept, so a rejected correct probe is expected
behaviour.

### Word identification

Nine frames of one document. Scrolling the original scrolls the other eight with it, and each
of those carries one word's detector as a CSS filter, flooding white when its word is present
in the visible region. The printed bits come from a separate rasterization of the visible slice
so they do not depend on the display.

Every detector is compiled from that word's own glyph raster, and every threshold is
calibrated from font metrics alone, never from this document. The document pages are frozen
rasters captured at device pixel ratio 1, which is what makes the detectors behave the same on
every machine: the reviewer's device never re-renders the text, so the result does not depend
on their fonts, browser build or display scaling. Over the full 329-page corpus these eight
detectors score 2632 decisions at 99.89% accuracy (1 false positive, 2 false negatives).

The eight visual frames apply their filter through CSS on live compositing, so they are the
one part of this page that can look different on a scaled display. The printed bits do not
share that path and are unaffected.

Ground truth is recorded per page. When the visible slice sits exactly on a page the page
shows an exact check; when it straddles two pages it labels the expectation as the union of
the two, which is an upper bound rather than a check.

## Notebook

`notebook/cup_detector_end_to_end.ipynb` runs the whole framework for the object-presence
model: install, download the dataset, train in FP32, quantize to INT8, compile to an SVG
filter graph, and run the compiled graph in the browser against the reference implementation.
It is saved with its outputs, so it can be read without being run.

The notebook is self-contained except for one file. `svg_cnn_generator_generic.py` sits beside
it and is imported rather than pasted, because it is the compiler itself and around ninety
thousand characters of it; it provides `GenericSVGCNNGenerator` and `ClassLogitsHead`, and is
the same source the experiments use. The architecture, the data pipeline, the classifier
folding, the block-scale recovery and the `<defs>` assembly are all defined in the notebook's
own cells.

Re-running it needs a Kaggle API token, because the dataset is downloaded from Kaggle. The
notebook prompts for `kaggle.json` and fails loudly if it is absent. If you already hold the
dataset, place it at `data/everyday-object-catalog` and no token is needed. It is a small set,
around 600 images, so training takes about ten seconds per epoch on CPU.

The notebook runs unchanged outside Colab as well; the Colab-specific upload prompts are
skipped when the environment is not Colab.

Two details in it are load-bearing. Quantization calibrates on the **training** split;
calibrating on the validation split leaks that split into the deployed model and inflates
everything measured afterwards. 
And the backend is `fbgemm`, which is what the compiler's
scale recovery assumes.

## Environment

- **Device pixel ratio.** Every demo runs at whatever ratio the display uses, by two
  different mechanisms.

  The same-origin demos rasterize a blob SVG onto a canvas, and a blob-rendered SVG carries no
  CSS device pixel ratio, so the ratio cannot reach them. Measured rather than assumed: each
  was run at 1, 1.25, 1.5 and 2 and produced identical verdicts at all four, the word
  detectors returning identical bits at all four.

  The cross-origin and end-to-end demos composite live, so they compensate instead. Each reads
  `devicePixelRatio`, publishes it as a CSS variable, cancels it on the frame with
  `zoom: calc(1 / var(--dpr))`, and injects the filter definitions as a template whose every
  region expression is divided by the live ratio. At ratio 1 the emitted values are byte-equal
  to the baked ones.

## Layout

    index.html                  landing page
    serve.py                    static server
    demos/
      same-origin/
        catsdogs/  cup/  face/  text/    the only demos that read local files
      cross-origin/                      victim fetched from another origin
      e2e/                               victim fetched from another origin
    notebook/
      cup_detector_end_to_end.ipynb
      svg_cnn_generator_generic.py     the compiler, the only external module
