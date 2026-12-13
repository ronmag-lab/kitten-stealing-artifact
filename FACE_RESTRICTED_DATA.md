# Face Verification: restricted-data drop

The numerical replay (`python -B review_results.py`) reproduces every published
Face number and needs nothing from this page. This page is only for re-running
the **Face end-to-end experiments** live from the original probe inputs.

Those probes are aligned CelebA images; the
[CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html#agreement)
forbids redistributing them, so the 100 probe images and the trial manifest are
withheld. Everything else the runner needs is already here. For access, contact
[Ron Magen](mailto:ronmag@post.bgu.ac.il); you receive one archive,
`face_restricted_data.zip`, of just the withheld files at their repo paths.

## Run it

Extract the archive at the artifact root (it only adds files), then one command
verifies the drop:

```sh
tar -xf face_restricted_data.zip        # or: unzip face_restricted_data.zip
python experiments/_shared/current_face.py --study gpu --mode check
```

`check` validates the drop and prints run metadata; a missing file stops it and
names the path. Then run each study (oracle gate, then attack):

```sh
# --study: gpu (exp 06), amd (exp 08), intel (exp 09)
python experiments/_shared/current_face.py --study gpu --mode oracle --results evaluation_outputs/face_gpu_oracle
python experiments/_shared/current_face.py --study gpu --mode attack --results evaluation_outputs/face_gpu_attack
```

The runner drives installed Chrome via Selenium (`selenium`, `pillow`, `numpy`);
Chrome must stay foreground and focused. No external display or 100% scaling
needed. Optional: `--chrome` / `--driver` to pick a binary, `--window-x/-y` for a
display, `--limit N` for a short trial.

## Training (separate)

Retraining uses the **full** CelebA dataset, which you obtain yourself. It is
independent of this drop: see the
[Face Verification setup](models/README.md#face-verification).
