# Retinal SSL — Self-Supervised Learning for Low-Label Retinal Disease

Research project: does self-supervised pretraining help detect retinal disease when labels
are scarce, compared to training from scratch and ImageNet transfer learning?

## How this is set up (so nothing ever disappears again)

- **Code lives in GitHub** (this repo) — permanent, version-controlled.
- **Training runs on Colab's free GPU** via `notebooks/run_colab.ipynb`.
- **Outputs (results, figures, model weights) save to Google Drive** — permanent.

The Colab session itself is disposable; that's fine, because the code is in Git and the
outputs are in Drive.

## Workflow

1. Push this repo to your GitHub.
2. Open `notebooks/run_colab.ipynb` in Colab (set runtime to T4 GPU).
3. Run the cells: it clones the repo, mounts Drive, downloads the data, and runs experiments,
   saving figures + results to `Drive/retinal_project/results/`.

## Editing the code

Use Claude Code locally to edit the modules in `src/`, commit, and push. Colab pulls the
latest each run. You never edit code inside Colab.

## The arms (pretraining methods being compared)

- `scratch`   — random init (knows nothing)
- `transfer`  — ImageNet-pretrained (general photos)
- `ssl`       — self-supervised pretraining on unlabeled retinal images (the contribution)

## Layout

```
config.py              paths, hyperparameters, fractions, seeds
src/data.py            dataset, transforms, image cache, label subsampling
src/models.py          build_model(arm)
src/train.py           training loop + run_experiment
src/evaluate.py        kappa, referable-DR AUC, calibration (ECE)
src/ssl_pretrain.py    SimCLR pretraining on unlabeled images
src/sweep.py           data-efficiency sweep across arms/fractions/seeds
src/plots.py           data-efficiency curve
src/persist.py         save/load results as JSON
notebooks/run_colab.ipynb   the thin runner you actually run
```
