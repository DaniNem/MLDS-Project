# MLDS-Project
### Finding an Optimal Small Training Subset with Pretrained Vision Embeddings

<p align="center">
  <img src="full_image.png" alt="" width="90%"/>
</p>

> **Goal:** Given a large image pool and a labeling budget of **N**, pick **N representative training samples** (via clustering in pretrained embedding space) and train a small downstream model on that subset.

This repo contains the **code** for the experiments/pipeline. The **theory + results** live in the paper(s).

---

## What’s inside

There are three main pieces:

1. **Feature extraction** (`feature_extraction/`)  
   Extract image embeddings from pretrained models (ResNet, ViT, OpenCLIP, etc.).
2. **Clustering + subset selection** (`clustering/`)  
   Run clustering on extracted features and select representative **indices**.
3. **Train on a subset** (`subset_training.py`)  
   Train a small CNN classifier using the selected indices (or a random subset baseline).

There’s also:
- **Linear probing** on saved features (`linear_probing.py`)
- Dataset helpers (`tinyimagenet.py`, `flowers102.py`)
- A bunch of **notebooks** used to run/visualize experiments (see `main._clustering-*.ipynb`, `results_plot.ipynb`, etc.)

---

## Project structure (actual)

```text
.
├── clustering/
│   ├── algorithms.py
│   ├── config.py
│   ├── evaluation.py
│   ├── main.py
│   └── utils.py
├── feature_extraction/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── extraction.py
│   ├── main.py
│   └── models.py
├── plots/                           # saved PCA/t-SNE visuals
├── subset_training.py               # train small CNN on selected indices
├── linear_probing.py                # train a linear head on extracted features
├── tinyimagenet.py                  # dataset helper
├── flowers102.py                    # dataset helper
├── general_utils.py
├── requirements.txt
└── *.ipynb                          # experiment notebooks
```

---

## Setup

### 1) Install dependencies

This repo includes a pinned `requirements.txt` (it’s big). The simplest setup:

```bash
python -m venv .venv
source .venv/bin/activate  # (Windows) .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) GPU (optional)

Everything runs on CPU too, but feature extraction is much faster on CUDA.

---

## End-to-end quickstart (works with this codebase)

### Step 1 — Extract pretrained features

⚠️ **Important:** `feature_extraction/main.py` uses local imports (`from config import ...`), so run it **from inside** the `feature_extraction/` folder.

Example (ResNet-18 on CIFAR-10):

```bash
cd feature_extraction
python main.py --model resnet18 --dataset cifar10
cd ..
```

This writes features here (relative to the repo root):

```text
features/<model>/<dataset>/
├── train/features.pt
├── train/labels.pt
├── valid/features.pt
└── valid/labels.pt
```

Supported datasets are listed in `feature_extraction/config.py`:
`cifar10, cifar100, svhn, tinyimagenet, flower102, balanced_flower102, food101, ...`

Supported embedding models include (see `feature_extraction/config.py`):
- `resnet18`, `resnet101`
- `vit_base_patch16_224`
- `openclip_vit_b_32`, `openclip_vit_b_16`, `openclip_vit-H14`

---

### Step 2 — Cluster embeddings + select representatives

Run clustering from the **repo root**.

Example: select **N=100** representatives using **k-medoids** on the training embeddings:

```bash
python clustering/main.py \
  --feature_path ./features/resnet18/cifar10/train \
  --algorithm kmedoids \
  --dataset cifar10 \
  --model resnet18 \
  --n_clusters 100 \
  --metric euclidean \
  --output_dir ./clustering_results
```

Output:
- clustering artifacts (labels/centers/metrics)
- a `.pt` file containing **selected training indices** (one per cluster)

> Tip: `--visualize` will create a PCA/t-SNE plot (`--vis_method pca|tsne`).

Supported clustering algorithms (see `clustering/config.py`):
`kmeans, kmedoids, hierarchical, gmm, dbscan, hdbscan, affinity_propagation, kcenter`

---

### Step 3 — Train a model on the selected subset

Use the saved `.pt` indices file from Step 2:

```bash
python subset_training.py \
  --dataset_name cifar10 \
  --indices_path ./clustering_results/<YOUR_SELECTED_INDICES>.pt \
  --epochs 100 \
  --batch_size 32 \
  --lr 0.001 \
  --output_dir ./runs/cifar10_resnet18_kmedoids_100
```

**Random baseline** (same downstream training, but a random subset of size N):

```bash
python subset_training.py \
  --dataset_name cifar10 \
  --random_subset_size 100 \
  --epochs 100 \
  --output_dir ./runs/cifar10_random_100
```

---

## Linear probing (fast sanity check)

If you just want to evaluate embeddings quickly without clustering:

```bash
python linear_probing.py \
  --feature_path ./features/resnet18/cifar10 \
  --epochs 10 \
  --output_dir ./runs/linear_probe_resnet18_cifar10
```

This trains a linear classifier on `train/` features and evaluates on `valid/`.

---

## Notebooks

If you prefer notebooks, start here:

- `main._clustering-cifar10.ipynb`
- `main._clustering-cifar100.ipynb`
- `main._clustering-svhn.ipynb`
- `main._clustering-food101.ipynb`
- `results_plot.ipynb`
- `visualization.ipynb`

These were used for running experiments and generating plots.

---

## Troubleshooting

- **`ModuleNotFoundError: config`**  
  You ran feature extraction from the wrong directory. Do:
  `cd feature_extraction && python main.py ...`
- **Paths go “outside” the repo**  
  Some defaults use `../`. Override with flags like `--output_dir ./clustering_results`.
- **`--normalize_features` behaves oddly**  
  It’s currently declared as `type=bool` in argparse. If you need it, pass `--normalize_features True`.

---

## Paper

The implementation here follows the paper’s core idea: **cluster in pretrained embedding space** and pick **one representative per cluster**.

If you use this code, please cite the work.

---

## License

Add a license file if you plan to publish this repo publicly.
(Recommended: MIT)

