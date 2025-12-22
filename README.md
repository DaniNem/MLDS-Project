# MLDS-Project
### Finding an Optimal Small Training Subset with Pretrained Vision Embeddings

<p align="center">
  <img src="assets/full_image.png" alt="Three-stage pipeline: feature extraction → clustering in embedding space → train on representatives" width="95%"/>
</p>

> **TL;DR**  
> Given a large *unlabeled* image pool and a strict labeling budget **N**, this project selects **N representative samples** using pretrained vision embeddings + clustering, then trains a lightweight classifier that punches well above its data budget.

---

## 🚀 What This Repo Is About

Labeling data is expensive. Training big models is expensive.  
This repo explores a **simple, practical pipeline** for learning effectively when you can only label *very few* samples.

The core idea:
1. Use a **frozen pretrained vision model** to extract embeddings
2. **Cluster** those embeddings into `N` groups
3. Pick **one representative image per cluster**
4. Train a small downstream model on just those `N` samples

Despite its simplicity, this approach **consistently beats random sampling**, especially in extreme low-data regimes.

The **theory, motivation, and experimental analysis** live in the accompanying paper.  
This repo is the **clean, runnable implementation**.

---

## 🧠 Key Insights (from the paper)

- Strong pretrained embeddings matter more than model depth
- Clustering in embedding space > random sampling
- k-means / k-medoids outperform hierarchical clustering
- Self-supervised models (DINO v1/v2/v3) all work surprisingly well
- Gains are largest when data is *really* scarce

If you care about **data efficiency**, this is for you.

---

## 📁 Project Structure

```text
.
├── data/                  # Dataset loaders and preprocessing
├── embeddings/            # Feature extraction scripts
├── clustering/            # k-means / k-medoids logic
├── models/                # Small CNN / ResNet training code
├── experiments/           # Reproducible experiment configs
├── assets/
│   └── full_image.png       # Pipeline diagram used above
├── requirements.txt
└── README.md
```

> Exact structure may evolve — see code for details.

---

## ⚙️ Setup

```bash
git clone https://github.com/your-username/MLDS-Project.git
cd MLDS-Project
pip install -r requirements.txt
```

Tested with Python ≥ 3.9 and PyTorch.

---

## ▶️ Quickstart

**1. Extract embeddings**
```bash
python embeddings/extract_embeddings.py --model resnet18 --dataset cifar10
```

**2. Select N samples via clustering**
```bash
python clustering/select_subset.py --k 100 --method kmedoids
```

**3. Train downstream model**
```bash
python models/train.py --subset-size 100
```

That’s it.

---

## 🔬 Supported Components

**Embedding Models**
- ResNet-18 / 50
- ViT-Small
- DINO v1 / v2 / v3

**Clustering**
- k-means
- k-medoids (default, more robust)
- hierarchical (for comparison)

**Datasets**
- CIFAR-10 / CIFAR-100
- SVHN
- Tiny ImageNet
- Food-101

---

## 📊 Results (High Level)

Across multiple datasets:
- +20–100% relative accuracy improvement over random sampling
- Biggest gains at ≤1% labeled data
- Diminishing returns as dataset size grows (as expected)

See the paper for full tables and plots.

---

## 🧪 Why This Is Useful

- Active learning *without labels*
- Coreset selection made dead simple
- Fast to run, easy to extend
- Works with any pretrained vision backbone

This is a **strong baseline** for low-data learning.

---

## 📄 Paper

If you use this code, please cite the paper:

> *Finding an Optimal Small Sample of Training Dataset Using Pretrained Computer Vision Models*

(See PDF in the repo for full details.)

---

## 🤝 Contributing

Issues, ideas, and PRs are welcome.  
If you try this on a new dataset or backbone — share results!

---

## 📜 License

MIT License.
