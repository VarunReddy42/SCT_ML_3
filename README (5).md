# 🐱🐶 SVM Cats vs Dogs Classifier

A binary image classifier that distinguishes **cats** from **dogs** using a **Support Vector Machine (SVM)** trained on HOG (Histogram of Oriented Gradients) features — no deep learning required.

---

## 📁 Project Structure

```
svm-cats-dogs/
├── train.py            # Feature extraction + SVM training + evaluation
├── predict.py          # Inference on single image or directory
├── requirements.txt    # Python dependencies
├── tests/
│   └── test_svm.py     # Unit & integration tests (pytest)
├── models/             # Saved model files (auto-created)
├── results/            # Confusion matrix plots (auto-created)
└── data/               # Dataset directory (you supply this)
    └── train/
        ├── Cat/        # or cat/
        └── Dog/        # or dog/
```

---

## 🗂️ Dataset Setup

Download the **Dogs vs. Cats** dataset from Kaggle:

```
https://www.kaggle.com/datasets/salader/dogs-vs-cats
```

After download, extract and organise as:

```
data/
└── train/
    ├── Cat/
    │   ├── cat.0.jpg
    │   ├── cat.1.jpg
    │   └── ...
    └── Dog/
        ├── dog.0.jpg
        ├── dog.1.jpg
        └── ...
```

> The scripts accept both `cat`/`dog` (lowercase) and `Cat`/`Dog` (capitalised) folder names.

---

## ⚙️ Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/svm-cats-dogs.git
cd svm-cats-dogs

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Train the model

```bash
# Full dataset
python train.py --data_dir data/train

# Quick test with 500 images per class
python train.py --data_dir data/train --max_per_class 500

# With hyperparameter tuning (slower, usually better accuracy)
python train.py --data_dir data/train --tune
```

Training saves the model to `models/svm_cats_dogs.pkl` and a confusion matrix to `results/confusion_matrix.png`.

### Predict on new images

```bash
# Single image
python predict.py --image path/to/image.jpg

# All images in a directory
python predict.py --dir path/to/images/
```

Sample output:

```
── Prediction ──────────────────────
  file        : my_pet.jpg
  prediction  : Dog
  confidence  : 87.3%
  cat_prob    : 12.7%
  dog_prob    : 87.3%
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 🔬 How It Works

| Step | Detail |
|------|--------|
| **Resize** | Every image is resized to 64 × 64 pixels |
| **Grayscale** | Converted to single-channel for HOG computation |
| **HOG features** | 8 × 8 cells, 16 × 16 blocks, 9 orientation bins → ~1 764-dim feature vector |
| **Scaling** | `StandardScaler` normalises features to zero mean / unit variance |
| **SVM** | RBF kernel, `C=10`, `gamma='scale'`; optional `GridSearchCV` tuning |
| **Evaluation** | Accuracy, precision, recall, F1-score, and confusion matrix |

### Why HOG + SVM?

- Interpretable and fast to train compared with CNNs
- HOG captures edge and gradient information that reliably distinguishes animal silhouettes and textures
- SVM with RBF kernel handles high-dimensional feature spaces effectively
- No GPU required

---

## 📊 Expected Results

| Setting | Test Accuracy |
|---------|--------------|
| Default (C=10, RBF) | ~70–75% |
| With GridSearchCV tuning | ~75–80% |

> Accuracy depends on dataset size; using the full 25 000-image Kaggle set is recommended.

---

## 🛠️ Extending the Project

- **Better features**: Try LBP, SIFT, or colour histograms alongside HOG
- **Larger images**: Increase `IMG_SIZE` to `(128, 128)` for richer features (slower training)
- **Transfer learning baseline**: Compare with a frozen ResNet-18 feature extractor + SVM

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
