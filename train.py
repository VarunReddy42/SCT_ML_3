"""
SVM Classifier for Cats vs Dogs - Kaggle Dataset
Uses HOG features + SVM for binary classification
"""

import os
import numpy as np
import cv2
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import argparse
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE = (64, 64)
# HOGDescriptor positional args: winSize, blockSize, blockStride, cellSize, nbins
_HOG_WIN        = IMG_SIZE
_HOG_BLOCK      = (16, 16)
_HOG_STRIDE     = (8, 8)
_HOG_CELL       = (8, 8)
_HOG_BINS       = 9
MODEL_PATH = "models/svm_cats_dogs.pkl"


# ── Feature Extraction ─────────────────────────────────────────────────────────
def extract_hog_features(image: np.ndarray) -> np.ndarray:
    """Extract HOG (Histogram of Oriented Gradients) features from an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    resized = cv2.resize(gray, IMG_SIZE)
    hog = cv2.HOGDescriptor(_HOG_WIN, _HOG_BLOCK, _HOG_STRIDE, _HOG_CELL, _HOG_BINS)
    features = hog.compute(resized)
    return features.flatten()


def load_dataset(data_dir: str, max_per_class: int = None):
    """
    Load images and labels from directory structure:
        data_dir/
            Cat/  (or cat/)
            Dog/  (or dog/)
    """
    features, labels = [], []
    class_map = {"cat": 0, "dog": 1}

    for class_name, label in class_map.items():
        # Support both capitalised and lowercase folder names
        for folder in [class_name, class_name.capitalize()]:
            class_dir = os.path.join(data_dir, folder)
            if not os.path.isdir(class_dir):
                continue

            image_files = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if max_per_class:
                image_files = image_files[:max_per_class]

            logger.info(f"Loading {len(image_files)} images for class '{class_name}'")
            for fname in tqdm(image_files, desc=class_name):
                path = os.path.join(class_dir, fname)
                img = cv2.imread(path)
                if img is None:
                    continue
                feat = extract_hog_features(img)
                features.append(feat)
                labels.append(label)
            break  # found the folder, stop trying alternatives

    if not features:
        raise ValueError(
            f"No images found in '{data_dir}'. "
            "Expected subdirectories named 'cat'/'Cat' and 'dog'/'Dog'."
        )

    return np.array(features), np.array(labels)


# ── Training ───────────────────────────────────────────────────────────────────
def build_pipeline(tune: bool = False) -> Pipeline:
    """Return an sklearn Pipeline with optional hyperparameter tuning."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)),
    ])

    if tune:
        param_grid = {
            "svm__C": [0.1, 1, 10, 100],
            "svm__gamma": ["scale", "auto", 0.001, 0.01],
            "svm__kernel": ["rbf", "linear"],
        }
        pipe = GridSearchCV(pipe, param_grid, cv=3, scoring="accuracy", n_jobs=-1, verbose=2)

    return pipe


def plot_confusion_matrix(y_true, y_pred, save_path: str = "results/confusion_matrix.png"):
    """Save a labelled confusion matrix plot."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Cat", "Dog"], yticklabels=["Cat", "Dog"],
    )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix — SVM (HOG features)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved → {save_path}")


def train(data_dir: str, max_per_class: int = None, tune: bool = False):
    logger.info("── Loading dataset ──────────────────────────────────────")
    X, y = load_dataset(data_dir, max_per_class=max_per_class)
    logger.info(f"Total samples: {len(X)}  |  Feature dim: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    logger.info("── Training SVM ─────────────────────────────────────────")
    model = build_pipeline(tune=tune)
    model.fit(X_train, y_train)

    if tune:
        logger.info(f"Best params: {model.best_params_}")
        logger.info(f"Best CV accuracy: {model.best_score_:.4f}")

    logger.info("── Evaluating ───────────────────────────────────────────")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Test Accuracy: {acc:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))
    plot_confusion_matrix(y_test, y_pred)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    logger.info(f"Model saved → {MODEL_PATH}")
    return model


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SVM on Cats vs Dogs dataset")
    parser.add_argument("--data_dir", default="data/train", help="Path to dataset root")
    parser.add_argument("--max_per_class", type=int, default=None,
                        help="Cap images per class (useful for quick tests)")
    parser.add_argument("--tune", action="store_true", help="Run GridSearchCV tuning")
    args = parser.parse_args()

    train(args.data_dir, max_per_class=args.max_per_class, tune=args.tune)
