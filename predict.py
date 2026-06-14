"""
Inference script — predict cat or dog from a single image or a directory.
Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --dir  path/to/images/
"""

import os
import sys
import argparse
import numpy as np
import cv2
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = "models/svm_cats_dogs.pkl"
IMG_SIZE = (64, 64)
_HOG_WIN    = IMG_SIZE
_HOG_BLOCK  = (16, 16)
_HOG_STRIDE = (8, 8)
_HOG_CELL   = (8, 8)
_HOG_BINS   = 9
LABELS = {0: "Cat", 1: "Dog"}


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    resized = cv2.resize(gray, IMG_SIZE)
    hog = cv2.HOGDescriptor(_HOG_WIN, _HOG_BLOCK, _HOG_STRIDE, _HOG_CELL, _HOG_BINS)
    return hog.compute(resized).flatten()


def predict_image(model, image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        return {"error": f"Cannot read image: {image_path}"}

    features = extract_hog_features(img).reshape(1, -1)
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None

    result = {
        "file": os.path.basename(image_path),
        "prediction": LABELS[pred],
    }
    if proba is not None:
        result["confidence"] = f"{max(proba) * 100:.1f}%"
        result["cat_prob"] = f"{proba[0] * 100:.1f}%"
        result["dog_prob"] = f"{proba[1] * 100:.1f}%"
    return result


def main():
    parser = argparse.ArgumentParser(description="SVM Cat/Dog Predictor")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single image")
    group.add_argument("--dir", help="Path to a directory of images")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to trained model (.pkl)")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        logger.error(f"Model not found at '{args.model}'. Run train.py first.")
        sys.exit(1)

    model = joblib.load(args.model)
    logger.info(f"Model loaded from {args.model}")

    if args.image:
        result = predict_image(model, args.image)
        print("\n── Prediction ──────────────────────")
        for k, v in result.items():
            print(f"  {k:<12}: {v}")

    elif args.dir:
        exts = (".jpg", ".jpeg", ".png")
        files = [f for f in os.listdir(args.dir) if f.lower().endswith(exts)]
        if not files:
            logger.error("No image files found in directory.")
            sys.exit(1)

        print(f"\n── Predictions for {len(files)} images ──")
        for fname in sorted(files):
            path = os.path.join(args.dir, fname)
            r = predict_image(model, path)
            conf = r.get("confidence", "N/A")
            print(f"  {r['file']:<40} → {r['prediction']:<5}  (confidence: {conf})")


if __name__ == "__main__":
    main()
