"""
Unit tests for SVM cat/dog classifier.
Run with: pytest tests/
"""

import os
import numpy as np
import pytest
import cv2

# Adjust sys.path so tests can import from the project root
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from train import extract_hog_features, build_pipeline, IMG_SIZE, _HOG_WIN, _HOG_BLOCK, _HOG_STRIDE, _HOG_CELL, _HOG_BINS


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture
def dummy_bgr_image():
    """256×256 random BGR image."""
    return (np.random.rand(256, 256, 3) * 255).astype(np.uint8)


@pytest.fixture
def dummy_gray_image():
    return (np.random.rand(128, 128) * 255).astype(np.uint8)


# ── Feature extraction tests ───────────────────────────────────────────────────
class TestHOGFeatures:
    def test_output_is_1d(self, dummy_bgr_image):
        feat = extract_hog_features(dummy_bgr_image)
        assert feat.ndim == 1

    def test_output_is_float(self, dummy_bgr_image):
        feat = extract_hog_features(dummy_bgr_image)
        assert feat.dtype in [np.float32, np.float64]

    def test_consistent_length_across_sizes(self):
        """HOG features should have the same length regardless of input size."""
        sizes = [(64, 64), (128, 128), (300, 200)]
        lengths = set()
        for h, w in sizes:
            img = (np.random.rand(h, w, 3) * 255).astype(np.uint8)
            lengths.add(len(extract_hog_features(img)))
        assert len(lengths) == 1, "Feature length should be constant across input sizes"

    def test_grayscale_input(self, dummy_gray_image):
        feat = extract_hog_features(dummy_gray_image)
        assert feat.ndim == 1
        assert len(feat) > 0

    def test_features_nonzero(self, dummy_bgr_image):
        feat = extract_hog_features(dummy_bgr_image)
        assert np.any(feat != 0)


# ── Pipeline / model tests ─────────────────────────────────────────────────────
class TestPipeline:
    def test_pipeline_smoke(self):
        """Pipeline trains and predicts without error on dummy data."""
        X = np.random.rand(20, 1764).astype(np.float32)
        y = np.array([0, 1] * 10)
        pipe = build_pipeline(tune=False)
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert preds.shape == (20,)
        assert set(preds).issubset({0, 1})

    def test_pipeline_probability(self):
        """Pipeline should output valid probabilities when predict_proba is called."""
        X = np.random.rand(20, 1764).astype(np.float32)
        y = np.array([0, 1] * 10)
        pipe = build_pipeline(tune=False)
        pipe.fit(X, y)
        proba = pipe.predict_proba(X)
        assert proba.shape == (20, 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_pipeline_classes(self):
        X = np.random.rand(20, 1764).astype(np.float32)
        y = np.array([0, 1] * 10)
        pipe = build_pipeline(tune=False)
        pipe.fit(X, y)
        assert list(pipe.classes_) == [0, 1]


# ── Integration: end-to-end with synthetic images ─────────────────────────────
class TestEndToEnd:
    def _make_synthetic_data(self, n=10):
        X, y = [], []
        for i in range(n):
            img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
            X.append(extract_hog_features(img))
            y.append(i % 2)
        return np.array(X), np.array(y)

    def test_full_training_loop(self):
        X, y = self._make_synthetic_data(20)
        pipe = build_pipeline(tune=False)
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(y)

    def test_model_serialization(self, tmp_path):
        import joblib
        X, y = self._make_synthetic_data(20)
        pipe = build_pipeline(tune=False)
        pipe.fit(X, y)
        path = tmp_path / "model.pkl"
        joblib.dump(pipe, path)
        loaded = joblib.load(path)
        preds_orig = pipe.predict(X)
        preds_load = loaded.predict(X)
        assert np.array_equal(preds_orig, preds_load)
