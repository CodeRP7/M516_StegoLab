"""Tests for training, scoring and evaluation, on small synthetic tables."""

import numpy as np
import pandas as pd
import pytest

from src import config, detector


def make_table(n_images=80, seed=0):
    """Feature table where only weighted_stego_rate tracks the embedding rate."""
    rng = np.random.default_rng(seed)
    variants = [("none", 0.0)] + [("replacement", rate) for rate in config.DETECTION_RATES]
    rows = []
    for image_id in range(n_images):
        content = rng.normal(size=len(detector.ALL_FEATURES))
        for method, rate in variants:
            row = dict(zip(detector.ALL_FEATURES, content + rng.normal(scale=0.01, size=content.size)))
            row["weighted_stego_rate"] = rate + rng.normal(scale=0.02)
            rows.append({"image_id": image_id, "scene_group": image_id // 2, "method": method,
                         "rate": rate, "label": int(method != "none"), **row})
    return pd.DataFrame(rows)


def test_feature_sets():
    assert len(detector.FEATURE_SETS["all"]) == 30
    assert len(detector.FEATURE_SETS["general"]) == 27
    assert not set(detector.FEATURE_SETS["general"]) & set(detector.RATE_ESTIMATORS)


def test_pairs_are_balanced_and_complete():
    table = make_table()
    for rows in (detector.balanced_pairs(table, 0.1), detector.mixed_rate_pairs(table)):
        assert rows["label"].value_counts().to_dict() == {0: 80, 1: 80}
        assert (rows.groupby("image_id")["label"].nunique() == 2).all()  # one cover, one stego
    mixed = detector.mixed_rate_pairs(table)
    assert (mixed[mixed["label"] == 1]["rate"].value_counts() == 10).all()
    with pytest.raises(ValueError):
        detector.balanced_pairs(table, 0.33)


@pytest.mark.parametrize("name", detector.MODEL_NAMES)
def test_models_learn_and_generalise(name):
    trained = detector.train_detector(detector.balanced_pairs(make_table(), 0.2), name, n_jobs=1)
    unseen = detector.balanced_pairs(make_table(seed=1), 0.2)
    metrics = detector.evaluate(unseen["label"], trained.score(unseen))
    assert metrics["roc_auc"] > 0.97 and metrics["accuracy"] > 0.9


def test_training_never_splits_a_scene_across_folds(monkeypatch):
    seen = []
    original = detector.GroupKFold.split

    def spy(self, X, y=None, groups=None):
        for train, held_out in original(self, X, y, groups):
            seen.append(set(np.asarray(groups)[train]) & set(np.asarray(groups)[held_out]))
            yield train, held_out

    monkeypatch.setattr(detector.GroupKFold, "split", spy)
    detector.train_detector(detector.balanced_pairs(make_table(), 0.2), "Logistic Regression", n_jobs=1)
    assert len(seen) == 5 and not any(seen)


def test_baseline_picks_the_informative_feature():
    baseline = detector.train_single_feature_baseline(detector.balanced_pairs(make_table(), 0.2))
    assert baseline.features == ["weighted_stego_rate"]


def test_evaluate_known_confusion_matrix():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([-2, -1, -1, 1, -1, 1, 2, 3])  # one false alarm, one miss
    metrics = detector.evaluate(labels, scores)
    assert metrics["accuracy"] == metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.75


def test_bootstrap_keeps_scenes_whole():
    groups = np.array([5, 5, 7, 7, 7, 9])
    for rows in detector.scene_bootstrap(groups, repeats=20):
        counts = np.bincount(rows, minlength=6)
        assert counts[0] == counts[1] and counts[2] == counts[3] == counts[4]


def test_saved_detector_gives_the_same_scores(tmp_path):
    table = make_table()
    trained = detector.train_detector(detector.mixed_rate_pairs(table), "Logistic Regression", n_jobs=1)
    detector.save_detector(trained, tmp_path / "d.joblib")
    loaded = detector.load_detector(tmp_path / "d.joblib")
    np.testing.assert_array_equal(loaded.score(table), trained.score(table))
    assert np.isfinite(loaded.score_image(np.zeros((64, 64), np.uint8)))
    with pytest.raises(FileNotFoundError):
        detector.load_detector(tmp_path / "missing.joblib")
