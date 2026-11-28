"""Focused tests for neural boosting and persisted tree inference."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.gnn.boosting import (
    NeuralBoostedModel,
    _make_single_and_pair_subsets,
    evaluate_candidate_subsets,
    load_tree_booster,
    logistic_pseudo_residuals,
    predict_tree_booster,
    select_candidate_pool,
    update_adaboost_weights,
)


class ConstantProbabilityModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        return {
            "probability": torch.full((len(inputs),), self.value),
            "logit": torch.full((len(inputs),), 0.0),
        }


class ConstantLogitModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        logits = torch.full((len(inputs),), self.value)
        return {"logit": logits, "probability": torch.sigmoid(logits)}


def test_adaboost_weight_update_increases_mistake_weights():
    updated = update_adaboost_weights(
        np.full(4, 0.25),
        np.array([True, True, False, False]),
        alpha=np.log(3),
    )

    assert np.isclose(updated.sum(), 1.0)
    assert np.allclose(updated, [0.45, 0.45, 0.05, 0.05])


def test_logistic_pseudo_residuals_are_negative_logit_gradients():
    residuals = logistic_pseudo_residuals(
        np.array([0, 1]),
        np.array([0.0, 0.0]),
    )

    assert np.allclose(residuals, [-0.5, 0.5])


def test_neural_booster_aggregates_adaboost_probabilities():
    booster = NeuralBoostedModel(
        "mlp",
        "adaboost",
        [ConstantProbabilityModel(0.2), ConstantProbabilityModel(0.8)],
        [1.0, 3.0],
    )

    output = booster(torch.zeros((2, 32)))

    assert torch.allclose(output["probability"], torch.full((2,), 0.65))


def test_neural_booster_adds_logit_gradient_stages():
    booster = NeuralBoostedModel(
        "mlp",
        "logit_gradient",
        [ConstantLogitModel(0.4)],
        [0.5],
        initial_logit=0.2,
        learning_rate=0.5,
    )

    output = booster(torch.zeros((2, 32)))

    assert torch.allclose(output["logit"], torch.full((2,), 0.4))
    assert torch.allclose(output["probability"], torch.sigmoid(torch.full((2,), 0.4)))


def test_candidate_pool_keeps_all_sources_and_105_singleton_pair_subsets():
    labels = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    source_counts = {
        "normal": 5,
        "ensemble": 5,
        "bagging": 5,
        "adaboost": 4,
        "logit_gradient": 4,
        "xgboost": 1,
        "lightgbm": 1,
    }
    rng = np.random.default_rng(42)
    candidates = []
    for source, count in source_counts.items():
        for index in range(count):
            probabilities = np.where(labels == 1, 0.85, 0.15)
            probabilities = np.clip(
                probabilities + rng.normal(0.0, 0.02, len(labels)),
                0.0,
                1.0,
            )
            candidates.append({
                "name": f"{source}:{index}",
                "source": source,
                "probabilities": {"val": probabilities, "test": probabilities},
            })

    selected = select_candidate_pool(candidates, labels)
    evaluated = evaluate_candidate_subsets(
        selected,
        {"val": labels, "test": labels},
    )

    assert len(selected) == 14
    assert {
        "normal", "ensemble", "bagging", "adaboost",
        "logit_gradient", "xgboost", "lightgbm",
    }.issubset({candidate["source"] for candidate in selected})
    assert len(_make_single_and_pair_subsets(selected)) == 105
    assert evaluated["subset_count"] == 105
    assert evaluated["weight_config_count"] == 315


def test_tree_boosters_reload_and_predict(tmp_path):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    rng = np.random.default_rng(7)
    features = rng.normal(size=(40, 32)).astype(np.float32)
    labels = (features[:, 0] > 0).astype(np.int64)
    checkpoint_dir = tmp_path / "boosting"

    xgb = XGBClassifier(
        n_estimators=3,
        max_depth=2,
        n_jobs=1,
        tree_method="hist",
        eval_metric="logloss",
        random_state=7,
    )
    xgb.fit(features, labels)
    xgb_path = checkpoint_dir / "xgboost" / "model.json"
    xgb_path.parent.mkdir(parents=True)
    xgb.get_booster().save_model(str(xgb_path))

    lightgbm = LGBMClassifier(
        n_estimators=3,
        num_leaves=7,
        min_child_samples=2,
        n_jobs=1,
        verbosity=-1,
        random_state=7,
    )
    lightgbm.fit(features, labels)
    lightgbm_path = checkpoint_dir / "lightgbm" / "model.txt"
    lightgbm_path.parent.mkdir(parents=True)
    lightgbm.booster_.save_model(str(lightgbm_path))

    for model_name in ("xgboost", "lightgbm"):
        model = load_tree_booster(model_name, checkpoint_dir)
        probabilities = predict_tree_booster(model_name, model, features[:5])

        assert probabilities.shape == (5,)
        assert np.isfinite(probabilities).all()
        assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
