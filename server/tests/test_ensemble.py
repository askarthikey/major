"""Focused tests for model-subset enumeration and validation-tuned ensembles."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.gnn.ensemble import (
    ProbabilityEnsemble,
    all_model_subsets,
    make_weight_schemes,
    safety_threshold,
)


def test_all_nonempty_subsets_are_unique():
    subsets = all_model_subsets()

    assert len(subsets) == 31
    assert len(set(subsets)) == 31
    assert subsets[-1] == ("gcn", "graphsage", "gat", "grgn", "mlp")


def test_weight_schemes_are_nonnegative_and_sum_to_one():
    labels = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    probabilities = np.array([
        [0.1, 0.2],
        [0.2, 0.3],
        [0.7, 0.8],
        [0.8, 0.7],
        [0.9, 0.9],
    ])

    schemes = make_weight_schemes(("gcn", "graphsage"), probabilities, labels)

    assert set(schemes) == {"uniform", "inverse_brier", "optimized_brier"}
    for weights in schemes.values():
        assert np.all(weights >= 0)
        assert np.isclose(weights.sum(), 1.0)


def test_safety_threshold_respects_validation_unsafe_accept_cap():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([0.9, 0.8, 0.2, 0.1, 0.95, 0.85, 0.5, 0.3])

    threshold = safety_threshold(labels, probabilities, max_unsafe_accept_rate=0.25)
    accepted_unsafe = np.sum((probabilities >= threshold) & (labels == 0))

    assert accepted_unsafe <= 1
    assert np.sum((probabilities >= threshold) & (labels == 1)) == 2


def test_probability_ensemble_returns_weighted_member_average():
    class ConstantModel(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def forward(self, inputs):
            return {"probability": torch.full((len(inputs),), self.value)}

    ensemble = ProbabilityEnsemble(
        {"gcn": ConstantModel(0.25), "mlp": ConstantModel(0.75)},
        [0.2, 0.8],
    )
    probabilities = ensemble(torch.zeros((3, 1)), torch.zeros((3, 32)))["probability"]

    assert torch.allclose(probabilities, torch.full((3,), 0.65))
