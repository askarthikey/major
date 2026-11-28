"""Focused tests for bootstrap-family probability aggregation."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.gnn.bagging import BaggedFamilyEnsemble, BaggedModel


class ConstantModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        return {"probability": torch.full((len(inputs),), self.value)}


def test_bagged_family_averages_bootstrap_members():
    family = BaggedModel(
        "gcn",
        [ConstantModel(0.2), ConstantModel(0.8), ConstantModel(0.4)],
    )

    probabilities = family(torch.zeros((2, 1)))["probability"]

    assert torch.allclose(probabilities, torch.full((2,), 0.46666667))


def test_combined_bagged_families_apply_configured_weights():
    ensemble = BaggedFamilyEnsemble(
        {
            "gcn": BaggedModel("gcn", [ConstantModel(0.2)]),
            "mlp": BaggedModel("mlp", [ConstantModel(0.8)]),
        },
        [0.25, 0.75],
    )

    probabilities = ensemble(
        torch.zeros((2, 1)),
        flat_features=torch.zeros((2, 32)),
    )["probability"]

    assert torch.allclose(probabilities, torch.full((2,), 0.65))
