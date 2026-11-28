"""
Evaluate probability ensembles of the saved grid-feasibility models.

Each non-empty subset of the five model families is evaluated with uniform,
inverse-validation-Brier, and validation-optimized weights. The test split is
used only for final reporting; weights and safety thresholds use validation
predictions only.
"""

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from torch_geometric.data import Batch, Data
from torch.utils.data import DataLoader

from core.feeder_setup import create_ieee13_feeder
from ml.gnn.evaluate import compute_metrics
from ml.gnn.model_zoo import create_model_zoo
from ml.utils.data_loader import TradeDataset, get_flat_features
from ml.utils.graph_features import NUM_NODE_FEATURES, build_edge_index

logger = logging.getLogger(__name__)

MODEL_NAMES = ("gcn", "graphsage", "gat", "grgn", "mlp")
WEIGHT_SCHEMES = ("uniform", "inverse_brier", "optimized_brier")
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints" / "zoo"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = PROJECT_ROOT / "server" / "data" / "synthetic_trades" / "training_data.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "figures" / "ensemble_results.json"


def all_model_subsets(model_names: Sequence[str] = MODEL_NAMES) -> List[Tuple[str, ...]]:
    """Return each non-empty model subset once in a stable order."""
    return [
        subset
        for size in range(1, len(model_names) + 1)
        for subset in itertools.combinations(model_names, size)
    ]


def optimize_brier_weights(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Find non-negative probability weights summing to one by minimizing Brier loss."""
    model_count = probabilities.shape[1]
    initial = np.full(model_count, 1.0 / model_count)

    def objective(weights):
        residual = probabilities @ weights - labels
        return float(np.mean(residual * residual))

    def gradient(weights):
        residual = probabilities @ weights - labels
        return (2.0 / len(labels)) * (probabilities.T @ residual)

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * model_count,
        constraints=[{"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        logger.warning("Brier weight optimization failed (%s); using uniform weights", result.message)
        return initial

    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def make_weight_schemes(
    model_names: Sequence[str],
    validation_probabilities: np.ndarray,
    validation_labels: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Create reproducible uniform and validation-derived weights for a subset."""
    model_count = len(model_names)
    uniform = np.full(model_count, 1.0 / model_count)
    model_brier = np.mean(
        (validation_probabilities - validation_labels[:, None]) ** 2,
        axis=0,
    )
    inverse_brier = 1.0 / np.maximum(model_brier, 1e-8)
    inverse_brier /= inverse_brier.sum()
    return {
        "uniform": uniform,
        "inverse_brier": inverse_brier,
        "optimized_brier": optimize_brier_weights(
            validation_probabilities, validation_labels,
        ),
    }


def safety_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    max_unsafe_accept_rate: float = 0.02,
) -> float:
    """
    Maximize safe-trade acceptance subject to the validation unsafe-accept cap.

    Feasibility is the positive class. An unsafe-accept is an infeasible label
    predicted feasible, i.e. a false positive under the project's convention.
    """
    unsafe_scores = np.sort(probabilities[labels == 0])[::-1]
    if not len(unsafe_scores):
        return 0.0

    allowed_unsafe_accepts = int(np.floor(max_unsafe_accept_rate * len(unsafe_scores)))
    if allowed_unsafe_accepts >= len(unsafe_scores):
        return 0.0

    return float(np.nextafter(unsafe_scores[allowed_unsafe_accepts], np.inf))


def create_pyg_batch(samples: Iterable[dict], edge_index: torch.Tensor) -> Batch:
    """Build the same six-feature graph batches used when training zoo models."""
    data_list = []
    for sample in samples:
        bus_voltages = sample["bus_voltages"]
        features = sample["features"]
        node_features = torch.zeros(
            (len(bus_voltages), NUM_NODE_FEATURES),
            dtype=torch.float32,
        )
        for bus_id in range(len(bus_voltages)):
            node_features[bus_id, 0] = bus_voltages[bus_id]
            node_features[bus_id, 2] = 0.0 if bus_id == 0 else 0.5
            if bus_id == features["seller_bus"]:
                node_features[bus_id, 3] = features["amount_kw"] / 10.0
            elif bus_id == features["buyer_bus"]:
                node_features[bus_id, 3] = -features["amount_kw"] / 10.0
            node_features[bus_id, 4] = float(
                bus_id in (features["seller_bus"], features["buyer_bus"])
            )
            node_features[bus_id, 5] = features["amount_kw"] / 10.0

        data_list.append(Data(
            x=node_features,
            edge_index=edge_index,
            y=sample["label"],
        ))
    return Batch.from_data_list(data_list)


class ProbabilityEnsemble(torch.nn.Module):
    """Weighted average of zoo-model feasibility probabilities."""

    def __init__(self, models: Dict[str, torch.nn.Module], weights: Sequence[float]):
        super().__init__()
        self.model_names = tuple(models)
        if (
            not self.model_names
            or len(self.model_names) != len(weights)
            or len(set(self.model_names)) != len(self.model_names)
        ):
            raise ValueError("Provide one weight for each ensemble member")
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32)
        if not torch.isfinite(weight_tensor).all() or (weight_tensor < 0).any():
            raise ValueError("Ensemble weights must be finite and non-negative")
        if not torch.isclose(weight_tensor.sum(), torch.tensor(1.0), atol=1e-6):
            raise ValueError("Ensemble weights must sum to one")

        self.models = torch.nn.ModuleDict(models)
        self.register_buffer("weights", weight_tensor)

    def forward(
        self,
        graph_batch: Batch,
        flat_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Average member probabilities; the MLP consumes flat feature vectors."""
        probabilities = []
        for name in self.model_names:
            if name == "mlp":
                if flat_features is None:
                    raise ValueError("flat_features are required when the MLP is an ensemble member")
                model_input = flat_features
            else:
                model_input = graph_batch
            probabilities.append(self.models[name](model_input)["probability"].reshape(-1))

        probability = torch.stack(probabilities).mul(self.weights[:, None]).sum(dim=0)
        clipped = probability.clamp(1e-7, 1.0 - 1e-7)
        return {"probability": probability, "logit": torch.logit(clipped)}


def load_model(
    name: str,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    device: torch.device = torch.device("cpu"),
) -> torch.nn.Module:
    """Load one zoo model from its saved state dictionary."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
    checkpoint_path = checkpoint_dir / f"{name}_best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing {name} checkpoint: {checkpoint_path}")

    model = create_model_zoo(name)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


def load_probability_ensemble(
    model_names: Sequence[str],
    weights: Sequence[float],
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    device: torch.device = torch.device("cpu"),
) -> ProbabilityEnsemble:
    """Build a weighted ensemble from the repository's trained checkpoints."""
    models = {
        name: load_model(name, checkpoint_dir=checkpoint_dir, device=device)
        for name in model_names
    }
    return ProbabilityEnsemble(models, weights).to(device).eval()


def load_models(checkpoint_dir: Path, device: torch.device) -> Dict[str, torch.nn.Module]:
    """Load each zoo checkpoint with its matching architecture."""
    return {
        name: load_model(name, checkpoint_dir=checkpoint_dir, device=device)
        for name in MODEL_NAMES
    }


def predict_split(
    dataset: TradeDataset,
    models: Dict[str, torch.nn.Module],
    net,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return aligned probabilities for all five models and their labels."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    edge_index = build_edge_index(net).to(device)
    predictions: Dict[str, List[float]] = {name: [] for name in MODEL_NAMES}
    labels: List[float] = []

    with torch.inference_mode():
        for samples in loader:
            batch = create_pyg_batch(samples, edge_index).to(device)
            for name in MODEL_NAMES:
                if name == "mlp":
                    flat = torch.stack([get_flat_features(sample) for sample in samples]).to(device)
                    output = models[name](flat)
                else:
                    output = models[name](batch)
                predictions[name].extend(output["probability"].reshape(-1).cpu().tolist())
            labels.extend(
                sample["label"].reshape(-1).item()
                for sample in samples
            )

    return (
        np.column_stack([predictions[name] for name in MODEL_NAMES]),
        np.asarray(labels, dtype=np.int64),
    )


def evaluate_ensembles(
    predictions: Dict[str, np.ndarray],
    labels: Dict[str, np.ndarray],
    max_unsafe_accept_rate: float = 0.02,
) -> dict:
    """Evaluate every subset and weighting scheme using validation-only tuning."""
    if len(labels["val"]) == 0 or len(labels["test"]) == 0:
        raise ValueError("Validation and test splits must both contain samples")
    if predictions["val"].shape[0] != len(labels["val"]):
        raise ValueError("Validation predictions and labels are misaligned")
    if predictions["test"].shape[0] != len(labels["test"]):
        raise ValueError("Test predictions and labels are misaligned")

    results = []
    configurations = []
    for subset in all_model_subsets():
        indices = [MODEL_NAMES.index(name) for name in subset]
        val_matrix = predictions["val"][:, indices]
        test_matrix = predictions["test"][:, indices]
        schemes = make_weight_schemes(subset, val_matrix, labels["val"])

        for scheme_name in WEIGHT_SCHEMES:
            weights = schemes[scheme_name]
            val_probability = val_matrix @ weights
            test_probability = test_matrix @ weights
            threshold = safety_threshold(
                labels["val"], val_probability, max_unsafe_accept_rate,
            )
            results.append({
                "models": list(subset),
                "weight_scheme": scheme_name,
                "weights": {
                    name: float(weight)
                    for name, weight in zip(subset, weights)
                },
                "validation": {
                    "brier_score": float(np.mean((val_probability - labels["val"]) ** 2)),
                    "threshold": threshold,
                    "metrics_at_0_5": compute_metrics(labels["val"], val_probability),
                    "metrics_at_safety_threshold": compute_metrics(
                        labels["val"], val_probability, threshold,
                    ),
                },
                "test": {
                    "brier_score": float(np.mean((test_probability - labels["test"]) ** 2)),
                    "metrics_at_0_5": compute_metrics(labels["test"], test_probability),
                    "metrics_at_validation_safety_threshold": compute_metrics(
                        labels["test"], test_probability, threshold,
                    ),
                },
            })
            configurations.append({
                "models": list(subset),
                "weight_scheme": scheme_name,
                "weights": {
                    name: float(weight)
                    for name, weight in zip(subset, weights)
                },
                "threshold": threshold,
            })

    # Select only from validation results: highest feasible acceptance with the
    # unsafe-accept cap, then lower Brier score, then simpler model membership.
    selected_index = max(
        range(len(results)),
        key=lambda i: (
            results[i]["validation"]["metrics_at_safety_threshold"]["recall"],
            -results[i]["validation"]["brier_score"],
            -len(results[i]["models"]),
        ),
    )
    return {
        "ensemble_count": len(all_model_subsets()),
        "weight_config_count": len(configurations),
        "max_unsafe_accept_rate": max_unsafe_accept_rate,
        "base_models": {
            name: {
                "validation": compute_metrics(labels["val"], predictions["val"][:, idx]),
                "test": compute_metrics(labels["test"], predictions["test"][:, idx]),
                "validation_brier_score": float(np.mean(
                    (predictions["val"][:, idx] - labels["val"]) ** 2
                )),
                "test_brier_score": float(np.mean(
                    (predictions["test"][:, idx] - labels["test"]) ** 2
                )),
            }
            for idx, name in enumerate(MODEL_NAMES)
        },
        "selected_by_validation": configurations[selected_index],
        "results": results,
    }


def run_ensemble_evaluation(
    data_path: Path = DEFAULT_DATA_PATH,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    batch_size: int = 128,
    max_unsafe_accept_rate: float = 0.02,
) -> dict:
    """Load saved models/data, evaluate ensembles, and write a JSON report."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(checkpoint_dir, device)
    datasets = {
        split: TradeDataset(str(data_path), split=split)
        for split in ("val", "test")
    }
    net = create_ieee13_feeder()
    predictions = {}
    labels = {}
    for split, dataset in datasets.items():
        predictions[split], labels[split] = predict_split(
            dataset, models, net, device, batch_size,
        )
        logger.info("%s split: %d predictions", split, len(labels[split]))

    report = evaluate_ensembles(
        predictions, labels, max_unsafe_accept_rate=max_unsafe_accept_rate,
    )
    report["data_path"] = str(data_path.resolve())
    report["checkpoint_dir"] = str(checkpoint_dir.resolve())
    report["split_sizes"] = {
        split: int(len(split_labels))
        for split, split_labels in labels.items()
    }
    report["device"] = str(device)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Evaluated %d subsets with %d weighting configurations. Results: %s",
        report["ensemble_count"],
        report["weight_config_count"],
        output_path,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-unsafe-accept-rate", type=float, default=0.02)
    args = parser.parse_args()

    if not 0.0 <= args.max_unsafe_accept_rate <= 1.0:
        parser.error("--max-unsafe-accept-rate must be between 0 and 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_ensemble_evaluation(
        data_path=args.data,
        checkpoint_dir=args.checkpoints,
        output_path=args.output,
        batch_size=args.batch_size,
        max_unsafe_accept_rate=args.max_unsafe_accept_rate,
    )


if __name__ == "__main__":
    main()
