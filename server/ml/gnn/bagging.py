"""
Train bootstrap ensembles for the five grid-feasibility model families.

Each member is trained from a bootstrap resample of the time-based training
split. Validation selects member checkpoints, tunes family-combination weights
and safety thresholds; the test split is reserved for final evaluation.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch_geometric.data import Batch, Data

from core.feeder_setup import create_ieee13_feeder
from ml.gnn.evaluate import compute_metrics
from ml.gnn.model_zoo import create_model_zoo
from ml.utils.data_loader import TradeDataset, get_flat_features
from ml.utils.graph_features import NUM_NODE_FEATURES, build_edge_index
from ml.gnn.ensemble import (
    MODEL_NAMES,
    all_model_subsets,
    make_weight_schemes,
    safety_threshold,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = PROJECT_ROOT / "server" / "data" / "synthetic_trades" / "training_data.csv"
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints" / "bagging"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "figures" / "bagging_results.json"


def create_pyg_batch(samples: Sequence[dict], edge_index: torch.Tensor) -> Batch:
    """Create training-compatible graph inputs for GCN, SAGE, GAT, and GRGN."""
    data_list = []
    for sample in samples:
        features = sample["features"]
        voltages = sample["bus_voltages"]
        node_features = torch.zeros(
            (len(voltages), NUM_NODE_FEATURES),
            dtype=torch.float32,
        )
        for bus_id in range(len(voltages)):
            node_features[bus_id, 0] = voltages[bus_id]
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


def model_input(
    model_name: str,
    samples: Sequence[dict],
    edge_index: torch.Tensor,
    device: torch.device,
):
    """Return the graph or flat input expected by one zoo architecture."""
    if model_name == "mlp":
        return torch.stack([get_flat_features(sample) for sample in samples]).to(device)
    return create_pyg_batch(samples, edge_index).to(device)


def train_bootstrap_member(
    model_name: str,
    member_index: int,
    train_dataset: TradeDataset,
    val_dataset: TradeDataset,
    edge_index: torch.Tensor,
    checkpoint_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    infeasible_weight: float,
) -> dict:
    """Train one model on a with-replacement bootstrap of training rows."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(0, len(train_dataset), size=len(train_dataset)).tolist()

    effective_batch_size = batch_size
    while model_name == "mlp" and len(bootstrap_indices) % effective_batch_size == 1:
        effective_batch_size += 1
    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        sampler=SubsetRandomSampler(bootstrap_indices),
        collate_fn=list,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=list,
    )

    model = create_model_zoo(model_name).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([1.0 / infeasible_weight], device=device),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(1, patience // 3),
    )

    member_dir = checkpoint_dir / model_name
    member_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = member_dir / f"member_{member_index:02d}.pt"
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics = {}
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_batches = 0
        for samples in train_loader:
            inputs = model_input(model_name, samples, edge_index, device)
            labels = torch.cat([sample["label"].reshape(-1) for sample in samples]).to(device)
            optimizer.zero_grad()
            logits = model(inputs)["logit"].reshape(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_batches += 1

        model.eval()
        val_probabilities = []
        val_labels = []
        with torch.inference_mode():
            for samples in val_loader:
                inputs = model_input(model_name, samples, edge_index, device)
                output = model(inputs)
                val_probabilities.extend(output["probability"].reshape(-1).cpu().tolist())
                val_labels.extend(sample["label"].reshape(-1).item() for sample in samples)

        metrics = compute_metrics(
            np.asarray(val_labels, dtype=np.int64),
            np.asarray(val_probabilities),
        )
        scheduler.step(metrics["f1"])
        if metrics["f1"] > best_val_f1:
            best_val_f1 = metrics["f1"]
            best_epoch = epoch + 1
            best_val_metrics = metrics
            epochs_without_improvement = 0
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()},
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                "%s member %02d epoch %d/%d train_loss=%.4f val_f1=%.4f",
                model_name, member_index, epoch + 1, epochs,
                train_loss / max(1, train_batches), metrics["f1"],
            )
        if epochs_without_improvement >= patience:
            break

    if best_epoch == 0:
        raise RuntimeError(f"No best checkpoint was produced for {model_name} member {member_index}")

    return {
        "model": model_name,
        "member": member_index,
        "seed": seed,
        "bootstrap_size": len(bootstrap_indices),
        "epochs_trained": epoch + 1,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_val_metrics,
        "checkpoint": str(checkpoint_path.resolve()),
    }


class BaggedModel(nn.Module):
    """Uniform probability average over bootstrap members of one architecture."""

    def __init__(self, model_name: str, members: Sequence[nn.Module]):
        super().__init__()
        if model_name not in MODEL_NAMES or not members:
            raise ValueError("A bagged family needs a known model name and at least one member")
        self.model_name = model_name
        self.members = nn.ModuleList(members)

    def forward(
        self,
        graph_batch: Batch,
        flat_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.model_name == "mlp":
            if flat_features is None:
                raise ValueError("flat_features are required for an MLP bag")
            inputs = flat_features
        else:
            inputs = graph_batch
        member_probabilities = [
            member(inputs)["probability"].reshape(-1)
            for member in self.members
        ]
        probability = torch.stack(member_probabilities).mean(dim=0)
        clipped = probability.clamp(1e-7, 1.0 - 1e-7)
        return {"probability": probability, "logit": torch.logit(clipped)}


class BaggedFamilyEnsemble(nn.Module):
    """Weighted probability ensemble over one or more bagged model families."""

    def __init__(self, families: Dict[str, BaggedModel], weights: Sequence[float]):
        super().__init__()
        self.family_names = tuple(families)
        if (
            not self.family_names
            or len(self.family_names) != len(weights)
            or len(set(self.family_names)) != len(self.family_names)
        ):
            raise ValueError("Provide one weight for each unique bagged family")
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32)
        if not torch.isfinite(weight_tensor).all() or (weight_tensor < 0).any():
            raise ValueError("Ensemble weights must be finite and non-negative")
        if not torch.isclose(weight_tensor.sum(), torch.tensor(1.0), atol=1e-6):
            raise ValueError("Ensemble weights must sum to one")
        self.families = nn.ModuleDict(families)
        self.register_buffer("weights", weight_tensor)

    def forward(
        self,
        graph_batch: Batch,
        flat_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        probabilities = [
            self.families[name](graph_batch, flat_features)["probability"].reshape(-1)
            for name in self.family_names
        ]
        probability = torch.stack(probabilities).mul(self.weights[:, None]).sum(dim=0)
        clipped = probability.clamp(1e-7, 1.0 - 1e-7)
        return {"probability": probability, "logit": torch.logit(clipped)}


def load_bagged_family(
    model_name: str,
    members: int,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    device: torch.device = torch.device("cpu"),
) -> BaggedModel:
    """Load a family of bootstrap checkpoints from disk."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {MODEL_NAMES}")
    if members < 1:
        raise ValueError("members must be at least one")
    loaded_members = []
    for member_index in range(1, members + 1):
        checkpoint_path = checkpoint_dir / model_name / f"member_{member_index:02d}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing bagging checkpoint: {checkpoint_path}")
        model = create_model_zoo(model_name)
        model.load_state_dict(torch.load(
            checkpoint_path, map_location=device, weights_only=True,
        ))
        loaded_members.append(model.to(device).eval())
    return BaggedModel(model_name, loaded_members).to(device).eval()


def load_bagged_ensemble(
    model_names: Sequence[str],
    weights: Sequence[float],
    members: int,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    device: torch.device = torch.device("cpu"),
) -> BaggedFamilyEnsemble:
    """Load a weighted ensemble of bagged model families."""
    families = {
        name: load_bagged_family(name, members, checkpoint_dir, device)
        for name in model_names
    }
    return BaggedFamilyEnsemble(families, weights).to(device).eval()


def predict_families(
    families: Dict[str, BaggedModel],
    dataset: TradeDataset,
    edge_index: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Predict all bagged families over one aligned dataset split."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    probabilities: Dict[str, List[float]] = {name: [] for name in MODEL_NAMES}
    labels: List[float] = []
    for family in families.values():
        family.eval()

    with torch.inference_mode():
        for samples in loader:
            graph = create_pyg_batch(samples, edge_index).to(device)
            flat = None
            if "mlp" in families:
                flat = torch.stack([get_flat_features(sample) for sample in samples]).to(device)
            for name, family in families.items():
                output = family(graph, flat)
                probabilities[name].extend(output["probability"].cpu().tolist())
            labels.extend(sample["label"].reshape(-1).item() for sample in samples)

    return (
        {name: np.asarray(values) for name, values in probabilities.items()},
        np.asarray(labels, dtype=np.int64),
    )


def evaluate_bagged_combinations(
    predictions: Dict[str, Dict[str, np.ndarray]],
    labels: Dict[str, np.ndarray],
    max_unsafe_accept_rate: float,
) -> dict:
    """Evaluate every non-empty subset of bagged families with three weight schemes."""
    if len(labels["val"]) == 0 or len(labels["test"]) == 0:
        raise ValueError("Validation and test splits must both contain samples")

    results = []
    for subset in all_model_subsets():
        val_matrix = np.column_stack([predictions["val"][name] for name in subset])
        test_matrix = np.column_stack([predictions["test"][name] for name in subset])
        schemes = make_weight_schemes(subset, val_matrix, labels["val"])
        for scheme_name, weights in schemes.items():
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

    selected_index = max(
        range(len(results)),
        key=lambda index: (
            results[index]["validation"]["metrics_at_safety_threshold"]["recall"],
            -results[index]["validation"]["brier_score"],
            -len(results[index]["models"]),
        ),
    )
    return {
        "combination_count": len(all_model_subsets()),
        "weight_config_count": len(results),
        "max_unsafe_accept_rate": max_unsafe_accept_rate,
        "bagged_families": {
            name: {
                "validation": compute_metrics(labels["val"], predictions["val"][name]),
                "test": compute_metrics(labels["test"], predictions["test"][name]),
                "validation_brier_score": float(np.mean(
                    (predictions["val"][name] - labels["val"]) ** 2
                )),
                "test_brier_score": float(np.mean(
                    (predictions["test"][name] - labels["test"]) ** 2
                )),
            }
            for name in MODEL_NAMES
        },
        "selected_by_validation": {
            key: results[selected_index][key]
            for key in ("models", "weight_scheme", "weights")
        } | {
            "threshold": results[selected_index]["validation"]["threshold"],
        },
        "results": results,
    }


def run_bagging(
    data_path: Path = DEFAULT_DATA_PATH,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    members: int = 5,
    epochs: int = 50,
    patience: int = 10,
    batch_size: int = 256,
    seed: int = 42,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    infeasible_weight: float = 3.0,
    max_unsafe_accept_rate: float = 0.02,
) -> dict:
    """Train all bootstrap members, evaluate the bags, and write a JSON report."""
    if members < 1 or epochs < 1 or patience < 1 or batch_size < 2:
        raise ValueError("members, epochs, and patience must be positive; batch_size must be at least 2")
    if infeasible_weight <= 0 or not 0.0 <= max_unsafe_accept_rate <= 1.0:
        raise ValueError("Invalid infeasible_weight or max_unsafe_accept_rate")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = TradeDataset(str(data_path), split="train")
    val_dataset = TradeDataset(str(data_path), split="val")
    test_dataset = TradeDataset(str(data_path), split="test")
    net = create_ieee13_feeder()
    edge_index = build_edge_index(net)

    member_results = []
    for model_index, model_name in enumerate(MODEL_NAMES):
        for member_index in range(1, members + 1):
            member_seed = seed + model_index * 100_000 + member_index
            logger.info(
                "Training bootstrap member %d/%d for %s (seed=%d)",
                member_index, members, model_name, member_seed,
            )
            member_results.append(train_bootstrap_member(
                model_name=model_name,
                member_index=member_index,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                edge_index=edge_index,
                checkpoint_dir=checkpoint_dir,
                device=device,
                seed=member_seed,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                infeasible_weight=infeasible_weight,
            ))

    families = {
        name: load_bagged_family(name, members, checkpoint_dir, device)
        for name in MODEL_NAMES
    }
    predictions: Dict[str, Dict[str, np.ndarray]] = {}
    labels: Dict[str, np.ndarray] = {}
    for split, dataset in (("val", val_dataset), ("test", test_dataset)):
        predictions[split], labels[split] = predict_families(
            families, dataset, edge_index, device, batch_size,
        )
        logger.info("%s split: %d predictions", split, len(labels[split]))

    report = evaluate_bagged_combinations(
        predictions, labels, max_unsafe_accept_rate,
    )
    report.update({
        "method": "bootstrap sampling with replacement; uniform probability average within each family",
        "members_per_family": members,
        "member_count": len(member_results),
        "member_training": member_results,
        "training": {
            "data_path": str(data_path.resolve()),
            "checkpoint_dir": str(checkpoint_dir.resolve()),
            "seed": seed,
            "max_epochs": epochs,
            "early_stopping_patience": patience,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "infeasible_weight": infeasible_weight,
            "device": str(device),
        },
        "split_sizes": {split: int(len(values)) for split, values in labels.items()},
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Trained %d members; evaluated %d combinations / %d weight configurations. Results: %s",
        report["member_count"], report["combination_count"],
        report["weight_config_count"], output_path,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-unsafe-accept-rate", type=float, default=0.02)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_bagging(
            data_path=args.data,
            checkpoint_dir=args.checkpoints,
            output_path=args.output,
            members=args.members,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            seed=args.seed,
            max_unsafe_accept_rate=args.max_unsafe_accept_rate,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
