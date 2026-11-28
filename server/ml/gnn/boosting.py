"""Train neural and tree-based boosters and compare a validation-screened pool."""

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import expit
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from core.feeder_setup import create_ieee13_feeder
from ml.gnn.bagging import (
    create_pyg_batch,
    load_bagged_family,
    predict_families,
)
from ml.gnn.ensemble import (
    MODEL_NAMES,
    load_models,
    make_weight_schemes,
    predict_split,
    safety_threshold,
)
from ml.gnn.evaluate import compute_metrics
from ml.gnn.model_zoo import create_model_zoo
from ml.utils.data_loader import TradeDataset, get_flat_features
from ml.utils.graph_features import build_edge_index

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = PROJECT_ROOT / "server" / "data" / "synthetic_trades" / "training_data.csv"
DEFAULT_ZOO_CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints" / "zoo"
DEFAULT_BAGGING_CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints" / "bagging"
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints" / "boosting"
DEFAULT_ENSEMBLE_REPORT = PROJECT_ROOT / "evaluation" / "figures" / "ensemble_results.json"
DEFAULT_BAGGING_REPORT = PROJECT_ROOT / "evaluation" / "figures" / "bagging_results.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "figures" / "boosting_results.json"
NEURAL_ARCHITECTURES = ("graphsage", "gat", "grgn", "mlp")
NEURAL_METHODS = ("adaboost", "logit_gradient")
MAX_CANDIDATES = 14
MAX_PRIOR_CONFIGS = 5


class IndexedDataset(Dataset):
    """Expose stable row indices so stage weights and residuals stay aligned."""

    def __init__(self, dataset: TradeDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return index, self.dataset[index]


class NeuralBoostedModel(nn.Module):
    """Probability interface for AdaBoost or additive-logit neural stages."""

    def __init__(
        self,
        architecture: str,
        method: str,
        stages: Sequence[nn.Module],
        stage_weights: Sequence[float],
        initial_logit: float = 0.0,
        learning_rate: float = 0.3,
    ):
        super().__init__()
        if architecture not in NEURAL_ARCHITECTURES or method not in NEURAL_METHODS:
            raise ValueError("Unknown neural boosting architecture or method")
        if method == "adaboost" and not stages:
            raise ValueError("AdaBoost needs at least one fitted stage")
        if len(stages) != len(stage_weights):
            raise ValueError("Each boosting stage must have one stage weight")
        if any(not np.isfinite(weight) or weight <= 0 for weight in stage_weights):
            raise ValueError("Stage weights must be positive and finite")
        if not np.isfinite(initial_logit) or learning_rate <= 0:
            raise ValueError("Invalid initial logit or learning rate")

        self.architecture = architecture
        self.method = method
        self.stages = nn.ModuleList(stages)
        weight_tensor = torch.as_tensor(stage_weights, dtype=torch.float32)
        self.register_buffer("stage_weights", weight_tensor)
        self.initial_logit = float(initial_logit)
        self.learning_rate = float(learning_rate)

    def forward(
        self,
        graph_batch,
        flat_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.architecture == "mlp":
            model_input = flat_features if flat_features is not None else graph_batch
            batch_size = model_input.shape[0]
            dtype = model_input.dtype
            device = model_input.device
        else:
            model_input = graph_batch
            batch_size = graph_batch.num_graphs
            dtype = graph_batch.x.dtype
            device = graph_batch.x.device

        if self.method == "adaboost":
            probabilities = torch.stack([
                stage(model_input)["probability"].reshape(-1)
                for stage in self.stages
            ])
            weights = self.stage_weights / self.stage_weights.sum()
            probability = (probabilities * weights[:, None]).sum(dim=0)
            logit = torch.logit(probability.clamp(1e-7, 1.0 - 1e-7))
        else:
            logit = torch.full(
                (batch_size,),
                self.initial_logit,
                dtype=dtype,
                device=device,
            )
            for stage in self.stages:
                logit = logit + self.learning_rate * stage(model_input)["logit"].reshape(-1)
            probability = torch.sigmoid(logit)
        return {"logit": logit, "probability": probability}


def _unpack_indexed_batch(batch) -> Tuple[List[int], List[dict]]:
    indices = [int(item[0]) for item in batch]
    samples = [item[1] for item in batch]
    return indices, samples


def _model_input(
    architecture: str,
    samples: Sequence[dict],
    edge_index: torch.Tensor,
    device: torch.device,
):
    if architecture == "mlp":
        return torch.stack([get_flat_features(sample) for sample in samples]).to(device)
    return create_pyg_batch(samples, edge_index).to(device)


def _predict_stage_logits(
    model: nn.Module,
    architecture: str,
    dataset: TradeDataset,
    edge_index: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    logits: List[float] = []
    labels: List[int] = []
    model.eval()
    with torch.inference_mode():
        for samples in loader:
            inputs = _model_input(architecture, samples, edge_index, device)
            output = model(inputs)
            logits.extend(output["logit"].reshape(-1).cpu().tolist())
            labels.extend(
                int(sample["label"].reshape(-1).item())
                for sample in samples
            )
    return np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _score_probabilities(labels: np.ndarray, probabilities: np.ndarray) -> Tuple[dict, float]:
    metrics = compute_metrics(labels, probabilities)
    brier = float(np.mean((probabilities - labels) ** 2))
    return metrics, brier


def _is_better_validation(
    metrics: dict,
    brier: float,
    best_metrics: Optional[dict],
    best_brier: float,
) -> bool:
    if best_metrics is None:
        return True
    return (
        metrics["f1"] > best_metrics["f1"]
        or (
            metrics["f1"] == best_metrics["f1"]
            and brier < best_brier - 1e-10
        )
    )


def _fit_neural_stage(
    architecture: str,
    train_dataset: TradeDataset,
    val_dataset: TradeDataset,
    edge_index: torch.Tensor,
    device: torch.device,
    checkpoint_path: Path,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    targets: np.ndarray,
    sample_weights: np.ndarray,
    loss_kind: str,
    val_base_logits: Optional[np.ndarray] = None,
    stage_learning_rate: float = 0.3,
) -> Tuple[nn.Module, dict]:
    """Fit one stage with weighted BCE or weighted logistic pseudo-residual MSE."""
    if loss_kind not in {"bce", "residual"}:
        raise ValueError("loss_kind must be 'bce' or 'residual'")
    if len(targets) != len(train_dataset) or len(sample_weights) != len(train_dataset):
        raise ValueError("Training targets and weights must align with the training split")
    if loss_kind == "residual" and (
        val_base_logits is None or len(val_base_logits) != len(val_dataset)
    ):
        raise ValueError("Residual stages require aligned validation logits")
    if not np.isfinite(sample_weights).all() or np.any(sample_weights <= 0):
        raise ValueError("Training sample weights must be positive and finite")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    effective_batch_size = batch_size
    while (
        architecture == "mlp"
        and len(train_dataset) % effective_batch_size == 1
    ):
        effective_batch_size += 1
    train_loader = DataLoader(
        IndexedDataset(train_dataset),
        batch_size=effective_batch_size,
        shuffle=True,
        collate_fn=list,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    model = create_model_zoo(architecture).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(1, patience // 3),
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_metrics: Optional[dict] = None
    best_brier = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    target_tensor = torch.as_tensor(targets, dtype=torch.float32)
    weight_tensor = torch.as_tensor(sample_weights, dtype=torch.float32)
    val_labels = np.asarray([
        int(val_dataset[index]["label"].reshape(-1).item())
        for index in range(len(val_dataset))
    ], dtype=np.int64)

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            indices, samples = _unpack_indexed_batch(batch)
            inputs = _model_input(architecture, samples, edge_index, device)
            index_tensor = torch.as_tensor(indices, dtype=torch.long)
            batch_targets = target_tensor[index_tensor].to(device)
            batch_weights = weight_tensor[index_tensor].to(device)
            logits = model(inputs)["logit"].reshape(-1)
            if loss_kind == "bce":
                losses = nn.functional.binary_cross_entropy_with_logits(
                    logits, batch_targets, reduction="none",
                )
            else:
                losses = (logits - batch_targets).square()
            loss = (losses * batch_weights).sum() / batch_weights.sum().clamp_min(1e-12)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        stage_logits: List[float] = []
        with torch.inference_mode():
            for samples in val_loader:
                inputs = _model_input(architecture, samples, edge_index, device)
                stage_logits.extend(
                    model(inputs)["logit"].reshape(-1).cpu().tolist()
                )
        stage_logits_array = np.asarray(stage_logits, dtype=np.float64)
        if loss_kind == "bce":
            probabilities = expit(stage_logits_array)
        else:
            probabilities = expit(
                val_base_logits + stage_learning_rate * stage_logits_array
            )
        metrics, brier = _score_probabilities(val_labels, probabilities)
        scheduler.step(metrics["f1"])

        if _is_better_validation(metrics, brier, best_metrics, best_brier):
            best_metrics = metrics
            best_brier = brier
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()},
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                "%s epoch %d/%d train_loss=%.5f val_f1=%.4f val_brier=%.5f",
                architecture, epoch + 1, epochs, float(loss.detach().cpu()),
                metrics["f1"], brier,
            )
        if epochs_without_improvement >= patience:
            break

    if best_epoch == 0 or best_metrics is None:
        raise RuntimeError(f"No validation checkpoint was produced for {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, {
        "epochs_trained": epoch + 1,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "best_validation_brier_score": best_brier,
        "checkpoint": str(checkpoint_path.resolve()),
    }


def _initial_cost_sensitive_logit(labels: np.ndarray, infeasible_weight: float) -> float:
    feasible = float(np.sum(labels == 1))
    infeasible = float(np.sum(labels == 0)) * infeasible_weight
    if feasible <= 0 or infeasible <= 0:
        raise ValueError("Training data must contain both feasibility classes")
    return float(np.log(feasible / infeasible))


def update_adaboost_weights(
    sample_weights: np.ndarray,
    misclassified: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Increase mistaken-row weights and return a normalized distribution."""
    weights = np.asarray(sample_weights, dtype=np.float64)
    mistakes = np.asarray(misclassified, dtype=bool)
    if weights.ndim != 1 or mistakes.shape != weights.shape:
        raise ValueError("AdaBoost weights and mistakes must be aligned vectors")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("AdaBoost weights must be positive and finite")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("AdaBoost alpha must be positive and finite")
    updated = weights * np.exp(np.where(mistakes, alpha, -alpha))
    return updated / updated.sum()


def logistic_pseudo_residuals(labels: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Return negative gradients of binary logistic loss with respect to logits."""
    labels = np.asarray(labels, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    if labels.shape != logits.shape or labels.ndim != 1:
        raise ValueError("Labels and logits must be aligned vectors")
    if not np.isfinite(labels).all() or not np.isfinite(logits).all():
        raise ValueError("Labels and logits must be finite")
    if np.any((labels != 0) & (labels != 1)):
        raise ValueError("Labels must be binary")
    return labels - expit(logits)


def train_adaboost_neural(
    architecture: str,
    train_dataset: TradeDataset,
    val_dataset: TradeDataset,
    edge_index: torch.Tensor,
    checkpoint_dir: Path,
    device: torch.device,
    seed: int,
    stages: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    infeasible_weight: float,
) -> Tuple[Optional[NeuralBoostedModel], dict]:
    """Train a neural AdaBoost.M1-style classifier using weighted BCE stages."""
    train_labels = np.asarray([
        int(train_dataset[index]["label"].reshape(-1).item())
        for index in range(len(train_dataset))
    ], dtype=np.int64)
    sample_weights = np.where(train_labels == 0, infeasible_weight, 1.0).astype(np.float64)
    sample_weights /= sample_weights.sum()
    fitted_stages: List[nn.Module] = []
    stage_alphas: List[float] = []
    stage_results = []
    stage_val_probabilities: List[np.ndarray] = []
    current_val_metrics: Optional[dict] = None
    current_val_brier = float("inf")

    for stage_index in range(stages):
        checkpoint = checkpoint_dir / "adaboost" / architecture / f"stage_{stage_index + 1:02d}.pt"
        stage, fit_result = _fit_neural_stage(
            architecture=architecture,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            edge_index=edge_index,
            device=device,
            checkpoint_path=checkpoint,
            seed=seed + stage_index,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            targets=train_labels.astype(np.float32),
            sample_weights=sample_weights,
            loss_kind="bce",
        )

        train_logits, aligned_train_labels = _predict_stage_logits(
            stage, architecture, train_dataset, edge_index, device, batch_size,
        )
        val_logits, val_labels = _predict_stage_logits(
            stage, architecture, val_dataset, edge_index, device, batch_size,
        )
        if not np.array_equal(aligned_train_labels, train_labels):
            raise RuntimeError("Training labels changed order during AdaBoost")
        predicted = (expit(train_logits) >= 0.5).astype(np.int64)
        misclassified = predicted != train_labels
        error = float(np.sum(sample_weights * misclassified) / sample_weights.sum())
        if error >= 0.5:
            checkpoint.unlink(missing_ok=True)
            if not fitted_stages:
                logger.warning(
                    "AdaBoost %s produced no weak learner (weighted error %.4f)",
                    architecture, error,
                )
                return None, {
                    "architecture": architecture,
                    "method": "adaboost",
                    "stage_count": 0,
                    "status": "no_weak_learner",
                    "attempted_stage": {
                        **fit_result,
                        "stage": stage_index + 1,
                        "weighted_error": error,
                    },
                    "checkpoint_dir": str(
                        (checkpoint_dir / "adaboost" / architecture).resolve()
                    ),
                }
            break
        clipped_error = max(error, 1e-12)
        alpha = float(0.5 * np.log((1.0 - clipped_error) / clipped_error))
        if len(stage_val_probabilities) == 0:
            candidate_val_probs = expit(val_logits)
        else:
            candidate_val_probs = np.average(
                np.vstack(stage_val_probabilities + [expit(val_logits)]),
                axis=0,
                weights=np.asarray(stage_alphas + [alpha]),
            )
        candidate_metrics, candidate_brier = _score_probabilities(
            val_labels, candidate_val_probs,
        )
        if not _is_better_validation(
            candidate_metrics, candidate_brier, current_val_metrics, current_val_brier,
        ):
            checkpoint.unlink(missing_ok=True)
            logger.info("Stopping AdaBoost %s after validation score stopped improving", architecture)
            break

        fitted_stages.append(stage)
        stage_alphas.append(alpha)
        stage_val_probabilities.append(expit(val_logits))
        current_val_metrics = candidate_metrics
        current_val_brier = candidate_brier
        stage_results.append({
            **fit_result,
            "stage": stage_index + 1,
            "weighted_error": error,
            "alpha": alpha,
        })
        sample_weights = update_adaboost_weights(sample_weights, misclassified, alpha)
        if error <= 1e-12:
            break

    if not fitted_stages:
        raise RuntimeError(f"AdaBoost did not retain any stage for {architecture}")
    model = NeuralBoostedModel(
        architecture, "adaboost", fitted_stages, stage_alphas,
    ).to(device).eval()
    return model, {
        "architecture": architecture,
        "method": "adaboost",
        "status": "trained",
        "stage_count": len(fitted_stages),
        "stages": stage_results,
        "checkpoint_dir": str((checkpoint_dir / "adaboost" / architecture).resolve()),
    }


def train_logit_gradient_neural(
    architecture: str,
    train_dataset: TradeDataset,
    val_dataset: TradeDataset,
    edge_index: torch.Tensor,
    checkpoint_dir: Path,
    device: torch.device,
    seed: int,
    stages: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    infeasible_weight: float,
    stage_learning_rate: float = 0.3,
) -> Tuple[NeuralBoostedModel, dict]:
    """Fit neural base learners to logistic negative-gradient residuals."""
    train_labels = np.asarray([
        int(train_dataset[index]["label"].reshape(-1).item())
        for index in range(len(train_dataset))
    ], dtype=np.int64)
    val_labels = np.asarray([
        int(val_dataset[index]["label"].reshape(-1).item())
        for index in range(len(val_dataset))
    ], dtype=np.int64)
    initial_logit = _initial_cost_sensitive_logit(train_labels, infeasible_weight)
    train_logits = np.full(len(train_labels), initial_logit, dtype=np.float64)
    val_logits = np.full(len(val_labels), initial_logit, dtype=np.float64)
    class_weights = np.where(train_labels == 0, infeasible_weight, 1.0).astype(np.float32)
    fitted_stages: List[nn.Module] = []
    stage_results = []
    current_metrics, current_brier = _score_probabilities(val_labels, expit(val_logits))

    for stage_index in range(stages):
        pseudo_residuals = logistic_pseudo_residuals(train_labels, train_logits)
        checkpoint = (
            checkpoint_dir / "logit_gradient" / architecture
            / f"stage_{stage_index + 1:02d}.pt"
        )
        stage, fit_result = _fit_neural_stage(
            architecture=architecture,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            edge_index=edge_index,
            device=device,
            checkpoint_path=checkpoint,
            seed=seed + stage_index,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            targets=pseudo_residuals.astype(np.float32),
            sample_weights=class_weights,
            loss_kind="residual",
            val_base_logits=val_logits,
            stage_learning_rate=stage_learning_rate,
        )
        train_stage_logits, _ = _predict_stage_logits(
            stage, architecture, train_dataset, edge_index, device, batch_size,
        )
        val_stage_logits, _ = _predict_stage_logits(
            stage, architecture, val_dataset, edge_index, device, batch_size,
        )
        candidate_train_logits = train_logits + stage_learning_rate * train_stage_logits
        candidate_val_logits = val_logits + stage_learning_rate * val_stage_logits
        candidate_metrics, candidate_brier = _score_probabilities(
            val_labels, expit(candidate_val_logits),
        )
        if not _is_better_validation(
            candidate_metrics, candidate_brier, current_metrics, current_brier,
        ):
            checkpoint.unlink(missing_ok=True)
            logger.info(
                "Stopping logit-gradient boosting %s after validation score stopped improving",
                architecture,
            )
            break

        fitted_stages.append(stage)
        stage_results.append({
            **fit_result,
            "stage": stage_index + 1,
            "validation_f1_after_stage": candidate_metrics["f1"],
            "validation_brier_after_stage": candidate_brier,
            "learning_rate": stage_learning_rate,
        })
        train_logits = candidate_train_logits
        val_logits = candidate_val_logits
        current_metrics = candidate_metrics
        current_brier = candidate_brier

    model = NeuralBoostedModel(
        architecture,
        "logit_gradient",
        fitted_stages,
        [stage_learning_rate] * len(fitted_stages),
        initial_logit=initial_logit,
        learning_rate=stage_learning_rate,
    ).to(device).eval()
    return model, {
        "architecture": architecture,
        "method": "logit_gradient",
        "status": "trained",
        "stage_count": len(fitted_stages),
        "stages": stage_results,
        "initial_logit": initial_logit,
        "stage_learning_rate": stage_learning_rate,
        "checkpoint_dir": str(
            (checkpoint_dir / "logit_gradient" / architecture).resolve()
        ),
    }


def save_neural_booster(
    model: NeuralBoostedModel,
    checkpoint_dir: Path,
    training: dict,
) -> Path:
    """Write stage metadata needed to reload a trained neural booster."""
    model_dir = checkpoint_dir / model.method / model.architecture
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "architecture": model.architecture,
        "method": model.method,
        "stage_count": len(model.stages),
        "stage_weights": model.stage_weights.detach().cpu().tolist(),
        "initial_logit": model.initial_logit,
        "learning_rate": model.learning_rate,
        "training": training,
    }
    manifest_path = model_dir / "model.json"
    manifest_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return manifest_path


def load_neural_booster(
    architecture: str,
    method: str,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    device: torch.device = torch.device("cpu"),
) -> NeuralBoostedModel:
    """Reload a neural booster from its manifest and stage checkpoints."""
    model_dir = checkpoint_dir / method / architecture
    manifest_path = model_dir / "model.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing boosting manifest: {manifest_path}")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata["architecture"] != architecture or metadata["method"] != method:
        raise ValueError(f"Boosting manifest does not describe {method}/{architecture}")
    stages = []
    for stage_index in range(1, metadata["stage_count"] + 1):
        stage_path = model_dir / f"stage_{stage_index:02d}.pt"
        if not stage_path.is_file():
            raise FileNotFoundError(f"Missing boosting stage checkpoint: {stage_path}")
        stage = create_model_zoo(architecture)
        stage.load_state_dict(torch.load(stage_path, map_location=device, weights_only=True))
        stages.append(stage.to(device).eval())
    return NeuralBoostedModel(
        architecture,
        method,
        stages,
        metadata["stage_weights"],
        initial_logit=metadata["initial_logit"],
        learning_rate=metadata["learning_rate"],
    ).to(device).eval()


def _flat_matrix(dataset: TradeDataset) -> Tuple[np.ndarray, np.ndarray]:
    features = np.stack([
        get_flat_features(dataset[index]).numpy()
        for index in range(len(dataset))
    ]).astype(np.float32)
    labels = np.asarray([
        int(dataset[index]["label"].reshape(-1).item())
        for index in range(len(dataset))
    ], dtype=np.int64)
    return features, labels


def load_tree_booster(model_name: str, checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR):
    """Load a persisted XGBoost or LightGBM model for inference."""
    if model_name == "xgboost":
        from xgboost import Booster

        model_path = checkpoint_dir / "xgboost" / "model.json"
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing XGBoost checkpoint: {model_path}")
        return Booster(model_file=str(model_path))
    if model_name == "lightgbm":
        from lightgbm import Booster

        model_path = checkpoint_dir / "lightgbm" / "model.txt"
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing LightGBM checkpoint: {model_path}")
        return Booster(model_file=str(model_path))
    raise ValueError("model_name must be 'xgboost' or 'lightgbm'")


def predict_tree_booster(model_name: str, model, features: np.ndarray) -> np.ndarray:
    """Return feasibility probabilities from a loaded tree-based booster."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Tree-model features must be a finite two-dimensional array")
    if model_name == "xgboost":
        from xgboost import Booster, DMatrix

        probabilities = (
            model.predict(DMatrix(features))
            if isinstance(model, Booster)
            else model.predict_proba(features)[:, 1]
        )
    elif model_name == "lightgbm":
        probabilities = model.predict(features)
    else:
        raise ValueError("model_name must be 'xgboost' or 'lightgbm'")
    return np.asarray(probabilities, dtype=np.float64)


def _tree_validation_rank(labels: np.ndarray, probabilities: np.ndarray) -> Tuple[float, float, float]:
    threshold = safety_threshold(labels, probabilities)
    metrics = compute_metrics(labels, probabilities, threshold)
    brier = float(np.mean((probabilities - labels) ** 2))
    return float(metrics["recall"]), -brier, -float(metrics["dangerous_error_rate"])


def train_tree_boosters(
    train_dataset: TradeDataset,
    val_dataset: TradeDataset,
    test_dataset: TradeDataset,
    checkpoint_dir: Path,
    seed: int,
    infeasible_weight: float,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[dict]]:
    """Train validation-searched XGBoost and LightGBM tabular predictors."""
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    from xgboost import XGBClassifier

    x_train, y_train = _flat_matrix(train_dataset)
    x_val, y_val = _flat_matrix(val_dataset)
    x_test, y_test = _flat_matrix(test_dataset)
    train_weights = np.where(y_train == 0, infeasible_weight, 1.0).astype(np.float32)
    val_weights = np.where(y_val == 0, infeasible_weight, 1.0).astype(np.float32)
    output: Dict[str, Dict[str, np.ndarray]] = {}
    search_results = []

    xgb_candidates = []
    for max_depth, eta in itertools.product((3, 5, 7), (0.05, 0.1)):
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=600,
            learning_rate=eta,
            max_depth=max_depth,
            min_child_weight=5,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            n_jobs=4,
            random_state=seed,
            early_stopping_rounds=50,
        )
        model.fit(
            x_train, y_train,
            sample_weight=train_weights,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        val_probs = model.predict_proba(x_val)[:, 1]
        rank = _tree_validation_rank(y_val, val_probs)
        xgb_candidates.append((rank, model, val_probs, {
            "max_depth": max_depth, "learning_rate": eta,
            "best_iteration": int(model.best_iteration),
        }))

    xgb_rank, xgb_model, xgb_val, xgb_params = max(xgb_candidates, key=lambda item: item[0])
    xgb_path = checkpoint_dir / "xgboost" / "model.json"
    xgb_path.parent.mkdir(parents=True, exist_ok=True)
    xgb_model.get_booster().save_model(str(xgb_path))
    xgb_model = load_tree_booster("xgboost", checkpoint_dir)
    xgb_val = predict_tree_booster("xgboost", xgb_model, x_val)
    output["xgboost"] = {
        "val": np.asarray(xgb_val, dtype=np.float64),
        "test": predict_tree_booster("xgboost", xgb_model, x_test),
    }
    search_results.append({
        "model": "xgboost",
        "selected_params": xgb_params,
        "validation_rank": list(xgb_rank),
        "checkpoint": str(xgb_path.resolve()),
    })

    lgbm_candidates = []
    for num_leaves, eta in itertools.product((7, 15, 31), (0.05, 0.1)):
        model = LGBMClassifier(
            objective="binary",
            n_estimators=600,
            learning_rate=eta,
            num_leaves=num_leaves,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            n_jobs=4,
            random_state=seed,
            verbosity=-1,
        )
        model.fit(
            x_train, y_train,
            sample_weight=train_weights,
            eval_set=[(x_val, y_val)],
            eval_sample_weight=[val_weights],
            eval_metric="binary_logloss",
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
        )
        val_probs = model.predict_proba(x_val)[:, 1]
        rank = _tree_validation_rank(y_val, val_probs)
        lgbm_candidates.append((rank, model, val_probs, {
            "num_leaves": num_leaves, "learning_rate": eta,
            "best_iteration": int(model.best_iteration_ or 0),
        }))

    lgbm_rank, lgbm_model, lgbm_val, lgbm_params = max(
        lgbm_candidates, key=lambda item: item[0],
    )
    lgbm_path = checkpoint_dir / "lightgbm" / "model.txt"
    lgbm_path.parent.mkdir(parents=True, exist_ok=True)
    lgbm_model.booster_.save_model(str(lgbm_path))
    lgbm_model = load_tree_booster("lightgbm", checkpoint_dir)
    lgbm_val = predict_tree_booster("lightgbm", lgbm_model, x_val)
    output["lightgbm"] = {
        "val": np.asarray(lgbm_val, dtype=np.float64),
        "test": predict_tree_booster("lightgbm", lgbm_model, x_test),
    }
    search_results.append({
        "model": "lightgbm",
        "selected_params": lgbm_params,
        "validation_rank": list(lgbm_rank),
        "checkpoint": str(lgbm_path.resolve()),
    })
    return output, search_results


def _top_prior_configs(report: dict, limit: int) -> List[dict]:
    """Select unique prior configurations using validation metrics only."""
    ranked = sorted(
        report["results"],
        key=lambda item: (
            -item["validation"]["metrics_at_safety_threshold"]["recall"],
            item["validation"]["brier_score"],
            -item["validation"]["metrics_at_safety_threshold"]["f1"],
            len(item["models"]),
        ),
    )
    selected = []
    signatures = set()
    for item in ranked:
        active = {
            name: round(float(weight), 8)
            for name, weight in item["weights"].items()
            if weight > 1e-8
        }
        signature = tuple(sorted(active.items()))
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append(item)
        if len(selected) == limit:
            break
    if len(selected) < limit:
        raise ValueError(f"Could only find {len(selected)} unique prior configurations")
    return selected


def _candidate_quality(candidate: dict, labels: np.ndarray) -> Tuple[float, float, float, float]:
    probabilities = candidate["probabilities"]["val"]
    threshold = safety_threshold(labels, probabilities)
    metrics = compute_metrics(labels, probabilities, threshold)
    brier = float(np.mean((probabilities - labels) ** 2))
    candidate["validation_screen"] = {
        "threshold": threshold,
        "metrics": metrics,
        "brier_score": brier,
    }
    return (
        -float(metrics["recall"]),
        brier,
        float(metrics["dangerous_error_rate"]),
        -float(metrics["f1"]),
    )


def select_candidate_pool(
    candidates: List[dict],
    val_labels: np.ndarray,
    limit: int = MAX_CANDIDATES,
) -> List[dict]:
    """Keep 14 validation-ranked predictors while preserving method coverage."""
    required_sources = (
        "normal", "ensemble", "bagging", "adaboost",
        "logit_gradient", "xgboost", "lightgbm",
    )
    for candidate in candidates:
        candidate["validation_rank"] = _candidate_quality(candidate, val_labels)
    ranked = sorted(candidates, key=lambda candidate: candidate["validation_rank"])
    selected = []
    selected_names = set()
    for source in required_sources:
        matching = [candidate for candidate in ranked if candidate["source"] == source]
        if not matching:
            raise ValueError(f"No candidates available for source {source}")
        selected.append(matching[0])
        selected_names.add(matching[0]["name"])
    for candidate in ranked:
        if candidate["name"] not in selected_names:
            selected.append(candidate)
            selected_names.add(candidate["name"])
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError(f"Expected {limit} candidates, found {len(selected)}")
    return selected


def _make_single_and_pair_subsets(candidates: Sequence[dict]) -> List[Tuple[dict, ...]]:
    """Return all singleton and pair subsets for the selected candidate pool."""
    return [
        subset
        for size in (1, 2)
        for subset in itertools.combinations(candidates, size)
    ]


def evaluate_candidate_subsets(
    candidates: Sequence[dict],
    labels: Dict[str, np.ndarray],
    max_unsafe_accept_rate: float = 0.02,
) -> dict:
    """Evaluate every singleton and pair with weights/thresholds fit on validation."""
    subsets = _make_single_and_pair_subsets(candidates)
    results = []
    for subset in subsets:
        names = [candidate["name"] for candidate in subset]
        val_matrix = np.column_stack([
            candidate["probabilities"]["val"] for candidate in subset
        ])
        test_matrix = np.column_stack([
            candidate["probabilities"]["test"] for candidate in subset
        ])
        schemes = make_weight_schemes(names, val_matrix, labels["val"])
        for scheme_name, weights in schemes.items():
            val_probs = val_matrix @ weights
            test_probs = test_matrix @ weights
            threshold = safety_threshold(
                labels["val"], val_probs, max_unsafe_accept_rate,
            )
            results.append({
                "models": names,
                "sources": [candidate["source"] for candidate in subset],
                "weight_scheme": scheme_name,
                "weights": {
                    name: float(weight)
                    for name, weight in zip(names, weights)
                },
                "validation": {
                    "brier_score": float(np.mean((val_probs - labels["val"]) ** 2)),
                    "threshold": threshold,
                    "metrics_at_0_5": compute_metrics(labels["val"], val_probs),
                    "metrics_at_safety_threshold": compute_metrics(
                        labels["val"], val_probs, threshold,
                    ),
                },
                "test": {
                    "brier_score": float(np.mean((test_probs - labels["test"]) ** 2)),
                    "metrics_at_0_5": compute_metrics(labels["test"], test_probs),
                    "metrics_at_validation_safety_threshold": compute_metrics(
                        labels["test"], test_probs, threshold,
                    ),
                },
            })

    ranked_indices = sorted(
        range(len(results)),
        key=lambda index: (
            -results[index]["validation"]["metrics_at_safety_threshold"]["recall"],
            results[index]["validation"]["brier_score"],
            len(results[index]["models"]),
        ),
    )
    selected = results[ranked_indices[0]]
    top20 = [
        {
            "rank": rank + 1,
            "models": results[index]["models"],
            "sources": results[index]["sources"],
            "weight_scheme": results[index]["weight_scheme"],
            "weights": results[index]["weights"],
            "validation": results[index]["validation"],
            "test": results[index]["test"],
        }
        for rank, index in enumerate(ranked_indices[:20])
    ]
    return {
        "subset_count": len(subsets),
        "weight_config_count": len(results),
        "max_unsafe_accept_rate": max_unsafe_accept_rate,
        "selected_by_validation": {
            "models": selected["models"],
            "sources": selected["sources"],
            "weight_scheme": selected["weight_scheme"],
            "weights": selected["weights"],
            "threshold": selected["validation"]["threshold"],
        },
        "top20_by_validation": top20,
        "results": results,
    }


def _predict_neural_booster(
    model: NeuralBoostedModel,
    datasets: Dict[str, TradeDataset],
    edge_index: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Dict[str, np.ndarray]:
    return {
        split: _predict_model_probabilities(
            model, dataset, edge_index, device, batch_size,
        )
        for split, dataset in datasets.items()
    }


def _predict_model_probabilities(
    model: nn.Module,
    dataset: TradeDataset,
    edge_index: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    probabilities = []
    model.eval()
    with torch.inference_mode():
        for samples in loader:
            inputs = _model_input(model.architecture, samples, edge_index, device)
            probabilities.extend(
                model(inputs)["probability"].reshape(-1).cpu().tolist()
            )
    return np.asarray(probabilities, dtype=np.float64)


def _candidate(
    name: str,
    source: str,
    probabilities: Dict[str, np.ndarray],
    details: Optional[dict] = None,
) -> dict:
    return {
        "name": name,
        "source": source,
        "probabilities": probabilities,
        "details": details or {},
    }


def _candidate_from_prior_config(
    source: str,
    item: dict,
    predictions: Dict[str, Dict[str, np.ndarray]],
) -> dict:
    active = [
        (name, float(weight))
        for name, weight in item["weights"].items()
        if float(weight) > 1e-8
    ]
    name = f"{source}:" + "+".join(model for model, _ in active)
    name += f":{item['weight_scheme']}"
    probabilities = {
        split: sum(
            weight * predictions[split][model]
            for model, weight in active
        )
        for split in ("val", "test")
    }
    return _candidate(name, source, probabilities, {
        "models": [model for model, _ in active],
        "weights": {model: weight for model, weight in active},
        "weight_scheme": item["weight_scheme"],
    })


def run_boosting(
    data_path: Path = DEFAULT_DATA_PATH,
    zoo_checkpoint_dir: Path = DEFAULT_ZOO_CHECKPOINTS,
    bagging_checkpoint_dir: Path = DEFAULT_BAGGING_CHECKPOINTS,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    ensemble_report_path: Path = DEFAULT_ENSEMBLE_REPORT,
    bagging_report_path: Path = DEFAULT_BAGGING_REPORT,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    stages: int = 5,
    epochs: int = 50,
    patience: int = 10,
    batch_size: int = 256,
    seed: int = 42,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    stage_learning_rate: float = 0.3,
    infeasible_weight: float = 3.0,
    members_per_bag: int = 5,
    max_unsafe_accept_rate: float = 0.02,
) -> dict:
    """Train boosted candidates and evaluate a validation-screened set of pairs."""
    if stages < 1 or epochs < 1 or patience < 1 or batch_size < 2:
        raise ValueError("stages, epochs, patience, and batch_size must be positive")
    if learning_rate <= 0 or weight_decay < 0 or stage_learning_rate <= 0:
        raise ValueError("Invalid learning rate, weight decay, or boosting shrinkage")
    if infeasible_weight <= 0 or not 0.0 <= max_unsafe_accept_rate <= 1.0:
        raise ValueError("Invalid infeasible_weight or max_unsafe_accept_rate")
    for path in (ensemble_report_path, bagging_report_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required prior evaluation report is missing: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = {
        split: TradeDataset(str(data_path), split=split)
        for split in ("train", "val", "test")
    }
    labels: Dict[str, np.ndarray] = {}
    for split, dataset in datasets.items():
        labels[split] = np.asarray([
            int(dataset[index]["label"].reshape(-1).item())
            for index in range(len(dataset))
        ], dtype=np.int64)

    net = create_ieee13_feeder()
    edge_index = build_edge_index(net)
    candidate_pool: List[dict] = []
    neural_results = []
    neural_predictions: Dict[str, Dict[str, np.ndarray]] = {}

    normal_models = load_models(zoo_checkpoint_dir, device)
    normal_predictions: Dict[str, Dict[str, np.ndarray]] = {}
    for split in ("val", "test"):
        matrix, split_labels = predict_split(
            datasets[split], normal_models, net, device, batch_size,
        )
        if not np.array_equal(split_labels, labels[split]):
            raise RuntimeError(f"{split} labels are misaligned with normal predictions")
        normal_predictions[split] = {
            name: matrix[:, index]
            for index, name in enumerate(MODEL_NAMES)
        }
    for name in MODEL_NAMES:
        candidate_pool.append(_candidate(
            f"normal:{name}", "normal",
            {split: normal_predictions[split][name] for split in ("val", "test")},
        ))

    ensemble_report = json.loads(ensemble_report_path.read_text(encoding="utf-8"))
    bagging_report = json.loads(bagging_report_path.read_text(encoding="utf-8"))
    for config in _top_prior_configs(ensemble_report, MAX_PRIOR_CONFIGS):
        candidate_pool.append(_candidate_from_prior_config(
            "ensemble", config, normal_predictions,
        ))

    bagged_families = {
        name: load_bagged_family(
            name, members_per_bag, bagging_checkpoint_dir, device,
        )
        for name in MODEL_NAMES
    }
    bagged_predictions: Dict[str, Dict[str, np.ndarray]] = {}
    for split in ("val", "test"):
        predicted, split_labels = predict_families(
            bagged_families, datasets[split], edge_index, device, batch_size,
        )
        if not np.array_equal(split_labels, labels[split]):
            raise RuntimeError(f"{split} labels are misaligned with bagging predictions")
        bagged_predictions[split] = predicted
    for config in _top_prior_configs(bagging_report, MAX_PRIOR_CONFIGS):
        candidate_pool.append(_candidate_from_prior_config(
            "bagging", config, bagged_predictions,
        ))

    for method_index, method in enumerate(NEURAL_METHODS):
        for architecture_index, architecture in enumerate(NEURAL_ARCHITECTURES):
            stage_seed = seed + method_index * 1_000_000 + architecture_index * 10_000
            logger.info("Training %s booster for %s", method, architecture)
            if method == "adaboost":
                model, result = train_adaboost_neural(
                    architecture, datasets["train"], datasets["val"], edge_index,
                    checkpoint_dir, device, stage_seed, stages, epochs, patience,
                    batch_size, learning_rate, weight_decay, infeasible_weight,
                )
            else:
                model, result = train_logit_gradient_neural(
                    architecture, datasets["train"], datasets["val"], edge_index,
                    checkpoint_dir, device, stage_seed, stages, epochs, patience,
                    batch_size, learning_rate, weight_decay, infeasible_weight,
                    stage_learning_rate,
                )
            neural_results.append(result)
            if model is None:
                continue
            manifest_path = save_neural_booster(model, checkpoint_dir, result)
            result["manifest"] = str(manifest_path.resolve())
            predictions = _predict_neural_booster(
                model, {"val": datasets["val"], "test": datasets["test"]},
                edge_index, device, batch_size,
            )
            neural_predictions[f"{method}:{architecture}"] = predictions
            candidate_pool.append(_candidate(
                f"{method}:{architecture}", method, predictions,
                {"method": method, "architecture": architecture},
            ))
            del model

    tree_predictions, tree_search = train_tree_boosters(
        datasets["train"], datasets["val"], datasets["test"],
        checkpoint_dir, seed, infeasible_weight,
    )
    for name, predictions in tree_predictions.items():
        candidate_pool.append(_candidate(name, name, predictions))

    selected_candidates = select_candidate_pool(candidate_pool, labels["val"])
    evaluation = evaluate_candidate_subsets(
        selected_candidates, labels, max_unsafe_accept_rate,
    )
    report = {
        **evaluation,
        "candidate_pool_count": len(candidate_pool),
        "candidate_pool": [
            {
                "name": candidate["name"],
                "source": candidate["source"],
                "details": candidate["details"],
                "validation_screen": candidate["validation_screen"],
            }
            for candidate in candidate_pool
        ],
        "selected_candidates": [
            {
                "name": candidate["name"],
                "source": candidate["source"],
                "details": candidate["details"],
                "validation_screen": candidate["validation_screen"],
            }
            for candidate in selected_candidates
        ],
        "neural_training": neural_results,
        "tree_search": tree_search,
        "prior_reports": {
            "ensemble": str(ensemble_report_path.resolve()),
            "bagging": str(bagging_report_path.resolve()),
        },
        "training": {
            "data_path": str(data_path.resolve()),
            "checkpoint_dir": str(checkpoint_dir.resolve()),
            "seed": seed,
            "neural_architectures": list(NEURAL_ARCHITECTURES),
            "neural_methods": list(NEURAL_METHODS),
            "stages": stages,
            "max_epochs_per_stage": epochs,
            "early_stopping_patience": patience,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "stage_learning_rate": stage_learning_rate,
            "infeasible_weight": infeasible_weight,
            "members_per_bag": members_per_bag,
            "device": str(device),
        },
        "split_sizes": {
            split: int(len(values))
            for split, values in labels.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Evaluated %d subsets / %d weight configurations; results: %s",
        report["subset_count"], report["weight_config_count"], output_path,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--zoo-checkpoints", type=Path, default=DEFAULT_ZOO_CHECKPOINTS)
    parser.add_argument("--bagging-checkpoints", type=Path, default=DEFAULT_BAGGING_CHECKPOINTS)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--ensemble-report", type=Path, default=DEFAULT_ENSEMBLE_REPORT)
    parser.add_argument("--bagging-report", type=Path, default=DEFAULT_BAGGING_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--stages", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage-learning-rate", type=float, default=0.3)
    parser.add_argument("--max-unsafe-accept-rate", type=float, default=0.02)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        run_boosting(
            data_path=args.data,
            zoo_checkpoint_dir=args.zoo_checkpoints,
            bagging_checkpoint_dir=args.bagging_checkpoints,
            checkpoint_dir=args.checkpoints,
            ensemble_report_path=args.ensemble_report,
            bagging_report_path=args.bagging_report,
            output_path=args.output,
            stages=args.stages,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            seed=args.seed,
            stage_learning_rate=args.stage_learning_rate,
            max_unsafe_accept_rate=args.max_unsafe_accept_rate,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
