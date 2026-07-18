from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from phd_fl_baseline.data import FederatedDataset
from phd_fl_baseline.metrics import classification_metrics, regression_metrics
from phd_fl_baseline.model import ModelWeights, MultiTaskMLP


def run_federated_training(
    data: FederatedDataset,
    rounds: int,
    local_epochs: int,
    hidden_dim: int,
    batch_size: int,
    lr: float,
    fault_loss_weight: float,
    seed: int,
    output_path: str,
    aggregation: str = "fedavg",
    fault_boost: float = 2.0,
    balanced_fault_loss: bool = False,
    max_positive_weight: float = 20.0,
) -> list[dict[str, float | int | str]]:
    global_model = MultiTaskMLP(data.input_dim, hidden_dim, seed=seed)
    rows: list[dict[str, float | int | str]] = []

    for round_idx in range(1, rounds + 1):
        local_weights: list[ModelWeights] = []
        sample_counts: list[int] = []
        fault_rates: list[float] = []

        for client in data.clients:
            local_model = global_model.clone()
            positive_weight = fault_positive_weight(client.y_fault_train, max_positive_weight)
            local_loss = local_model.train(
                client.x_train,
                client.y_rul_train,
                client.y_fault_train,
                epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                fault_loss_weight=fault_loss_weight,
                seed=seed + round_idx * 100 + client.client_id,
                fault_positive_weight=positive_weight if balanced_fault_loss else 1.0,
            )
            local_weights.append(local_model.get_weights())
            sample_counts.append(len(client.x_train))
            fault_rates.append(float(client.y_fault_train.mean()))

            metrics = evaluate_model(local_model, client, data.rul_scale)
            metrics.update({"round": round_idx, "client_id": client.client_id, "local_loss": local_loss})
            rows.append(metrics)

        if aggregation == "fedavg":
            global_model.set_weights(fedavg(local_weights, sample_counts))
        elif aggregation == "fault_aware":
            global_model.set_weights(fault_aware_fedavg(local_weights, sample_counts, fault_rates, fault_boost))
        else:
            raise ValueError(f"Unknown aggregation strategy: {aggregation}")

        global_metrics = evaluate_global(global_model, data)
        global_metrics.update({"round": round_idx, "client_id": "global", "local_loss": np.nan})
        rows.append(global_metrics)
        print(format_round(global_metrics, round_idx))

    write_metrics(rows, output_path)
    return rows


def fedavg(weights: list[ModelWeights], sample_counts: list[int]) -> ModelWeights:
    total = float(sum(sample_counts))
    factors = [count / total for count in sample_counts]
    fields = asdict(weights[0]).keys()
    averaged = {}

    for field in fields:
        averaged[field] = sum(factor * getattr(weight, field) for weight, factor in zip(weights, factors))

    return ModelWeights(**averaged)


def fault_aware_fedavg(
    weights: list[ModelWeights],
    sample_counts: list[int],
    fault_rates: list[float],
    fault_boost: float,
) -> ModelWeights:
    mean_fault_rate = float(np.mean(fault_rates))
    raw_factors = []

    for sample_count, fault_rate in zip(sample_counts, fault_rates):
        scarcity = max(mean_fault_rate - fault_rate, 0.0)
        multiplier = 1.0 + fault_boost * scarcity / max(mean_fault_rate, 1e-8)
        raw_factors.append(sample_count * multiplier)

    total = float(sum(raw_factors))
    factors = [factor / total for factor in raw_factors]
    fields = asdict(weights[0]).keys()
    averaged = {}

    for field in fields:
        averaged[field] = sum(factor * getattr(weight, field) for weight, factor in zip(weights, factors))

    return ModelWeights(**averaged)


def fault_positive_weight(y_fault: np.ndarray, max_positive_weight: float) -> float:
    positives = float(np.sum(y_fault == 1))
    negatives = float(np.sum(y_fault == 0))
    if positives == 0:
        return 1.0
    return float(min(negatives / positives, max_positive_weight))


def evaluate_model(model: MultiTaskMLP, client, rul_scale: float) -> dict[str, float]:
    y_rul_pred, y_fault_score = model.predict(client.x_test, rul_scale=rul_scale)
    metrics = regression_metrics(client.y_rul_test, y_rul_pred)
    metrics.update(classification_metrics(client.y_fault_test, y_fault_score))
    return metrics


def evaluate_global(model: MultiTaskMLP, data: FederatedDataset) -> dict[str, float]:
    y_rul_true = []
    y_rul_pred = []
    y_fault_true = []
    y_fault_score = []

    for client in data.clients:
        rul_pred, fault_score = model.predict(client.x_test, rul_scale=data.rul_scale)
        y_rul_true.append(client.y_rul_test)
        y_rul_pred.append(rul_pred)
        y_fault_true.append(client.y_fault_test)
        y_fault_score.append(fault_score)

    metrics = regression_metrics(np.concatenate(y_rul_true), np.concatenate(y_rul_pred))
    metrics.update(classification_metrics(np.concatenate(y_fault_true), np.concatenate(y_fault_score)))
    return metrics


def write_metrics(rows: list[dict[str, float | int | str]], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "round",
        "client_id",
        "local_loss",
        "rul_rmse",
        "rul_mae",
        "fault_accuracy",
        "fault_precision",
        "fault_recall",
        "fault_f1",
        "fault_auprc",
    ]

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_round(metrics: dict[str, float | int | str], round_idx: int) -> str:
    return (
        f"round={round_idx:03d} "
        f"global_rul_rmse={metrics['rul_rmse']:.2f} "
        f"global_fault_f1={metrics['fault_f1']:.3f} "
        f"global_fault_auprc={metrics['fault_auprc']:.3f}"
    )
