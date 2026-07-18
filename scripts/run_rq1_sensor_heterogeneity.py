from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phd_fl_baseline.data import ClientData, FederatedDataset, load_federated_dataset
from phd_fl_baseline.federated import run_federated_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RQ1 experiment: heterogeneous sensor subsets across FL clients.")
    parser.add_argument("--dataset", choices=["auto", "cmaps", "synthetic"], default="auto")
    parser.add_argument("--data-dir", default="data/CMAPSSData")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--fault-loss-weight", type=float, default=0.5)
    parser.add_argument("--min-feature-fraction", type=float, default=0.5)
    parser.add_argument("--common-features", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="results/rq1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_federated_dataset(
        dataset=args.dataset,
        data_dir=args.data_dir,
        num_clients=args.clients,
        seed=args.seed,
    )
    masks = make_client_feature_masks(
        num_clients=len(data.clients),
        input_dim=data.input_dim,
        min_feature_fraction=args.min_feature_fraction,
        common_feature_count=args.common_features,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_mask_table(masks, output_dir / "client_feature_masks.csv")

    print(f"dataset_source={data.source}")
    print_mask_table(masks)

    print("\nRunning common-sensor baseline")
    common_rows = run_federated_training(
        data=make_common_sensor_dataset(data, masks),
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        fault_loss_weight=args.fault_loss_weight,
        seed=args.seed,
        output_path=str(output_dir / "common_sensor_metrics.csv"),
    )

    print("\nRunning masked-input FL")
    masked_rows = run_federated_training(
        data=make_masked_sensor_dataset(data, masks),
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        fault_loss_weight=args.fault_loss_weight,
        seed=args.seed,
        output_path=str(output_dir / "masked_input_metrics.csv"),
    )

    summary_path = output_dir / "summary.csv"
    write_summary(common_rows, masked_rows, summary_path)
    print(f"\nwrote_summary={summary_path}")


def make_client_feature_masks(
    num_clients: int,
    input_dim: int,
    min_feature_fraction: float,
    common_feature_count: int,
    seed: int,
) -> list[np.ndarray]:
    if not 0.25 <= min_feature_fraction <= 1.0:
        raise ValueError("--min-feature-fraction must be between 0.25 and 1.0")

    rng = np.random.default_rng(seed)
    min_features = max(1, int(round(input_dim * min_feature_fraction)))
    common_feature_count = min(common_feature_count, min_features, input_dim)
    keep_counts = np.linspace(input_dim, min_features, num_clients).round().astype(int)

    common_features = np.arange(common_feature_count)
    optional_features = np.arange(common_feature_count, input_dim)
    masks = []

    for keep_count in keep_counts:
        mask = np.zeros(input_dim, dtype=bool)
        mask[common_features] = True
        extra_count = max(0, keep_count - common_feature_count)
        if extra_count:
            extra_features = rng.choice(optional_features, size=extra_count, replace=False)
            mask[extra_features] = True
        masks.append(mask)

    return masks


def make_common_sensor_dataset(data: FederatedDataset, masks: list[np.ndarray]) -> FederatedDataset:
    common_mask = np.logical_and.reduce(masks)
    clients = []

    for client in data.clients:
        clients.append(
            replace(
                client,
                x_train=client.x_train[:, common_mask],
                x_test=client.x_test[:, common_mask],
            )
        )

    return replace(
        data,
        clients=clients,
        input_dim=int(np.sum(common_mask)),
        source=f"{data.source} with RQ1 common-sensor reduction",
    )


def make_masked_sensor_dataset(data: FederatedDataset, masks: list[np.ndarray]) -> FederatedDataset:
    clients = []

    for client, mask in zip(data.clients, masks):
        clients.append(
            replace(
                client,
                x_train=apply_masked_representation(client.x_train, mask),
                x_test=apply_masked_representation(client.x_test, mask),
            )
        )

    return replace(
        data,
        clients=clients,
        input_dim=data.input_dim * 2,
        source=f"{data.source} with RQ1 masked sensor representation",
    )


def apply_masked_representation(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    numeric = x * mask.astype(float)
    mask_matrix = np.broadcast_to(mask.astype(float), x.shape)
    return np.concatenate([numeric, mask_matrix], axis=1)


def write_summary(
    common_rows: list[dict[str, float | int | str]],
    masked_rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    rows = final_rows(common_rows, "common_sensor") + final_rows(masked_rows, "masked_input")
    fieldnames = [
        "method",
        "client_id",
        "round",
        "rul_rmse",
        "rul_mae",
        "fault_precision",
        "fault_recall",
        "fault_f1",
        "fault_auprc",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nFinal global comparison")
    for row in rows:
        if row["client_id"] == "global":
            print(
                f"{row['method']}: "
                f"rul_rmse={row['rul_rmse']:.2f} "
                f"fault_recall={row['fault_recall']:.3f} "
                f"fault_f1={row['fault_f1']:.3f} "
                f"fault_auprc={row['fault_auprc']:.3f}"
            )


def final_rows(rows: list[dict[str, float | int | str]], method: str) -> list[dict[str, float | int | str]]:
    final_round = max(int(row["round"]) for row in rows)
    selected = [row for row in rows if int(row["round"]) == final_round]
    return [
        {
            "method": method,
            "client_id": row["client_id"],
            "round": row["round"],
            "rul_rmse": row["rul_rmse"],
            "rul_mae": row["rul_mae"],
            "fault_precision": row["fault_precision"],
            "fault_recall": row["fault_recall"],
            "fault_f1": row["fault_f1"],
            "fault_auprc": row["fault_auprc"],
        }
        for row in selected
    ]


def write_mask_table(masks: list[np.ndarray], path: Path) -> None:
    fieldnames = ["client_id", "available_features", "missing_features", "feature_indices"]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for client_id, mask in enumerate(masks):
            feature_indices = [str(idx) for idx in np.where(mask)[0]]
            writer.writerow(
                {
                    "client_id": client_id,
                    "available_features": int(np.sum(mask)),
                    "missing_features": int(np.sum(~mask)),
                    "feature_indices": " ".join(feature_indices),
                }
            )


def print_mask_table(masks: list[np.ndarray]) -> None:
    print("client available_features missing_features")
    for client_id, mask in enumerate(masks):
        print(f"{client_id:>6} {int(np.sum(mask)):>18} {int(np.sum(~mask)):>16}")


if __name__ == "__main__":
    main()
