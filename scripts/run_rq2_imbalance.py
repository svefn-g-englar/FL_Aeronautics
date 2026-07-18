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
    parser = argparse.ArgumentParser(description="RQ2 experiment: client class imbalance in federated PHM.")
    parser.add_argument("--dataset", choices=["auto", "cmaps", "synthetic"], default="auto")
    parser.add_argument("--data-dir", default="data/CMAPSSData")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--fault-loss-weight", type=float, default=0.5)
    parser.add_argument("--fault-boost", type=float, default=2.0)
    parser.add_argument("--max-positive-weight", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="results/rq2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_federated_dataset(
        dataset=args.dataset,
        data_dir=args.data_dir,
        num_clients=args.clients,
        seed=args.seed,
    )
    imbalanced = make_fault_imbalanced_dataset(data, seed=args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"dataset_source={imbalanced.source}")
    print_client_table(imbalanced)

    print("\nRunning standard FedAvg under client fault imbalance")
    fedavg_rows = run_federated_training(
        data=imbalanced,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        fault_loss_weight=args.fault_loss_weight,
        seed=args.seed,
        output_path=str(output_dir / "fedavg_metrics.csv"),
        aggregation="fedavg",
    )

    print("\nRunning FaultAwareFedAvg under client fault imbalance")
    fault_aware_rows = run_federated_training(
        data=imbalanced,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        fault_loss_weight=args.fault_loss_weight,
        seed=args.seed,
        output_path=str(output_dir / "fault_aware_metrics.csv"),
        aggregation="fault_aware",
        fault_boost=args.fault_boost,
    )

    print("\nRunning FedAvg with class-balanced local fault loss")
    balanced_rows = run_federated_training(
        data=imbalanced,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        fault_loss_weight=args.fault_loss_weight,
        seed=args.seed,
        output_path=str(output_dir / "balanced_loss_metrics.csv"),
        aggregation="fedavg",
        balanced_fault_loss=True,
        max_positive_weight=args.max_positive_weight,
    )

    summary_path = output_dir / "summary.csv"
    write_summary(fedavg_rows, fault_aware_rows, balanced_rows, summary_path)
    print(f"\nwrote_summary={summary_path}")


def make_fault_imbalanced_dataset(data: FederatedDataset, seed: int) -> FederatedDataset:
    rng = np.random.default_rng(seed)
    retention = np.linspace(1.0, 0.1, len(data.clients))
    clients = []

    for client, keep_rate in zip(data.clients, retention):
        positive_idx = np.where(client.y_fault_train == 1)[0]
        negative_idx = np.where(client.y_fault_train == 0)[0]
        keep_positive_count = max(1, int(round(len(positive_idx) * keep_rate))) if len(positive_idx) else 0
        kept_positive = rng.choice(positive_idx, size=keep_positive_count, replace=False) if keep_positive_count else []
        kept_idx = np.concatenate([negative_idx, np.asarray(kept_positive, dtype=int)])
        rng.shuffle(kept_idx)

        clients.append(
            ClientData(
                client_id=client.client_id,
                x_train=client.x_train[kept_idx],
                y_rul_train=client.y_rul_train[kept_idx],
                y_fault_train=client.y_fault_train[kept_idx],
                x_test=client.x_test,
                y_rul_test=client.y_rul_test,
                y_fault_test=client.y_fault_test,
            )
        )

    return replace(data, clients=clients, source=f"{data.source} with RQ2 fault-positive downsampling")


def print_client_table(data: FederatedDataset) -> None:
    print("client train_samples train_fault_rate test_fault_rate")
    for client in data.clients:
        print(
            f"{client.client_id:>6} "
            f"{len(client.x_train):>13} "
            f"{client.y_fault_train.mean():>16.3f} "
            f"{client.y_fault_test.mean():>15.3f}"
        )


def write_summary(
    fedavg_rows: list[dict[str, float | int | str]],
    fault_aware_rows: list[dict[str, float | int | str]],
    balanced_rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    fedavg_final = final_rows(fedavg_rows, method="fedavg")
    fault_aware_final = final_rows(fault_aware_rows, method="fault_aware")
    balanced_final = final_rows(balanced_rows, method="balanced_fault_loss")
    rows = fedavg_final + fault_aware_final + balanced_final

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

    global_rows = [row for row in rows if row["client_id"] == "global"]
    print("\nFinal global comparison")
    for row in global_rows:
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
    compact = []

    for row in selected:
        compact.append(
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
        )

    return compact


if __name__ == "__main__":
    main()
