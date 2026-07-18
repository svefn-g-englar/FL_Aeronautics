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
from phd_fl_baseline.federated import evaluate_global, evaluate_model, fault_positive_weight, fedavg, write_metrics
from phd_fl_baseline.model import ModelWeights, MultiTaskMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RQ4 experiment: client-specific concept drift in federated PHM.")
    parser.add_argument("--dataset", choices=["auto", "cmaps", "synthetic"], default="auto")
    parser.add_argument("--data-dir", default="data/CMAPSSData")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--target-client", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--drift-round", type=int, default=11)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--fault-loss-weight", type=float, default=0.5)
    parser.add_argument("--drift-shift", type=float, default=1.25)
    parser.add_argument("--drop-threshold", type=float, default=0.08)
    parser.add_argument("--adapt-epochs", type=int, default=2)
    parser.add_argument("--adapt-lr", type=float, default=0.02)
    parser.add_argument("--max-positive-weight", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="results/rq4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_federated_dataset(
        dataset=args.dataset,
        data_dir=args.data_dir,
        num_clients=args.clients,
        seed=args.seed,
    )
    if not 0 <= args.target_client < len(data.clients):
        raise ValueError("--target-client must be a valid client id")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"dataset_source={data.source}")
    print(f"target_client={args.target_client} drift_round={args.drift_round}")

    print("\nRunning FedAvg with no drift response")
    baseline_rows = run_drift_training(data, args, method="fedavg")
    write_rq4_metrics(baseline_rows, output_dir / "fedavg_drift_metrics.csv")

    print("\nRunning drift-aware local fault-head adaptation")
    adaptive_rows = run_drift_training(data, args, method="drift_aware")
    write_rq4_metrics(adaptive_rows, output_dir / "drift_aware_metrics.csv")

    summary_path = output_dir / "summary.csv"
    write_summary(baseline_rows, adaptive_rows, args, summary_path)
    print(f"\nwrote_summary={summary_path}")


def run_drift_training(
    data: FederatedDataset,
    args: argparse.Namespace,
    method: str,
) -> list[dict[str, float | int | str]]:
    global_model = MultiTaskMLP(data.input_dim, args.hidden_dim, seed=args.seed)
    rows: list[dict[str, float | int | str]] = []
    reference_auprc: float | None = None
    adaptation_active = False

    for round_idx in range(1, args.rounds + 1):
        drift_active = round_idx >= args.drift_round
        round_data = drifted_dataset(data, args.target_client, args.drift_shift) if drift_active else data
        local_weights: list[ModelWeights] = []
        sample_counts: list[int] = []

        for client in round_data.clients:
            local_model = global_model.clone()
            local_loss = local_model.train(
                client.x_train,
                client.y_rul_train,
                client.y_fault_train,
                epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                fault_loss_weight=args.fault_loss_weight,
                seed=args.seed + round_idx * 100 + client.client_id,
            )

            adapt_this_round = method == "drift_aware" and client.client_id == args.target_client and adaptation_active
            if adapt_this_round:
                if adaptation_active:
                    local_loss = local_model.adapt_fault_head(
                        client.x_train,
                        client.y_fault_train,
                        epochs=args.adapt_epochs,
                        batch_size=args.batch_size,
                        lr=args.adapt_lr,
                        seed=args.seed + round_idx * 1000 + client.client_id,
                        fault_positive_weight=fault_positive_weight(client.y_fault_train, args.max_positive_weight),
                    )

            local_weights.append(local_model.get_weights())
            sample_counts.append(len(client.x_train))

            metrics = evaluate_model(local_model, client, round_data.rul_scale)
            if client.client_id == args.target_client:
                if not drift_active:
                    reference_auprc = max(reference_auprc or 0.0, metrics["fault_auprc"])
                elif method == "drift_aware" and not adaptation_active:
                    drop = (reference_auprc or metrics["fault_auprc"]) - metrics["fault_auprc"]
                    if drop >= args.drop_threshold:
                        adaptation_active = True

            metrics.update(
                {
                    "method": method,
                    "round": round_idx,
                    "client_id": client.client_id,
                    "local_loss": local_loss,
                    "drift_active": int(drift_active),
                    "adaptation_active": int(adapt_this_round),
                }
            )
            rows.append(metrics)

        global_model.set_weights(fedavg(local_weights, sample_counts))
        global_metrics = evaluate_global(global_model, round_data)
        global_metrics.update(
            {
                "method": method,
                "round": round_idx,
                "client_id": "global",
                "local_loss": np.nan,
                "drift_active": int(drift_active),
                "adaptation_active": int(adaptation_active),
            }
        )
        rows.append(global_metrics)

        target_row = next(
            row for row in rows if row["round"] == round_idx and row["client_id"] == args.target_client
        )
        print(
            f"round={round_idx:03d} "
            f"target_auprc={target_row['fault_auprc']:.3f} "
            f"target_recall={target_row['fault_recall']:.3f} "
            f"global_auprc={global_metrics['fault_auprc']:.3f} "
            f"adapt={global_metrics['adaptation_active']}"
        )

    return rows


def drifted_dataset(data: FederatedDataset, target_client: int, shift: float) -> FederatedDataset:
    clients = []
    for client in data.clients:
        if client.client_id == target_client:
            clients.append(apply_fault_mode_shift(client, shift))
        else:
            clients.append(client)
    return replace(data, clients=clients, source=f"{data.source} with RQ4 drift on client {target_client}")


def apply_fault_mode_shift(client: ClientData, shift: float) -> ClientData:
    return ClientData(
        client_id=client.client_id,
        x_train=shift_fault_positive_rows(client.x_train, client.y_fault_train, shift),
        y_rul_train=client.y_rul_train,
        y_fault_train=client.y_fault_train,
        x_test=shift_fault_positive_rows(client.x_test, client.y_fault_test, shift),
        y_rul_test=client.y_rul_test,
        y_fault_test=client.y_fault_test,
    )


def shift_fault_positive_rows(x: np.ndarray, y_fault: np.ndarray, shift: float) -> np.ndarray:
    shifted = x.copy()
    positive = y_fault == 1
    if shifted.shape[1] >= 24:
        shifted[np.ix_(positive, np.arange(3, 10))] -= shift
        shifted[np.ix_(positive, np.arange(17, 24))] += shift
    else:
        midpoint = shifted.shape[1] // 2
        shifted[positive, :midpoint] -= shift
        shifted[positive, midpoint:] += shift
    return shifted


def write_rq4_metrics(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "round",
        "client_id",
        "local_loss",
        "drift_active",
        "adaptation_active",
        "rul_rmse",
        "rul_mae",
        "fault_accuracy",
        "fault_precision",
        "fault_recall",
        "fault_f1",
        "fault_auprc",
    ]
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    baseline_rows: list[dict[str, float | int | str]],
    adaptive_rows: list[dict[str, float | int | str]],
    args: argparse.Namespace,
    output_path: Path,
) -> None:
    rows = [
        summarize_method(baseline_rows, args, "fedavg"),
        summarize_method(adaptive_rows, args, "drift_aware"),
    ]
    fieldnames = [
        "method",
        "target_client",
        "pre_drift_auprc",
        "first_drift_auprc",
        "final_auprc",
        "drop_after_drift",
        "recovery_after_10_rounds",
        "final_recall",
        "final_f1",
        "final_rul_rmse",
    ]
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nRQ4 target-client summary")
    for row in rows:
        print(
            f"{row['method']}: "
            f"pre={row['pre_drift_auprc']:.3f} "
            f"first_drift={row['first_drift_auprc']:.3f} "
            f"final={row['final_auprc']:.3f} "
            f"recovery_10={row['recovery_after_10_rounds']:.3f}"
        )


def summarize_method(
    rows: list[dict[str, float | int | str]],
    args: argparse.Namespace,
    method: str,
) -> dict[str, float | int | str]:
    target_rows = [
        row for row in rows if row["client_id"] == args.target_client
    ]
    pre_rows = [row for row in target_rows if int(row["round"]) < args.drift_round]
    first_drift = next(row for row in target_rows if int(row["round"]) == args.drift_round)
    final = target_rows[-1]
    recovery_round = min(args.rounds, args.drift_round + 10)
    recovery = next(row for row in target_rows if int(row["round"]) == recovery_round)
    pre_best = max(float(row["fault_auprc"]) for row in pre_rows) if pre_rows else float(first_drift["fault_auprc"])

    return {
        "method": method,
        "target_client": args.target_client,
        "pre_drift_auprc": pre_best,
        "first_drift_auprc": first_drift["fault_auprc"],
        "final_auprc": final["fault_auprc"],
        "drop_after_drift": pre_best - float(first_drift["fault_auprc"]),
        "recovery_after_10_rounds": float(recovery["fault_auprc"]) - float(first_drift["fault_auprc"]),
        "final_recall": final["fault_recall"],
        "final_f1": final["fault_f1"],
        "final_rul_rmse": final["rul_rmse"],
    }


if __name__ == "__main__":
    main()
