from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phd_fl_baseline.data import load_federated_dataset
from phd_fl_baseline.federated import run_federated_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Federated C-MAPSS baseline for RUL and early fault detection.")
    parser.add_argument("--dataset", choices=["auto", "cmaps", "synthetic"], default="auto")
    parser.add_argument("--data-dir", default="data/CMAPSSData")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--fault-loss-weight", type=float, default=0.5)
    parser.add_argument("--balanced-fault-loss", action="store_true")
    parser.add_argument("--max-positive-weight", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="results/baseline_metrics.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_federated_dataset(
        dataset=args.dataset,
        data_dir=args.data_dir,
        num_clients=args.clients,
        seed=args.seed,
    )
    print(f"dataset_source={data.source}")
    print(f"clients={len(data.clients)} input_dim={data.input_dim}")
    for client in data.clients:
        print(
            f"client={client.client_id} "
            f"train_samples={len(client.x_train)} "
            f"test_samples={len(client.x_test)} "
            f"train_fault_rate={client.y_fault_train.mean():.3f}"
        )

    run_federated_training(
        data=data,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        fault_loss_weight=args.fault_loss_weight,
        seed=args.seed,
        output_path=args.output,
        balanced_fault_loss=args.balanced_fault_loss,
        max_positive_weight=args.max_positive_weight,
    )
    print(f"wrote_metrics={args.output}")


if __name__ == "__main__":
    main()
