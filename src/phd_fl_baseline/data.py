from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class ClientData:
    client_id: int
    x_train: np.ndarray
    y_rul_train: np.ndarray
    y_fault_train: np.ndarray
    x_test: np.ndarray
    y_rul_test: np.ndarray
    y_fault_test: np.ndarray


@dataclass
class FederatedDataset:
    clients: list[ClientData]
    input_dim: int
    rul_scale: float
    source: str


def load_federated_dataset(
    dataset: str,
    data_dir: str,
    num_clients: int,
    seed: int,
    rul_clip: float = 125.0,
    fault_threshold: float = 30.0,
) -> FederatedDataset:
    if not 3 <= num_clients <= 6:
        raise ValueError("--clients must be between 3 and 6")

    data_path = Path(data_dir)
    if dataset == "synthetic":
        frame = make_synthetic_cmaps(num_units=max(72, num_clients * 18), seed=seed)
        source = "synthetic"
    elif dataset == "cmaps":
        frame = load_cmaps_train_file(data_path / "train_FD001.txt")
        source = str(data_path / "train_FD001.txt")
    else:
        cmaps_file = data_path / "train_FD001.txt"
        if cmaps_file.exists():
            frame = load_cmaps_train_file(cmaps_file)
            source = str(cmaps_file)
        else:
            frame = make_synthetic_cmaps(num_units=max(72, num_clients * 18), seed=seed)
            source = "synthetic fallback because data/CMAPSSData/train_FD001.txt was not found"

    frame = add_targets(frame, rul_clip=rul_clip, fault_threshold=fault_threshold)
    feature_cols = [col for col in frame.columns if col.startswith("setting_") or col.startswith("sensor_")]
    return split_clients(frame, feature_cols, num_clients, seed, rul_scale=rul_clip, source=source)


def load_cmaps_train_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"C-MAPSS file not found: {path}")

    columns = (
        ["unit", "cycle"]
        + [f"setting_{idx}" for idx in range(1, 4)]
        + [f"sensor_{idx}" for idx in range(1, 22)]
    )
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=columns)
    return frame.dropna(axis=1, how="all")


def make_synthetic_cmaps(num_units: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []

    for unit in range(1, num_units + 1):
        lifetime = int(rng.integers(115, 260))
        fault_mode = int(rng.integers(0, 3))
        unit_offset = rng.normal(0.0, 0.35, size=21)

        for cycle in range(1, lifetime + 1):
            progress = cycle / lifetime
            degradation = max(0.0, progress - 0.45) / 0.55
            settings = rng.normal(0.0, 1.0, size=3)
            sensors = rng.normal(0.0, 0.12, size=21) + unit_offset

            sensors[:7] += degradation * (0.8 + 0.5 * fault_mode)
            sensors[7:14] += degradation**2 * (0.7 + 0.3 * fault_mode)
            sensors[14:] -= degradation * (0.5 + 0.2 * fault_mode)
            sensors += 0.08 * settings.mean()

            row: dict[str, float] = {"unit": unit, "cycle": cycle}
            row.update({f"setting_{idx + 1}": settings[idx] for idx in range(3)})
            row.update({f"sensor_{idx + 1}": sensors[idx] for idx in range(21)})
            rows.append(row)

    return pd.DataFrame(rows)


def add_targets(frame: pd.DataFrame, rul_clip: float, fault_threshold: float) -> pd.DataFrame:
    frame = frame.copy()
    max_cycle = frame.groupby("unit")["cycle"].transform("max")
    rul = (max_cycle - frame["cycle"]).clip(upper=rul_clip)
    frame["rul"] = rul.astype(float)
    frame["fault"] = (frame["rul"] <= fault_threshold).astype(float)
    return frame


def split_clients(
    frame: pd.DataFrame,
    feature_cols: list[str],
    num_clients: int,
    seed: int,
    rul_scale: float,
    source: str,
) -> FederatedDataset:
    rng = np.random.default_rng(seed)
    units = np.array(sorted(frame["unit"].unique()))
    rng.shuffle(units)
    client_units = np.array_split(units, num_clients)

    clients: list[ClientData] = []
    for client_id, units_for_client in enumerate(client_units):
        local = frame[frame["unit"].isin(units_for_client)].copy()
        local_units = np.array(sorted(local["unit"].unique()))
        rng.shuffle(local_units)

        split_at = max(1, int(0.8 * len(local_units)))
        train_units = local_units[:split_at]
        test_units = local_units[split_at:]
        if len(test_units) == 0:
            test_units = train_units[-1:]
            train_units = train_units[:-1]

        train = local[local["unit"].isin(train_units)]
        test = local[local["unit"].isin(test_units)]

        x_train_raw = train[feature_cols].to_numpy(dtype=np.float64)
        mean = x_train_raw.mean(axis=0)
        std = x_train_raw.std(axis=0)
        std = np.where(std > 1e-8, std, 1.0)

        x_train = (x_train_raw - mean) / std
        x_test = (test[feature_cols].to_numpy(dtype=np.float64) - mean) / std

        clients.append(
            ClientData(
                client_id=client_id,
                x_train=x_train,
                y_rul_train=train["rul"].to_numpy(dtype=np.float64) / rul_scale,
                y_fault_train=train["fault"].to_numpy(dtype=np.float64),
                x_test=x_test,
                y_rul_test=test["rul"].to_numpy(dtype=np.float64),
                y_fault_test=test["fault"].to_numpy(dtype=np.float64),
            )
        )

    input_dim = len(feature_cols)

    return FederatedDataset(clients=clients, input_dim=input_dim, rul_scale=rul_scale, source=source)
