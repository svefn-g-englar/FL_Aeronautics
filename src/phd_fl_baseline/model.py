from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ModelWeights:
    w1: np.ndarray
    b1: np.ndarray
    w_rul: np.ndarray
    b_rul: np.ndarray
    w_fault: np.ndarray
    b_fault: np.ndarray


class MultiTaskMLP:
    def __init__(self, input_dim: int, hidden_dim: int, seed: int):
        rng = np.random.default_rng(seed)
        self.weights = ModelWeights(
            w1=rng.normal(0, np.sqrt(2 / input_dim), size=(input_dim, hidden_dim)),
            b1=np.zeros(hidden_dim),
            w_rul=rng.normal(0, np.sqrt(2 / hidden_dim), size=(hidden_dim, 1)),
            b_rul=np.zeros(1),
            w_fault=rng.normal(0, np.sqrt(2 / hidden_dim), size=(hidden_dim, 1)),
            b_fault=np.zeros(1),
        )

    def clone(self) -> "MultiTaskMLP":
        clone = MultiTaskMLP(self.weights.w1.shape[0], self.weights.w1.shape[1], seed=0)
        clone.set_weights(self.get_weights())
        return clone

    def get_weights(self) -> ModelWeights:
        return ModelWeights(
            w1=self.weights.w1.copy(),
            b1=self.weights.b1.copy(),
            w_rul=self.weights.w_rul.copy(),
            b_rul=self.weights.b_rul.copy(),
            w_fault=self.weights.w_fault.copy(),
            b_fault=self.weights.b_fault.copy(),
        )

    def set_weights(self, weights: ModelWeights) -> None:
        self.weights = ModelWeights(
            w1=weights.w1.copy(),
            b1=weights.b1.copy(),
            w_rul=weights.w_rul.copy(),
            b_rul=weights.b_rul.copy(),
            w_fault=weights.w_fault.copy(),
            b_fault=weights.b_fault.copy(),
        )

    def predict(self, x: np.ndarray, rul_scale: float) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(0.0, x @ self.weights.w1 + self.weights.b1)
        rul_norm = hidden @ self.weights.w_rul + self.weights.b_rul
        fault_logit = hidden @ self.weights.w_fault + self.weights.b_fault
        rul = np.clip(rul_norm.ravel(), 0.0, 1.0) * rul_scale
        fault = sigmoid(fault_logit.ravel())
        return rul, fault

    def train(
        self,
        x: np.ndarray,
        y_rul: np.ndarray,
        y_fault: np.ndarray,
        epochs: int,
        batch_size: int,
        lr: float,
        fault_loss_weight: float,
        seed: int,
        fault_positive_weight: float = 1.0,
    ) -> float:
        rng = np.random.default_rng(seed)
        last_loss = 0.0

        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                batch_idx = order[start : start + batch_size]
                last_loss = self._train_batch(
                    x[batch_idx],
                    y_rul[batch_idx],
                    y_fault[batch_idx],
                    lr=lr,
                    fault_loss_weight=fault_loss_weight,
                    fault_positive_weight=fault_positive_weight,
                )

        return float(last_loss)

    def _train_batch(
        self,
        x: np.ndarray,
        y_rul: np.ndarray,
        y_fault: np.ndarray,
        lr: float,
        fault_loss_weight: float,
        fault_positive_weight: float,
    ) -> float:
        batch_size = len(x)
        z1 = x @ self.weights.w1 + self.weights.b1
        hidden = np.maximum(0.0, z1)
        rul_pred = hidden @ self.weights.w_rul + self.weights.b_rul
        fault_logit = hidden @ self.weights.w_fault + self.weights.b_fault
        fault_pred = sigmoid(fault_logit)

        y_rul_col = y_rul.reshape(-1, 1)
        y_fault_col = y_fault.reshape(-1, 1)

        rul_error = rul_pred - y_rul_col
        rul_loss = np.mean(rul_error**2)
        sample_weights = np.where(y_fault_col == 1.0, fault_positive_weight, 1.0)
        bce = -np.mean(
            sample_weights
            * (
                y_fault_col * np.log(fault_pred + 1e-8)
            + (1.0 - y_fault_col) * np.log(1.0 - fault_pred + 1e-8)
            )
        )
        loss = rul_loss + fault_loss_weight * bce

        d_rul = (2.0 / batch_size) * rul_error
        d_fault = (fault_loss_weight / batch_size) * sample_weights * (fault_pred - y_fault_col)

        grad_w_rul = hidden.T @ d_rul
        grad_b_rul = d_rul.sum(axis=0)
        grad_w_fault = hidden.T @ d_fault
        grad_b_fault = d_fault.sum(axis=0)

        d_hidden = d_rul @ self.weights.w_rul.T + d_fault @ self.weights.w_fault.T
        d_z1 = d_hidden * (z1 > 0)
        grad_w1 = x.T @ d_z1
        grad_b1 = d_z1.sum(axis=0)

        self.weights.w1 -= lr * grad_w1
        self.weights.b1 -= lr * grad_b1
        self.weights.w_rul -= lr * grad_w_rul
        self.weights.b_rul -= lr * grad_b_rul
        self.weights.w_fault -= lr * grad_w_fault
        self.weights.b_fault -= lr * grad_b_fault

        return float(loss)

    def adapt_fault_head(
        self,
        x: np.ndarray,
        y_fault: np.ndarray,
        epochs: int,
        batch_size: int,
        lr: float,
        seed: int,
        fault_positive_weight: float = 1.0,
    ) -> float:
        rng = np.random.default_rng(seed)
        last_loss = 0.0

        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                batch_idx = order[start : start + batch_size]
                last_loss = self._adapt_fault_head_batch(
                    x[batch_idx],
                    y_fault[batch_idx],
                    lr=lr,
                    fault_positive_weight=fault_positive_weight,
                )

        return float(last_loss)

    def _adapt_fault_head_batch(
        self,
        x: np.ndarray,
        y_fault: np.ndarray,
        lr: float,
        fault_positive_weight: float,
    ) -> float:
        batch_size = len(x)
        hidden = np.maximum(0.0, x @ self.weights.w1 + self.weights.b1)
        fault_logit = hidden @ self.weights.w_fault + self.weights.b_fault
        fault_pred = sigmoid(fault_logit)
        y_fault_col = y_fault.reshape(-1, 1)
        sample_weights = np.where(y_fault_col == 1.0, fault_positive_weight, 1.0)

        loss = -np.mean(
            sample_weights
            * (
                y_fault_col * np.log(fault_pred + 1e-8)
                + (1.0 - y_fault_col) * np.log(1.0 - fault_pred + 1e-8)
            )
        )
        d_fault = (1.0 / batch_size) * sample_weights * (fault_pred - y_fault_col)

        self.weights.w_fault -= lr * (hidden.T @ d_fault)
        self.weights.b_fault -= lr * d_fault.sum(axis=0)
        return float(loss)


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))
