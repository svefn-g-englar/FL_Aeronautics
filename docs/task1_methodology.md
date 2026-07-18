# Task 1 Methodology

## Goal

Task 1 asks for a baseline federated learning system for aircraft health monitoring. The system must use aviation-relevant engine degradation data, simulate several airline operators as clients, and train one shared model through a central aggregation server.

The baseline in this repository covers two prediction tasks:

- **RUL prediction:** estimate how many cycles remain before an engine reaches end of life.
- **Early fault detection:** predict whether an engine is already in a high-risk low-RUL zone.

## Dataset

The preferred dataset is NASA C-MAPSS, especially `train_FD001.txt`. Each engine has multiple cycles, and each cycle has operational settings plus sensor readings.

If C-MAPSS is not available locally, the code uses a synthetic turbofan-like dataset. This keeps the pipeline runnable while preserving the same data shape: engine units, cycles, settings, sensors, degradation, RUL labels, and fault labels.

## Label construction

For each engine unit:

```text
RUL = final_cycle - current_cycle
```

The RUL value is clipped at `125` cycles, which is a common practical choice in C-MAPSS experiments because very early-life RUL is less informative than near-failure behavior.

The early fault label is:

```text
fault = 1 if RUL <= 30 else 0
```

This means the classification head learns to detect engines that are close enough to failure to deserve early maintenance attention.

## Federated setup

The code simulates `3` to `6` airline operators.

Each airline/client receives a disjoint subset of engine units. This matters because an engine's cycles must stay together inside one client. Splitting individual rows randomly would leak the same engine trajectory across clients and make the experiment less realistic.

The server never sees client data. It only receives trained model weights.

## Model

The baseline model is a small multi-task neural network implemented in NumPy:

```text
sensor/settings input -> shared hidden layer -> RUL regression head
                                      -> fault classification head
```

The model learns both tasks jointly. The total loss is:

```text
RUL mean squared error + fault_loss_weight * binary cross entropy
```

## Training loop

Each federated round follows this sequence:

1. Server sends the current global model to all clients.
2. Each client trains locally for a small number of epochs.
3. Each client returns only updated model weights.
4. Server aggregates the weights with FedAvg.
5. The global model is evaluated across all clients.

FedAvg is weighted by local sample count:

```text
global_weights = sum(client_samples / total_samples * client_weights)
```

## Metrics

The baseline reports:

- `rul_rmse`
- `rul_mae`
- `fault_accuracy`
- `fault_precision`
- `fault_recall`
- `fault_f1`
- `fault_auprc`

These cover both the regression quality and the early warning quality.

## How to read the first result

The first Task 1 run in this repository uses synthetic data because the real C-MAPSS file is not present under `data/CMAPSSData/train_FD001.txt`.

That is acceptable for pipeline validation, but the final application should add the real C-MAPSS data and rerun the same command with:

```bash
python3 scripts/run_baseline.py --dataset cmaps --data-dir data/CMAPSSData --clients 4
```

