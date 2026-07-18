# RQ4 Methodology: Concept Drift

## Research Question

RQ4 asks what happens when the sensor-to-fault relationship changes during federated training:

```text
If a fault mode shift is injected mid-training on one client, how quickly does that client's AUPRC degrade, and can a lightweight drift-detection trigger on the local classifier head recover performance within 10 FL rounds?
```

## Experiment Design

The experiment starts from the Task 1 federated baseline.

One airline operator is selected as the drift client. Before the drift round, all clients use their original training and test distributions. At the drift round, the target client's fault-positive examples are shifted in feature space to simulate a new fault mode.

The other clients remain unchanged.

## Compared Methods

### FedAvg

The standard baseline continues normal federated training after the drift. It has no drift detector and no recovery mechanism.

### Drift-Aware Local Adaptation

The drift-aware method tracks the target client's local fault AUPRC before drift. After drift begins, if the target client's AUPRC drops by more than a threshold, the client triggers a lightweight recovery step:

```text
extra class-balanced adaptation on the local fault classifier head
```

Only the fault head is adapted. The shared representation and RUL head are left mostly stable, which reduces disruption to RUL prediction.

## Metrics

The main RQ4 metric is target-client `fault_auprc`.

The output summary reports:

- pre-drift target-client AUPRC
- first post-drift target-client AUPRC
- final target-client AUPRC
- AUPRC drop after drift
- AUPRC recovery after 10 rounds
- final target-client recall, F1, and RUL RMSE

## How To Run

```bash
python3 scripts/run_rq4_drift.py \
  --dataset cmaps \
  --data-dir data/CMAPSSData \
  --clients 4 \
  --target-client 3 \
  --rounds 25 \
  --drift-round 11 \
  --local-epochs 2 \
  --output-dir results/rq4
```

## Interpretation Template

If the drift-aware method recovers more AUPRC than FedAvg, report:

```text
The injected client-specific concept drift caused a sharp target-client AUPRC drop. Standard FedAvg recovered slowly because the global model averaged the drifted signal with unchanged clients. The drift-aware method detected the local AUPRC degradation and adapted the local classifier head, recovering target-client fault detection within the next 10 FL rounds.
```

