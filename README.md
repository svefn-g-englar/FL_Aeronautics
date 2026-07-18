# Federated Aircraft Health Monitoring Baseline

This repository implements Task 1 from the PhD applicant project: a federated learning baseline for aircraft engine health monitoring.

The baseline simulates `3` to `6` airline operators as federated clients and one central aggregation server. Each client trains locally on private engine time-series records, then the server combines model weights with FedAvg.

The model predicts two aviation maintenance outputs at the same time:

- Remaining Useful Life (RUL), as a regression task.
- Early fault detection, as a binary classification task where low RUL means high risk.

## Step-by-step idea

1. **Prepare engine records**
   Each row is one engine cycle with operational settings and sensor readings.

2. **Create labels**
   RUL is computed as `final_cycle - current_cycle`, clipped to a maximum value. Early fault is `1` when RUL is below a threshold.

3. **Simulate airlines**
   Engine units are split across `3` to `6` clients. Each client owns only its own engines.

4. **Train locally**
   Every client receives the current global model and runs local gradient descent.

5. **Aggregate centrally**
   The server averages local model weights using FedAvg, weighted by each client's sample count.

6. **Evaluate**
   The code reports RUL RMSE/MAE and fault detection accuracy, precision, recall, F1, and AUPRC.

## Dataset options

Recommended real dataset:

- NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset.

Expected local layout:

```text
data/CMAPSSData/train_FD001.txt
```

If the real dataset is missing, the script automatically runs on a synthetic turbofan-like dataset. This is useful for verifying the pipeline, but real results for the application should use C-MAPSS or another aviation PHM dataset.

## Run

```bash
python3 scripts/run_baseline.py --clients 4 --rounds 20 --local-epochs 2
```

Use C-MAPSS explicitly:

```bash
python3 scripts/run_baseline.py --dataset cmaps --data-dir data/CMAPSSData --clients 4
```

Use synthetic data explicitly:

```bash
python3 scripts/run_baseline.py --dataset synthetic --clients 4
```

Outputs are written to:

```text
results/baseline_metrics.csv
```

## Notes for the project report

This is a baseline, not the final research contribution. It is intentionally simple and transparent so later tasks can add heterogeneity, personalization, imbalance-aware aggregation, interpretability, drift detection, or security experiments on top.

