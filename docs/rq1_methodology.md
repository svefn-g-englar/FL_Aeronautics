# RQ1 Methodology: Variable Sensor Inputs

## Research Question

RQ1 asks how federated aircraft health monitoring can work when airline operators do not log the same sensor channels.

```text
One operator may have all sensors, another may have fewer channels, and another may log a different subset. Basic FL assumes identical input features across all clients.
```

## Experiment Design

The experiment uses the same C-MAPSS FD001 setup as Task 1, then simulates heterogeneous airline sensor availability.

For four clients, the default setup is:

```text
Client 0: 24 available features
Client 1: 20 available features
Client 2: 16 available features
Client 3: 12 available features
```

The first three features are treated as shared operating settings. The remaining sensor channels differ across clients.

## Compared Methods

### Common-Sensor Baseline

This is the simplest practical workaround. It keeps only the features available to every client.

Benefit:

```text
All clients have identical input dimensions.
```

Cost:

```text
Many client-specific sensors are discarded.
```

### Masked-Input FL

This method keeps the full feature space but adds a binary mask.

For each client:

```text
missing sensor values are set to 0
the mask tells the model which sensors are present
```

The model input becomes:

```text
[masked sensor values, binary availability mask]
```

This allows all clients to participate without reducing everyone to the lowest common sensor subset.

## Metrics

The experiment reports:

- RUL RMSE and MAE
- fault precision, recall, F1, and AUPRC

## How To Run

```bash
python3 scripts/run_rq1_sensor_heterogeneity.py \
  --dataset cmaps \
  --data-dir data/CMAPSSData \
  --clients 4 \
  --rounds 20 \
  --local-epochs 2 \
  --output-dir results/rq1
```

## Interpretation Template

If masked-input FL improves over common-sensor FL:

```text
The masked-input representation preserved client-specific sensor information and improved performance compared with dropping all nonshared sensors.
```

If masked-input FL performs similarly:

```text
The masked-input representation allowed heterogeneous clients to participate without large performance loss, suggesting that sensor masks are a feasible baseline for variable-input FL.
```

If common-sensor FL performs better:

```text
The result suggests that naive masking is not enough; variable-sensor FL likely needs stronger feature alignment, sensor-specific encoders, or representation learning.
```

