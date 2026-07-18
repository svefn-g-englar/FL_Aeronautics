# RQ2 Methodology: Class Imbalance Across Clients

## Research Question

RQ2 asks how federated aircraft health monitoring behaves when some airline clients have very few failure examples.

In real airline fleets, this can happen because one operator may have newer aircraft, better maintenance, or fewer observed engine removals. As a result, that client's local dataset contains mostly healthy examples and only a weak failure signal.

The key question is:

```text
How can aggregation or training methods protect weak failure signals instead of suppressing them?
```

## Experiment Design

The experiment starts from the Task 1 federated baseline using C-MAPSS FD001-style turbofan degradation data.

To simulate class imbalance across airline operators, each client keeps a different fraction of fault-positive training examples:

```text
Client 0: many fault examples
Client 1: moderate fault examples
Client 2: fewer fault examples
Client 3: very few fault examples
```

The test sets are kept unchanged so evaluation remains fair.

## Compared Methods

### FedAvg

This is the standard federated averaging baseline.

Each client trains locally, and the server averages client model weights according to local sample count.

### FaultAwareFedAvg

This method increases the aggregation weight of clients with lower local fault rates.

The goal is to prevent low-failure clients from being ignored by the server.

However, this method can be risky because a client with very few failures may mostly contribute healthy-engine patterns rather than useful failure patterns.

### Balanced Fault Loss

This method keeps standard FedAvg aggregation but changes local training.

On each client, rare fault-positive samples receive higher loss weight:

```text
positive fault weight = number of healthy samples / number of fault samples
```

This makes missed failures more costly during local optimization, helping the model learn from rare failure examples before the server aggregation step.

## Metrics

The experiment reports:

- RUL RMSE
- RUL MAE
- fault precision
- fault recall
- fault F1
- fault AUPRC

For RQ2, the most important metrics are:

```text
fault recall
fault F1
fault AUPRC
```

Recall is especially important because missing an actual early fault can be safety-critical.

## Result Summary

The strongest method was `balanced_fault_loss`.

Compared with standard FedAvg, it improved global fault detection:

```text
Fault recall: 0.594 -> 0.950
Fault F1:     0.715 -> 0.824
Fault AUPRC:  0.886 -> 0.939
```

RUL prediction stayed almost unchanged:

```text
FedAvg RUL RMSE:              23.04
Balanced fault loss RUL RMSE: 23.08
```

The main tradeoff was lower precision:

```text
FedAvg precision:              0.900
Balanced fault loss precision: 0.727
```

This means the model catches many more true faults but also raises more false alarms. In aviation maintenance, this tradeoff can be acceptable because missing a true fault is more serious than inspecting a healthy engine early.

## Interpretation

The results show that simple aggregation reweighting is not enough to protect weak failure signals.

`FaultAwareFedAvg` did not improve fault detection because clients with few failures mostly provide healthy-engine examples. Giving those clients more aggregation weight can accidentally strengthen healthy-class patterns.

In contrast, `balanced_fault_loss` directly protects rare failure examples during local training. This is why it improved recall, F1, and AUPRC.

## Conclusion

For RQ2, the main finding is:

```text
Rare failure signals are better protected during local client optimization than by naive server-side aggregation reweighting alone.
```

