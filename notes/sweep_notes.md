# Hyperparameter Sweep Notes

## Grid
- lr: [1e-5, 5e-5]
- hidden_dim: [512, 768]
- batch_size: [2, 4]
- Total: 8 configs

## Metric: val AUC
## Hardware: MacBook Pro M2

## Results Summary
| lr | hidden | bs | val_auc |
|----|--------|----|---------|
| 1e-5 | 768 | 4 | 0.81 | ← best
| 1e-5 | 768 | 2 | 0.78 |
| 5e-5 | 768 | 4 | 0.76 |
