# Training Notes

## Hyperparameters (initial)
- optimizer: AdamW, lr=1e-4
- loss: BCEWithLogitsLoss
- epochs: 20
- early stopping: patience=3 on val AUC

## Early Stopping
Monitor: val AUC
Patience: 3 epochs
Save: best_model.pt (atomic write)

## Evaluation Metrics
- Accuracy (sklearn)
- AUC-ROC (sklearn)
- BCEWithLogitsLoss for val loss
