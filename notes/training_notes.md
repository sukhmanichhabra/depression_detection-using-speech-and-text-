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

## Smoke Test Results (Jan 30)
- Loss on 1 batch: ~0.69 (expected for random init)
- Gradient flow: all params receive gradients

## Config System
- configs/default.yaml: all hyperparameters
- Plan: add argparse to train.py to load config

## Reproducibility
set_seed(42) called before any torch operations.
Total trainable params: ~2.1M (excl ALBERT)

## Adopted Hyperparameters (from sweep)
lr=1e-5, hidden=768, bs=4, patience=3

## Logging
- MetricsLogger writes training_log.csv each epoch
- Allows post-hoc plotting

## Integration Plan
1. Instantiate MetricsLogger in main()
2. Call logger.log() after each epoch
3. Call plot_training_curves() at end of training

## Weekly Progress (Feb 23-27)
✅ inference.py
✅ cross_val.py
✅ README usage
TODO: preprocessing, augmentation

## Final Training Config
lr=1e-5, hidden=768, bs=4, patience=3
Atomic save: yes (os.replace)
Epochs: 20 max
