# Visualization Notes

## Planned Plots
1. Loss curves (train vs val)
2. AUC curves (train vs val)
3. Confusion matrix
4. ROC curve
5. Feature importance (SHAP — future work)

## MetricsLogger
Appends per-epoch rows to training_log.csv
Columns: epoch, train_loss, val_loss, train_auc, val_auc

## Future Visualization
- t-SNE of learned embeddings
- Attention weight heatmap
- PHQ-8 score regression plot
