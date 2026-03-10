# Evaluation Notes

## Metrics Used
- Accuracy: correct / total
- AUC-ROC: area under ROC curve
- F1: harmonic mean of precision/recall
- RMSE: for PHQ-8 score regression

## Threshold
- Default: 0.5 on sigmoid output

## evaluate_full.py Output
{
  'accuracy': 0.832,
  'f1': 0.812,
  'auc': 0.841,
  'confusion': [[42,8],[7,50]]
}
