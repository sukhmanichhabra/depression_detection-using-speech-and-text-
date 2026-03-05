# Experiment 027: LayerNorm Ablation

Date: 2026-03-04
## Plan
Test: with LayerNorm before classifier
Baseline: current (no LayerNorm)
Metric: val AUC after 5 epochs


## Results (Mar 5)
With LayerNorm: val_auc=0.83
Without: val_auc=0.84
Decision: keep without (marginally better)
