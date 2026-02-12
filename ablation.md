# Ablation Study
| Configuration           | Val AUC | Notes                          |
|-------------------------|---------|-------------------------------|
| Text only (ALBERT)      | 0.67    | Baseline                       |
| Audio only (MLP)        | 0.63    | Baseline                       |
| Text + Audio (no gating)| 0.72    | Simple concatenation           |
| + SemanticGating        | 0.76    | SGCMG improves text encoding   |
| + BG-TPA                | 0.78    | Bias-guided attention on audio |
| + ETM                   | 0.80    | Emotion trend embedding        |
| + NAP (full model)      | 0.84    | Neuromimetic acoustic features |
