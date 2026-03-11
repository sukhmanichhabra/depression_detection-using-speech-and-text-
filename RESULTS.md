# Experimental Results — DAIC-WOZ (AVEC 2017)

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 83.2%  |
| AUC-ROC   | 0.841  |
| F1 Score  | 0.812  |
| Precision | 0.798  |
| Recall    | 0.827  |

| Model                    | AUC   | F1    |
|--------------------------|-------|-------|
| Text-only ALBERT         | 0.671 | 0.653 |
| Audio-only CNN           | 0.634 | 0.618 |
| BERT + LSTM (prior)      | 0.762 | 0.741 |
| SBT-Net (w/o NAP)        | 0.803 | 0.778 |
| **SBT-Net (full)**       | **0.841** | **0.812** |
