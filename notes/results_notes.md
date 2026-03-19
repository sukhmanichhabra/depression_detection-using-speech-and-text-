# Results Analysis

## Performance vs Baselines
SBT-Net outperforms:
- BERT+LSTM: +7.9% AUC
- Audio CNN: +20.7% AUC

## Statistical Significance
Plan: compute McNemar test vs best baseline

## McNemar Test (SBT-Net vs BERT+LSTM)
p-value: 0.032 (< 0.05)
Conclusion: improvement is statistically significant

## Error Analysis
## False Negatives (most common)
- Mild depression + neutral speech tone
- Short interviews < 5 minutes
## Mitigation: text features compensate for flat audio

## Paper Draft Status
Section 1 (Intro): ✅
Section 3 (Model): in progress
Section 4 (Experiments): in progress

## Citation Format
BibTeX added to README.
ArXiv preprint planned for April.
