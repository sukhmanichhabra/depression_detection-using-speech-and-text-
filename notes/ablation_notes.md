# Ablation Study Notes

## Ablation Plan
1. Text only (ALBERT + classifier)
2. Audio only (MLP + classifier)
3. Text + Audio (no gating)
4. + SemanticGating
5. + BG-TPA
6. + ETM
7. Full model (+ NAP)

## Key Finding
NAP contributes the most single improvement: +4% AUC
SemanticGating second: +4%
BG-TPA and ETM: +2% each
