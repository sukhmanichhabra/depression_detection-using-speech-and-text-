# Cross-Validation Notes

## Strategy
- StratifiedKFold (k=5)
- Maintains depressed/non-depressed ratio per fold
- seed=42 for reproducibility

## Expected
~85 train / 21 val per fold

## Implementation
Subset + DataLoader per fold
TODO: call train_one_epoch + evaluate per fold
