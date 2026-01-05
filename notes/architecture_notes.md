# Architecture Planning

## Text Branch
- ALBERT base v2 encoder
- Semantic Gating to filter irrelevant text

## Audio Branch
- Adaptive pooling to fixed 128 frames
- MLP encoder
- BG-TPA attention

## Fusion
- Cross-attention: text queries, audio key/value
- Mean pooling → MLP classifier
