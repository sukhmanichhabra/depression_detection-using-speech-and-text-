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

## SemanticGating (SGCMG)
gate = sigmoid(W * knowledge_vec)
gated_seq = text_seq * gate

## BG-TPA
bias = mean(seq)
attn_scores = softmax(seq @ bias.T / sqrt(H))
output = attn_scores @ seq

## ETM (Emotion Trend Module)
Input: audio_seq [B, T, H]
Output: trend [B, H]
Method: mean pool → linear → ReLU → linear
