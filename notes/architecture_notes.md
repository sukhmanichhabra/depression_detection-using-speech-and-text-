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

## Forward Pass Flow
1. Text: input_ids → ALBERT → [B,L,H]
2. CLS → SemanticGating → gated text
3. Audio: wav → pool → encoder → BG-TPA + ETM
4. Fuse: audio_trend added to gated text
5. Cross-attn → mean pool → classifier

## Confirmed Shapes
text_gated: [B, L, 768]
audio_bias_attended: [B, 1, 768]
attn_output: [B, L, 768]
logits: [B]

## Mermaid Diagram Status
Added to ARCHITECTURE.md
Covers: Tokenizer → ALBERT → SemanticGating → CrossAttn → Classifier

## NAP Fusion Gate
gate = sigmoid(W * [audio_trend; nap_feat])
fused = gate * nap_feat + (1-gate) * audio_trend

## Potential Improvement: LayerNorm
Adding LayerNorm before classifier MLP may stabilize training.
Plan: test with and without.

## Final Decision: No LayerNorm
LayerNorm before classifier did not improve AUC.
Keeping current architecture.

## Final Architecture (v1.0)
1. ALBERT text encoder + SemanticGating
2. Audio MLP + BG-TPA + ETM
3. NAP (DE+Hjorth, 5 sub-bands)
4. Gate fusion: NAP + ETM
5. Optional: CSV feature branch
6. Cross-attention + classifier
