"""
model.py — SBT-Net: Skeleton (initial)
"""
import torch
import torch.nn as nn
from transformers import AlbertModel
from semantic_gating import SemanticGating
from bias_tensor_attention import BiasGuidedTensorAttention
from emotion_trend_modeling import EmotionTrendModule


class DepressionPredictor(nn.Module):
    """Multimodal depression predictor — initial skeleton."""

    def __init__(self, hidden_dim=768):
        super().__init__()
        self.text_encoder = AlbertModel.from_pretrained("albert-base-v2")
        self.sgcmg = SemanticGating(hidden_dim)
        self.audio_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.bg_tpa = BiasGuidedTensorAttention(hidden_dim)
        self.etm = EmotionTrendModule(hidden_dim, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask, wav, csv_feat=None):
        # TODO: implement full forward pass
        pass
