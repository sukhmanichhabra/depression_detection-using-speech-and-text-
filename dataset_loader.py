import os
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AlbertTokenizer
import librosa
import pandas as pd


class DepressionDataset(Dataset):
    """Initial skeleton — loads transcripts and audio from DAIC-WOZ."""

    def __init__(self, split_file, base_dir, tokenizer_name="albert-base-v2",
                 max_len=512, sr=16000):
        self.df = pd.read_csv(split_file)
        self.base_dir = Path(base_dir)
        self.tokenizer = AlbertTokenizer.from_pretrained(tokenizer_name)
        self.max_len = max_len
        self.sr = sr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # TODO: implement full loading
        pass
