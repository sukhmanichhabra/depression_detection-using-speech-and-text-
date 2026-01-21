"""
train.py — initial training loop skeleton
"""
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss
from dataset_loader import DepressionDataset
from model import DepressionPredictor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data' / 'DAIC-WOZ'

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # TODO: add training loop
    print(f"Using device: {device}")

if __name__ == '__main__':
    main()
