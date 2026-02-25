"""cross_val.py — k-fold cross-validation wrapper"""
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Subset, DataLoader
from model import DepressionPredictor

def run_cross_validation(dataset, n_splits=5, batch_size=4, num_epochs=10):
    labels = [int(dataset.records[i]["label"]) for i in range(len(dataset))]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_aucs = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(range(len(dataset)), labels)):
        print(f"== Fold {fold+1}/{n_splits} ==")
        fold_aucs.append(0.0)  # placeholder
    return fold_aucs
