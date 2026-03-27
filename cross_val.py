"""
cross_val.py — stratified k-fold cross-validation wrapper.
"""

from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Subset


def run_cross_validation(dataset, n_splits=5, batch_size=4, num_epochs=10):
    """Run stratified k-fold cross-validation.

    Parameters
    ----------
    dataset : DepressionDataset
        The full dataset to split.
    n_splits : int
        Number of folds.
    batch_size : int
        Mini-batch size used during training.
    num_epochs : int
        Maximum epochs per fold.

    Returns
    -------
    list[float]
        Validation AUC per fold.
    """
    labels = [int(dataset.records[i]["label"]) for i in range(len(dataset))]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_aucs = []

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(range(len(dataset)), labels)
    ):
        print(f"== Fold {fold + 1}/{n_splits} ==")
        train_subset = Subset(dataset, train_idx)  # noqa: F841
        val_subset = Subset(dataset, val_idx)  # noqa: F841
        # TODO: train model on fold, collect AUC, and append.
        fold_aucs.append(0.0)

    return fold_aucs
