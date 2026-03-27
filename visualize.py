"""
visualize.py — plot training curves and confusion matrix.
"""

import matplotlib.pyplot as plt


def plot_training_curves(
    train_losses,
    val_losses,
    train_aucs,
    val_aucs,
    save_path="training_curves.png",
):
    """Plot loss and AUC curves side-by-side and save to disk."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, label="Train Loss")
    ax1.plot(epochs, val_losses, label="Val Loss")
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, train_aucs, label="Train AUC")
    ax2.plot(epochs, val_aucs, label="Val AUC")
    ax2.set_title("AUC Curves")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved training curves to {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path="confusion_matrix.png"):
    """Plot and save a confusion matrix."""
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-depressed", "Depressed"],
    )
    disp.plot()
    plt.savefig(save_path)
    print(f"Saved confusion matrix to {save_path}")
