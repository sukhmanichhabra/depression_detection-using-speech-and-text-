"""
logger.py — CSV logger for tracking epoch-level training metrics.
"""

import csv
from pathlib import Path


class MetricsLogger:
    """Append per-epoch metrics to a CSV file."""

    def __init__(self, log_path="training_log.csv"):
        self.log_path = Path(log_path)
        self._init_file()

    def _init_file(self):
        if not self.log_path.exists():
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["epoch", "train_loss", "val_loss", "train_auc", "val_auc"]
                )

    def log(self, epoch, train_loss, val_loss, train_auc, val_auc):
        """Write a single row of metrics."""
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.4f}",
                    f"{val_loss:.4f}",
                    f"{train_auc:.4f}",
                    f"{val_auc:.4f}",
                ]
            )
