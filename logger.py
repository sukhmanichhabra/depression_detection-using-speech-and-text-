"""logger.py — CSV logger for epoch metrics"""
import csv
from pathlib import Path

class MetricsLogger:
    def __init__(self, log_path="training_log.csv"):
        self.log_path=Path(log_path)
        if not self.log_path.exists():
            with open(self.log_path,"w",newline="") as f:
                csv.writer(f).writerow(["epoch","train_loss","val_loss","train_auc","val_auc"])
    def log(self,epoch,tl,vl,ta,va):
        with open(self.log_path,"a",newline="") as f:
            csv.writer(f).writerow([epoch,f"{tl:.4f}",f"{vl:.4f}",f"{ta:.4f}",f"{va:.4f}"])
