"""
sweep.py — simple grid-search hyperparameter sweep.
"""

import csv
import itertools


LRS = [1e-5, 5e-5]
HIDDEN_DIMS = [512, 768]
BATCH_SIZES = [2, 4]


def main():
    results = []
    for lr, hd, bs in itertools.product(LRS, HIDDEN_DIMS, BATCH_SIZES):
        print(f"Running: lr={lr}, hidden={hd}, batch={bs}")
        # Replace with an actual train() call and collect real AUC.
        results.append({"lr": lr, "hidden_dim": hd, "batch_size": bs, "val_auc": 0.0})

    with open("sweep_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("Sweep complete. Results saved to sweep_results.csv")


if __name__ == "__main__":
    main()
