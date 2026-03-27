"""
evaluate_full.py — end-to-end evaluation of the trained model on a test split.
"""

import json
import sys

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from dataset_loader import DepressionDataset
from metrics import compute_all_metrics
from model import DepressionPredictor


def pad_collate(batch):
    """Collate variable-length waveforms into a padded batch."""
    ids, masks, wavs, feats, labels = zip(*batch)
    wavs = pad_sequence(wavs, batch_first=True)
    return (
        torch.stack(ids),
        torch.stack(masks),
        wavs,
        torch.stack(feats),
        torch.stack(labels),
    )


def evaluate_model(
    model_path: str,
    split_csv: str,
    data_dir: str,
    output_path: str = "eval_results.json",
) -> dict:
    """Run full evaluation and write results to *output_path*.

    Parameters
    ----------
    model_path : str
        Path to the saved ``best_model.pt`` checkpoint.
    split_csv : str
        CSV file listing the participants to evaluate.
    data_dir : str
        Root directory of the DAIC-WOZ dataset.
    output_path : str
        Where to write the JSON results file.

    Returns
    -------
    dict
        Evaluation metrics dictionary.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = DepressionDataset(split_csv, data_dir)
    loader = DataLoader(dataset, batch_size=1, collate_fn=pad_collate)

    model = DepressionPredictor(csv_feature_dim=dataset.feature_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for ids, mask, wav, feats, label in loader:
            logit = model(
                ids.to(device),
                mask.to(device),
                wav.to(device),
                feats.to(device),
            )
            prob = torch.sigmoid(logit).cpu().item()
            all_probs.append(prob)
            all_labels.append(label.item())

    results = compute_all_metrics(all_labels, all_probs)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_path}")
    return results


if __name__ == "__main__":
    evaluate_model(sys.argv[1], sys.argv[2], sys.argv[3])
