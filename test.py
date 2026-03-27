from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from dataset_loader import DepressionDataset
from model import DepressionPredictor
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data' / 'DAIC-WOZ'
MODEL_PATH = BASE_DIR / 'saved_models' / 'best_model.pt'
TRAIN_SPLIT = DATA_DIR / 'train_split_Depression_AVEC2017.csv'
TEST_SPLIT = DATA_DIR / 'test_split_Depression_AVEC2017.csv'


def pad_collate(batch):
    ids, masks, wavs, feats, labels = zip(*batch)
    wavs = pad_sequence(wavs, batch_first=True)
    feats = torch.stack(feats)
    return torch.stack(ids), torch.stack(masks), wavs, feats, torch.stack(labels)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for ids, mask, wav, feats, label in tqdm(loader):
        ids = ids.to(device)
        mask = mask.to(device)
        wav = wav.to(device)
        feats = feats.to(device)
        label = label.to(device)
        output = model(ids, mask, wav, feats)
        preds = torch.sigmoid(output).cpu().numpy() > 0.5
        all_preds.extend(preds)
        all_labels.extend(label.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_preds)
    print(f"[Test] Accuracy: {acc:.4f}, AUC: {auc:.4f}")

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_schema = DepressionDataset(TRAIN_SPLIT, DATA_DIR)
    test_data = DepressionDataset(
        TEST_SPLIT,
        DATA_DIR,
        feature_schema=train_schema.feature_schema,
        feature_keys=train_schema.feature_keys,
        feature_dim=train_schema.feature_dim,
    )
    test_loader = DataLoader(test_data, batch_size=2, shuffle=False, collate_fn=pad_collate)
    model = DepressionPredictor(csv_feature_dim=train_schema.feature_dim).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    evaluate(model, test_loader, device)

if __name__ == '__main__':
    main()
