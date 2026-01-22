import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss
from sklearn.metrics import accuracy_score, roc_auc_score
from dataset_loader import DepressionDataset
from model import DepressionPredictor
from tqdm import tqdm
import os


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data' / 'DAIC-WOZ'
MODEL_DIR = BASE_DIR / 'saved_models'
TRAIN_SPLIT = DATA_DIR / 'train_split_Depression_AVEC2017.csv'
DEV_SPLIT = DATA_DIR / 'dev_split_Depression_AVEC2017.csv'


def pad_collate(batch):
    ids, masks, wavs, feats, labels = zip(*batch)
    wavs = pad_sequence(wavs, batch_first=True)
    feats = torch.stack(feats)
    return torch.stack(ids), torch.stack(masks), wavs, feats, torch.stack(labels)



# 验证函数
def evaluate(model, loader, criterion, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for ids, mask, wav, feats, label in loader:
            ids = ids.to(device)
            mask = mask.to(device)
            wav = wav.to(device)
            feats = feats.to(device)
            label = label.to(device)
            output = model(ids, mask, wav, feats)
            loss = criterion(output, label)
            total_loss += loss.item()
            preds = torch.sigmoid(output).cpu().numpy() > 0.5
            all_preds.extend(preds)
            all_labels.extend(label.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    if len(set(all_labels)) < 2:
        auc = 0.5
        print("⚠️ Skipping AUC: only one class present in val set")
    else:
        auc = roc_auc_score(all_labels, all_preds)
    return total_loss / len(loader), acc, auc


# 单轮训练函数
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    for ids, mask, wav, feats, label in tqdm(loader, desc="Training"):
        ids = ids.to(device)
        mask = mask.to(device)
        wav = wav.to(device)
        feats = feats.to(device)
        label = label.to(device)
        optimizer.zero_grad()
        output = model(ids, mask, wav, feats)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        preds = torch.sigmoid(output).detach().cpu().numpy() > 0.5
        all_preds.extend(preds)
        all_labels.extend(label.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    if len(set(all_labels)) < 2:
        auc = 0.5
        print("⚠️ Skipping AUC: only one class present in train set")
    else:
        auc = roc_auc_score(all_labels, all_preds)
    return total_loss / len(loader), acc, auc


# 主流程
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_data = DepressionDataset(TRAIN_SPLIT, DATA_DIR)
    val_data = DepressionDataset(
        DEV_SPLIT,
        DATA_DIR,
        feature_schema=train_data.feature_schema,
        feature_keys=train_data.feature_keys,
        feature_dim=train_data.feature_dim,
    )

    batch_size = int(os.getenv("BATCH_SIZE", "1"))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=pad_collate, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, collate_fn=pad_collate, num_workers=0)

    model = DepressionPredictor(csv_feature_dim=train_data.feature_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    criterion = BCEWithLogitsLoss()

    # Early stopping参数
    best_auc = 0
    patience = 3
    counter = 0
    num_epochs = int(os.getenv('NUM_EPOCHS', '20'))

    os.makedirs(MODEL_DIR, exist_ok=True)

    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch+1}/{num_epochs} =====")
        train_loss, train_acc, train_auc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion, device)

        print(f"Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f}")
        print(f"Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            counter = 0
            # Atomic save to avoid partial-write / iostream errors
            try:
                tmp_path = MODEL_DIR / f"best_model.pt.tmp{os.getpid()}"
                target_path = MODEL_DIR / 'best_model.pt'
                torch.save(model.state_dict(), tmp_path)
                os.replace(tmp_path, target_path)
                print("✅ Model saved (Val AUC improved)")
            except Exception as e:
                print(f"❌ Failed to save model atomically: {e}")
                # fallback: try normal save
                try:
                    torch.save(model.state_dict(), MODEL_DIR / 'best_model.pt')
                    print("✅ Model saved (fallback)")
                except Exception as e2:
                    print(f"❌ Fallback save also failed: {e2}")
        else:
            counter += 1
            print(f"⏳ No AUC improvement. Early stopping counter: {counter}/{patience}")
            if counter >= patience:
                print("🛑 Early stopping triggered.")
                break

if __name__ == '__main__':
    main()
