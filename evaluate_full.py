"""evaluate_full.py — full model evaluation on test set"""
import torch, json
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from dataset_loader import DepressionDataset
from model import DepressionPredictor
from metrics import compute_all_metrics

def pad_collate(batch):
    ids,masks,wavs,feats,labels=zip(*batch)
    return torch.stack(ids),torch.stack(masks),pad_sequence(wavs,batch_first=True),torch.stack(feats),torch.stack(labels)

def evaluate_model(model_path, split_csv, data_dir, output_path="eval_results.json"):
    device="cuda" if torch.cuda.is_available() else "cpu"
    dataset=DepressionDataset(split_csv,data_dir)
    loader=DataLoader(dataset,batch_size=1,collate_fn=pad_collate)
    model=DepressionPredictor(csv_feature_dim=dataset.feature_dim).to(device)
    model.load_state_dict(torch.load(model_path,map_location=device)); model.eval()
    probs,labels=[],[]
    with torch.no_grad():
        for ids,mask,wav,feats,label in loader:
            logit=model(ids.to(device),mask.to(device),wav.to(device),feats.to(device))
            probs.append(torch.sigmoid(logit).cpu().item()); labels.append(label.item())
    results=compute_all_metrics(labels,probs)
    with open(output_path,"w") as f: json.dump(results,f,indent=2)
    return results
