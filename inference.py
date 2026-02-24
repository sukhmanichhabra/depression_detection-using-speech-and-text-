"""inference.py — run depression prediction on a single sample"""
import torch, librosa
from model import DepressionPredictor
from transformers import AlbertTokenizer

def predict(audio_path, transcript_text, model_path="saved_models/best_model.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepressionPredictor().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    tokenizer = AlbertTokenizer.from_pretrained("albert-base-v2")
    enc = tokenizer(transcript_text, return_tensors="pt", truncation=True, padding="max_length", max_length=512)
    wav, _ = librosa.load(audio_path, sr=16000)
    wav_t = torch.tensor(wav).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), wav_t)
        prob = torch.sigmoid(logit).item()
    return {"probability": prob, "prediction": "Depressed" if prob > 0.5 else "Non-depressed"}
