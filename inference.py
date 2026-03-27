"""
inference.py — run depression prediction on a single audio/transcript sample.
"""

import sys

import librosa
import torch
from transformers import AlbertTokenizer

from model import DepressionPredictor


def predict(
    audio_path: str,
    transcript_text: str,
    model_path: str = "saved_models/best_model.pt",
) -> dict:
    """Return a depression probability and label for one sample.

    Parameters
    ----------
    audio_path : str
        Path to a 16 kHz WAV file.
    transcript_text : str
        Raw transcript string for the participant.
    model_path : str
        Path to the saved model checkpoint.

    Returns
    -------
    dict
        ``{"probability": float, "prediction": str}``
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = DepressionPredictor().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    tokenizer = AlbertTokenizer.from_pretrained("albert-base-v2")
    enc = tokenizer(
        transcript_text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512,
    )

    wav, _ = librosa.load(audio_path, sr=16000)
    wav_tensor = torch.tensor(wav).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
            wav_tensor,
        )
        prob = torch.sigmoid(logit).item()

    return {
        "probability": prob,
        "prediction": "Depressed" if prob > 0.5 else "Non-depressed",
    }


if __name__ == "__main__":
    result = predict(sys.argv[1], sys.argv[2])
    print(result)
