"""preprocess.py — audio preprocessing utilities"""
import numpy as np, librosa

def normalize_audio(wav):
    peak = np.abs(wav).max()
    return wav / peak if peak > 0 else wav

def extract_mfcc(wav, sr=16000, n_mfcc=40):
    return librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=n_mfcc)

def extract_melspectrogram(wav, sr=16000, n_mels=128):
    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=n_mels)
    return librosa.power_to_db(S, ref=np.max)

def trim_silence(wav, sr=16000, top_db=20):
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    return trimmed
