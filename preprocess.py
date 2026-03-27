"""
preprocess.py — audio preprocessing utilities.
"""

import numpy as np
import librosa


def normalize_audio(wav: np.ndarray) -> np.ndarray:
    """Peak-normalize *wav* to the range [-1, 1]."""
    peak = np.abs(wav).max()
    return wav / peak if peak > 0 else wav


def extract_mfcc(wav: np.ndarray, sr: int = 16000, n_mfcc: int = 40) -> np.ndarray:
    """Extract MFCC features from *wav*."""
    return librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=n_mfcc)


def extract_melspectrogram(
    wav: np.ndarray, sr: int = 16000, n_mels: int = 128
) -> np.ndarray:
    """Extract a log-mel spectrogram from *wav*."""
    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=n_mels)
    return librosa.power_to_db(S, ref=np.max)


def trim_silence(
    wav: np.ndarray, sr: int = 16000, top_db: int = 20  # noqa: F841
) -> np.ndarray:
    """Trim leading and trailing silence from *wav*."""
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    return trimmed
