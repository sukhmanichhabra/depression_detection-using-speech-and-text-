"""
augment.py — audio data augmentation for training robustness.
"""

import numpy as np
import librosa


def add_gaussian_noise(wav: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add Gaussian noise to *wav* at the requested SNR (dB)."""
    signal_power = np.mean(wav ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), wav.shape)
    return wav + noise


def time_stretch(wav: np.ndarray, rate: float = 1.1) -> np.ndarray:
    """Time-stretch *wav* without changing pitch."""
    return librosa.effects.time_stretch(wav, rate=rate)


def pitch_shift(wav: np.ndarray, sr: int = 16000, n_steps: float = 2.0) -> np.ndarray:
    """Shift the pitch of *wav* by *n_steps* semitones."""
    return librosa.effects.pitch_shift(wav, sr=sr, n_steps=n_steps)


def random_augment(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Apply a randomly chosen augmentation to *wav*."""
    choice = np.random.randint(3)
    if choice == 0:
        return add_gaussian_noise(wav)
    elif choice == 1:
        rate = np.random.uniform(0.9, 1.1)
        return time_stretch(wav, rate=rate)
    else:
        n = np.random.uniform(-2, 2)
        return pitch_shift(wav, sr=sr, n_steps=n)
