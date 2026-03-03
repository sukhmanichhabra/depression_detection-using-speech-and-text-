"""augment.py — audio data augmentation"""
import numpy as np, librosa

def add_gaussian_noise(wav, snr_db=20.0):
    sig_p = np.mean(wav**2); noise_p = sig_p/(10**(snr_db/10))
    return wav + np.random.normal(0, np.sqrt(noise_p), wav.shape)

def time_stretch(wav, rate=1.1):
    return librosa.effects.time_stretch(wav, rate=rate)

def pitch_shift(wav, sr=16000, n_steps=2.0):
    return librosa.effects.pitch_shift(wav, sr=sr, n_steps=n_steps)

def random_augment(wav, sr=16000):
    c = np.random.randint(3)
    if c==0: return add_gaussian_noise(wav)
    elif c==1: return time_stretch(wav, np.random.uniform(0.9,1.1))
    else: return pitch_shift(wav, sr, np.random.uniform(-2,2))
