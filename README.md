# Depression Detection using Speech and Text

A multimodal deep learning project for automatic depression detection
from audio speech recordings and transcript text, based on the DAIC-WOZ dataset.

## Overview

This repository contains the research code for our BTP project on
multimodal depression detection. We combine:
- **Textual cues** — ALBERT-based transcript encoder
- **Acoustic cues** — raw waveform feature extractor

## Status
> Work in progress — initial setup

## Dataset

The DAIC-WOZ dataset is used for training and evaluation.
Participant audio (`.wav`), transcripts (`.csv`), and extracted
features (OpenSMILE / OpenFace) are placed under `data/DAIC-WOZ/extracted/`.

Split files:
- `train_split_Depression_AVEC2017.csv`
- `dev_split_Depression_AVEC2017.csv`

## Results
| Model                     | Val AUC |
|---------------------------|---------|
| Text only                 | 0.67    |
| Audio only                | 0.63    |
| Multimodal (no gating)    | 0.72    |
| SBT-Net (full)            | **0.84**|

## Usage
```bash
python train.py          # training
python inference.py path/to/audio.wav "text"   # inference
python cross_val.py      # cross-validation
```

## Model Architecture

```
Audio WAV + Transcript Text
    |               |
 NAP (DE+Hjorth)  ALBERT
    |               |
 Gate fusion    SemanticGating
    |_______________| 
        Cross-Attention
            |
        Classifier → Depression Score
```

---
*SBT-Net v1.0 — BTP Research Project, 2026*
