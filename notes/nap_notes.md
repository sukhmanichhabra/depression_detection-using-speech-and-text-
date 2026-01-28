# NAP (Neuromimetic Acoustic Processor) Notes

## Sub-bands (EEG-inspired)
- Delta: 1-4 Hz
- Theta: 4-8 Hz
- Alpha: 8-13 Hz
- Beta: 13-30 Hz
- Gamma: 30-50 Hz

## Features
- Differential Entropy per sub-band
- Hjorth: activity, mobility, complexity

## Pipeline
1. Epoch raw audio into 250ms windows (50% overlap)
2. Bandpass filter per sub-band
3. Compute DE + Hjorth per epoch
4. Stack features → Transformer encoder → NAP embedding

## Implementation Details
- Bandpass: scipy.signal.butter + sosfilt
- Transformer: 2 layers, 4 heads
- Output: [B, H] via mean pooling over epochs
