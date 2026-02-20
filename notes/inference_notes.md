# Inference Notes

## Pipeline
1. Load model from saved_models/best_model.pt
2. Tokenize input text
3. Load audio via librosa
4. Forward pass
5. sigmoid → probability → label

## Usage
python inference.py audio.wav 'transcript text'
## Output
{'probability': 0.23, 'prediction': 'Non-depressed'}
