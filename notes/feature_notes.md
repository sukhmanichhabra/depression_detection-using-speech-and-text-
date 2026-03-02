# Feature Engineering Notes

## OpenSMILE Features
- IS13 ComParE: 6373 features
- eGeMAPS: 88 features

## OpenFace Features
- AUs, head pose, gaze

## Decision: use all available CSVs in features/ dir

## Feature Loading
- Compute mean+std per column → stat vector
- Concatenate all feature stat vectors

## CSV Separator Detection
- Count ';' vs ',' in header line
- Auto-select correct separator

## Preprocessing Functions
- normalize_audio: peak norm to [-1,1]
- extract_mfcc: librosa MFCC (n=40)
- extract_melspectrogram: log mel (128 bins)
- trim_silence: librosa trim (top_db=20)
