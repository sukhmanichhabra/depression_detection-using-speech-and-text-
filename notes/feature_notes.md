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
