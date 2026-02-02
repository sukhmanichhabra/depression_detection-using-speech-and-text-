# DAIC-WOZ Dataset Notes

- 189 participants total (train/dev/test splits)
- PHQ-8 binary label: >= 10 = depressed
- Audio: 16kHz WAV files
- Transcripts: Ellie-Participant CSV

## Data Loading Strategy
- Load transcript CSVs and concatenate Text column
- Load audio with librosa at 16kHz
- Cache feature vectors as .pt files

## Transcript Format
Columns: start_time, stop_time, speaker, value, Text
Filter: speaker == 'Participant'

## Label Columns
- PHQ8_Binary: 0/1 (primary)
- PHQ_Score: continuous 0-24
- PHQ8_Score: subset score

## Edge Cases
- Some participants have no audio: skip with warning
- Mono vs stereo: librosa forces mono
- Sample rate: resample to 16kHz always
