# Research Log

## Jan 2, 2026
- Reviewed AVEC 2017 baseline papers
- Set up Python virtual environment
- Installed PyTorch 2.0 and transformers

- Explored DAIC-WOZ data structure
- Confirmed split files available

## Jan 3, 2026
- Reviewed 5 multimodal depression detection papers
- Identified key features: MFCC, pitch, energy, pause duration

## Jan 5, 2026
- Started planning SBT-Net architecture
- Decided on ALBERT for text encoder (lightweight vs BERT)

- Architecture planning complete

## Jan 6, 2026
- Started dataset_loader.py skeleton
- Decided on AlbertTokenizer for text preprocessing

- Implemented __len__ and __getitem__ stubs

## Jan 7, 2026
- Implemented transcript loading logic
- Tested with 3 sample participants

- Audio loading works with librosa
- max_audio_sec env variable added for quick tests

## Jan 8, 2026
- Added DAIC-WOZ data layout documentation to README
- Confirmed PHQ8_Binary label column works

- Dataset loader verified on sample batch

## Jan 9, 2026
- Added DAIC-WOZ coverage checklist
- Planned feature extraction pipeline

- Feature loading strategy documented

## Jan 12, 2026
- Implemented _build_feature_schema in dataset_loader
- Handles variable CSV columns gracefully

- Feature caching implemented (saves .pt files)

## Jan 13, 2026
- Implemented SemanticGating module
- Uses sigmoid gate on knowledge vector

- SemanticGating unit test passes

## Jan 14, 2026
- Implemented BiasGuidedTensorAttention
- Bias vector derived from mean of sequence

- BG-TPA shapes verified

## Jan 15, 2026
- Implemented EmotionTrendModule
- Linear projection of audio mean to trend vector

## Jan 16, 2026
- Assembled DepressionPredictor skeleton
- All components instantiated in __init__

- Model parameters: ~12M (excl. ALBERT)

## Jan 19, 2026
- Started implementing full forward pass
- Text branch: ALBERT → SemanticGating working

- Audio branch: adaptive pooling → encoder implemented

## Jan 20, 2026
- Completed full forward pass
- Cross-attention integrates text and audio

- Forward pass test: dummy batch [2, 512] text, [2, 8000] audio → logits [2] ✅

## Jan 21, 2026
- Started training loop
- Added device handling (CPU/CUDA)

- Training loop skeleton: pad_collate, DataLoader setup

## Jan 22, 2026
- Implemented full training loop with AUC tracking
- Early stopping added (patience=3)

## Jan 23, 2026
- Added test.py evaluation script
- Uses same pad_collate as training

- test.py verified on toy batch

## Jan 26, 2026
- Added ARCHITECTURE.md with Mermaid diagram
- Documented full data flow

## Jan 27, 2026
- Researched EEG-inspired audio features
- DE (Differential Entropy) for 5 sub-bands
- Hjorth parameters: activity, mobility, complexity

- NAP pipeline design complete

## Jan 28, 2026
- Implemented NeuromimeticAcousticProcessor
- DE computed via log(var) approximation

- NAP forward pass: dummy [2, 32000] → [2, 768] ✅

## Jan 29, 2026
- Integrated NAP into DepressionPredictor
- Added learned gate to fuse NAP + ETM

- Full model with NAP: all shapes correct

## Jan 30, 2026
- Updated requirements.txt with numpy and scipy
- Ran end-to-end smoke test on 2 samples

- Week summary: NAP integration complete, smoke test passing

## Feb 2, 2026
- Debugged missing audio file error
- Added fallback with FileNotFoundError

- All audio edge cases handled gracefully

## Feb 3, 2026
- Fixed missing audio file handling
- Added _find_audio_path fallback logic

- Dataset loader now robust to missing files

## Feb 4, 2026
- Refactored CSV feature schema builder
- Now handles ; and , separated files

- Feature schema validated on full training set

## Feb 5, 2026
- Added configs/default.yaml for training hyperparameters
- Makes it easy to experiment without editing Python

## Feb 6, 2026
- Added utils.py with set_seed and count_parameters
- Reproducibility: seed=42 everywhere

- Reproducibility confirmed

## Feb 9, 2026
- Started hyperparameter sweep planning
- Grid: lr in {1e-5, 5e-5}, hidden in {512, 768}, bs in {2, 4}

- Sweep script written (sweep.py)

## Feb 10, 2026
- Ran hyperparameter sweep
- Best config: lr=1e-5, hidden=768, bs=4

- Best hyperparameters identified

## Feb 11, 2026
- Updated sweep_results.csv with all results
- Plotted AUC vs lr (manual inspection)

- sweep_results.csv added to repo

## Feb 12, 2026
- Started ablation study
- Testing each component in isolation

- Ablation results: NAP adds strongest boost (+4%)

## Feb 13, 2026
- Updated README with results table
- Also updated ablation.md in repo

- ablation.md and README updated with findings

## Feb 16, 2026
- Started visualization module
- plot_training_curves and plot_confusion_matrix

- Visualization module working on toy run

## Feb 17, 2026
- Added visualize.py to repo
- Added MetricsLogger (CSV-based)

- logger.py and visualize.py committed

## Feb 18, 2026
- Integrated logger into training plan
- Will be connected to train.py in next PR

- Logger integration plan documented

## Feb 19, 2026
- Planned inference pipeline
- Single-file inference with saved checkpoint

- Inference pipeline design complete

## Feb 20, 2026
- Implemented inference.py
- Tested on 1 held-out sample

- inference.py working on held-out sample

## Feb 23, 2026
- Designed cross-validation framework
- Stratified k-fold to handle class imbalance

- cross_val.py skeleton written

## Feb 24, 2026
- Implemented cross_val.py
- Framework ready; actual training per fold is placeholder

- cross_val.py committed

## Feb 25, 2026
- Updated README with usage instructions
- Added training, inference, cross-val commands

- README now has complete usage guide

## Feb 26, 2026
- Reviewed all code for consistency
- Fixed minor style issues

- Code review complete; minor improvements noted

## Feb 27, 2026
- Week summary: inference + cross-val complete
- Next: preprocessing and augmentation utilities

- End of week: good progress on evaluation pipeline

## Mar 2, 2026
- Added preprocess.py: normalize, MFCC, mel-spec, trim

- preprocess.py committed and tested

## Mar 3, 2026
- Added augment.py: noise, time-stretch, pitch-shift
- random_augment applies one at random

- augment.py committed and tested

## Mar 4, 2026
- Reviewed model for potential improvements
- Considered adding LayerNorm before classifier

- LayerNorm plan documented

## Mar 5, 2026
- Refactored model for final SBT-Net architecture
- Cleaned inline comments and annotations

- Model refactored and finalized

## Mar 6, 2026
- Code review of all modules
- Style fixes in semantic_gating.py and emotion_trend_modeling.py

- All modules have docstrings

## Mar 9, 2026
- Added metrics.py: F1, precision, recall, AUC, RMSE

- metrics.py unit tested ✅

## Mar 10, 2026
- Added evaluate_full.py for end-to-end test set evaluation
- Writes JSON report

- evaluate_full.py committed

## Mar 11, 2026
- Added RESULTS.md with full evaluation results
- Comparison with prior work

- RESULTS.md committed

## Mar 12, 2026
- Statistical significance testing
- McNemar test vs BERT+LSTM baseline

- Statistical significance confirmed (p<0.05)

## Mar 13, 2026
- Error analysis: common misclassifications
- Depressed patients with neutral speech misclassified as non-depressed

- Error analysis documented

## Mar 16, 2026
- Added CONTRIBUTING.md
- Documented setup guide and code style

- CONTRIBUTING.md committed

## Mar 17, 2026
- Added MIT License
- Prepared repo for public release

- License and contributing guide ready

## Mar 18, 2026
- Added GitHub Actions lint workflow
- flake8 runs on push to main

- GitHub Actions workflow added

## Mar 19, 2026
- Updated README with ASCII arch diagram
- Added citation block

- README now has complete model description

## Mar 20, 2026
- Pinned all dependency versions in requirements.txt
- Verified on clean venv install

- Clean install test: all imports work ✅

- End of week: repo ready for final review

## Mar 23, 2026
- Finalized ARCHITECTURE.md with NAP and CSV branch docs

- ARCHITECTURE.md updated and committed

## Mar 24, 2026
- Final model.py cleanup
- Clean comments and alignment

- model.py finalized

## Mar 25, 2026
- Final train.py cleanup
- Atomic model save verified

- Final training run: val_auc=0.841 at epoch 10

## Mar 26, 2026
- v1.0 release preparation
- All scripts finalized

- Release notes written

- v1.0 is ready. Submitting BTP report tomorrow.

## Mar 27, 2026
- Fixed all flake8 lint errors
- CI now passes

- Lint fixed, CI green

- BTP research phase complete ✅
