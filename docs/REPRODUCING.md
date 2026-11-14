# Reproducing the experiments

This guide covers everything needed to rerun the study from raw ECG files: environment, data download, preprocessing, training, evaluation and the explainability pass. For the project overview and results, see the [README](../README.md).

Run every command from the repository root. The code is an importable Python package, so each stage is started with `python -m ...`.

All 12 trained checkpoints are already in [`artifacts/checkpoints/`](../artifacts/checkpoints), so you can evaluate or explain the models without retraining them.

## Environment Setup

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Core dependencies include PyTorch, WFDB, NumPy, SciPy, scikit-learn, pandas, matplotlib, and tqdm.

## Data Setup

The preprocessing code expects the PhysioNet Challenge 2020 v1.0.2 training-folder layout. Use that release as the single dataset reference for CPSC 2018, Georgia, and PTB-XL.

Expected local structure:

```text
data/raw/
|- cpsc_2018/
|  \- cpsc_2018/
|     |- g1/
|     |- g2/
|     \- ...
|- georgia/
|  \- georgia/
|     |- g1/
|     |- g2/
|     \- ...
\- ptb-xl/
   \- ptb-xl/
      |- g1/
      |- g2/
      \- ...
```

Download the three folders used by this project:

```bash
mkdir -p data/raw/cpsc_2018 data/raw/georgia data/raw/ptb-xl

wget -r -N -c -np -nH --cut-dirs=4 -P data/raw/cpsc_2018 \
  https://physionet.org/files/challenge-2020/1.0.2/training/cpsc_2018/

wget -r -N -c -np -nH --cut-dirs=4 -P data/raw/georgia \
  https://physionet.org/files/challenge-2020/1.0.2/training/georgia/

wget -r -N -c -np -nH --cut-dirs=4 -P data/raw/ptb-xl \
  https://physionet.org/files/challenge-2020/1.0.2/training/ptb-xl/
```

Dataset reference:

- PhysioNet Challenge 2020 v1.0.2 training files: <https://physionet.org/files/challenge-2020/1.0.2/training/>

Important: use the Challenge 2020 `training/ptb-xl/` folder for PTB-XL. Other PTB-XL downloads may use `records100/` and `records500/` directories, which are not drop-in compatible with this repository because [ecg_lead_reduction/data/preprocess.py](../ecg_lead_reduction/data/preprocess.py) searches for Challenge-style `g*/*.hea` files under the paths configured in [ecg_lead_reduction/core/config.py](../ecg_lead_reduction/core/config.py).

## Reproducing the Pipeline

### 1. Preprocess Raw ECG Records

```bash
python -m ecg_lead_reduction.data.preprocess
```

This creates `data/processed/combined.npz`. To rebuild the cache even when it already exists:

```bash
python -m ecg_lead_reduction.data.preprocess --force
```

The preprocessing stage:

- scans the configured raw dataset folders for WFDB headers,
- extracts SNOMED diagnosis codes from `# Dx:` header lines,
- maps supported SNOMED codes to compact diagnosis abbreviations,
- keeps classes with at least 1800 examples,
- loads records that contain the standard 12 leads,
- pads or truncates each ECG to 5000 samples,
- applies a 0.5-47.0 Hz fourth-order Butterworth band-pass filter,
- normalises each lead independently,
- writes signals, labels, record IDs, class names, and class count to a compressed `.npz` file.

The code assumes records are compatible with the configured 500 Hz sampling setup. It does not perform a separate resampling step.

### 2. Train One Configuration

```bash
python -m ecg_lead_reduction.training.train --arch resnet --lead-config 12-lead
python -m ecg_lead_reduction.training.train --arch cnn_lstm --lead-config 1-lead
```

Valid architectures:

- `resnet`
- `cnn_lstm`

Valid lead configurations:

- `12-lead`
- `6-lead`
- `4-lead`
- `3-lead`
- `2-lead`
- `1-lead`

Training saves:

- `artifacts/checkpoints/best_<arch>_<lead-config>.pt`
- `artifacts/results/results_<arch>_<lead-config>.json`

### 3. Run the Full Experiment Grid

```bash
python -m ecg_lead_reduction.experiments.run_experiments
```

Useful variants:

```bash
python -m ecg_lead_reduction.experiments.run_experiments --arch resnet
python -m ecg_lead_reduction.experiments.run_experiments --lead-config 6-lead
python -m ecg_lead_reduction.experiments.run_experiments --skip-training
python -m ecg_lead_reduction.experiments.run_experiments --parallel 4
```

`--skip-training` evaluates existing checkpoints and regenerates summaries/figures without retraining. `--parallel N` runs multiple experiments at once; on Apple Silicon, parallel workers use CPU to avoid MPS contention.

### 4. Regenerate XAI Outputs

```bash
python -m ecg_lead_reduction.analysis.xai
```

This loads saved checkpoints and writes Integrated Gradients outputs under `artifacts/figures/xai/`.

## Lead Configurations

Lead subsets are defined in [ecg_lead_reduction/core/config.py](../ecg_lead_reduction/core/config.py).

| Configuration | Leads used |
| --- | --- |
| 12-lead | I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6 |
| 6-lead | I, II, III, aVR, aVL, aVF |
| 4-lead | I, II, V1, V5 |
| 3-lead | I, II, III |
| 2-lead | I, II |
| 1-lead | II |

## Models and Training Defaults

Model definitions live in [ecg_lead_reduction/models/model.py](../ecg_lead_reduction/models/model.py).

ResNet:

- 1D convolutional input stem.
- Four pre-activation residual blocks.
- Squeeze-and-Excitation attention enabled by default.
- Global average pooling before the multi-label output layer.

CNN-LSTM:

- Four convolutional blocks with filters `[32, 64, 128, 256]`.
- Max-pooling after each convolutional block to shorten the sequence.
- Two-layer bidirectional LSTM with hidden size 128.
- Dropout before the final classification layer.

Training defaults are configured in [ecg_lead_reduction/core/config.py](../ecg_lead_reduction/core/config.py):

| Setting | Value |
| --- | ---: |
| Batch size | 64 |
| Max epochs | 50 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Early-stopping patience | 10 epochs |
| Dropout | 0.3 |
| Random seed | 42 |
| Prediction threshold | 0.5 |

The training loop uses AdamW, `BCEWithLogitsLoss` with positive-class weights, gradient clipping, `ReduceLROnPlateau`, and early stopping on validation macro AUROC. Device selection prefers CUDA, then Apple MPS, then CPU.

## Data Splits and Labels

[ecg_lead_reduction/data/dataset.py](../ecg_lead_reduction/data/dataset.py) builds deterministic train/validation/test splits from the processed cache.

- Test split: 10% of the full processed dataset.
- Validation split: 12.5% of the remaining train/validation pool.
- Effective split: about 78.75% train, 11.25% validation, and 10% test.
- Stratification proxy: `labels.argmax(axis=1)` for each multi-label row.
- Training augmentation: small Gaussian noise, amplitude scaling, and temporal shifts.

The classes retained in a run depend on the processed data and `MIN_CLASS_COUNT`. The current saved result files include AF, IAVB, LAD, LAnFB, NSR, PAC, RBBB, SB, STD, STach, and TAb.

## Outputs

Primary generated files:

- Processed cache: `data/processed/combined.npz`
- Checkpoints: `artifacts/checkpoints/best_<arch>_<lead-config>.pt`
- Per-run metrics: `artifacts/results/results_<arch>_<lead-config>.json`
- Summary table: [artifacts/results/results_summary.csv](../artifacts/results/results_summary.csv)
- Summary JSON: [artifacts/results/results_summary.json](../artifacts/results/results_summary.json)

Comparison figures generated by [ecg_lead_reduction/analysis/visualise.py](../ecg_lead_reduction/analysis/visualise.py):

- [artifacts/figures/comparison_auroc_macro.png](../artifacts/figures/comparison_auroc_macro.png)
- [artifacts/figures/comparison_f1_macro.png](../artifacts/figures/comparison_f1_macro.png)
- [artifacts/figures/per_class_auroc_heatmap.png](../artifacts/figures/per_class_auroc_heatmap.png)
- [artifacts/figures/training_curves.png](../artifacts/figures/training_curves.png)
- [artifacts/figures/lead_degradation.png](../artifacts/figures/lead_degradation.png)

The figures embedded in the README are drawn separately from the saved result files, so they need neither the dataset nor the checkpoints:

```bash
python scripts/make_readme_figures.py
```

This writes light and dark variants of each figure to `docs/assets/`.

XAI artifacts generated by [ecg_lead_reduction/analysis/xai.py](../ecg_lead_reduction/analysis/xai.py) include per-run lead-importance heatmaps, cross-configuration heatmaps, and JSON score exports under `artifacts/figures/xai/`.

## Code Map

- Configuration, paths, labels, lead subsets, and defaults: [ecg_lead_reduction/core/config.py](../ecg_lead_reduction/core/config.py)
- Raw WFDB parsing and signal preprocessing: [ecg_lead_reduction/data/preprocess.py](../ecg_lead_reduction/data/preprocess.py)
- Dataset splitting, augmentation, and dataloaders: [ecg_lead_reduction/data/dataset.py](../ecg_lead_reduction/data/dataset.py)
- Model architectures: [ecg_lead_reduction/models/model.py](../ecg_lead_reduction/models/model.py)
- Training loop, checkpointing, and single-run CLI: [ecg_lead_reduction/training/train.py](../ecg_lead_reduction/training/train.py)
- Metric computation and summary tables: [ecg_lead_reduction/evaluation/evaluate.py](../ecg_lead_reduction/evaluation/evaluate.py)
- Full experiment orchestration: [ecg_lead_reduction/experiments/run_experiments.py](../ecg_lead_reduction/experiments/run_experiments.py)
- Comparison plotting: [ecg_lead_reduction/analysis/visualise.py](../ecg_lead_reduction/analysis/visualise.py)
- Integrated Gradients lead-importance analysis: [ecg_lead_reduction/analysis/xai.py](../ecg_lead_reduction/analysis/xai.py)

## Common Issues

### `Preprocessed data not found`

Run preprocessing first:

```bash
python -m ecg_lead_reduction.data.preprocess
```

### No `.hea` files are found

Check that the raw data uses the nested Challenge 2020 folder layout shown above. The configured paths are in [ecg_lead_reduction/core/config.py](../ecg_lead_reduction/core/config.py).

### Existing checkpoints should be reused

Run the experiment runner in evaluation mode:

```bash
python -m ecg_lead_reduction.experiments.run_experiments --skip-training
```

### Only figures or XAI outputs need to be refreshed

For XAI outputs only:

```bash
python -m ecg_lead_reduction.analysis.xai
```

For summary tables plus comparison figures from saved checkpoints:

```bash
python -m ecg_lead_reduction.experiments.run_experiments --skip-training
```
