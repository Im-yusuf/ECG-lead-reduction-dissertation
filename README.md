<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
  <img alt="How many ECG leads does a deep model really need? 99.7% of 12-lead macro AUROC kept with just 4 leads." src="docs/assets/banner-light.png">
</picture>

# ECG Lead Reduction for Multi-label ECG Classification

**How few ECG leads can a deep-learning classifier use before its diagnoses stop being reliable?**

My BSc Computer Science dissertation (2026), awarded a strong First.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Data: PhysioNet Challenge 2020](https://img.shields.io/badge/data-PhysioNet%20Challenge%202020-0a7ea4)
![Grade: First](https://img.shields.io/badge/grade-First%20Class-2ea44f)

A standard 12-lead ECG needs ten electrodes and a clinical setting. Wearables and home monitors record far fewer leads. If a model can diagnose from a handful of them, screening becomes cheaper and portable.

This project trains two neural networks on 35,053 hospital ECGs from three countries, retrains them on five smaller lead sets, and measures what each of 11 diagnoses loses at every step. Integrated Gradients, implemented from scratch, then shows which leads the models actually rely on.

## Key findings

- **Four leads are enough.** With leads I, II, V1 and V5, the models keep 99.7% (CNN-LSTM) and 99.9% (ResNet) of their 12-lead macro AUROC, and beat the standard 6-lead limb set on both AUROC and F1.
- **The six limb leads are really only two.** III, aVR, aVL and aVF are computed from I and II, and the results show it: the CNN-LSTM scores 0.953, 0.954 and 0.953 macro AUROC with 6, 3 and 2 limb leads. Two chest leads add what four extra limb leads cannot.
- **Rhythm survives on one lead; ST and T-wave changes do not.** Atrial fibrillation, bradycardia, tachycardia and normal rhythm lose less than 1 AUROC point on lead II alone. ST depression and T-wave abnormalities lose 3.7 to 7.4 points. Adding V1 and V5 to leads I and II cuts the CNN-LSTM's T-wave loss from 3.4 points to 0.5.
- **The models use the chest leads they are given.** In the 4-lead models, V1 and V5 receive 42% to 44% of the Integrated Gradients attribution.
- **A model five times smaller is close behind.** The 0.29M-parameter ResNet stays within 0.01 macro AUROC of the 1.44M-parameter CNN-LSTM in every configuration.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lead-reduction-dark.png">
  <img alt="Line charts of macro AUROC and macro F1 against the number of leads (12, 6, 4, 3, 2, 1) for the CNN-LSTM and ResNet. Both models peak among the reduced sets at 4 leads, keeping 99.7% and 99.9% of 12-lead AUROC, and drop most at 1 lead." src="docs/assets/lead-reduction-light.png">
</picture>

## Approach

```mermaid
flowchart LR
    data["35,053 ECGs<br/>CPSC · Georgia · PTB-XL"]
    prep["Preprocess<br/>filter · normalise<br/>11 diagnoses"]
    subsets["6 lead subsets<br/>12 · 6 · 4 · 3 · 2 · 1"]
    resnet["1D ResNet + SE"]
    lstm["CNN-BiLSTM"]
    evaluate["Test set<br/>AUROC · F1"]
    explain["Integrated<br/>Gradients"]
    data --> prep --> subsets
    subsets --> resnet & lstm
    resnet & lstm --> evaluate --> explain
```

Every architecture is trained from scratch on every lead subset, giving 12 models that share one data split, one set of hyperparameters and one evaluation, so the only thing that changes between runs is the input leads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lead-sets-dark.png">
  <img alt="Grid of the six lead configurations against the twelve leads. Lead sets hold 8, 2, 4, 2, 2 and 1 independent signals for 12, 6, 4, 3, 2 and 1 leads, with each model's macro AUROC alongside." src="docs/assets/lead-sets-light.png">
</picture>

Counting independent signals rather than leads explains most of the results: the 6-, 3- and 2-lead sets all hold the same two signals, and the 4-lead set is the only reduced set that adds new ones from the chest.

| | Details |
| --- | --- |
| **Data** | CPSC 2018 (China), Georgia 12-lead ECG Challenge database (USA) and PTB-XL (Germany), from the [PhysioNet/CinC Challenge 2020](https://physionet.org/content/challenge-2020/1.0.2/) training set |
| **Labels** | SNOMED-CT codes mapped to 11 multi-label diagnoses, keeping classes with at least 1,800 examples |
| **Signal** | 12 standard leads, padded or truncated to 10 s at 500 Hz, 4th-order Butterworth band-pass at 0.5–47 Hz, each lead normalised |
| **Split** | 78.75% train, 11.25% validation, 10% test, stratified and fixed by seed 42 |
| **Training** | AdamW, BCE with positive-class weights, gradient clipping, `ReduceLROnPlateau`, early stopping on validation macro AUROC; noise, amplitude and time-shift augmentation |
| **Evaluation** | Macro and per-class AUROC, F1, precision, recall, specificity, sample-wise F1 and exact-match accuracy |
| **Explainability** | Integrated Gradients against a zero baseline, aggregated into per-lead shares for each diagnosis |

### The two architectures

| | 1D ResNet + SE | CNN-LSTM |
| --- | --- | --- |
| Parameters | ~0.29M | ~1.44M |
| Feature extractor | Convolutional stem and four pre-activation residual blocks with squeeze-and-excitation attention | Four convolutional blocks (32 to 256 filters), each followed by max-pooling |
| Sequence model | Global average pooling | Two-layer bidirectional LSTM, 128 hidden units |
| Output | 11 sigmoid outputs, one per diagnosis | 11 sigmoid outputs, one per diagnosis |

Both are defined in [`models/model.py`](ecg_lead_reduction/models/model.py).

## Results

All numbers are on the held-out test set and come straight from [`artifacts/results/`](artifacts/results).

| Leads | Leads used | Independent signals | CNN-LSTM AUROC | CNN-LSTM F1 | ResNet AUROC | ResNet F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 12 | all | 8 | 0.961 | 0.703 | 0.953 | 0.646 |
| 6 | I, II, III, aVR, aVL, aVF | 2 | 0.953 | 0.661 | 0.947 | 0.629 |
| **4** | **I, II, V1, V5** | **4** | **0.958** | **0.683** | **0.951** | **0.645** |
| 3 | I, II, III | 2 | 0.954 | 0.672 | 0.947 | 0.626 |
| 2 | I, II | 2 | 0.953 | 0.682 | 0.948 | 0.624 |
| 1 | II | 1 | 0.940 | 0.649 | 0.938 | 0.603 |

AUROC and F1 are macro-averaged over the 11 diagnoses. F1 uses a fixed 0.5 threshold.

### Which diagnoses suffer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/per-class-change-dark.png">
  <img alt="Heatmaps of per-diagnosis AUROC change against 12 leads for each reduced lead set and both models. Rhythm diagnoses barely change; ST depression and T-wave abnormality lose the most, up to 7.4 points at 1 lead, and lose far less at 4 leads." src="docs/assets/per-class-change-light.png">
</picture>

AF, bradycardia, tachycardia and normal rhythm barely move even with one lead, because rhythm is about the timing of beats and every lead shows it. ST depression and T-wave abnormalities show up in specific leads, many of them on the chest, and they are what the limb-only sets lose. The 4-lead set wins most of that back with only two chest electrodes.

### What the models look at

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lead-importance-dark.png">
  <img alt="Bar charts of the share of Integrated Gradients attribution per lead. In the 12-lead models, II, aVR and V1 receive the most. In the 4-lead models, V1 and V5 together receive 42% (CNN-LSTM) and 44% (ResNet)." src="docs/assets/lead-importance-light.png">
</picture>

With all 12 leads, both models lean most on II, aVR and V1. With 4 leads, the two chest leads take 42% (CNN-LSTM) and 44% (ResNet) of the attribution, which fits the finding that they add information the limb leads do not have. Per-diagnosis heatmaps for every model are in [`artifacts/figures/xai/`](artifacts/figures/xai).

<details>
<summary><b>Diagnosis abbreviations</b></summary>

| Code | Diagnosis |
| --- | --- |
| AF | Atrial fibrillation |
| IAVB | First-degree atrioventricular block |
| LAD | Left axis deviation |
| LAnFB | Left anterior fascicular block |
| NSR | Normal sinus rhythm |
| PAC | Premature atrial contraction |
| RBBB | Right bundle branch block |
| SB | Sinus bradycardia |
| STD | ST-segment depression |
| STach | Sinus tachycardia |
| TAb | T-wave abnormality |

</details>

## Limitations and next steps

- **One seed, one split.** There are no confidence intervals yet, so gaps under about 0.005 AUROC, such as 6 against 3 against 2 leads, should not be read as real differences. Repeated seeds or bootstrapped intervals are the next step.
- **Reduced sets come from hospital recordings.** A wearable records its leads with different electrode placement and more noise. Testing on device-recorded ECGs would show how far the results transfer.
- **Records, not patients, are split.** The split is stratified on one label per record and does not group records by patient.
- **One threshold for every diagnosis.** Tuning a threshold per class on the validation set would likely raise F1 for PAC, STD and TAb, where precision is lowest.

## Run it yourself

```bash
git clone https://github.com/Im-yusuf/ECG-lead-reduction-dissertation.git
cd ECG-lead-reduction-dissertation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained weights for all 12 models are included in [`artifacts/checkpoints/`](artifacts/checkpoints). After downloading the three PhysioNet folders (see the [reproduction guide](docs/REPRODUCING.md#data-setup)):

```bash
python -m ecg_lead_reduction.data.preprocess                              # build the processed cache
python -m ecg_lead_reduction.experiments.run_experiments                  # train and evaluate all 12 models
python -m ecg_lead_reduction.experiments.run_experiments --skip-training  # or evaluate the included checkpoints
python -m ecg_lead_reduction.analysis.xai                                 # Integrated Gradients
```

The README figures need no dataset at all: `python scripts/make_readme_figures.py` redraws them from the saved results.

[`docs/REPRODUCING.md`](docs/REPRODUCING.md) covers data layout, single-run training, every CLI option, hyperparameters and common issues.

## Repository layout

```text
ecg_lead_reduction/
├── core/          config: paths, SNOMED label map, lead subsets, hyperparameters
├── data/          WFDB parsing, filtering, normalisation, splits, augmentation
├── models/        1D ResNet + SE and CNN-LSTM
├── training/      training loop, early stopping, checkpointing
├── evaluation/    metrics and summary tables
├── experiments/   runs the full architecture × lead-subset grid
└── analysis/      comparison plots and Integrated Gradients
artifacts/
├── checkpoints/   trained weights for all 12 models
├── results/       per-run metrics (JSON) and summary tables (CSV, JSON)
└── figures/       figures generated for the dissertation, including XAI
docs/              reproduction guide and README figures
scripts/           README figure generator
```

**Built with** Python, PyTorch, NumPy, SciPy, scikit-learn, pandas, WFDB and matplotlib.

## Author

**Yusuf Demir** · [GitHub](https://github.com/Im-yusuf)

If you build on this work, GitHub's **Cite this repository** button gives a ready-made citation.

## References

- Perez Alday, E. A. et al. (2020). Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020. *Physiological Measurement*, 41(12), 124003.
- Wagner, P. et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.
- Goldberger, A. L. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.
- Sundararajan, M., Taly, A. and Yan, Q. (2017). Axiomatic attribution for deep networks. *ICML 2017*.
- Hu, J., Shen, L. and Sun, G. (2018). Squeeze-and-excitation networks. *CVPR 2018*.
