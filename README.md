# SSVEP Brain-Computer Interface Classification using CCA

A Python implementation of an optimized **Canonical Correlation Analysis (CCA)** pipeline
for classifying **12-class Steady-State Visual Evoked Potential (SSVEP)** EEG signals,
achieving a mean accuracy of **88.2%** across 10 subjects.

This project was developed as part of the **Ibn Sina Neurotech Summer School**,
organized by **Arabs in Neuroscience (AiN)** — September 2024, Cairo, Egypt.

---

## Table of Contents
- [Background](#background)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [Key Design Choices](#key-design-choices)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

---

## Background

A **Brain-Computer Interface (BCI)** allows users to communicate with a computer
using only brain signals — no movement required. SSVEP-based BCIs work by presenting
the user with multiple flickering stimuli on screen, each at a different frequency.
When the user focuses on one of them, their visual cortex generates an electrical
response at that exact frequency, which can be picked up by EEG electrodes placed
on the scalp.

**CCA (Canonical Correlation Analysis)** is the most widely used method for SSVEP
classification. It works by measuring the correlation between the recorded EEG signal
and mathematically generated reference signals (sine/cosine waves) at each target
frequency. The frequency whose reference signal correlates most strongly with the EEG
is selected as the predicted class.

---

## Dataset

The dataset was provided during the **Ibn Sina Neurotech Summer School (ISNeurotech24)**,
organized by Arabs in Neuroscience (AiN), September 2024, New Cairo, Egypt.

| Property | Value |
|----------|-------|
| Subjects | 10 |
| EEG Channels | 8 |
| Target Frequencies | 12 (9.25 to 14.75 Hz) |
| Trials per class | 15 |
| Trial duration | ~4.35 seconds |
| Sampling rate | 256 Hz |
| Total trials per subject | 180 (12 classes × 15 trials) |

**Target Frequencies (Hz):**
```
9.25  11.25  13.25
9.75  11.75  13.75
10.25  12.25  14.25
10.75  12.75  14.75
```

Each `.mat` file corresponds to one subject and contains an EEG array of shape:
```
(12 classes, 8 channels, 1114 samples, 15 trials)
```

---

## Method

### 1. Preprocessing
- **Onset removal:** The first 135ms of each trial is cropped to eliminate
  the visual transient response at stimulus onset.
- **Bandpass filtering:** A 4th-order Butterworth filter (6–80 Hz) is applied
  to each channel independently to isolate SSVEP-relevant frequency content
  and remove slow drifts and high-frequency noise.

### 2. Reference Signal Generation
For each of the 12 target frequencies, a set of reference signals is constructed
using sine and cosine waves at the fundamental frequency and its harmonics:

```
Y_f = [sin(2πft), cos(2πft), sin(4πft), cos(4πft), ..., sin(2Nπft), cos(2Nπft)]
```

Where `N = 4` harmonics were used (optimized empirically).

### 3. CCA Classification
For each trial, CCA finds the linear combinations of the EEG channels and the
reference signals that maximize their mutual correlation. The predicted class
is the frequency whose reference signal yields the highest canonical correlation:

```
predicted_class = argmax_f [ corr(CCA(EEG, Y_f)) ]
```

### 4. Optimized Configuration
After evaluating multiple configurations, the following settings produced the best results:

| Parameter | Value | Reason |
|-----------|-------|--------|
| Window length | 3 seconds (768 samples) | Longer window → higher SNR |
| Harmonics | 4 | Captures non-sinusoidal brain response |
| Bandpass | 6–80 Hz | Covers all target frequencies and harmonics |
| Filter order | 4 | Good roll-off without phase distortion |

---

## Results

### Per-Subject Accuracy

| Subject | Accuracy |
|---------|----------|
| s1 | 53.9% |
| s2 | 57.2% |
| s3 | 91.7% |
| s4 | 99.4% |
| s5 | 96.1% |
| s6 | 99.4% |
| s7 | 98.3% |
| s8 | 100.0% |
| s9 | 94.4% |
| s10 | 91.1% |

### Summary

| Metric | Value |
|--------|-------|
| Mean Accuracy | **88.2%** |
| Standard Deviation | ± 16.6% |
| Best Subject | 100.0% |
| Worst Subject | 53.9% |

### Visualizations

**Per-Subject Accuracy**
![Accuracy Bar Chart](figures/fig1_accuracy_bar.png)

**Raw vs Filtered EEG Signal**
![Raw vs Filtered](figures/fig2_raw_vs_filtered.png)

**Power Spectral Density — SSVEP Response**
![PSD](figures/fig3_psd.png)

**CCA Correlation Matrix**
![CCA Heatmap](figures/fig4_cca_heatmap.png)

### Comparison with Baseline CCA Configurations

| Configuration | Mean Accuracy |
|--------------|--------------|
| CCA — 3 harmonics, 2s window | 79.0% |
| CCA — 4 harmonics, 2s window | 78.7% |
| CCA — 4 harmonics, 3s window (sliding) | 78.7% |
| **CCA — 4 harmonics, 3s window (this work)** | **88.2%** |

---

## Project Structure

```
SSVEP-CCA-Classification/
│
├── ssvep_cca_optimized.py   # Main classification script
├── README.md                # This file
│
└── data/                    # Dataset folder (not included)
    ├── s1.mat
    ├── s2.mat
    └── ...
```

---

## Requirements

```
Python >= 3.8
numpy
scipy
scikit-learn
```

Install dependencies:
```bash
pip install numpy scipy scikit-learn
```

---

## Usage

1. Clone the repository:
```bash
git clone https://github.com/MaryamAwadallah/SSVEP-CCA-Classification.git
cd SSVEP-CCA-Classification
```

2. Add your dataset files (`s1.mat` ... `s10.mat`) inside a `data/` folder.

3. Update the `DATA_PATH` variable at the top of the script:
```python
DATA_PATH = "data"   # or the full path to your .mat files
```

4. Run:
```bash
python ssvep_cca_optimized.py
```

---

## Key Design Choices

**Why 4 harmonics instead of 2 or 3?**
The brain's SSVEP response is not a pure sine wave — it contains energy at
harmonic frequencies as well. Including up to the 4th harmonic allows CCA
to capture more of the signal structure, improving classification accuracy.

**Why a 3-second window?**
A longer analysis window gives CCA more data to work with, which improves
the signal-to-noise ratio and produces more reliable correlation estimates.
Going beyond 3 seconds did not yield additional gains on this dataset.

**Why does subject variability exist?**
Not all people produce strong SSVEP responses. Subjects s1 and s2 are known
as "poor SSVEP responders" — their visual cortex generates weaker or less
consistent oscillatory responses to flickering stimuli. This is a well-documented
phenomenon in BCI research and is independent of the classification method.

---

## Limitations

- No subject-specific calibration — a single configuration is applied to all subjects.
- Poor responders (s1, s2) significantly lower the mean accuracy.
- Potential next steps include **Filter Bank CCA (FBCCA)** which typically improves
  mean accuracy by 5–8% by analyzing multiple frequency sub-bands simultaneously,
  or **TRCA (Task-Related Component Analysis)** for even higher performance.

---

## Acknowledgements

This work was carried out as part of the **Ibn Sina Neurotech Summer School (ISNeurotech24)**,
organized by **Arabs in Neuroscience (AiN)** in partnership with **IBRO**,
September 2024, New Cairo, Egypt.

The summer school provided training in EEG signal processing, BCI paradigms (SSVEP,
Motor Imagery, P300), and hands-on implementation of classification algorithms.
