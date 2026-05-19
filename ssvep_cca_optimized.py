import numpy as np
import scipy.io as sio
from sklearn.cross_decomposition import CCA
from sklearn.metrics import accuracy_score
from scipy.signal import butter, filtfilt
import warnings
warnings.filterwarnings('ignore')

# ─── Configuration ────────────────────────────────────────────────────────────
DATA_PATH = r"C:\Users\R\Downloads\SSVEP (2)\SSVEP\data"  
SAMPLE_RATE = 256
N_SUBJECTS  = 10
WINDOW_LEN  = 3.0    # seconds — best found
N_HARMONICS = 4      # CCA harmonics — best found
LOWCUT      = 6      # Hz bandpass low
HIGHCUT     = 80     # Hz bandpass high
FILTER_ORD  = 4

# 12 target SSVEP frequencies (Hz)
FLICKER_FREQ = np.array([
    9.25, 11.25, 13.25,
    9.75, 11.75, 13.75,
    10.25, 12.25, 14.25,
    10.75, 12.75, 14.75
])

# ─── Signal Processing ────────────────────────────────────────────────────────

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Apply Butterworth bandpass filter."""
    b, a = butter(order, [lowcut, highcut], btype='band', fs=fs)
    return filtfilt(b, a, data)


def get_filtered_eeg(eeg, lowcut, highcut, order, fs):
    """
    Bandpass-filter all channels and trials.
    Crops the signal to [0.135s, 0.135s + 4s) to remove the visual onset transient.

    Args:
        eeg: (num_classes, num_channels, num_samples, num_trials)

    Returns:
        filtered: same shape but with trial_len samples in axis 2
    """
    trial_start = int(0.135 * fs)
    trial_end   = int(0.135 * fs + 4 * fs - 1)
    trial_len   = trial_end - trial_start

    filtered = np.zeros((eeg.shape[0], eeg.shape[1], trial_len, eeg.shape[3]))
    for t in range(eeg.shape[0]):
        for c in range(eeg.shape[1]):
            for tr in range(eeg.shape[3]):
                filtered[t, c, :, tr] = bandpass_filter(
                    eeg[t, c, trial_start:trial_end, tr],
                    lowcut, highcut, fs, order
                )
    return filtered


def get_reference_signals(data_len, target_freq, fs, n_harmonics=4):
    """
    Build sine/cosine reference signals for CCA.

    Returns:
        refs: (2 * n_harmonics, data_len)
    """
    t = np.arange(0, data_len / fs, 1.0 / fs)
    refs = []
    for h in range(1, n_harmonics + 1):
        refs.append(np.sin(2 * np.pi * h * target_freq * t))
        refs.append(np.cos(2 * np.pi * h * target_freq * t))
    return np.array(refs)


def cca_correlation(eeg_segment, ref_signal):
    """
    Compute the first canonical correlation between EEG segment and reference.

    Args:
        eeg_segment: (num_channels, duration)
        ref_signal:  (2 * n_harmonics, duration)

    Returns:
        float: canonical correlation coefficient
    """
    cca = CCA(n_components=1)
    cca.fit(eeg_segment.T, ref_signal.T)
    u, v = cca.transform(eeg_segment.T, ref_signal.T)
    return np.corrcoef(u[:, 0], v[:, 0])[0, 1]


# ─── Classification ───────────────────────────────────────────────────────────

def classify_subject(filtered_eeg, reference_templates, duration):
    """
    Classify every trial of one subject using CCA + argmax.

    Args:
        filtered_eeg:       (num_classes, num_channels, trial_len, num_trials)
        reference_templates: list of (2*n_harmonics, duration) arrays
        duration:            number of samples to use per trial

    Returns:
        labels, predictions (both numpy arrays)
    """
    num_classes = filtered_eeg.shape[0]
    num_trials  = filtered_eeg.shape[3]
    use_len     = min(filtered_eeg.shape[2], duration)

    labels, predictions = [], []

    for target in range(num_classes):
        for trial in range(num_trials):
            seg   = filtered_eeg[target, :, :use_len, trial]   # channels × time
            corrs = [cca_correlation(seg, r[:, :use_len]) for r in reference_templates]
            predictions.append(np.argmax(corrs))
            labels.append(target)

    return np.array(labels), np.array(predictions)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    duration = int(WINDOW_LEN * SAMPLE_RATE)

    # Build reference templates once (shared across subjects)
    reference_templates = [
        get_reference_signals(duration, f, SAMPLE_RATE, N_HARMONICS)
        for f in FLICKER_FREQ
    ]

    all_acc = []

    print("=" * 55)
    print("  SSVEP CCA Classification  |  optimized settings")
    print("=" * 55)
    print(f"  Window   : {WINDOW_LEN}s   ({duration} samples)")
    print(f"  Harmonics: {N_HARMONICS}")
    print(f"  Bandpass : {LOWCUT}–{HIGHCUT} Hz  (order {FILTER_ORD})")
    print(f"  Subjects : {N_SUBJECTS}")
    print("=" * 55)

    for subj_idx in range(1, N_SUBJECTS + 1):
        mat_file = f"{DATA_PATH}/s{subj_idx}.mat"
        dataset  = sio.loadmat(mat_file)
        eeg      = np.array(dataset['eeg'], dtype='float32')

        filtered = get_filtered_eeg(eeg, LOWCUT, HIGHCUT, FILTER_ORD, SAMPLE_RATE)
        labels, preds = classify_subject(filtered, reference_templates, duration)

        acc = accuracy_score(labels, preds)
        all_acc.append(acc)
        print(f"  Subject {subj_idx:2d}  →  {acc * 100:6.1f}%")

    print("=" * 55)
    print(f"  Mean Accuracy : {np.mean(all_acc) * 100:.1f}%")
    print(f"  Std           : {np.std(all_acc)  * 100:.1f}%")
    print(f"  Best Subject  : {np.max(all_acc)  * 100:.1f}%")
    print(f"  Worst Subject : {np.min(all_acc)  * 100:.1f}%")
    print("=" * 55)


if __name__ == "__main__":
    main()
