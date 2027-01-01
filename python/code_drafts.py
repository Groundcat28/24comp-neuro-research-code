# code_first and code_second, which are two drafts of the same analysis
#   python3 code_drafts.py first  recording.md.bp.csv markers.csv
#   python3 code_drafts.py second recording.md.bp.csv markers.csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.interpolate import griddata
from scipy.signal import find_peaks, resample_poly

from config import FS, LABELS, LOCATIONS, parser
from signal_utils import bandpass, periodogram, plot_stft, pwelch

p = parser()
p.add_argument("draft", choices=["first", "second"])
p.add_argument("recording")
p.add_argument("markers")
p.add_argument("--out", type=Path, default=Path("figures"))
args = p.parse_args()
second = args.draft == "second"
args.out.mkdir(parents=True, exist_ok=True)


def save(name):
    plt.savefig(args.out / f"{args.draft}_{name}.png")
    plt.close()


def lms_filter(reference, eeg, length=512, step=0.0005):
    # dsp.LMSFilter, returns the error signal
    # the weights carry over from one channel to the next like in MATLAB
    weights = np.zeros(length)
    history = np.zeros(length - 1)
    err = np.empty_like(eeg)
    for i in range(eeg.shape[1]):
        ref = np.concatenate([history, reference])
        for n in range(len(eeg)):
            x = ref[n:n + length]
            e = eeg[n, i] - weights @ x
            weights += step * e * x
            err[n, i] = e
        history = ref[len(ref) - length + 1:]
        print("denoised", LABELS[i])
    return err


def get_time_stamp(task_name):
    # returns the time stamp of the specified task_name
    stamp = markers.timestamp[markers.Tasks == task_name]
    if len(stamp) == 0:
        raise SystemExit(f"no marker {task_name}")
    return float(stamp.iloc[0])


def cut(start, end):
    return EEG_data[(timestamps >= start) & (timestamps <= end)]


markers = pd.read_csv(args.markers)
with open(args.recording, encoding="utf-8-sig") as f:
    # some exports have an extra line above the column names
    skip = 0 if f.readline().startswith("Timestamp") else 1
data = pd.read_csv(args.recording, skiprows=skip, low_memory=False)
timestamps = data["Timestamp"].to_numpy()

# EEG is in the 5th to the 36th column
EEG_data = data.iloc[:, 4:36].to_numpy(float)

# extract accelerometer data stored in columns 119 to 121, remove missing values
ACC_signal = data.iloc[:, 118:121].dropna().to_numpy(float)

# Calculate the acceleration magnitude
ACC = np.sqrt((ACC_signal ** 2).sum(axis=1))

# Upsample from 16 Hz to 128 Hz
upsampled_ACC = resample_poly(ACC, FS, 16)

# Pad with zeros at the end to match the length of the EEG data
pad_size = max(0, len(EEG_data) - len(upsampled_ACC))
upsampled_ACC = np.concatenate([upsampled_ACC, np.zeros(pad_size)])
upsampled_ACC = upsampled_ACC[:len(EEG_data)]


# ---------- Denoising ----------
noisy = EEG_data
EEG_data = lms_filter(upsampled_ACC, noisy)
if not second:
    for i in range(32):
        fig, ax = plt.subplots(2, 1, layout="constrained")
        ax[0].plot(noisy[499:, i])
        ax[0].set_title("Noise + Signal")
        ax[1].plot(EEG_data[499:, i])
        ax[1].set_title("Signal")
        save(f"denoise_{LABELS[i]}")


# ---------- Baseline ----------
# Baseline 10 mins
Baseline = cut(get_time_stamp("start 10min"), get_time_stamp("end 10min")).T
# number of EEG channels and the number of samples in the baseline data
# e.g., (32, 1000) = 32 channels with 1000 samples/channel
print("Size of Baseline:", Baseline.shape)


# ---------- Task1 ----------
# Video 1 and 2
Video = [cut(get_time_stamp(f"Task 1 vid-{i} start"),
             get_time_stamp(f"Task 1 vid-{i} end")) for i in (1, 2)]

MI = []
for i in (1, 2) if second else (1, 2, 3):
    start = get_time_stamp(f"Task 1 MI-{i} start")
    end = get_time_stamp(f"Task 1 MI-{i} end")
    # debug for subject 14: no MI-1 start, use the duration of MI-2
    if second and i == 1 and np.isnan(start):
        start = end - (get_time_stamp("Task 1 MI-2 end")
                       - get_time_stamp("Task 1 MI-2 start"))
    MI.append(cut(start, end))

if not second:
    # Task1 was never defined in MATLAB, video 1 is used here
    plt.plot(Video[0][:10 * FS])
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.title("First 10 seconds of Task1 EEG data")
    save("task1")


# ---------- Microstate ----------
# Step 1: Calculate Global Field Power (GFP)
GFP = Baseline.std(axis=0, ddof=1)

# Step 2: Find peaks in the GFP to identify potential microstate maps
locations, _ = find_peaks(GFP)

# Extract EEG data at the peaks for clustering
EEG_peaks = Baseline[:, locations].T

# Step 3: Microstate Prototype Identification using k-means clustering
num_clusters = 2  # Number of microstates (can be adjusted)
lowest = np.inf
for seed in range(5):  # keep the best of 5 replicates
    centers, idx = kmeans2(EEG_peaks, num_clusters, minit="++", seed=seed, iter=100)
    distance = ((EEG_peaks - centers[idx]) ** 2).sum()
    if distance < lowest:
        lowest = distance
        C = centers

# Step 4: Back-Fitting Microstate Prototypes
# Compute correlation between EEG data and each cluster centroid
b = Baseline - Baseline.mean(axis=0)
c = C - C.mean(axis=1, keepdims=True)
correlations = (c @ b) / (np.linalg.norm(c, axis=1)[:, None]
                          * np.linalg.norm(b, axis=0))

# Assign each time point to the closest prototype
states = correlations.argmax(axis=0)

# Step 5: Analysis of Microstate Metrics
# (Example) Calculate the duration of each microstate
print("Microstate Durations:", np.bincount(states, minlength=num_clusters))

fig, ax = plt.subplots(num_clusters, 1, layout="constrained")
for i in range(num_clusters):
    ax[i].plot(range(1, 33), C[i])
    ax[i].set_xlabel("Electrode number")
    ax[i].set_ylabel("Potential")
save("microstates")

if second:
    # Assuming all electrodes are at the same radius
    theta, phi = np.array(LOCATIONS, float).T
    if args.fixed:
        # MATLAB passes degrees to cos and sin, which expect radians
        theta, phi = np.radians(theta), np.radians(phi)
    x = np.cos(phi) * np.sin(theta)
    y = np.sin(phi) * np.sin(theta)

    # Create a fine grid for interpolation
    Xi, Yi = np.meshgrid(np.linspace(x.min(), x.max(), 300),
                         np.linspace(y.min(), y.max(), 300))

    # Interpolate scalar values onto the grid
    # (scipy has no 'natural' method, so this uses cubic)
    Zi = griddata((x, y), C[0], (Xi, Yi), "cubic")

    # Only display contour within the circle
    Zi[np.hypot(Xi, Yi) > 1] = np.nan
    plt.figure(figsize=(8, 8))
    plt.contourf(Xi, Yi, Zi)
    plt.title("Microstate 1")
    plt.axis("equal")
    plt.axis("off")
    save("topography")


# ---------- STFT ----------
# channel 27 (FC6)
MI_27 = MI[0][:, 26] - MI[0][:, 26].mean()
Baseline_27 = Baseline[26, :len(MI[0])]
Baseline_27 = Baseline_27 - Baseline_27.mean()

for name, title, x in (("mi1", "MI 1", MI_27), ("baseline", "Baseline", Baseline_27)):
    plt.plot(np.arange(len(x)) / FS, x)
    plt.xlabel("Time(s)")
    plt.title(f"{title} time series")
    save(f"{name}_series")

    fig, ax = plt.subplots()
    plot_stft(x, FS, ax)
    save(f"{name}_stft")


# ---------- Periodogram & Pwelch ----------
# bandpass filter, lower and upper cutoff frequencies: 8Hz, 13Hz
baselineMu = bandpass(Baseline.T, (8, 13), FS)

# periodogram of the first channel, with a Hamming window as long as the signal
pxx, f = periodogram(baselineMu[:, 0], FS)
plt.plot(f, 10 * np.log10(pxx))
plt.title("Periodogram of Mu band baseline")
plt.xlabel("Frequency")
plt.ylabel("power")
save("periodogram")

# pwelch is similar to the periodogram, but it uses overlapping windows to estimate
# the power spectral density (window length 2048, overlap 1024)
pxx, f = pwelch(baselineMu[:, 0], 2048, 1024, 1024, FS)
plt.plot(f, 10 * np.log10(pxx), label="mu band")
if second:
    pxx, f = pwelch(Baseline[0], 2048, 1024, 1024, FS)
    plt.plot(f, 10 * np.log10(pxx), label="unfiltered")
    plt.xlim(0, 40)
    plt.legend()
plt.title("Pwelch of Mu band baseline")
plt.xlabel("Frequency")
plt.ylabel("power")
save("pwelch")


# ---------- ERD/ERS in Mu band ----------
# truncate each MI task to the length of the shortest one, so that the power
# spectral density (PSD) of each MI task can be compared on an equal basis
min_length = min(len(m) for m in MI)
MI_power = [periodogram(bandpass(m[:min_length], (8, 13), FS), FS)[0] for m in MI]
if args.fixed:
    activity_power = np.mean(MI_power, axis=0)
else:
    activity_power = MI_power[-1]  # MATLAB computes the average but uses the last one
baseline_power, _ = periodogram(baselineMu, FS)

# Here, we simply compare the peak power during baseline and activity.
# More sophisticated analysis might be needed for real-world applications.
activity_peak = activity_power.max(axis=0)
baseline_peak = baseline_power.max(axis=0)

# Change in power (Activity vs Baseline)
power_change = (activity_peak - baseline_peak) / baseline_peak

plt.figure(figsize=(10, 5))
plt.plot(range(1, 33), power_change, "-o")
plt.title("ERD/ERS in Mu Band")
plt.xlabel("Channel")
plt.ylabel("Power Change")
plt.xticks(range(1, 33))
plt.grid(True)
save("erd_ers")
