# Load and clean the data of one subject (used by rundata, run_m123, erp_true_false)
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

from clean_rawdata import clean_artifacts, eegfiltnew, interpolate_channels
from config import DATA_DIR, FS, LABELS, LOCATIONS, parser
from signal_utils import isoutlier


def channel_locations():
    # Convert theta and phi to Cartesian coordinates
    theta, phi = np.radians(np.array(LOCATIONS, float)).T
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.array([x, y, z])


def read_edf(path, channels):
    with open(path, "rb") as f:
        head = f.read(256)
        header_size = int(head[184:192])
        duration = float(head[244:252])
        ns = int(head[252:256])
        raw = f.read(256 * ns).decode("latin-1")
        f.seek(header_size)
        samples = np.fromfile(f, "<i2")

    def field(offset, width):
        start = offset * ns
        return [raw[start + i * width:start + (i + 1) * width].strip()
                for i in range(ns)]

    names = field(0, 16)
    phys_min = np.array(field(104, 8), float)
    phys_max = np.array(field(112, 8), float)
    dig_min = np.array(field(120, 8), float)
    dig_max = np.array(field(128, 8), float)
    n = np.array(field(216, 8), int)  # samples per record

    size = n.sum()
    samples = samples[:len(samples) // size * size].reshape(-1, size)
    start = np.r_[0, np.cumsum(n)]
    data = []
    for name in channels:
        i = names.index(name)
        if n[i] / duration != FS:
            raise ValueError(f"{name} is not sampled at {FS} Hz")
        x = samples[:, start[i]:start[i + 1]].ravel().astype(float)
        gain = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
        data.append((x - dig_min[i]) * gain + phys_min[i])
    return np.array(data)


def clean_data(data, fixed):
    xyz = channel_locations()

    # Rereference EEG data to average reference
    data = data - data.mean(axis=0)

    # Apply bandpass filter (0.5 to 40 Hz)
    # The MATLAB call pop_eegfiltnew(dataset, 0.5, 40, [], 1) is actually a notch
    # filter because of the last 1, so it removes this range unless --fixed is used
    data = eegfiltnew(data, FS, 0.5, 40, notch=not fixed)

    # Calculate mean amplitude and variance for each channel
    mean_amplitude = np.abs(data).mean(axis=1)
    variance = data.var(axis=1, ddof=1)

    # Combine all strange channels and take them out
    strange = isoutlier(mean_amplitude) | isoutlier(variance)
    print("strange channels:", [LABELS[i] for i in np.flatnonzero(strange)])
    good = np.flatnonzero(~strange)

    # Clean raw data
    cleaned, kept = clean_artifacts(
        data[good], FS, xyz[:, good],
        burst=10,      # Burst criterion in standard deviations
        line=4,        # Line noise criterion in standard deviations
        channel=0.6)   # Channel noise criterion (correlation with neighbours)
    print("noisy channels:", [LABELS[i] for i in good[~kept]])

    # Interpolate the channels that were removed
    mask = np.zeros(len(LABELS), bool)
    mask[good[kept]] = True
    return interpolate_channels(cleaned, mask, xyz)


def find_file(files, what):
    if len(files) != 1:
        raise SystemExit(f"expected 1 {what} file, found {[f.name for f in files]}")
    return files[0]


def load_subject(default):
    p = parser()
    p.add_argument("--data", type=Path, default=DATA_DIR)
    p.add_argument("--subject", default=default, help="folder number or name")
    args = p.parse_args()

    data_dir = args.data.expanduser()
    if not data_dir.is_dir():
        raise SystemExit(f"{data_dir} not found, check DATA_DIR in config.py")

    # all subject folders, find the folder by name or by index (starting at 1)
    folders = sorted((f for f in data_dir.iterdir() if f.is_dir()),
                     key=lambda f: f.name.lower())
    names = [f.name for f in folders]
    if args.subject in names:
        folder = folders[names.index(args.subject)]
    elif args.subject.isdigit() and 1 <= int(args.subject) <= len(folders):
        folder = folders[int(args.subject) - 1]
    else:
        raise SystemExit(f"no subject {args.subject}, found {names}")
    print(folder.name)

    # the files can also be in a subfolder
    files = [f for f in sorted(folder.rglob("*")) if not f.name.startswith("._")]
    marker_file = find_file([f for f in files if "Marker" in f.name
                             and f.suffix == ".csv"], "marker")
    data_file = find_file([f for f in files if f.suffix == ".edf"
                           and not f.name.endswith(".md.edf")], "edf")

    markers = pd.read_csv(marker_file)
    data = clean_data(read_edf(data_file, LABELS), args.fixed)
    return folder, markers, data, args.fixed


def get_time_latency(task_name, markers):
    # latency (in seconds) of the first marker with this name
    latency = markers.latency[markers.Tasks == task_name]
    if len(latency) == 0:
        raise KeyError(task_name)
    return float(latency.iloc[0])


def cut(data, start, end):
    times = np.arange(data.shape[1]) * 1000 / FS
    return data[:, (times >= start * 1000) & (times <= end * 1000)]


def get_mi(number, markers, data, fixed):
    start = get_time_latency(f"Task 1 MI-{number} start", markers)
    end = get_time_latency(f"Task 1 MI-{number} end", markers)

    # debug for subject 14: no MI-1 start, use the duration of MI-2
    if number == 1 and np.isnan(start):
        start_2 = get_time_latency("Task 1 MI-2 start", markers)
        duration = get_time_latency("Task 1 MI-2 end", markers) - start_2
        if fixed:
            start = end - duration
        else:
            start = start_2  # as in MATLAB, this is after MI-1 ends so MI is empty
    return cut(data, start, end)


def average_trials(trials, fixed):
    if not trials:
        return np.empty((len(LABELS), 0))

    # trials can differ by a few samples, cut them to the shortest one
    shortest = min(t.shape[1] for t in trials)
    trials = [t[:, :shortest] for t in trials]
    if fixed:
        return np.nanmean(trials, axis=0)

    # Same as reshape(cell2mat(trials), [trials, channels, time]) in MATLAB.
    # The order of the dimensions is wrong there, it mixes channels and time points
    joined = np.concatenate(trials, axis=1)
    joined = joined.reshape((len(trials), len(LABELS), shortest), order="F")
    return np.nanmean(joined, axis=0)


def task2_erp(folder, markers, data, fixed):
    task2, task2_hit, task2_false = [], [], []

    # extract jumps 1 and 2
    jumps = markers[markers.Tasks.astype(str).str.contains("jump")]
    tasks = jumps.Tasks.tolist()
    PR = jumps.PR.tolist()  # get the performance
    if len(tasks) % 2:
        raise SystemExit("odd number of jump markers")

    for i in range(0, len(tasks), 2):
        stim = get_time_latency(tasks[i], markers)
        react = get_time_latency(tasks[i + 1], markers)
        task2.append(cut(data, stim, react))

        # 200 ms before to 800 ms after the reaction
        if PR[i] == "T":
            task2_hit.append(cut(data, react - 0.2, react + 0.8))
        elif PR[i] == "F":
            task2_false.append(cut(data, react - 0.2, react + 0.8))
    print(f"task 2: {len(task2)} trials, {len(task2_hit)} true, "
          f"{len(task2_false)} false")

    savemat(folder / "ERP_true_false.mat",
            {"ERP_true": average_trials(task2_hit, fixed),
             "ERP_false": average_trials(task2_false, fixed)})

    # calculate Task 2 ERP
    savemat(folder / "ERP_task2.mat", {"ERP_task2": average_trials(task2, fixed)})
