import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat

from config import FS, GROUP_DIR, GROUPS, LABELS, group_folder, parser
from signal_utils import bandpass, periodogram, plot_stft, pwelch

p = parser()
p.add_argument("--groups", default=GROUP_DIR)
args = p.parse_args()
root = group_folder(args.groups)
fixed = args.fixed

# time windows of interest in seconds, the baseline is the 3 s before each one
tw_start = [15, 44, 62, 70, 80, 106, 118, 130]
tw_length = 3 * FS
conditions = ["MI1", "MI2", "MI3"]


def cell(items):
    # cell array for savemat
    c = np.empty(len(items), object)
    for i, item in enumerate(items):
        c[i] = item
    return c


def subject_windows(folder):
    toi, bl = [], []
    for condi in conditions:
        try:
            data = loadmat(str(folder / f"{condi}.mat"))[condi].astype(float)
        except (FileNotFoundError, KeyError):
            print(f"{folder.name} {condi} is missing")
            continue
        # find the data for each of time windows of interest / baseline
        for t in tw_start:
            i = t * FS - 1  # MATLAB starts counting at 1
            if i + tw_length > data.shape[1]:
                print(f"{folder.name} {condi} is too short for the window at {t} s")
                break
            toi.append(data[:, i:i + tw_length])
            bl.append(data[:, i - tw_length:i])
    return toi, bl


# ---------- STFT ----------
# get average signal of tw of interest and baseline for each group
data_toi, data_bl = {}, {}
for group in GROUPS:
    data_toi[group], data_bl[group] = [], []
    for folder in sorted(f for f in (root / group).iterdir() if f.is_dir()):
        toi, bl = subject_windows(folder)
        if toi:
            data_toi[group].append(np.nanmean(toi, axis=0))
            data_bl[group].append(np.nanmean(bl, axis=0))
    if not data_toi[group]:
        raise SystemExit(f"no MI data in {root / group}")
    savemat(root / group / "data_toi_bl.mat",
            {"data_toi": cell(data_toi[group])[:, None],
             "data_bl": cell(data_bl[group])[:, None]})

    for name, data in (("toi", data_toi[group]), ("bl", data_bl[group])):
        average = np.nanmean(data, axis=0)
        for i in range(32):
            fig, ax = plt.subplots()
            plot_stft(average[i], FS, ax)
            fig.savefig(root / group / f"stft_{name}_channel {i + 1}.png")
            plt.close(fig)


# ---------- Periodogram & Pwelch ----------
choose_frequency = (8, 13)  # change if you need


def get_spectra(data, scaling="density"):
    x = bandpass(data.T, choose_frequency, FS)
    pdg, f_pdg = periodogram(x, FS, scaling)
    pw, f_pw = pwelch(x, 128, 64, 1024, FS)
    return pdg, f_pdg, pw, f_pw


periodogram_groups, pwelch_groups = [], []
for group in GROUPS:
    # row 1 is baseline, row 2 is time of interest
    n = len(data_bl[group])
    pdg_cell = np.empty((2, n), object)
    pw_cell = np.empty((2, n), object)
    for i in range(n):
        # MATLAB uses 'power' for the baseline only, so the units do not match
        scaling = "density" if fixed else "spectrum"
        pdg_cell[0, i], _, pw_cell[0, i], _ = get_spectra(data_bl[group][i], scaling)
        pdg_cell[1, i], _, pw_cell[1, i], _ = get_spectra(data_toi[group][i])
    periodogram_groups.append(pdg_cell)
    pwelch_groups.append(pw_cell)

    # calculate the avg pwelch and periodogram
    pdg_bl, f_pdg, pw_bl, f_pw = get_spectra(np.nanmean(data_bl[group], axis=0))
    pdg_toi, _, pw_toi, _ = get_spectra(np.nanmean(data_toi[group], axis=0))

    for i in range(32):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].plot(f_pdg, 10 * np.log10(pdg_bl[:, i]), label="baseline")
        ax[0].plot(f_pdg, 10 * np.log10(pdg_toi[:, i]), label="toi")
        ax[0].set_title("Periodogram of time of interest and baseline")
        ax[1].plot(f_pw, 10 * np.log10(pw_bl[:, i]), label="baseline")
        ax[1].plot(f_pw, 10 * np.log10(pw_toi[:, i]), label="toi")
        ax[1].set_title("Pwelch of time of interest and baseline")
        ax[1].set_xlim(0, 40)
        for a in ax:
            a.set_xlabel("Frequency")
            a.set_ylabel("power")
            a.legend()
        fig.savefig(root / group / f"freqpower_channel {i + 1}.png")
        plt.close(fig)

savemat(root / "freqpower.mat",
        {"periodogram_groups": cell(periodogram_groups)[None],
         "pwelch_groups": cell(pwelch_groups)[None]})


# ---------- ERS & ERD ----------
choose_frequency = (13, 30)  # change if you need


def power_change(toi, bl):
    # Here, we simply compare the peak power during baseline and activity.
    # More sophisticated analysis might be needed for real-world applications.
    power_toi, _ = periodogram(bandpass(toi.T, choose_frequency, FS), FS)
    power_bl, _ = periodogram(bandpass(bl.T, choose_frequency, FS), FS)
    power_toi = power_toi.max(axis=0)
    power_bl = power_bl.max(axis=0)
    # Change in power (Activity vs Baseline)
    return (power_toi - power_bl) / power_bl


changes = []
fig, ax = plt.subplots(figsize=(11, 5))
for group in GROUPS:
    changes.append(np.array([power_change(toi, bl) for toi, bl
                             in zip(data_toi[group], data_bl[group])]))

    toi_avg = np.nanmean(data_toi[group], axis=0)
    bl_avg = np.nanmean(data_bl[group], axis=0)
    if not fixed:
        toi_avg, bl_avg = bl_avg, toi_avg  # these two are swapped in MATLAB
    ax.plot(range(1, 33), power_change(toi_avg, bl_avg), "o", label=group)

ax.set_title("ERD/ERS in beta band")
ax.set_xlabel("Channel")
ax.set_ylabel("Power Change")
ax.set_xticks(range(1, 33), LABELS, rotation=90)
ax.grid(True)
ax.legend()
fig.tight_layout()
fig.savefig(root / "freqpower_change.png")
savemat(root / "freqpowerChange.mat", {"powerChange": cell(changes)[None]})
