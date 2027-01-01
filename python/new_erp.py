import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from config import FS, GROUP_DIR, LABELS, group_folder, parser

p = parser()
p.add_argument("--groups", default=GROUP_DIR)
root = group_folder(p.parse_args().groups)


def group_average(group, filename, variable, samples=None):
    erp_data = []
    for folder in sorted(f for f in (root / group).iterdir() if f.is_dir()):
        try:
            erp = loadmat(str(folder / filename))[variable]
        except (FileNotFoundError, KeyError):
            print(f"{folder.name} {filename} is missing")
            continue
        if erp.shape[1] < (samples or 1):
            print(f"{folder.name} {variable} is too short")
            continue
        erp_data.append(erp[:, :samples])
    if not erp_data:
        raise SystemExit(f"no {variable} in {root / group}")
    shortest = min(e.shape[1] for e in erp_data)
    return np.mean([e[:, :shortest] for e in erp_data], axis=0)


def compare_groups(filename, variable, start, tick, samples=None):
    dancer = group_average("Dancer", filename, variable, samples)
    skater = group_average("Skater", filename, variable, samples)
    novice = group_average("Novice", filename, variable, samples)

    # plot ERP for each channel
    for i in range(32):
        plt.figure()
        for erp, name in ((dancer, "Dancer"), (skater, "Skater"), (novice, "Novice")):
            plt.plot(start + np.arange(erp.shape[1]) * 1000 / FS, erp[i], label=name)
        plt.gca().xaxis.set_major_locator(plt.MultipleLocator(tick))
        plt.xlabel("time/ms")
        plt.title(f"{variable}, channel {i + 1} ({LABELS[i]})")
        plt.legend()
        plt.savefig(root / f"{variable}_channel{i + 1}.png")
        plt.close()


# Compare groups regardless of true/false
compare_groups("ERP_task2.mat", "ERP_task2", start=0, tick=250, samples=320)

# Compare groups for correct trials
compare_groups("ERP_true_false.mat", "ERP_true", start=-200, tick=200)

# Compare groups for false trials
compare_groups("ERP_true_false.mat", "ERP_false", start=-200, tick=200)
