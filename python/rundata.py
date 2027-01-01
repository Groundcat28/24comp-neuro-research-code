import numpy as np
from scipy.io import savemat

from preprocess import cut, get_mi, get_time_latency, load_subject, task2_erp

folder, markers, data, fixed = load_subject(default="12")

# Baseline 10 mins
try:
    start = get_time_latency("start 10min", markers)
    end = get_time_latency("end 10min", markers)
    savemat(folder / "Baseline.mat", {"Baseline": cut(data, start, end)})
except KeyError:
    print("check Baseline:", folder.name)

# Task 1, all motor imagery trials together
MI = []
for i in (1, 2, 3):
    try:
        MI.append(get_mi(i, markers, data, fixed))
    except KeyError:
        print(f"{folder.name} MI {i} is missing")
if MI:
    savemat(folder / "MI.mat", {"MI": np.concatenate(MI, axis=1)})

# Task 2
task2_erp(folder, markers, data, fixed)
