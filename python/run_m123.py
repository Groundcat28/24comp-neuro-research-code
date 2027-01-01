from scipy.io import savemat

from preprocess import get_mi, load_subject

folder, markers, data, fixed = load_subject(default="24")

# save each motor imagery trial in its own file
for i in (1, 2, 3):
    try:
        MI = get_mi(i, markers, data, fixed)
    except KeyError:
        print(f"{folder.name} MI {i} is missing")
        continue
    savemat(folder / f"MI{i}.mat", {f"MI{i}": MI})
