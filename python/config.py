import argparse
from pathlib import Path

# change these to your own folders
DATA_DIR = Path("~/Desktop/ISEF/Data").expanduser()       # all subject folders
GROUP_DIR = Path("~/Desktop/EEG New Data").expanduser()   # Dancer, Novice, Skater

GROUPS = ["Dancer", "Novice", "Skater"]
FS = 128  # sampling rate

# channel location labels
LABELS = [
    "Cz", "Fz", "Fp1", "F7", "F3", "FC1", "C3", "FC5", "FT9", "T7", "CP5",
    "CP1", "P3", "P7", "PO9", "O1", "Pz", "Oz", "O2", "PO10", "P8", "P4",
    "CP2", "CP6", "T8", "FT10", "FC6", "C4", "FC2", "F4", "F8", "Fp2",
]

# theta, phi in degrees, same order as the labels
LOCATIONS = [
    (0, 0), (46, 90), (-92, -72), (-92, -36), (-60, -51), (-32, -45),
    (-46, 0), (-71, -21), (-115, -18), (-92, 0), (-71, 21), (-32, 45),
    (-60, 51), (-92, 36), (-115, 54), (-92, 72), (46, -90), (92, -90),
    (92, -72), (115, -54), (92, -36), (60, -51), (32, -45), (71, -21),
    (92, 0), (115, 18), (71, 21), (46, 0), (32, 45), (60, 51), (92, 36),
    (92, 72),
]


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--fixed", action="store_true",
                   help="correct the bugs in the MATLAB code")
    return p


def group_folder(path):
    root = Path(path).expanduser()
    for group in GROUPS:
        if not (root / group).is_dir():
            raise SystemExit(f"{root / group} not found, check GROUP_DIR in config.py")
    return root
