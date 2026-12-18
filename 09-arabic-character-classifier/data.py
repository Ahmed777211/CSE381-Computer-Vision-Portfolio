"""AHCD loading and the 28 class names (dataset order, labels 1-28 -> 0-27)."""
import os

import numpy as np

CLASSES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain",
           "seen", "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf",
           "lam", "meem", "noon", "heh", "waw", "yeh"]
ARABIC = ["ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ",
          "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"]

DATA_DIR = os.environ.get("AHCD_DIR", "data/ahcd")


def _csv(name):
    return os.path.join(DATA_DIR, name)


def load_ahcd():
    """Return Xtr, ytr, Xte, yte. Images are 32x32 uint8, white ink on black.

    The CSVs store each image column by column, so every row is transposed back.
    A cached .npz is written next to the CSVs the first time.
    """
    cache = _csv("ahcd.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]

    def load(img, lab):
        X = np.loadtxt(_csv(img), delimiter=",", dtype=np.uint8).reshape(-1, 32, 32).transpose(0, 2, 1)
        y = np.loadtxt(_csv(lab), delimiter=",", dtype=int) - 1
        return np.ascontiguousarray(X), y

    Xtr, ytr = load("csvTrainImages 13440x1024.csv", "csvTrainLabel 13440x1.csv")
    Xte, yte = load("csvTestImages 3360x1024.csv", "csvTestLabel 3360x1.csv")
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte
