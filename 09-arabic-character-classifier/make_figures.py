"""Figures for the README: method comparison, training curves, confusions, domain gap, sheet result."""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from data import ARABIC, CLASSES, load_ahcd
from sheet import find_letters, to_ahcd

m = json.load(open("results/metrics.json"))
plt.rcParams["font.family"] = "DejaVu Sans"

# 1. method comparison + training curves
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
names = ["kNN on pixels\n(Lab 10 baseline)", "HOG features\n+ linear SVM", "CNN\n(this project)"]
accs = [m["knn_pixels"]["test_acc"], m["hog_svm"]["test_acc"], m["cnn"]["test_acc"]]
bars = ax[0].bar(names, [a * 100 for a in accs], color=["#b0b0b0", "#7aa6c2", "#2e6f9e"])
for b, a in zip(bars, accs):
    ax[0].text(b.get_x() + b.get_width() / 2, a * 100 + 1.5, f"{a:.1%}", ha="center", fontsize=11, fontweight="bold")
ax[0].set_ylim(0, 105); ax[0].set_ylabel("test accuracy (%)"); ax[0].set_title("AHCD test set, 3,360 letters, 28 classes")
h = m["cnn"]["history"]; e = np.arange(1, len(h["accuracy"]) + 1)
ax[1].plot(e, h["accuracy"], label="train (with augmentation)"); ax[1].plot(e, h["val_accuracy"], label="validation")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].set_title("CNN training"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("assets/results.png", dpi=110); plt.close()

# 2. most confused pairs, with an example of each letter
Xtr, ytr, _, _ = load_ahcd()
cm = np.load("results/confusion_cnn.npy")
pairs = sorted(((cm[i, j] + cm[j, i], i, j) for i in range(28) for j in range(i + 1, 28)), reverse=True)[:5]
fig, ax = plt.subplots(2, 5, figsize=(10, 4.3))
for c, (n, i, j) in enumerate(pairs):
    for r, k in enumerate((i, j)):
        ax[r, c].imshow(Xtr[np.where(ytr == k)[0][3]], cmap="gray"); ax[r, c].axis("off")
        ax[r, c].set_title(f"{ARABIC[k]}  {CLASSES[k]}", fontsize=11)
    ax[1, c].text(16, 38, f"{n} mix-ups", ha="center", fontsize=10, color="#c0392b")
plt.suptitle("The CNN's most confused pairs: same body, different dots", fontsize=12)
plt.tight_layout(); plt.savefig("assets/confusions.png", dpi=110); plt.close()

# 3. domain gap: AHCD sample vs my first tiles vs matched tiles
img = cv2.imread("data/my_handwriting.jpeg")
rows, ink = find_letters(img)
boxes = [b for r in rows for b in r][:9]
fig, ax = plt.subplots(3, 9, figsize=(11, 4.2))
for c, b in enumerate(boxes):
    k = c
    ax[0, c].imshow(Xtr[np.where(ytr == k)[0][7]], cmap="gray")
    ax[1, c].imshow(to_ahcd(ink, b, inner=26, stroke=3), cmap="gray")
    ax[2, c].imshow(to_ahcd(ink, b), cmap="gray")
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel("AHCD\n(training)", fontsize=10)
ax[1, 0].set_ylabel("my page,\nfirst try\n25% right", fontsize=10)
ax[2, 0].set_ylabel("my page,\nmatched\n82% right", fontsize=10)
plt.suptitle("Same letters, three looks: matching size and stroke width closed most of the gap", fontsize=12)
plt.tight_layout(); plt.savefig("assets/domain_gap.png", dpi=110); plt.close()

# 4. the page result (cropped to the written part)
r = cv2.imread("results/sheet_read.png")
cv2.imwrite("assets/sheet_read.png", r[150:930, 40:980])
print("figures done")
