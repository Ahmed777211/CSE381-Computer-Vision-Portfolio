import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("results/metrics.json"))
rows = [("majority", "always\n'COVID-19'", "#bdbdbd"), ("view_only", "view only\n(no pixels)", "#e57373"),
        ("hog_lr", "HOG +\nlog. reg.", "#64b5f6"), ("cnn_lr", "MobileNetV2 +\nlog. reg.", "#1565c0"),
        ("cnn_lungs_hidden", "same CNN,\nLUNGS HIDDEN", "#e53935"), ("cnn_lungs_only", "same CNN,\nlungs only", "#90caf9")]
fig, ax = plt.subplots(figsize=(10, 4))
for i, (k, n, c) in enumerate(rows):
    v, s = r[k]["balanced_accuracy"], r[k]["bal_acc_fold_std"]
    ax.bar(i, v, color=c, yerr=s, capsize=4); ax.text(i, v + s + 0.01, f"{v:.2f}", ha="center", fontsize=10)
ax.axhline(0.5, ls=":", c="k", lw=1)
ax.set_xticks(range(len(rows)), [n for _, n, _ in rows], fontsize=9); ax.set_ylim(0.4, 0.8)
ax.set_ylabel("balanced accuracy (5-fold, by patient)")
ax.set_title("COVID-19 vs other pneumonia: a model that can't see the lungs does almost as well")
plt.tight_layout(); plt.savefig("assets/results.png", dpi=110)
