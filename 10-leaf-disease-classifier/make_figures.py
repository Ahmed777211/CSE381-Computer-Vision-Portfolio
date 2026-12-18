import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

m = json.load(open("results/metrics.json"))
classes = [c.replace("Tomato__Tomato_", "").replace("Tomato__", "").replace("Tomato_", "").replace("_", " ")
           .replace("Two spotted spider mite", "").replace("YellowLeaf  Curl Virus", "Yellow Leaf Curl").strip()
           for c in m["classes"]]
order = [("knn_features", "Colour+texture\nfeatures + kNN"), ("svm_features", "Colour+texture\nfeatures + SVM"),
         ("transfer_mobilenetv2", "MobileNetV2\nfrozen"), ("finetuned_mobilenetv2", "MobileNetV2\nfine-tuned")]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
xs = np.arange(len(order))
acc = [m[k]["test_acc"] * 100 for k, _ in order]
f1 = [m[k]["macro_f1"] * 100 for k, _ in order]
ax.bar(xs - 0.2, acc, 0.38, label="accuracy", color="#2e7d32")
ax.bar(xs + 0.2, f1, 0.38, label="macro F1 (treats rare diseases equally)", color="#9ccc65")
for x, a in zip(xs, acc):
    ax.text(x - 0.2, a + 0.4, f"{a:.1f}", ha="center", fontsize=9)
for x, a in zip(xs, f1):
    ax.text(x + 0.2, a + 0.4, f"{a:.1f}", ha="center", fontsize=9)
ax.set_xticks(xs, [n for _, n in order]); ax.set_ylim(80, 100); ax.set_ylabel("%")
ax.set_title(f"Tomato leaf disease, 10 classes, {m['n_test']} test photos of leaves never seen in training")
ax.legend(loc="lower right", fontsize=9); plt.tight_layout(); plt.savefig("assets/results.png", dpi=110); plt.close()

cm = np.load("results/confusion_finetuned_mobilenetv2.npy")
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
for i in range(len(classes)):
    for j in range(len(classes)):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > .5 else "black")
ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right"); ax.set_yticks(range(len(classes)), classes)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title("Fine-tuned MobileNetV2: confusion matrix (test)")
plt.tight_layout(); plt.savefig("assets/confusion.png", dpi=110); plt.close()
rec = cm.diagonal() / cm.sum(1)
print("recall", dict(zip(classes, rec.round(3))))
pairs = sorted(((cm[i, j] + cm[j, i], classes[i], classes[j]) for i in range(10) for j in range(i + 1, 10)), reverse=True)[:4]
print("top pairs", pairs)

d = np.load("tomato128.npz")
X, y = d["X"], d["y"]
fig, ax = plt.subplots(2, 5, figsize=(11, 4.8))
for c in range(10):
    a = ax[c // 5, c % 5]
    a.imshow(cv2.cvtColor(X[np.where(y == c)[0][5]], cv2.COLOR_BGR2RGB)); a.axis("off"); a.set_title(classes[c], fontsize=10)
plt.suptitle("The 10 tomato leaf classes"); plt.tight_layout(); plt.savefig("assets/classes.jpg", dpi=90); plt.close()
