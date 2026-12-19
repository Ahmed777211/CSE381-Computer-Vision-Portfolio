"""Occlusion maps: grey out one patch at a time and see how much the COVID-19
probability changes. Big changes = the model relies on that region."""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = np.load("xray224.npz", allow_pickle=True)
X, y, patient = d["X"], d["y"], d["patient"]
clahe = cv2.createCLAHE(2.0, (8, 8))
Xc = np.stack([clahe.apply(x) for x in X])
F = np.load("features_cnn.npy")
bb = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None, pooling="avg")
bb.load_weights("weights/mnv2_224_no_top.h5")
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, patient))
clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced")).fit(F[tr], y[tr])


def prob(imgs):
    out = []
    for i in range(0, len(imgs), 16):
        b = np.repeat(imgs[i:i + 16, ..., None], 3, -1).astype(np.float32)
        out.append(bb(tf.keras.applications.mobilenet_v2.preprocess_input(b), training=False).numpy())
    return clf.predict_proba(np.concatenate(out))[:, 1]


def occlusion(img, size=40, stride=16):
    base = prob(img[None])[0]
    pos = [(r, c) for r in range(0, 224 - size + 1, stride) for c in range(0, 224 - size + 1, stride)]
    batch = []
    for r, c in pos:
        o = img.copy(); o[r:r + size, c:c + size] = int(img.mean()); batch.append(o)
    p = prob(np.stack(batch))
    heat = np.zeros((224, 224)); cnt = np.zeros((224, 224))
    for (r, c), v in zip(pos, p):
        heat[r:r + size, c:c + size] += abs(base - v); cnt[r:r + size, c:c + size] += 1
    return base, heat / np.maximum(cnt, 1)


rng = np.random.default_rng(3)
pick = list(rng.choice(te[y[te] == 1], 4, replace=False)) + list(rng.choice(te[y[te] == 0], 4, replace=False))
centre_share = []
fig, ax = plt.subplots(2, 8, figsize=(17, 5))
for k, i in enumerate(pick):
    p, hm = occlusion(Xc[i])
    hm_n = hm / (hm.max() + 1e-9)
    inside = hm[34:190, 34:190].sum() / hm.sum()
    centre_share.append(float(inside))
    ax[0, k].imshow(Xc[i], cmap="gray"); ax[0, k].axis("off")
    ax[0, k].set_title(f"{'COVID-19' if y[i] else 'other'}\nP(covid)={p:.2f}", fontsize=9)
    ax[1, k].imshow(Xc[i], cmap="gray"); ax[1, k].imshow(hm_n, cmap="jet", alpha=0.45)
    ax[1, k].add_patch(plt.Rectangle((34, 34), 156, 156, fill=False, ec="white", lw=1, ls="--"))
    ax[1, k].axis("off"); ax[1, k].set_title(f"{inside:.0%} of effect in centre", fontsize=9)
plt.suptitle("Occlusion maps: red = hiding this patch changes the prediction most (dashed box = lung area)")
plt.tight_layout(); plt.savefig("assets/occlusion.png", dpi=95)
# the centre box is 49% of the image area: an unbiased model looking at lungs should put well over half its effect there
json.dump({"centre_share_of_effect": centre_share, "centre_area_share": round(156 * 156 / 224 ** 2, 3)},
          open("results/occlusion.json", "w"), indent=1)
print("centre share per image", np.round(centre_share, 2), "mean", round(float(np.mean(centre_share)), 2))
