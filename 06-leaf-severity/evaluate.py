"""Evaluate the severity estimator two ways.

A. Known-answer test: paint lesions of known total area onto healthy leaves, using
   colours sampled from real early-blight lesions, and compare estimated severity
   to the painted share.
B. Real diseases: severity per class on all photos not used for tuning, and how
   well severity alone separates each disease from healthy leaves (ROC AUC).
"""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from severity import damage_mask, leaf_mask, overlay, severity

d = np.load("tomato128.npz")
X, y, classes = d["X"], d["y"], [str(c) for c in d["classes"]]
names = [c.replace("Tomato__Tomato_", "").replace("Tomato__", "").replace("Tomato_", "").replace("_", " ")
         .replace("Two spotted spider mite", "").replace("YellowLeaf  Curl Virus", "Yellow leaf curl").strip() for c in classes]
HEALTHY = classes.index("Tomato_healthy")
rng = np.random.default_rng(0)
tune = np.concatenate([rng.choice(np.where(y == c)[0], 120, replace=False) for c in range(10)])
held = np.setdiff1d(np.arange(len(y)), tune)
res = {"n_tuning_photos": int(len(tune)), "n_eval_photos": int(len(held))}

# ---- A. known-answer test ------------------------------------------------------------
eb = classes.index("Tomato_Early_blight")
palette = []
for i in rng.choice(np.where(y == eb)[0], 60, replace=False):
    l = leaf_mask(X[i]); m = damage_mask(X[i], l)
    if m.any():
        palette.append(X[i][m > 0])
palette = np.concatenate(palette)


def paint(img, target):
    """Paint brown blobs until about `target` of the leaf is covered. Returns image, true share."""
    leaf = leaf_mask(img)
    inner = cv2.erode(leaf, np.ones((7, 7), np.uint8)) > 0
    if inner.sum() < 500:
        return None, None
    lesion = np.zeros(img.shape[:2], bool)
    ys, xs = np.nonzero(inner)
    tries = 0
    while lesion[inner].mean() < target and tries < 400:
        tries += 1
        k = rng.integers(len(ys))
        blob = np.zeros(img.shape[:2], np.uint8)
        cv2.ellipse(blob, (int(xs[k]), int(ys[k])), (int(rng.integers(3, 12)), int(rng.integers(3, 10))),
                    float(rng.uniform(0, 180)), 0, 360, 1, -1)
        lesion |= (blob > 0) & inner
    out = img.copy()
    cols = palette[rng.integers(len(palette), size=int(lesion.sum()))].astype(np.float32)
    cols = cols * rng.uniform(0.85, 1.15, (len(cols), 1))            # mottled texture
    out[lesion] = np.clip(cols, 0, 255).astype(np.uint8)
    out = np.where(lesion[..., None], cv2.GaussianBlur(out, (3, 3), 0), out)
    true = lesion.sum() / max(1, (leaf > 0).sum())
    return out, float(true)


healthy_eval = rng.choice(np.intersect1d(np.where(y == HEALTHY)[0], held), 300, replace=False)
truth, est = [], []
for i in healthy_eval:
    img, t = paint(X[i], rng.uniform(0.0, 0.45))
    if img is None:
        continue
    truth.append(t); est.append(severity(img)[0])
truth, est = np.array(truth), np.array(est)
err = est - truth
res["known_answer"] = {"leaves": int(len(truth)), "mae_points": round(float(np.abs(err).mean() * 100), 2),
                       "bias_points": round(float(err.mean() * 100), 2),
                       "correlation": round(float(np.corrcoef(truth, est)[0, 1]), 3)}
print("known answer:", res["known_answer"], flush=True)

# ---- B. real diseases -------------------------------------------------------------------
sev = np.array([severity(X[i])[0] for i in held])
yh = y[held]
res["per_class"] = {}
h = sev[yh == HEALTHY]
for c in range(10):
    s = sev[yh == c]
    r = {"photos": int(len(s)), "median_%": round(float(np.median(s) * 100), 1),
         "p90_%": round(float(np.percentile(s, 90) * 100), 1)}
    if c != HEALTHY:
        r["auc_vs_healthy"] = round(float(roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(s))], np.r_[h, s])), 3)
    res["per_class"][names[c]] = r
    print(names[c], r, flush=True)
json.dump(res, open("results/metrics.json", "w"), indent=1)

# ---- figures ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.6]})
ax[0].scatter(truth * 100, est * 100, s=10, alpha=.6)
ax[0].plot([0, 50], [0, 50], "k--", lw=1)
ax[0].set_xlabel("painted lesion area (% of leaf)"); ax[0].set_ylabel("estimated severity (%)")
ax[0].set_title(f"Known-answer test: MAE {res['known_answer']['mae_points']:.1f} points")
order = sorted(range(10), key=lambda c: np.median(sev[yh == c]))
ax[1].boxplot([sev[yh == c] * 100 for c in order], showfliers=False)
ax[1].set_xticks(range(1, 11), [names[c] for c in order], rotation=40, ha="right", fontsize=9)
ax[1].set_ylabel("estimated severity (%)"); ax[1].set_title("Severity on real photos (not used for tuning)")
plt.tight_layout(); plt.savefig("assets/evaluation.png", dpi=105)

tiles = []
for c in [classes.index(k) for k in ("Tomato_healthy", "Tomato_Bacterial_spot", "Tomato_Septoria_leaf_spot",
                                      "Tomato_Early_blight", "Tomato_Late_blight")]:
    pool = np.intersect1d(np.where(y == c)[0], held)
    for i in rng.choice(pool, 3, replace=False):
        s, l, m = severity(X[i])
        t = cv2.resize(np.hstack([X[i], overlay(X[i], l, m)]), (320, 160), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(t, (162, 2), (318, 22), (0, 0, 0), -1)
        cv2.putText(t, f"{names[c][:14]}: {s:.0%}", (166, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
cv2.imwrite("assets/examples.jpg", np.vstack([np.hstack(tiles[r * 3:r * 3 + 3]) for r in range(5)]), [cv2.IMWRITE_JPEG_QUALITY, 88])

# a painted example, for the README
i = healthy_eval[5]; img, t = paint(X[i], 0.25); s, l, m = severity(img)
cv2.imwrite("assets/painted_example.jpg", cv2.resize(np.hstack([X[i], img, overlay(img, l, m)]), (480, 160),
            interpolation=cv2.INTER_NEAREST))
res["painted_example"] = {"true_%": round(t * 100, 1), "estimated_%": round(s * 100, 1)}
json.dump(res, open("results/metrics.json", "w"), indent=1)
print("painted example", res["painted_example"])
