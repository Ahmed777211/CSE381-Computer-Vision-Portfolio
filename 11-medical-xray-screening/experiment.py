"""COVID-19 vs other pneumonia on chest X-rays, with shortcut checks.

Everything is evaluated with 5-fold cross-validation grouped by patient (no
patient's X-rays are ever in both train and test), because 679 images is too few
for one fixed test split to be trustworthy.

Models
  majority        always say COVID-19
  view only       logistic regression on the X-ray view (PA / AP / AP supine) alone
  HOG + LR        classical texture/shape features
  CNN + LR        ImageNet MobileNetV2 features (frozen) + logistic regression
Shortcut tests (same CNN + LR)
  lungs hidden    centre of the image blacked out: only borders, labels, markers left
  lungs only      everything except the centre blacked out
"""
import json
import cv2
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

d = np.load("xray224.npz", allow_pickle=True)
X, y, patient, view = d["X"], d["y"], d["patient"], d["view"]
clahe = cv2.createCLAHE(2.0, (8, 8))
Xc = np.stack([clahe.apply(x) for x in X])     # even out exposure differences between hospitals

# centre box covering the lungs on a typical frontal film
H = W = 224
y0, y1, x0, x1 = int(0.15 * H), int(0.85 * H), int(0.15 * W), int(0.85 * W)


def hide_lungs(imgs):
    out = imgs.copy(); out[:, y0:y1, x0:x1] = 0; return out


def lungs_only(imgs):
    out = np.zeros_like(imgs); out[:, y0:y1, x0:x1] = imgs[:, y0:y1, x0:x1]; return out


def backbone():
    b = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None, pooling="avg")
    b.load_weights("weights/mnv2_224_no_top.h5")
    return b


BB = backbone()


def cnn_features(imgs):
    out = []
    for i in range(0, len(imgs), 16):
        b = np.repeat(imgs[i:i + 16, ..., None], 3, -1).astype(np.float32)
        out.append(BB(tf.keras.applications.mobilenet_v2.preprocess_input(b), training=False).numpy())
    return np.concatenate(out)


hog = cv2.HOGDescriptor((224, 224), (32, 32), (16, 16), (16, 16), 9)
hog_features = lambda imgs: np.array([hog.compute(cv2.resize(x, (224, 224))).ravel() for x in imgs])

print("extracting features...", flush=True)
F = {
    "hog": hog_features(Xc),
    "cnn": cnn_features(Xc),
    "cnn_lungs_hidden": cnn_features(hide_lungs(Xc)),
    "cnn_lungs_only": cnn_features(lungs_only(Xc)),
    "view": OneHotEncoder(sparse_output=False).fit_transform(view.reshape(-1, 1)),
}
np.save("features_cnn.npy", F["cnn"])

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
folds = list(cv.split(X, y, patient))
for tr, te in folds:
    assert not set(patient[tr]) & set(patient[te])


def evaluate(name, feats, C=1.0):
    pred = np.zeros(len(y), int); prob = np.zeros(len(y))
    per_fold = []
    for tr, te in folds:
        if feats is None:  # majority class
            p = np.ones(len(te)); pr = np.ones(len(te))
        else:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
            m.fit(feats[tr], y[tr]); pr = m.predict_proba(feats[te])[:, 1]; p = (pr > 0.5).astype(int)
        pred[te], prob[te] = p, pr
        per_fold.append(balanced_accuracy_score(y[te], p))
    cm = confusion_matrix(y, pred)
    r = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "bal_acc_fold_std": float(np.std(per_fold)),
         "covid_precision": precision_score(y, pred, zero_division=0), "covid_recall": recall_score(y, pred),
         "other_recall": cm[0, 0] / cm[0].sum(), "f1_covid": f1_score(y, pred),
         "auc": roc_auc_score(y, prob) if feats is not None else 0.5, "confusion": cm.tolist()}
    r = {k: (round(float(v), 3) if not isinstance(v, list) else v) for k, v in r.items()}
    print(f"{name:18} bal.acc {r['balanced_accuracy']:.3f} ±{r['bal_acc_fold_std']:.3f}  AUC {r['auc']:.3f}  "
          f"COVID P {r['covid_precision']:.2f} R {r['covid_recall']:.2f}  other R {r['other_recall']:.2f}", flush=True)
    return r, prob


results = {}
results["majority"], _ = evaluate("majority", None)
results["view_only"], _ = evaluate("view only", F["view"])
results["hog_lr"], _ = evaluate("HOG + LR", F["hog"], C=0.01)
results["cnn_lr"], prob_cnn = evaluate("CNN + LR", F["cnn"], C=0.1)
results["cnn_lungs_hidden"], _ = evaluate("CNN, lungs hidden", F["cnn_lungs_hidden"], C=0.1)
results["cnn_lungs_only"], _ = evaluate("CNN, lungs only", F["cnn_lungs_only"], C=0.1)
results["n_images"], results["n_patients"] = int(len(y)), int(len(set(patient)))
results["class_counts"] = {"covid": int(y.sum()), "other": int((1 - y).sum())}
json.dump(results, open("results/metrics.json", "w"), indent=1)
np.save("results/prob_cnn.npy", prob_cnn)
