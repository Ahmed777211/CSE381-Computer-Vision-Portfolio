"""Tomato leaf disease: classical features vs a CNN, on a leaf-grouped split.

1. Handcrafted features (colour histogram + LBP texture) -> kNN and an RBF SVM
2. A CNN trained from scratch with augmentation
Writes results/metrics.json, results/confusion_*.npy, models/leaf_cnn.keras.
"""
import json, os, time
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.metrics import confusion_matrix, f1_score
from split import make_split

os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
d = np.load("tomato128.npz")
X, y, g, classes = d["X"], d["y"], d["g"], list(d["classes"])
tr, va, te = make_split(y, g)
metrics = {"classes": classes, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}


def features(img):
    """Colour: what the disease does to the leaf's colours. Texture: spots and mould patterns."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # ignore the plain background: leaf pixels are saturated enough
    leaf = (hsv[..., 1] > 40).astype(np.uint8)
    h = cv2.calcHist([hsv], [0, 1, 2], leaf, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    h /= h.sum() + 1e-6
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tex = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gray, P, R, "uniform")
        hist = np.bincount(lbp[leaf > 0].astype(int), minlength=P + 2).astype(np.float32)
        tex.append(hist / (hist.sum() + 1e-6))
    return np.concatenate([h, *tex])


def score(name, pred, idx, t0):
    acc = float((pred == y[idx]).mean())
    f1 = float(f1_score(y[idx], pred, average="macro"))
    metrics[name] = {"test_acc": acc, "macro_f1": f1, "seconds": round(time.time() - t0, 1)}
    np.save(f"results/confusion_{name}.npy", confusion_matrix(y[idx], pred, labels=range(len(classes))))
    print(name, metrics[name], flush=True)


t0 = time.time()
F = np.array([features(x) for x in X[np.concatenate([tr, va, te])]])
Ftr, Fva, Fte = F[:len(tr)], F[len(tr):len(tr) + len(va)], F[len(tr) + len(va):]
print("features", F.shape, round(time.time() - t0), "s", flush=True)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sc = StandardScaler().fit(Ftr)
t0 = time.time()
k = max([1, 3, 5, 9], key=lambda k: KNeighborsClassifier(k).fit(sc.transform(Ftr), y[tr]).score(sc.transform(Fva), y[va]))
score("knn_features", KNeighborsClassifier(k).fit(sc.transform(Ftr), y[tr]).predict(sc.transform(Fte)), te, t0)
metrics["knn_features"]["k"] = k
t0 = time.time()
C = max([1, 10], key=lambda C: SVC(C=C).fit(sc.transform(Ftr), y[tr]).score(sc.transform(Fva), y[va]))
score("svm_features", SVC(C=C).fit(sc.transform(Ftr), y[tr]).predict(sc.transform(Fte)), te, t0)
metrics["svm_features"]["C"] = C
json.dump(metrics, open("results/metrics.json", "w"), indent=1)

# ---- CNN -------------------------------------------------------------------------
import tensorflow as tf
tf.keras.utils.set_random_seed(42)
L = tf.keras.layers
S = 96
prep = lambda idx: np.stack([cv2.resize(X[i], (S, S), interpolation=cv2.INTER_AREA) for i in idx])[..., ::-1].astype(np.float32) / 255
inp = L.Input((S, S, 3))
x = L.RandomFlip("horizontal_and_vertical")(inp)
x = L.RandomRotation(0.1)(x)
x = L.RandomZoom(0.1)(x)
x = L.RandomBrightness(0.15, value_range=(0, 1))(x)
for f in (32, 64, 128, 192):
    x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = L.MaxPooling2D()(x)
x = L.GlobalAveragePooling2D()(x)
x = L.Dropout(0.4)(x)
out = L.Dense(len(classes), activation="softmax")(x)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Xtr_, Xva_, Xte_ = prep(tr), prep(va), prep(te)
t0 = time.time()
hist = model.fit(Xtr_, y[tr], validation_data=(Xva_, y[va]), epochs=40, batch_size=64, verbose=2,
                 callbacks=[tf.keras.callbacks.EarlyStopping("val_accuracy", patience=6, restore_best_weights=True),
                            tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3)])
score("cnn", model.predict(Xte_, verbose=0).argmax(1), te, t0)
metrics["cnn"]["epochs"] = len(hist.history["loss"])
metrics["cnn"]["params"] = int(model.count_params())
metrics["cnn"]["history"] = {k: [float(v) for v in vals] for k, vals in hist.history.items() if k != "learning_rate"}
model.save("models/leaf_cnn.keras")
json.dump(metrics, open("results/metrics.json", "w"), indent=1)
print("done", flush=True)
