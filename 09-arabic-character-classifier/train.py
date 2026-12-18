"""Train and compare: kNN on pixels, HOG + linear SVM, and a CNN on AHCD.

Writes results/metrics.json, results/confusion_cnn.npy and models/arabic_cnn.keras.
"""
import json
import os
import time

import numpy as np

from data import CLASSES, load_ahcd

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
rng = np.random.default_rng(0)

Xtr, ytr, Xte, yte = load_ahcd()
# hold out 10% of the training set for validation (choosing k / C / epochs); test is touched once
idx = rng.permutation(len(Xtr))
va, tr = idx[: len(idx) // 10], idx[len(idx) // 10:]
metrics = {}

# ---- 1. kNN on raw pixels (the Lab 10 baseline) ------------------------------------
from sklearn.neighbors import KNeighborsClassifier
t = time.time()
flat = lambda X: X.reshape(len(X), -1).astype(np.float32) / 255
best = max([1, 3, 5, 7], key=lambda k: KNeighborsClassifier(k).fit(flat(Xtr[tr]), ytr[tr]).score(flat(Xtr[va]), ytr[va]))
knn = KNeighborsClassifier(best).fit(flat(Xtr), ytr)
metrics["knn_pixels"] = {"k": best, "test_acc": float(knn.score(flat(Xte), yte)), "seconds": time.time() - t}
print("kNN pixels", metrics["knn_pixels"], flush=True)

# ---- 2. HOG features + linear SVM (classical features) -----------------------------
import cv2
from sklearn.svm import LinearSVC
hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
H = lambda X: np.array([hog.compute(x).ravel() for x in X])
t = time.time()
Htr, Hte = H(Xtr), H(Xte)
bestC = max([0.1, 1.0], key=lambda C: LinearSVC(C=C, max_iter=5000).fit(Htr[tr], ytr[tr]).score(Htr[va], ytr[va]))
svm = LinearSVC(C=bestC, max_iter=5000).fit(Htr, ytr)
metrics["hog_svm"] = {"C": bestC, "test_acc": float(svm.score(Hte, yte)), "seconds": time.time() - t}
print("HOG+SVM", metrics["hog_svm"], flush=True)

# ---- 3. CNN ------------------------------------------------------------------------
import tensorflow as tf
tf.keras.utils.set_random_seed(42)
L = tf.keras.layers


def block(x, f):
    # No BatchNorm: in this TensorFlow build its inference mode gave chance-level
    # accuracy (75% in training mode vs 7% in inference mode on the same weights).
    x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
    return L.MaxPooling2D()(x)


inp = L.Input((32, 32, 1))
x = L.RandomRotation(0.06, fill_mode="constant")(inp)        # small slant
x = L.RandomTranslation(0.08, 0.08, fill_mode="constant")(x)
x = L.RandomZoom(0.1, fill_mode="constant")(x)
x = block(x, 32)
x = block(x, 64)
x = block(x, 128)
x = L.Flatten()(x)
x = L.Dropout(0.5)(x)
x = L.Dense(256, activation="relu")(x)
x = L.Dropout(0.4)(x)
out = L.Dense(len(CLASSES), activation="softmax")(x)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

prep = lambda X: (X.astype(np.float32) / 255)[..., None]
t = time.time()
hist = model.fit(prep(Xtr[tr]), ytr[tr], validation_data=(prep(Xtr[va]), ytr[va]),
                 epochs=40, batch_size=128, verbose=2,
                 callbacks=[tf.keras.callbacks.EarlyStopping("val_accuracy", patience=6, restore_best_weights=True),
                            tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=2)])
pred = model.predict(prep(Xte), verbose=0).argmax(1)
acc = float((pred == yte).mean())
metrics["cnn"] = {"test_acc": acc, "params": int(model.count_params()), "epochs": len(hist.history["loss"]),
                  "seconds": time.time() - t,
                  "history": {k: [float(v) for v in vals] for k, vals in hist.history.items() if k != "learning_rate"}}
print("CNN test acc", acc, flush=True)
model.save("models/arabic_cnn.keras")

cm = np.zeros((len(CLASSES), len(CLASSES)), int)
for a, b in zip(yte, pred):
    cm[a, b] += 1
np.save("results/confusion_cnn.npy", cm)
json.dump(metrics, open("results/metrics.json", "w"), indent=1)
print("done", flush=True)
