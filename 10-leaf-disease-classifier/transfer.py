"""Transfer learning: ImageNet MobileNetV2 (frozen) as a feature extractor + a new head.

The backbone never trains, so its BatchNorm layers only use the statistics saved
with the ImageNet weights. That also avoids the BatchNorm inference problem I hit
in this TensorFlow build when training BatchNorm from scratch.
"""
import json, os, time
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score
from split import make_split

S = 96
WEIGHTS = "weights/mnv2_96_no_top.h5"

d = np.load("tomato128.npz")
X, y, g, classes = d["X"], d["y"], d["g"], list(d["classes"])
tr, va, te = make_split(y, g)
metrics = json.load(open("results/metrics.json")) if os.path.exists("results/metrics.json") else {}


def backbone():
    base = tf.keras.applications.MobileNetV2(input_shape=(S, S, 3), include_top=False, weights=None, pooling="avg")
    base.load_weights(WEIGHTS)
    base.trainable = False
    return base


def embed(base, idx, flip=False):
    out = []
    for i in range(0, len(idx), 256):
        b = np.stack([cv2.resize(X[j], (S, S), interpolation=cv2.INTER_AREA)[..., ::-1] for j in idx[i:i + 256]])
        if flip:
            b = b[:, :, ::-1]
        b = tf.keras.applications.mobilenet_v2.preprocess_input(b.astype(np.float32))
        out.append(base(b, training=False).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    t0 = time.time()
    base = backbone()
    # train on originals + mirrored copies (cheap augmentation, leaves have no left/right)
    Etr = np.concatenate([embed(base, tr), embed(base, tr, flip=True)])
    ytr2 = np.concatenate([y[tr], y[tr]])
    Eva, Ete = embed(base, va), embed(base, te)
    print("embeddings", Etr.shape, round(time.time() - t0), "s", flush=True)

    tf.keras.utils.set_random_seed(42)
    L = tf.keras.layers
    head = tf.keras.Sequential([L.Input((Etr.shape[1],)), L.Dropout(0.3), L.Dense(256, activation="relu"),
                                L.Dropout(0.3), L.Dense(len(classes), activation="softmax")])
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = head.fit(Etr, ytr2, validation_data=(Eva, y[va]), epochs=60, batch_size=128, verbose=0,
                 callbacks=[tf.keras.callbacks.EarlyStopping("val_accuracy", patience=8, restore_best_weights=True)])
    pred = head.predict(Ete, verbose=0).argmax(1)
    acc, f1 = float((pred == y[te]).mean()), float(f1_score(y[te], pred, average="macro"))
    metrics["transfer_mobilenetv2"] = {"test_acc": acc, "macro_f1": f1, "seconds": round(time.time() - t0, 1),
                                       "epochs": len(h.history["loss"]),
                                       "history": {k: [float(v) for v in vals] for k, vals in h.history.items()}}
    np.save("results/confusion_transfer_mobilenetv2.npy", confusion_matrix(y[te], pred, labels=range(len(classes))))
    print("transfer", acc, f1, flush=True)

    # one model file for the app: backbone + head
    inp = L.Input((S, S, 3))
    full = tf.keras.Model(inp, head(base(tf.keras.applications.mobilenet_v2.preprocess_input(inp), training=False)))
    full.save("models/leaf_mobilenetv2.keras")
    json.dump(metrics, open("results/metrics.json", "w"), indent=1)
    print("done")
