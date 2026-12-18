"""Fine-tune the top of MobileNetV2 on the leaves (BatchNorm kept in inference mode)."""
import json, time
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score
from split import make_split
from transfer import S, backbone

d = np.load("tomato128.npz")
X, y, g, classes = d["X"], d["y"], d["g"], list(d["classes"])
tr, va, te = make_split(y, g)
del d
rs = lambda idx: np.stack([cv2.resize(X[j], (S, S), interpolation=cv2.INTER_AREA)[..., ::-1] for j in idx]).astype(np.float32)
Xtr, Xva, Xte = rs(tr), rs(va), rs(te)
del X

tf.keras.utils.set_random_seed(42)
L = tf.keras.layers
base = backbone()
base.trainable = True
for layer in base.layers[:-30]:      # unfreeze only the last ~2 inverted-residual blocks
    layer.trainable = False
for layer in base.layers:            # never update BatchNorm statistics
    if isinstance(layer, L.BatchNormalization):
        layer.trainable = False
inp = L.Input((S, S, 3))
x = L.RandomFlip("horizontal_and_vertical")(inp)
x = L.RandomRotation(0.1)(x)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = L.Dropout(0.3)(x)
out = L.Dense(len(classes), activation="softmax")(x)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
t0 = time.time()
h = model.fit(Xtr, y[tr], validation_data=(Xva, y[va]), epochs=12, batch_size=64, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping("val_accuracy", patience=3, restore_best_weights=True)])
pred = model.predict(Xte, verbose=0).argmax(1)
acc, f1 = float((pred == y[te]).mean()), float(f1_score(y[te], pred, average="macro"))
m = json.load(open("results/metrics.json"))
m["finetuned_mobilenetv2"] = {"test_acc": acc, "macro_f1": f1, "seconds": round(time.time() - t0, 1),
                              "epochs": len(h.history["loss"]),
                              "history": {k: [float(v) for v in vals] for k, vals in h.history.items() if k != "learning_rate"}}
np.save("results/confusion_finetuned_mobilenetv2.npy", confusion_matrix(y[te], pred, labels=range(len(classes))))
json.dump(m, open("results/metrics.json", "w"), indent=1)
model.save("models/leaf_mobilenetv2_finetuned.keras")
print("finetuned", acc, f1, flush=True)
