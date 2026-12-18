"""Unpack the tomato PlantVillage zip into 128x128 arrays, with a leaf-grouped split.

PlantVillage often has several photos of the same physical leaf (file names like
'Leaf 259.JPG' and 'Leaf 259.1.JPG'). A random split would put near-copies in both
train and test and inflate the score, so photos are grouped by leaf ID first.
"""
import re, sys, zipfile, io, collections
import numpy as np, cv2

zpath = sys.argv[1]
z = zipfile.ZipFile(zpath)
names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
classes = sorted({n.split("/")[0] for n in names})
X, y, groups = [], [], []
for n in names:
    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        continue
    X.append(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA))
    cls = n.split("/")[0]
    y.append(classes.index(cls))
    stem = n.split("/")[-1].rsplit(".", 1)[0]
    leaf = stem.split("___")[-1] if "___" in stem else stem
    leaf = re.sub(r"\.\d+$", "", leaf).strip()          # 'Leaf 259.1' -> 'Leaf 259'
    groups.append(f"{cls}|{leaf}")
X = np.stack(X); y = np.array(y)
ug = {g: i for i, g in enumerate(sorted(set(groups)))}
g = np.array([ug[k] for k in groups])
np.savez("tomato128.npz", X=X, y=y, g=g, classes=np.array(classes))
print(X.shape, len(ug), "leaf groups", collections.Counter(y.tolist()))
