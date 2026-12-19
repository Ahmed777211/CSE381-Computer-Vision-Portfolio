"""Frontal chest X-rays from the COVID-19 image data collection (Cohen et al.):
COVID-19 vs other pneumonia. Images resized to 224, kept with patient IDs and views."""
import sys
import cv2, numpy as np, pandas as pd
root = sys.argv[1]
d = pd.read_csv(f"{root}/metadata.csv")
x = d[(d.modality == "X-ray") & d.view.isin(["PA", "AP", "AP Supine"]) & (d.folder == "images")]
x = x[x.finding.str.startswith("Pneumonia") | (x.finding == "Tuberculosis")].copy()
x["y"] = x.finding.str.contains("COVID").astype(int)
imgs, keep = [], []
for i, r in x.iterrows():
    im = cv2.imread(f"{root}/images/{r.filename}", cv2.IMREAD_GRAYSCALE)
    if im is None:
        continue
    imgs.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)); keep.append(i)
x = x.loc[keep]
np.savez_compressed("xray224.npz", X=np.stack(imgs), y=x.y.values, patient=x.patientid.astype(str).values,
                    view=x.view.values, finding=x.finding.values, source=x.url.fillna("").str.extract(r"https?://([^/]+)")[0].fillna("?").values)
print(len(x), x.y.value_counts().to_dict(), "patients", x.patientid.nunique())
