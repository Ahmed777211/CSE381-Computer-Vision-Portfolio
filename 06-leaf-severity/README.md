# Leaf Disease Severity Estimator

My [leaf classifier](../10-leaf-disease-classifier/) answers *which* disease. A farmer also needs to know *how bad* it is, which decides whether to spray, remove the leaf or wait. This project measures **what percentage of a leaf is damaged**, using classical segmentation with no training at all.

![examples](assets/examples.jpg)
*Left of each pair: the photo. Right: leaf outline in cyan, damaged tissue in red, with the estimated severity.*

## Results

### Known-answer test
I painted lesions of known total area onto **298 healthy leaves**, using colours sampled from real early-blight lesions, and compared the estimate to the truth:

| Mean absolute error | Bias | Correlation |
|---|---|---|
| **3.2 percentage points** | −2.5 points (slight underestimate) | **0.95** |

![painted](assets/painted_example.jpg)
*Healthy leaf, the same leaf with 21.6% painted lesions, and the estimate: 17.7%.*

### Real diseases (14,811 photos not used for tuning)

![evaluation](assets/evaluation.png)

| Class | Median severity | 90th percentile | Separates from healthy (AUC) |
|---|---|---|---|
| Healthy | **0.0%** | 1.7% | — |
| Early blight | 4.8% | 26.5% | **0.93** |
| Septoria leaf spot | 3.1% | 24.1% | **0.87** |
| Late blight | 6.0% | 40.1% | **0.84** |
| Bacterial spot | 1.3% | 13.5% | 0.79 |
| Target spot | 0.6% | 3.5% | 0.72 |
| Leaf mold | 0.2% | 6.2% | 0.57 |
| Yellow leaf curl virus | 0.2% | 3.2% | 0.58 |
| Spider mites | 0.2% | 2.5% | 0.57 |
| Mosaic virus | 0.0% | 0.5% | 0.37 |

**It measures what it was built to measure:** diseases that kill tissue in spots (the blights and Septoria) separate clearly from healthy leaves. **It is blind, by design, to diseases that don't make spots.** Mosaic virus mottles the green, spider mites leave fine speckles and leaf curl yellows the leaf only slightly. None of those take the leaf's colour out of the green band, so they score near zero. Measuring them would need texture or shape features, or the classifier from project 10.

## How it works

1. **Find the leaf.** Leaves are colourful (high chroma in Lab colour space); the backdrop and the shadows on it are grey. An Otsu threshold on chroma, minus anything blue or purple (a coloured backdrop, never a leaf), then the biggest blob with its holes filled. Grey mould or dead spots *inside* the leaf lose their colour but still belong to it.
2. **Find the damage.** Inside the leaf, tissue is damaged when its hue leaves the green band (yellowing, brown, red), or when it's both dark and colourless (black, dead tissue). Darkness alone isn't damage: shade darkens a leaf but leaves it green.
3. **Severity** = damaged pixels ÷ leaf pixels. A thin rim around the outline is ignored, because blur makes edges off-colour.

The hue cutoff (31 on OpenCV's 0–180 scale) was chosen on a separate tuning sample of 1,200 photos: it gave the fewest false alarms on healthy leaves while keeping the spot diseases detectable. All results above come from the other 14,811 photos.

## What went wrong first

| Version | Problem | Fix |
|---|---|---|
| HSV saturation for the leaf, dark pixels = damage | **Healthy leaves scored 17–38%**: shade and cast shadows counted as disease | Lab chroma for the leaf; damage by hue only |
| Hue-only damage | Black lesion centres missed (no hue); a purple backdrop swallowed as "leaf" (a healthy leaf at 43%) | dark + colourless = dead tissue; blue/purple excluded from the leaf |

Healthy leaves now score 0.0% median.

## Limitations

- A leaf edge that has died and blackened completely can be cut out of the leaf outline, so its damage isn't counted.
- Tuned on PlantVillage photos: one leaf, plain backdrop. A field photo with soil and overlapping leaves would need a better leaf segmentation first.
- Severity is area only: it can't tell one big lesion from many small ones.

## How to run

```bash
cd 06-leaf-severity
pip install -r requirements.txt
python measure.py my_leaf.jpg              # e.g. "23.4% of the leaf damaged" + an overlay image
python measure.py leaf_photos/ --out out   # a folder -> out/severity.csv
python evaluate.py                         # the tests above (needs tomato128.npz from project 10's prep.py)
```

## Built with

Python · OpenCV · NumPy. Applies the segmentation lab (thresholding, morphology, connected components) from CSE381, MSA University.
