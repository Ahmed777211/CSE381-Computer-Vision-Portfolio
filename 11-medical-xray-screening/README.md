# Medical Imaging Screening: Is the Model Looking at the Lungs?

*Extra project (catalog #18). Not a medical device, and not for diagnosis.*

The task: given a frontal chest X-ray of a patient with pneumonia, tell whether it's COVID-19 or another cause. The more important question turned out to be **what the model actually bases its answer on**. On public COVID X-ray collections, models are known to score well for the wrong reasons, and this project measures how much of that happens here.

## Data

The COVID-19 image data collection (Cohen et al., [github.com/ieee8023/covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset)): frontal X-rays (PA, AP, AP supine) gathered from published papers and websites.
- **478 COVID-19 and 201 other pneumonias** (bacterial, viral, fungal, TB), from 419 patients.
- Only 22 normal X-rays exist in the collection, too few for "normal vs abnormal", so this is COVID-19 vs other pneumonia.
- Every result is **5-fold cross-validation grouped by patient**: no patient's X-rays are ever in both training and testing. With only 679 images, a single test split would be too noisy to trust.

## Results

![results](assets/results.png)

| Model | Balanced accuracy | AUC | COVID-19 precision | COVID-19 recall | Other-pneumonia recall |
|---|---|---|---|---|---|
| Always say "COVID-19" | 0.50 | 0.50 | 0.70 | 1.00 | 0.00 |
| **X-ray view only (no pixels at all)** | **0.61** | 0.60 | 0.79 | 0.59 | 0.63 |
| HOG features + logistic regression | **0.69** ± 0.03 | **0.76** | 0.81 | 0.84 | 0.53 |
| MobileNetV2 (ImageNet) + logistic regression | 0.64 ± 0.04 | 0.72 | 0.78 | 0.82 | 0.46 |
| **Same CNN, lungs blacked out** | **0.63** ± 0.02 | 0.66 | 0.78 | 0.78 | 0.47 |
| Same CNN, only the lungs visible | 0.61 ± 0.04 | 0.68 | 0.77 | 0.81 | 0.42 |

*Balanced accuracy averages the two recalls, so the 70/30 class imbalance can't flatter it. ± is the standard deviation across the 5 folds.*

### What this shows

1. **The task is hard and the honest ceiling is low.** The best model reaches 0.69 balanced accuracy. Telling COVID-19 apart from other pneumonias on an X-ray alone is difficult even for radiologists.
2. **Shortcuts carry much of the signal.**
   - Knowing only *how the patient was positioned* gives 0.61. COVID-19 X-rays are much more often "AP supine" (28% vs 11%), because those patients were often in ICU and too sick to stand.
   - A CNN that can't see the lungs at all (0.63) does almost as well as one that can (0.64).
   - The rest of the picture is image borders, text, rulers and the source hospital or paper.
3. **Occlusion maps agree.** Hiding one patch at a time and measuring the change in prediction puts only **60%** of the model's sensitivity in the central lung box, which covers 49% of the image. Several maps highlight the diaphragm, the image edges, or, in one case, the arrows a paper's authors drew on the film.

![occlusion](assets/occlusion.png)

The fair conclusion: **on this dataset, a high-looking score would not mean a useful screening tool.** A real system would need normal controls, images from the same hospitals and machines for both classes, and lung segmentation before classification.

## How to run

```bash
cd 11-medical-xray-screening
pip install -r requirements.txt
git clone --depth 1 https://github.com/ieee8023/covid-chestxray-dataset
python prep.py covid-chestxray-dataset     # -> xray224.npz (679 frontal X-rays, patient IDs, views)
# put the ImageNet MobileNetV2 weights at weights/mnv2_224_no_top.h5
# (mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5, JonathanCMitchell/mobilenet_v2_keras releases)
python experiment.py                       # every model + both shortcut tests, 5-fold by patient
python occlusion.py                        # occlusion maps on held-out patients
python make_figures.py
```

## How it works

- **Preprocessing:** resize to 224 × 224, then CLAHE contrast equalisation to reduce brightness differences between hospitals.
- **Classical:** HOG (shape and texture gradients) + logistic regression with class weights.
- **Transfer learning:** frozen ImageNet MobileNetV2 as a feature extractor + logistic regression. Fine-tuning was deliberately skipped: with about 540 training images per fold it would mostly learn the shortcuts faster.
- **Shortcut tests:** the same pipeline on images with the centre 70% blacked out (lungs hidden), and on images with only that centre kept.
- **Occlusion maps:** a 40 × 40 grey patch slid in 16 px steps; the change in COVID-19 probability is mapped back onto the image.

## What I learned

The number worth reporting wasn't the accuracy but the gap between "with lungs" and "without lungs". It's very nearly zero. Medical image datasets assembled from many sources need this kind of control experiment before any accuracy figure means anything.

## Built with

Python · TensorFlow/Keras · OpenCV · scikit-learn. CSE381 Computer Vision, MSA University.
Data: J. P. Cohen et al., *COVID-19 Image Data Collection*, 2020. Each image keeps the license listed in the collection's metadata.
