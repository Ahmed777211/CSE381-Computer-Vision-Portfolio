# Tomato Leaf Disease Classifier

Photograph a tomato leaf and get a diagnosis: healthy, or one of 9 diseases and pests. Built two ways, a classical computer-vision pipeline and a deep network, so they can be compared on the same leaves.

![classes](assets/classes.jpg)

## Results

On **3,190 test photos of leaves that never appeared in training**:

| Method | Accuracy | Macro F1 |
|---|---|---|
| Colour + texture features, kNN | 87.6% | 86.1% |
| Colour + texture features, RBF SVM | 93.6% | **93.2%** |
| MobileNetV2 (ImageNet), frozen, new head | 92.1% | 91.2% |
| **MobileNetV2, top layers fine-tuned** | **94.2%** | 93.1% |

![results](assets/results.png)

**The honest reading: fine-tuned transfer learning and the handcrafted SVM are about level.** The network wins on accuracy by 0.6 points; the SVM wins on macro F1 by 0.1. That surprised me, and it says something about the problem. These diseases mostly show up as colour changes (yellowing, brown patches) and spot textures, which is exactly what a hue histogram and local binary patterns measure. ImageNet features were learned on everyday objects, so even fine-tuned they only just catch up, at 96 × 96 px and with 600 training photos per class on a CPU.

What the network does better is the hard pairs: the classical features can't separate diseases that share a colour, while the network picks up shapes as well.

## Where it goes wrong

![confusion](assets/confusion.png)

Healthy leaves and mosaic virus: 100% recall. The mistakes cluster in diseases that look alike even to people:
- **Early blight ↔ late blight** (22 test leaves): both are brown patches.
- **Spider mites ↔ target spot** (19): both are fine speckles.
- **Bacterial spot ↔ Septoria leaf spot** (14): both are small dark spots.

## Doing the split properly

PlantVillage often has several photos of the same physical leaf (`Leaf 259.JPG`, `Leaf 259.1.JPG`). A random split puts near-copies of one leaf in both training and test, which inflates the score. Here photos are **grouped by leaf ID** before splitting: 70% train, 10% validation, 20% test, by leaf. The script asserts that no leaf appears on both sides. k, C, early stopping and the choice between models were all made on validation; the test set was used once.

Training uses up to 600 photos per class (5,638 in total) to fit a CPU budget. Validation has 1,601 and test 3,190.

## How it works

**Classical** (`train.py`):
1. Ignore the background (leaf pixels are saturated, the backdrop isn't).
2. Build a 12 × 4 × 4 HSV colour histogram of the leaf.
3. Add uniform LBP texture histograms at two scales.
4. That gives 220 numbers per photo, fed to kNN and an RBF SVM.

**Transfer learning** (`transfer.py`, `ft.py`):
1. MobileNetV2 with ImageNet weights at 96 × 96.
2. First as a frozen feature extractor with a new dense head.
3. Then with its last ~30 layers fine-tuned, with flips and rotations as augmentation.

BatchNorm layers stay frozen in inference mode throughout. That's standard practice for fine-tuning on small data, and it also avoids a BatchNorm problem I found in this TensorFlow build (see the Arabic classifier).

**Tried and rejected:**
- **A CNN from scratch:** about 33% after 5 epochs at a minute each. It was clearly going to take far longer than the alternatives to get anywhere.
- **Fine-tuning at 128 × 128 with twice as many layers unfrozen:** stuck around 87% validation, worse than the 96 × 96 model, so it was dropped on validation.

## How to run

```bash
cd 10-leaf-disease-classifier
pip install -r requirements.txt
python app.py               # upload a leaf photo, get the top 5 diagnoses
```

To reproduce everything, get PlantVillage from Kaggle and zip the 10 `Tomato_*` folders, then:

```bash
python prep.py tomato.zip   # -> tomato128.npz with leaf groups
python train.py             # classical baselines
python transfer.py          # frozen MobileNetV2 (needs ImageNet weights in weights/, see below)
python ft.py                # fine-tuned MobileNetV2
python make_figures.py
```

The ImageNet weights are the original Keras MobileNetV2 release: `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5` from the `JonathanCMitchell/mobilenet_v2_keras` GitHub releases, saved as `weights/mnv2_96_no_top.h5`.

## Deploy as a Hugging Face Space (the catalog's stretch goal)

`hf_space/` is a complete, ready-to-upload Gradio Space: the app, the model, example leaves and the Space config.

1. On huggingface.co: **New → Space**, SDK **Gradio**, hardware **CPU basic (free)**.
2. **Files → Add file → Upload files**, then drag in everything inside `hf_space/`, including the `examples` folder and the 22 MB `.keras` model.
3. Wait for the build (about 3 minutes). The Space then runs publicly at `huggingface.co/spaces/<your-name>/<space-name>`.

## Limitations

PlantVillage photos are single leaves on a plain background in controlled light. Real field photos (several leaves, soil, sun) are much harder, and published work shows big drops on them. The app crops to the centre square and works best on a leaf photographed the same way.

## Built with

Python · TensorFlow/Keras · OpenCV · scikit-learn · scikit-image · Gradio. CSE381 Computer Vision, MSA University.
Data: PlantVillage (Hughes & Salathé, 2015), tomato subset.
