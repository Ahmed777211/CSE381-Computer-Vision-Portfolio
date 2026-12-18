# Arabic Handwritten Character Classifier

A CNN that recognises the 28 Arabic letters from handwriting. It's tested on the standard AHCD benchmark and then on a page of my own handwriting, photographed in a ruled notebook.

![my page read by the model](assets/sheet_read.png)
*My notebook page, read by the model. Green = right, red = wrong, grey = not one of the 28 classes (لا and ء).*

## Results

| Method | AHCD test accuracy (3,360 letters) |
|---|---|
| kNN on raw pixels (my Lab 10 baseline) | 56.1% |
| HOG features + linear SVM | 85.2% |
| **CNN (this project)** | **97.3%** |
| CNN on **my own handwriting** (56 letters) | **82%** |

![results](assets/results.png)

The CNN beats the classical pipeline by 12 points and raw-pixel kNN by 41. The test set was used once, at the end. k, C and the number of epochs were all chosen on a 10% validation split taken from the training data.

## The interesting part: from 25% to 82% on real handwriting

97% on the benchmark didn't carry over to my notebook at first: **only 14 of 56 letters were right.** The model wasn't broken; my letters just didn't look like its training data. AHCD letters are small in the frame (about 17 px across out of 32) and thin (about 1.9 px strokes). I'd been cropping mine tight and thickening them, so they came out 28 px across with 3.3 px strokes.

I measured those statistics on AHCD and picked the crop size and stroke width that reproduce them, without looking at my page's labels. Then I ran the test once: **46/56 (82%)**.

![domain gap](assets/domain_gap.png)

The 10 letters it still misses make sense:
- **ه ↔ و** (4 of the errors): I write ه in a joined style that really does look like و.
- **ت → ن, ث → ك, ض → ش, ق → ص, ف → ك, د → ل**: letters that share a body and differ in dots or a small stroke.

## Where the CNN struggles on AHCD

![confusions](assets/confusions.png)

Almost every confusion is between two letters with the same shape that differ only in their dots (ذ/ز, ت/ث, ر/ز, ط/ظ). At 32 × 32 a dot is only a few pixels, so this is the hardest part of Arabic for any model at this resolution.

## How it works

**Model:** three blocks of two 3×3 convolutions and a max-pool (32 → 64 → 128 filters), then dropout, a 256-unit dense layer and softmax. That's 818k parameters, trained on CPU in about 7 minutes. Training uses light augmentation (±6% rotation, 8% shift, 10% zoom) to mimic how people's letters vary.

**Reading a notebook page** (`sheet.py`):
1. **Keep the ink, drop the ruling.** The ruled lines read around 145 grey and the ink under 60, so a fixed threshold of 80 separates them. Bits of line that survive are removed as long, flat shapes.
2. **Group each letter's pieces.** Arabic letters are often a body plus dots. Dilating tall (17 × 41 px) merges a letter with its own dots but not with its neighbours.
3. **Remove specks without removing dots.** Small flat slivers are line leftovers; small round blobs are dots and are kept. My first filter removed anything under 12 px, which deleted the dots from خ, ذ, ز, ض, غ, ف and ن.
4. **Order the letters** into rows and right-to-left, then turn each into an AHCD-style 32 × 32 tile.

**A bug worth mentioning:** my first CNN used BatchNorm and reached 93% training accuracy but 6% validation. Running the same weights in training mode and inference mode gave 75% vs 7%, which shows BatchNorm's inference path was the problem in this TensorFlow build. I removed BatchNorm instead of fighting it, and the plain network trained fine.

## How to run

```bash
cd 09-arabic-character-classifier
pip install -r requirements.txt

# read my handwriting page with the trained model (included in models/)
python read_sheet.py data/my_handwriting.jpeg --expected

# try your own handwriting in the browser: draw a letter or upload a photo
python app.py
```

To retrain from scratch, download the Arabic Handwritten Characters Dataset (AHCD) from Kaggle (search "Arabic Handwritten Characters Dataset") and put the four CSV files in `data/ahcd/`. Then:

```bash
python train.py          # kNN, HOG+SVM and the CNN; writes results/ and models/
python make_figures.py
```

## What I learned

A test-set accuracy only tells you about data that looks like the test set. The fix for my handwriting wasn't a bigger model; it was measuring what the training data actually looks like and matching it. I also learned to check the simple things first: when validation sat at chance level, comparing training-mode and inference-mode predictions on the same weights pointed straight at BatchNorm.

## Built with

Python · TensorFlow/Keras · OpenCV · scikit-learn · Gradio. CSE381 Computer Vision, MSA University.
Dataset: AHCD (El-Sawy, Loey & El-Bakry, 2017).
