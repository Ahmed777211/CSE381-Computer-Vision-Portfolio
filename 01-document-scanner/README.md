# Document & ID Scanner

The CamScanner idea: photograph a page at an angle, in bad light, on whatever table you're at, and get back a flat, even, scanner-like page, or a whole folder of them as one PDF.

![demo](assets/demo.gif)

## Result

Tested on 12 phone photos of A4 sheets on a patterned marble table, several with heavy shadows:

- **12/12 pages found** automatically, with no clicking on corners.
- **0.4 mm mean leftover distortion** (median 0.3 mm, worst 1.3 mm) after flattening, on a 210 × 297 mm page.

![before and after](assets/before_after.jpg)

### How the distortion was measured

My test sheets have four black squares printed at the corners of a 176 × 263 mm rectangle. The scanner never looks at them: it only uses the page's outline. If the flattening is right, the four squares come out as a perfect rectangle of that shape. `evaluate.py` fits the best scale and shift of the ideal rectangle to where the squares landed and reports what's left over, in millimetres.

My first version of this test compared against the squares' absolute position on the page and reported about 8 mm of error on every sheet. The page corners were visibly in the right place, so I mapped the paper's edges into the printed template's coordinates. The paper measured 230 × 326 template-mm instead of 210 × 297: **my printer had shrunk the sheet to 91%** ("fit to page"). The squares recover that scale independently, at 91.1%. Testing the rectangle's *shape* instead of its absolute position removes the printer from the measurement.

## How it works

1. **Separate paper from table.** Paper is the most uniform thing in the photo, so its colour is sampled from the middle of the image and every pixel is compared to it in Lab colour space. That alone fails in two ways: a light table is about as bright as paper, and a shadowed part of the page is darker than paper. **GrabCut**, seeded with that first guess, fixes both by learning the two colour models: shadowed paper stays grey and smooth, while the marble has texture and mixed colours.
2. **Find four corners.** Convex hull of the paper region, then a polygon fit that must end up with exactly 4 corners, then sub-pixel corner refinement. If that fails, two fallbacks run: the largest 4-sided contour on Canny edges, and Hough lines (the four outermost lines, intersected).
3. **Flatten.** A homography maps the four corners to an upright rectangle. Its proportions come from the corner distances, or are set exactly with `--a4`.
4. **Clean.** A wide morphological closing estimates the paper's brightness everywhere; dividing by it evens out shadows. `--mode bw` adds an adaptive threshold for a photocopy look.

## How to run

```bash
cd 01-document-scanner
pip install -r requirements.txt
python scan.py data --a4 --pdf scans.pdf          # every photo -> results/*_scan.png + one PDF
python scan.py data/answer_key.jpeg --mode bw     # a single page, black and white
python evaluate.py data                           # the distortion measurement above
```

## What didn't work first

- **"Paper is bright and grey."** On a light marble table, the mask flooded into the table on 10 of 12 photos.
- **Colour distance with lightness weighted down** (to ignore shadows). The table and the paper then looked alike.
- **Colour distance with lightness weighted up.** The table was excluded, but shadowed parts of the page went with it, and three pages lost a corner.
- **GrabCut on top of the colour mask.** All 12 correct, at 0.18 s per photo.

## Limitations

- A shadow with a sharp edge leaves a faint outline after cleaning, because the brightness correction assumes light changes gradually across the page.
- The page has to be the main object near the centre of the photo, since that's where the paper colour is sampled.
- No OCR: the PDF holds images, not searchable text.

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
