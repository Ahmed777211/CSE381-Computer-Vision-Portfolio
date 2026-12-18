# Bubble-Sheet Exam Grader

Point a phone at a filled multiple-choice answer sheet and get the score back, with every answer checked and anything doubtful flagged for a human. No scanner, no special paper: a normal A4 printout photographed at an angle on a desk, shadows and all.

![demo](assets/demo.gif)

## Result

On 11 real phone photos of filled sheets (220 answers), the grader read **220/220 answers correctly, got all 11 scores exactly right, and caught all 7 problem cases** (2 double marks, 3 blanks, 2 half-filled bubbles). It got the same 100% on 11 extra synthetic sheets with heavier artificial shadows.

| Sheet | Score | Flagged for review |
|---|---|---|
| sheet_01 | 20/20 | - |
| sheet_02 | 18/20 | - |
| sheet_03 | 17/20 | - |
| sheet_04 | 15/20 | - |
| sheet_05 | 14/20 | - |
| sheet_06 | 12/20 | - |
| sheet_07 | 10/20 | - |
| sheet_08 | 7/20 | - |
| sheet_09 | 14/20 | Q7 double mark, Q14 blank |
| sheet_10 | 15/20 | Q3 half filled, Q18 double mark |
| sheet_11 | 15/20 | Q5 blank, Q11 blank, Q16 half filled |

It also produces an item analysis: the share of students who got each question right (the "facility"). Here Q11 was the hardest at 45%. A very low facility is worth a second look, because it can also mean the key is wrong.

## How it works

1. **Find the four corner markers.** The photo is divided by a smoothed background estimate so shadows don't look like ink. Dark, convex, four-sided blobs become candidates. Filled bubbles can sneak in as candidates too, so every set of four is checked by flattening the photo with it and correlating the result against the blank template. Only the real markers line the whole page up.
2. **Flatten the page.** A homography maps the four markers to their known positions on A4, which undoes the camera angle.
3. **Remove the lighting.** A wide morphological closing estimates the paper's brightness everywhere; dividing by it removes shadows and gradients.
4. **Read every bubble.** For each of the 80 bubbles, measure the fraction of its inner disc that is ink. The printed outline is left out of the disc, so empty bubbles read near 0.1 and filled ones near 1.0.
5. **Decide.** Over 0.75 counts as filled and 0.35 to 0.75 counts as a partial mark. One filled bubble is an answer. Two or more filled, a partial mark, or nothing at all gets flagged instead of silently guessed. A half-filled bubble costs a student the mark until a person looks at it, which is fairer than the grader guessing.

The answer key is just another sheet filled with the right answers, so making a new quiz means filling one sheet.

## How to run

```bash
cd 05-bubble-sheet-grader
pip install -r requirements.txt
python grade.py data/real --evaluate
```

This prints each score and the item analysis, and writes `results/scores.csv`, `results/item_analysis.csv` and an annotated image per sheet into `results/annotated/` (green = correct, red = wrong with the right answer circled, orange = needs review).

To grade your own quiz: print `assets/answer_sheet_template.pdf`, fill one copy as the key, photograph everything into one folder with the key named `answer_key.jpeg`, and run `python grade.py <folder>`.

## Data

- `data/real/`: my phone photos. The answer key plus 11 sheets I filled myself to a planned pattern, so `ground_truth.csv` records exactly what's on each one.
- `data/synthetic/`: 11 computer-generated sheets (`tools/make_synthetic_sheets.py`) with random perspective, desk textures and heavy fake shadows. I used them as a stress test while building the grader. They're clearly not real photos and the headline result above is from the real set.

## What I learned

My first version picked the four darkest square blobs as markers and failed on 3 of 12 photos. Filled bubbles also look like dark blobs, and a marker seen at a steep angle stops looking square. Checking each candidate set against the actual template, instead of tuning shape thresholds further, is what made it reliable. Setting the fill thresholds from measured values (empty at most 0.20, half-filled about 0.54, filled about 1.0) instead of guessing them gave wide safety margins on both sides.

## Files

| File | What it is |
|---|---|
| `grader.py` | The pipeline: marker detection, rectification, bubble reading, decisions, annotation |
| `grade.py` | Command-line tool: grades a folder, writes the CSVs, optionally evaluates against ground truth |
| `template.png` | The blank sheet at 150 dpi, used to verify marker choices |
| `assets/answer_sheet_template.pdf` | The printable sheet |
| `tools/` | Scripts that regenerate the template PDF, the synthetic set and the demo GIF |

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
