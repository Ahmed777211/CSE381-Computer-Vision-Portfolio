"""Grade a folder of photographed answer sheets.

    python grade.py data/real                    # key = data/real/answer_key.jpeg
    python grade.py data/real --key answer_key.jpeg --out results
    python grade.py data/real --evaluate         # also compare with ground_truth.csv

Writes, into --out:
    scores.csv           one row per sheet: score, per-question answers, review flags
    item_analysis.csv    per question: facility (share of students who got it right)
    annotated/<sheet>    the rectified sheet with green/red/orange marks
"""
import argparse
import csv
from pathlib import Path

import cv2

from grader import N_QUESTIONS, annotate, grade


def read_key(path):
    """The key is just another sheet, filled with the right answers."""
    res = grade(cv2.imread(str(path)), ["?"] * N_QUESTIONS)
    bad = [f"Q{i + 1}" for i, a in enumerate(res.answers) if len(a) != 1]
    if bad:
        raise SystemExit(f"The answer key has unclear questions: {', '.join(bad)}")
    return res.answers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--key", default="answer_key.jpeg", help="answer key photo inside the folder")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--evaluate", action="store_true", help="compare against ground_truth.csv in the folder")
    args = ap.parse_args()

    key = read_key(args.folder / args.key)
    print("Answer key:", " ".join(f"{i + 1}{a}" for i, a in enumerate(key)))
    (args.out / "annotated").mkdir(parents=True, exist_ok=True)

    sheets = sorted(p for p in args.folder.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.name != args.key)
    results = {}
    for p in sheets:
        try:
            res = grade(cv2.imread(str(p)), key)
        except RuntimeError as e:
            print(f"{p.name:18} could not be graded: {e}")
            continue
        results[p.name] = res
        cv2.imwrite(str(args.out / "annotated" / p.name), annotate(res, key))
        flags = ", ".join(res.flags) or "-"
        print(f"{p.name:18} {res.score:2}/{N_QUESTIONS}   review: {flags}")

    with open(args.out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "score", "review_flags"] + [f"Q{q}" for q in range(1, N_QUESTIONS + 1)])
        for name, r in results.items():
            w.writerow([name, r.score, ";".join(r.flags)] + r.answers)

    # Item analysis: facility = proportion of students answering correctly.
    # Very low facility can mean a hard question, or a wrong key.
    with open(args.out / "item_analysis.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "key", "facility", "flagged_for_review"])
        print("\nItem analysis (facility = share correct):")
        for q in range(N_QUESTIONS):
            right = sum(r.answers[q] == key[q] for r in results.values())
            flagged = sum(len(r.answers[q]) > 1 for r in results.values())
            fac = right / max(1, len(results))
            w.writerow([q + 1, key[q], f"{fac:.2f}", flagged])
            note = "  <- hardest" if fac < 0.5 else ""
            print(f"  Q{q + 1:<2} key {key[q]}  {fac:4.0%} {'#' * round(fac * 20)}{note}")

    if args.evaluate:
        gt_path = args.folder / "ground_truth.csv"
        gt = {row["file"]: row for row in csv.DictReader(open(gt_path))}
        q_ok = q_all = s_ok = flag_hit = flag_all = 0
        for name, r in results.items():
            truth = [gt[name][f"Q{q}"] for q in range(1, N_QUESTIONS + 1)]
            q_ok += sum(t == a for t, a in zip(truth, r.answers))
            q_all += N_QUESTIONS
            s_ok += r.score == int(gt[name]["score_out_of_20"])
            for t, a in zip(truth, r.answers):
                if len(t) > 1:  # a problem case: BLANK / MULTI / PARTIAL
                    flag_all += 1
                    flag_hit += t == a
        print(f"\nEvaluation against {gt_path}:")
        print(f"  questions read correctly : {q_ok}/{q_all} ({q_ok / q_all:.1%})")
        print(f"  sheets with exact score  : {s_ok}/{len(results)}")
        print(f"  problem cases caught     : {flag_hit}/{flag_all} (blank, double mark, partial fill)")


if __name__ == "__main__":
    main()
