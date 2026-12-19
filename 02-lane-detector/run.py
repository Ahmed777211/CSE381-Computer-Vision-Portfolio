"""Process a clip: two passes. Pass 1 learns the car's usual position in the lane,
pass 2 writes the annotated video and the statistics.

    python run.py data/clip1.mp4 --out results/clip1_lanes.mp4
"""
import argparse, json
import cv2
import numpy as np
from lanes import Tracker, calibrate, draw, offset, pick_boundaries, segments


def track(path, cal, writer=None, baseline=None, keep=None):
    roi, _ = cal.roi_mask()
    cap = cv2.VideoCapture(path)
    tr, mem, offs, kept, i = Tracker(cal), [], [], {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        L, R = tr.step(*pick_boundaries(segments(f, roi, mem)[0], cal))
        o = offset(cal, L, R)
        offs.append(np.nan if o is None else o)
        if writer is not None or (keep and i in keep):
            vis = draw(f, cal, L, R, tr.inferred, baseline)
            if writer is not None:
                writer.write(vis)
            if keep and i in keep:
                kept[i] = vis
        i += 1
    cap.release()
    return tr, np.array(offs), kept


def stats(tr, offs, baseline):
    h = tr.history
    seen_any = np.mean([a[0] or a[1] for a in h])
    present = np.mean([a[2] is not None and a[3] is not None for a in h])
    xs = np.array([np.nan if a[3] is None else a[3] for a in h])
    jitter = np.nanmedian(np.abs(np.diff(xs)))
    drift = np.nanmean(np.abs(offs - baseline) > 0.2)
    return {"frames": len(h), "a_boundary_seen": round(float(seen_any), 3),
            "lane_drawn": round(float(present), 3), "inferred_side": round(float(np.mean([bool(a[4]) for a in h])), 3),
            "jitter_px_per_frame": round(float(jitter), 2), "drift_warning_share": round(float(drift), 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--out")
    args = ap.parse_args()
    cal = calibrate(args.clip)
    _, offs, _ = track(args.clip, cal)
    baseline = float(np.nanmedian(offs))
    cal = calibrate(args.clip)            # fresh calibration for pass 2 (pass 1 adapted the VP)
    writer = None
    if args.out:
        cap = cv2.VideoCapture(args.clip)
        fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cal.w, cal.h))
    tr, offs, _ = track(args.clip, cal, writer, baseline)
    if writer:
        writer.release()
    s = stats(tr, offs, baseline)
    s["baseline_offset"] = round(baseline, 3)
    print(json.dumps(s))
