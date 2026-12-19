"""python run.py clip.mp4 out_side_by_side.mp4 -> stabilised video + numbers"""
import json, sys
import cv2, numpy as np
from stabilize import apply, frame_motions, hood_line, itf, jitter, transforms

src, dst = sys.argv[1], sys.argv[2]
hood = hood_line(src)
mot, sup = frame_motions(src, hood)
traj, corr = transforms(mot)
# measure: how much shake is left when we re-run the motion estimate on the output
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS)
frames_in, frames_out = [], []
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    c = corr[i - 1] if i > 0 else (0, 0, 0, 0)
    o = apply(f, c)
    # compare only the scene part (above the hood), at half size, for the ITF numbers
    frames_in.append(cv2.resize(cv2.cvtColor(apply(f, (0, 0, 0, 0)), cv2.COLOR_BGR2GRAY)[:hood], None, fx=0.5, fy=0.5))
    frames_out.append(cv2.resize(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)[:hood], None, fx=0.5, fy=0.5))
    if dst:
        if i == 0:
            h, w = f.shape[:2]
            vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * w, h))
        both = np.hstack([apply(f, (0, 0, 0, 0)), o])
        cv2.putText(both, "original", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        cv2.putText(both, "stabilised", (w + 20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        vw.write(both)
    i += 1
cap.release(); vw.release()
# shake left in the output, measured the same way as in the input
tmp = "/tmp/_stab_out.mp4"
vw2 = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames_out[0].shape[1], frames_out[0].shape[0]), isColor=False)
for fr in frames_out:
    vw2.write(fr)
vw2.release()
mot_out, _ = frame_motions(tmp, frames_out[0].shape[0])
j_in, j_out = jitter(mot), jitter(mot_out * np.array([2, 2, 1, 1]))  # output was measured at half size
res = {"frames": i, "median_points_supporting_motion": int(np.median(sup)),
       "itf_db_before": round(itf(frames_in), 2), "itf_db_after": round(itf(frames_out), 2),
       "shake_px_before": round(j_in[0], 2), "shake_px_after": round(j_out[0], 2),
       "shake_deg_before": round(j_in[1], 3), "shake_deg_after": round(j_out[1], 3)}
print(json.dumps(res))
np.save(dst.replace(".mp4", "_traj.npy"), np.stack([traj, traj + corr]))
