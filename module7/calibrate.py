import os
import re

import cv2
import numpy as np
from scipy.optimize import least_squares

CHECKERBOARD = (9, 6)
SQUARE_MM = 23.0
LEFT_DIR = "left"
RIGHT_DIR = "right"
OUTPUT_FILE = "stereo_calibration.npz"
EXTS = (".jpg", ".jpeg", ".png")
OUTLIER_MM = 15.0
ANGLE_DEG = 1.0

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_MM

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def photo_number(filename):
    m = re.search(r"(\d+)", os.path.splitext(filename)[0])
    return int(m.group(1)) if m else None


def index_folder(folder):
    result = {}
    for f in os.listdir(folder):
        if f.lower().endswith(EXTS):
            n = photo_number(f)
            if n is not None:
                result[n] = os.path.join(folder, f)
    return result


left_map = index_folder(LEFT_DIR)
right_map = index_folder(RIGHT_DIR)

obj_pts, left_pts, right_pts = [], [], []
img_size = None

for n in sorted(left_map):
    if n not in right_map:
        print(f"No right photo numbered {n}, skipping")
        continue

    gl = cv2.imread(left_map[n], cv2.IMREAD_GRAYSCALE)
    gr = cv2.imread(right_map[n], cv2.IMREAD_GRAYSCALE)
    if gl is None or gr is None:
        print(f"Could not read pair {n}, skipping")
        continue

    if gl.shape != gr.shape:
        ratio_l = gl.shape[1] / gl.shape[0]
        ratio_r = gr.shape[1] / gr.shape[0]
        if ratio_l > ratio_r:
            new_w = int(round(gl.shape[0] * ratio_r))
            x0 = (gl.shape[1] - new_w) // 2
            gl = gl[:, x0:x0 + new_w]
        elif ratio_r > ratio_l:
            new_w = int(round(gr.shape[0] * ratio_l))
            x0 = (gr.shape[1] - new_w) // 2
            gr = gr[:, x0:x0 + new_w]
        w = min(gl.shape[1], gr.shape[1])
        h = int(round(w / (gl.shape[1] / gl.shape[0])))
        gl = cv2.resize(gl, (w, h), interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, (w, h), interpolation=cv2.INTER_AREA)

    img_size = gl.shape[::-1]
    found_l, corners_l = cv2.findChessboardCorners(gl, CHECKERBOARD)
    found_r, corners_r = cv2.findChessboardCorners(gr, CHECKERBOARD)

    if found_l and found_r:
        corners_l = cv2.cornerSubPix(gl, corners_l, (11, 11), (-1, -1), criteria)
        corners_r = cv2.cornerSubPix(gr, corners_r, (11, 11), (-1, -1), criteria)
        obj_pts.append(objp)
        left_pts.append(corners_l)
        right_pts.append(corners_r)
        print(f"OK: pair {n}")
    else:
        print(f"Board not found in both photos of pair {n}")

print(f"\nUsable pairs: {len(obj_pts)}")
if len(obj_pts) < 10:
    raise SystemExit("Need at least 10 usable pairs. Check the output above for the bad ones.")

rms_l, K_l, d_l, _, _ = cv2.calibrateCamera(obj_pts, left_pts, img_size, None, None)
rms_r, K_r, d_r, _, _ = cv2.calibrateCamera(obj_pts, right_pts, img_size, None, None)

rel_R, rel_T, poses_l = [], [], []
for op, lp, rp in zip(obj_pts, left_pts, right_pts):
    _, rl, tl = cv2.solvePnP(op, lp, K_l, d_l)
    _, rr, tr = cv2.solvePnP(op, rp, K_r, d_r)
    Rl, _ = cv2.Rodrigues(rl)
    Rr, _ = cv2.Rodrigues(rr)
    Rrel = Rr @ Rl.T
    Trel = (tr - Rrel @ tl).ravel()
    rel_R.append(Rrel)
    rel_T.append(Trel)
    poses_l.append((Rl, tl))

rel_T = np.array(rel_T)
norms = np.linalg.norm(rel_T, axis=1)
median_mm = float(np.median(norms))

M_all = np.mean(rel_R, axis=0)
U_a, _, Vt_a = np.linalg.svd(M_all)
R_ref = U_a @ Vt_a
if np.linalg.det(R_ref) < 0:
    U_a[:, -1] *= -1
    R_ref = U_a @ Vt_a
angles = np.array([np.degrees(np.linalg.norm(cv2.Rodrigues(R_ref.T @ Ri)[0])) for Ri in rel_R])

keep = (np.abs(norms - median_mm) < OUTLIER_MM) & (angles < ANGLE_DEG)
kept_idx = [i for i in range(len(obj_pts)) if keep[i]]

print("\n--- Per-pair checks ---")
for i in range(len(norms)):
    flag = "" if keep[i] else "  <- excluded"
    print(f"Pair {i + 1}: baseline {norms[i]:.1f} mm, rotation off {angles[i]:.2f} deg{flag}")
print(f"Kept {len(kept_idx)} of {len(obj_pts)} pairs")

if len(kept_idx) < 5:
    raise SystemExit("Too few pairs passed the checks. Send me this output.")

T0 = rel_T[keep].mean(axis=0).reshape(3, 1)
M = np.mean([rel_R[i] for i in kept_idx], axis=0)
U, _, Vt = np.linalg.svd(M)
R0 = U @ Vt
if np.linalg.det(R0) < 0:
    U[:, -1] *= -1
    R0 = U @ Vt
rv0, _ = cv2.Rodrigues(R0)
p0 = np.concatenate([rv0.ravel(), T0.ravel()])


def residuals(p):
    Rm, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    t = p[3:6].reshape(3, 1)
    res = []
    for i in kept_idx:
        Rl, tl = poses_l[i]
        rvec_r, _ = cv2.Rodrigues(Rm @ Rl)
        tr = Rm @ tl + t
        proj, _ = cv2.projectPoints(obj_pts[i], rvec_r, tr, K_r, d_r)
        res.append((proj.reshape(-1, 2) - right_pts[i].reshape(-1, 2)).ravel())
    return np.concatenate(res)


init_err = np.sqrt(np.mean(residuals(p0) ** 2))
sol = least_squares(residuals, p0, method="lm")
R, _ = cv2.Rodrigues(sol.x[:3].reshape(3, 1))
T = sol.x[3:6].reshape(3, 1)
refined_err = np.sqrt(np.mean(sol.fun ** 2))
baseline_mm = float(np.linalg.norm(T))

np.savez(
    OUTPUT_FILE,
    K_l=K_l, d_l=d_l, K_r=K_r, d_r=d_r,
    R=R, T=T, img_size=np.array(img_size),
)

print("\n--- Results ---")
print(f"Image size: {img_size[0]} x {img_size[1]} px")
print(f"Left camera reprojection error:  {rms_l:.3f} px")
print(f"Right camera reprojection error: {rms_r:.3f} px")
print(f"Stereo error before refinement:  {init_err:.3f} px")
print(f"Stereo error after refinement:   {refined_err:.3f} px")
print(f"Baseline (distance between lenses): {baseline_mm:.1f} mm")
print(f"Saved to {OUTPUT_FILE}")