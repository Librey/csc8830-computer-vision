"""
CSc 8830 - Assignment 7 - Stereo calibration from checkerboard pairs.

HOW TO RUN
    python stereo_calibrate.py --left_dir left --right_dir right \
        --cols 9 --rows 6 --square_size 23.0 --out stereo_calib.npz
Photos: same checkerboard, both cameras fired at the same instant (rigidly mounted side by side),
15-25 pairs, board at different tilts/distances. File names must match in both folders
(left/01.jpg <-> right/01.jpg). Units of --square_size (mm) become the units of T and of all sizes.
Output npz: K1,D1,K2,D2,R,T,E,F, rms (stereo reprojection error, px).
"""
import argparse, glob, os
import cv2, numpy as np

def stereo_calibrate(left_dir, right_dir, cols, rows, square):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    op, pl, pr, size = [], [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    for fl in sorted(glob.glob(os.path.join(left_dir, "*"))):
        fr = os.path.join(right_dir, os.path.basename(fl))
        a, b = cv2.imread(fl, 0), cv2.imread(fr, 0)
        if a is None or b is None:
            continue
        size = a.shape[::-1]
        ok1, c1 = cv2.findChessboardCorners(a, (cols, rows)); ok2, c2 = cv2.findChessboardCorners(b, (cols, rows))
        if not (ok1 and ok2):
            print("skip", os.path.basename(fl)); continue
        pl.append(cv2.cornerSubPix(a, c1, (11, 11), (-1, -1), crit)); pr.append(cv2.cornerSubPix(b, c2, (11, 11), (-1, -1), crit)); op.append(objp)
    if len(op) < 8:
        raise RuntimeError(f"only {len(op)} usable pairs (need >= 8, ideally 15+)")
    _, K1, D1, _, _ = cv2.calibrateCamera(op, pl, size, None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(op, pr, size, None, None)
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(op, pl, pr, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    print(f"{len(op)} pairs, stereo RMS reprojection error {rms:.3f} px, baseline {np.linalg.norm(T):.1f}")
    return dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, rms=rms)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--left_dir", required=True); ap.add_argument("--right_dir", required=True)
    ap.add_argument("--cols", type=int, default=9); ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square_size", type=float, default=23.0); ap.add_argument("--out", default="stereo_calib.npz")
    a = ap.parse_args()
    np.savez(a.out, **stereo_calibrate(a.left_dir, a.right_dir, a.cols, a.rows, a.square_size))