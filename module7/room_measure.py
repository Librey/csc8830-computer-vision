import sys
import cv2
import numpy as np

CALIB = "stereo_calibration.npz"
VIDEO_L = "room_left.mp4"
VIDEO_R = "room_right.mp4"
VID_W, VID_H = 1920, 1080
OLD_W, OLD_H = 3000, 4000
DISPLAY_H = 900

T_SEC = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0


def grab(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame at {t}s from {path}")
    return frame


def video_K(K_old):
    s = VID_W / OLD_H
    crop0 = (OLD_W - VID_H / s) / 2
    fx, fy = K_old[0, 0], K_old[1, 1]
    cx, cy = K_old[0, 2], K_old[1, 2]
    return np.array([
        [s * fy, 0, s * cy],
        [0, s * fx, s * (cx - crop0)],
        [0, 0, 1.0],
    ])


def click_points(img, title, n):
    h, w = img.shape[:2]
    scale = DISPLAY_H / h
    disp = cv2.resize(img, (int(w * scale), DISPLAY_H))
    pts = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x / scale, y / scale))
            cv2.circle(disp, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow(title, disp)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_click)
    cv2.imshow(title, disp)
    while len(pts) < n:
        if cv2.waitKey(20) == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled")
    cv2.destroyWindow(title)
    return np.array(pts, dtype=np.float64)


c = np.load(CALIB)
K_l = video_K(c["K_l"])
K_r = video_K(c["K_r"])
d_l, d_r = c["d_l"], c["d_r"]
R, T = c["R"], c["T"]

frame_l = grab(VIDEO_L, T_SEC)
frame_r = grab(VIDEO_R, T_SEC)

print("LEFT frame: click 5 points in this order:")
print("  1-4: floor corners around the room, in order")
print("  5: the ceiling corner directly above floor corner 1")
pl = click_points(frame_l, "LEFT", 5)
print("RIGHT frame: click the same 5 points in the same order")
pr = click_points(frame_r, "RIGHT", 5)
cv2.destroyAllWindows()

ul = cv2.undistortPoints(pl.reshape(-1, 1, 2), K_l, d_l, P=K_l).reshape(-1, 2).T
ur = cv2.undistortPoints(pr.reshape(-1, 1, 2), K_r, d_r, P=K_r).reshape(-1, 2).T

P_l = K_l @ np.hstack([np.eye(3), np.zeros((3, 1))])
P_r = K_r @ np.hstack([R, T])
X = cv2.triangulatePoints(P_l, P_r, ul, ur)
X = (X[:3] / X[3]).T

for name, p in zip(["F1", "F2", "F3", "F4", "C1"], X):
    print(f"{name}: x={p[0]:.0f}  y={p[1]:.0f}  z={p[2]:.0f} mm")

width = np.linalg.norm(X[0] - X[1])
length = np.linalg.norm(X[1] - X[2])
height = np.linalg.norm(X[0] - X[4])

print(f"\nWidth  (F1-F2): {width:.0f} mm")
print(f"Length (F2-F3): {length:.0f} mm")
print(f"Height (F1-C1): {height:.0f} mm")
print("Approximate: the calibration was scaled from portrait photos to 1920x1080 video.")