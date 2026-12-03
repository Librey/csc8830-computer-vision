import sys
import cv2
import numpy as np

CALIB = "stereo_calibration.npz"
DISPLAY_H = 1000
REAL_LENGTH_MM = 162.0
REAL_WIDTH_MM = 82.0


def fit_to(img, size):
    w_t, h_t = size
    h, w = img.shape[:2]
    if (w, h) == (w_t, h_t):
        return img
    target = w_t / h_t
    if w / h > target:
        new_w = int(round(h * target))
        x0 = (w - new_w) // 2
        img = img[:, x0:x0 + new_w]
    elif w / h < target:
        new_h = int(round(w / target))
        y0 = (h - new_h) // 2
        img = img[y0:y0 + new_h, :]
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def click_points(img, title):
    h, w = img.shape[:2]
    scale = DISPLAY_H / h
    disp = cv2.resize(img, (int(w * scale), DISPLAY_H))
    pts = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))
            cv2.circle(disp, (x, y), 8, (0, 0, 255), -1)
            cv2.imshow(title, disp)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_click)
    cv2.imshow(title, disp)
    while len(pts) < 4:
        if cv2.waitKey(20) == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled")
    cv2.destroyWindow(title)
    return np.array(pts, dtype=np.float64)


if len(sys.argv) != 3:
    raise SystemExit("Usage: python measure_object.py obj_left.jpg obj_right.jpg")

c = np.load(CALIB)
K_l, d_l, K_r, d_r = c["K_l"], c["d_l"], c["K_r"], c["d_r"]
R, T = c["R"], c["T"]
img_size = tuple(int(v) for v in c["img_size"])

L = cv2.imread(sys.argv[1])
Rt = cv2.imread(sys.argv[2])
if L is None or Rt is None:
    raise SystemExit("Could not read one of the photos")

L = fit_to(L, img_size)
Rt = fit_to(Rt, img_size)

print("LEFT photo: click the box's top face corners in this order: top-left, top-right, bottom-right, bottom-left")
pl = click_points(L, "LEFT")
print("RIGHT photo: click the same four corners in the same order")
pr = click_points(Rt, "RIGHT")
cv2.destroyAllWindows()

ul = cv2.undistortPoints(pl.reshape(-1, 1, 2), K_l, d_l, P=K_l).reshape(-1, 2).T
ur = cv2.undistortPoints(pr.reshape(-1, 1, 2), K_r, d_r, P=K_r).reshape(-1, 2).T

P_l = K_l @ np.hstack([np.eye(3), np.zeros((3, 1))])
P_r = K_r @ np.hstack([R, T])
X = cv2.triangulatePoints(P_l, P_r, ul, ur)
X = (X[:3] / X[3]).T

for name, p in zip(["TL", "TR", "BR", "BL"], X):
    print(f"{name}: x={p[0]:.0f}  y={p[1]:.0f}  z={p[2]:.0f} mm")

d01 = np.linalg.norm(X[0] - X[1])
d12 = np.linalg.norm(X[1] - X[2])
d23 = np.linalg.norm(X[2] - X[3])
d30 = np.linalg.norm(X[3] - X[0])
length = (d01 + d23) / 2
width = (d12 + d30) / 2

print("\n--- Edges (mm) ---")
print(f"Top edge:    {d01:.1f}")
print(f"Right edge:  {d12:.1f}")
print(f"Bottom edge: {d23:.1f}")
print(f"Left edge:   {d30:.1f}")
print(f"\nMeasured length: {length:.1f} mm (real {REAL_LENGTH_MM} mm)")
print(f"Measured width:  {width:.1f} mm (real {REAL_WIDTH_MM} mm)")
print(f"Distance from left camera: {X[:, 2].mean():.1f} mm")