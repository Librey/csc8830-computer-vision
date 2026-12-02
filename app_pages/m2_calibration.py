import pandas as pd
import streamlit as st

st.title("Module 2: camera calibration and perspective measurement")
st.write(
    "A checkerboard calibration gives the camera's focal length and distortion. A single "
    "photo, two clicks on an object edge, and a depth then give the edge's length in "
    "millimetres. This page shows the calibration and the 20-trial validation of that method."
)

st.subheader("Calibration")
st.write(
    "Calibrated on a 9 × 6 internal-corner checkerboard with 25 mm squares. The photos are "
    "1496 × 1496 pixels, the same size as the trial photos."
)
calib = pd.DataFrame(
    {
        "Parameter": ["Focal length fx", "Focal length fy", "Principal point cx", "Principal point cy",
                      "OpenCV overall RMS reprojection error"],
        "Value": ["1468.3 px", "1473.1 px", "768.3 px", "785.1 px", "see calibration output"],
    }
)
st.table(calib)

st.subheader("Validation: 20 trials")
st.write(
    "Each trial clicks the two ends of an object edge, converts the pixel length to millimetres "
    "at a depth of 609.6 mm, and compares it with a ground-truth length."
)
st.warning(
    "The depth of 609.6 mm (2 ft) was not measured directly. It was inferred from the trial "
    "data: for most trials, the ground-truth and pixel lengths agree at about 610 mm. "
    "Eight trials were clicked a second time after a first pass gave large errors."
)

summary = pd.DataFrame(
    {
        "Metric": ["Mean signed error", "Mean absolute error", "RMSE",
                   "Standard deviation of error", "Mean percentage error",
                   "Minimum / maximum absolute error"],
        "Value": ["+13.23 mm", "14.78 mm", "27.15 mm", "23.71 mm", "56.87 %",
                  "0.07 mm / 80.40 mm"],
    }
)
st.table(summary)
st.caption(
    "The percentage error is inflated by small ground-truth lengths (20 mm). "
    "The absolute errors are the more reliable measure."
)

trials = pd.DataFrame(
    [
        ("photo01", 69.9, 70, 0.1), ("photo02", 69.9, 70, 0.1), ("photo03", 31.9, 30, 1.9),
        ("photo04", 24.8, 30, 5.2), ("photo05", 50.1, 50, 0.1), ("photo06", 68.6, 50, 18.6),
        ("photo07", 36.2, 30, 6.2), ("photo08", 28.7, 30, 1.3), ("photo09", 18.8, 20, 1.2),
        ("photo10", 81.3, 20, 61.3), ("photo11", 24.9, 30, 5.1), ("photo12", 41.2, 30, 11.2),
        ("photo13", 28.0, 30, 2.0), ("photo14", 85.3, 30, 55.3), ("photo15", 19.3, 20, 0.7),
        ("photo16", 44.4, 20, 24.4), ("photo17", 21.6, 20, 1.6), ("photo18", 37.0, 20, 17.0),
        ("photo19", 32.2, 30, 2.2), ("photo20", 110.4, 30, 80.4),
    ],
    columns=["Trial", "Predicted (mm)", "Ground truth (mm)", "Absolute error (mm)"],
)
st.dataframe(trials, hide_index=True, use_container_width=True)

st.write(
    "Twelve trials agree within 7 mm. Photos 10, 14, and 20 are more than 50 mm off. They "
    "predict 81, 85, and 110 mm for objects measured at 20 to 30 mm. The clicked points most "
    "likely miss the measured edge, and these three trials were not clicked again."
)
