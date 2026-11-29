# Validation of camera–ArUco–robot calibration

Samples: 28   Dictionary: DICT_ARUCO_ORIGINAL

| ArUco | samples | side mm | center above floor mm | above base_link mm |
|---|---|---|---|---|
| 21 (mount) | 28 | 86.0 | 46 | -2 |
Mount used (base_link -> camera_link): x=0.073 y=0.000 z=0.195 m, roll=-0.90° pitch=15.09° yaw=2.93°

## 1. Real vs camera (errors = camera - real)

| # | d | y | θ° | dist | vista° | eX mm | eY mm | eθ° | eZ mm | σX mm | σθ° | amb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.30 | +0.00 | +0 | 0.30 | 46 | +2.4 | +8.9 | -1.72 | -0.7 | 0.1 | 0.06 | 37.50 |
| 1 | 0.30 | +0.00 | +0 | 0.30 | 45 | +0.2 | +6.3 | -2.32 | +1.6 | 0.2 | 0.05 | 12.58 |
| 2 | 0.40 | +0.00 | +0 | 0.38 | 34 | -1.0 | +16.8 | -2.26 | +2.5 | 1.2 | 0.41 | 5.30 |
| 3 | 0.40 | +0.00 | +0 | 0.38 | 34 | +2.3 | +17.0 | -1.98 | -1.1 | 1.4 | 0.64 | 5.85 |
| 4 | 0.50 | +0.00 | +0 | 0.47 | 27 | +5.4 | -16.1 | +0.93 | -3.8 | 0.7 | 0.23 | 12.13 |
| 5 | 0.50 | +0.00 | +0 | 0.47 | 26 | +3.5 | -10.9 | +0.91 | -2.2 | 0.3 | 0.17 | 13.03 |
| 6 | 0.60 | +0.00 | +0 | 0.56 | 21 | +0.2 | -13.4 | +1.44 | -0.5 | 0.5 | 0.21 | 4.42 |
| 7 | 0.60 | +0.00 | +0 | 0.56 | 20 | -1.0 | -35.3 | +2.59 | +2.2 | 0.6 | 0.27 | 4.31 |
| 8 | 0.70 | +0.00 | +0 | 0.65 | 13 | +7.5 | -47.8 | +3.50 | -2.9 | 1.5 | 1.10 | 2.78 |
| 9 | 0.70 | +0.00 | +0 | 0.66 | 12 | +3.8 | -29.5 | +1.96 | -0.4 | 1.3 | 0.88 | 3.12 |
| 10 | 0.80 | +0.00 | +0 | 0.73 | 14 | +28.7 | -45.8 | +3.02 | -27.2 | 2.0 | 0.89 | 1.41 ⚠ |
| 11 | 0.80 | +0.00 | +0 | 0.72 | 18 | +34.9 | -97.7 | +7.11 | -29.1 | 2.8 | 1.17 | 1.59 |
| 12 | 0.90 | +0.00 | +0 | 0.85 | 14 | +9.5 | +106.8 | -7.28 | -3.0 | 2.7 | 1.20 | 1.62 |
| 13 | 0.90 | +0.00 | +0 | 0.85 | 17 | +22.3 | +1.7 | -0.18 | -2.2 | 54.8 | 9.99 | 1.01 ⚠ |
| 14 | 1.00 | +0.00 | +0 | 0.94 | 15 | +12.1 | +124.8 | -7.72 | -3.7 | 2.3 | 0.64 | 2.22 |
| 15 | 1.00 | +0.00 | +0 | 0.96 | 12 | +0.4 | +128.0 | -7.74 | +8.9 | 3.7 | 0.93 | 1.65 |
| 16 | 1.10 | +0.00 | +0 | 1.07 | 15 | -7.5 | +76.2 | -5.17 | +20.9 | 32.7 | 11.18 | 1.00 ⚠ |
| 17 | 1.10 | +0.00 | +0 | 1.08 | 15 | +41.1 | -268.0 | +13.72 | +35.4 | 8.2 | 0.68 | 1.14 ⚠ |
| 18 | 0.50 | -0.25 | +27 | 0.51 | 37 | +26.5 | -14.8 | +4.70 | -18.0 | 24.7 | 2.28 | 1.90 |
| 19 | 0.70 | -0.35 | +27 | 0.70 | 35 | +41.2 | -5.1 | +3.22 | -33.7 | 2.6 | 0.21 | 2.75 |
| 20 | 0.90 | -0.45 | +27 | 0.97 | 29 | -13.9 | -14.7 | +1.00 | +18.7 | 2.8 | 0.19 | 2.83 |
| 21 | 0.50 | -0.50 | +45 | 0.64 | 50 | +21.6 | +19.9 | -0.49 | -27.4 | 1.7 | 0.11 | 5.25 |
| 22 | 0.70 | +0.70 | -45 | 0.93 | 51 | +44.1 | +23.2 | +0.29 | -16.9 | 2.2 | 0.16 | 7.99 |
| 23 | 0.90 | +0.90 | -45 | 1.29 | 48 | -26.7 | +80.6 | -0.98 | +74.6 | 26.9 | 1.15 | 1.53 |
| 24 | 0.50 | +0.00 | +20 | 0.49 | 24 | -11.3 | +43.3 | -3.87 | +10.5 | 0.4 | 0.67 | 4.96 |
| 25 | 0.50 | +0.00 | -20 | 0.47 | 27 | +9.5 | -56.5 | +6.10 | -5.8 | 1.5 | 0.48 | 10.73 |
| 26 | 0.90 | +0.00 | +20 | 0.85 | 15 | +11.1 | +107.7 | -7.61 | +1.7 | 21.6 | 4.19 | 1.01 ⚠ |
| 27 | 0.90 | +0.00 | -20 | 0.86 | 18 | +14.1 | -178.6 | +10.56 | +0.8 | 2.9 | 0.78 | 1.48 ⚠ |

## 2. Scale (intrinsic parameters and ArUco size)

**ArUco 21** (28 samples)

camera_distance = 1.0335 · real_distance -0.0245 m
- Scale +3.4 %: if it comes from the ArUco size, the real side would be ~0.0832 m (configured 0.0860 m). If the size is measured correctly, check fx/fy.
- Offset -24.5 mm: error in the x position of the camera (mounting) or in the reference of the tape.
- Mean bias: range +0.3 mm, bearing +0.03°


## 3. Error Margin of the Calibration (AX = XB, as RAS / MoveIt)

Only samples of ArUco 21 (one fixed marker is the condition of AX = XB).

Metric of moveit_calibration (getReprojectionError): RMS of the angle and the translation between AX and XB in pairs of consecutive samples.

- Mount measured, all samples (28): 9.53° / 143.0 mm
- Mount measured, reliable samples (21; dist ≤ 1.00 m, no ambiguity): 6.44° / 79.4 mm

The difference between both lines is the effect of the noisy orientation of the distant/ambiguous ArUco: AX = XB depends on it through B.

| mount camera_link | x mm | y mm | z mm | roll° | pitch° | yaw° | margin AX=XB (confiables) |
|---|---|---|---|---|---|---|---|
| measured (tape measure) | 72.7 | 0.2 | 195.0 | -0.90 | 15.09 | 2.93 | 6.44° / 79.4 mm |
| AX=XB plane (reliable, z fixed) | 75.9 | -41.0 | 195.0 | -0.40 | 18.70 | 6.77 | 6.39° / 77.5 mm |
| Position of the ArUco (all) | 72.7 | 0.2 | 195.0 | -0.90 | 15.09 | 2.93 | 6.44° / 79.4 mm |

In the plane, AX = XB cannot observe z (the measurement is left). The estimation by positions uses the known height of the ArUco and only the position of the PnP, the part precise of the measurement: it is the recommended for correcting the config.

## 4. Error against distance and angle

| real d | n | RMS eX mm | RMS eY mm | RMS eθ° | RMS eZ mm | jitter X mm |
|---|---|---|---|---|---|---|
| 0.30 | 2 | 1.7 | 7.7 | 2.04 | 1.2 | 0.13 |
| 0.40 | 2 | 1.8 | 16.9 | 2.13 | 1.9 | 1.31 |
| 0.50 | 6 | 15.4 | 31.8 | 3.56 | 14.4 | 10.12 |
| 0.60 | 2 | 0.7 | 26.7 | 2.10 | 1.6 | 0.57 |
| 0.70 | 4 | 30.5 | 30.5 | 2.58 | 18.9 | 1.97 |
| 0.80 | 2 | 32.0 | 76.3 | 5.46 | 28.1 | 2.44 |
| 0.90 | 6 | 17.4 | 101.3 | 6.12 | 31.4 | 26.51 |
| 1.00 | 2 | 8.5 | 126.4 | 7.73 | 6.8 | 3.04 |
| 1.10 | 2 | 29.6 | 197.0 | 10.36 | 29.1 | 23.85 |

| view angle | n | RMS eX mm | RMS eθ° | jitter θ° |
|---|---|---|---|---|
| 0–15° | 9 | 18.3 | 7.23 | 4.06 |
| 15–30° | 10 | 15.4 | 4.75 | 3.20 |
| 30–45° | 5 | 22.0 | 3.06 | 1.08 |
| 45–60° | 4 | 28.0 | 1.03 | 0.58 |

## 5. Error Model for the Kalman Filter

sigma(r, angle) = (c0 + c2·r²)·f(angle), adjusted with samples of angle ≤ 20°; x, y, θ without ambiguous samples (6 of 28 are).

| axis | bias | c0 | c2 | sigma at 0.5 m | sigma at 1.0 m | sigma at 1.5 m |
|---|---|---|---|---|---|---|
| x [mm] | +11.37 | 11.46 | 0.00 | 11.46 | 11.46 | 11.46 |
| y [mm] | +30.78 | 73.89 | 25.38 | 80.23 | 99.27 | 130.99 |
| yaw [°] | -1.69 | 5.16 | 1.25 | 5.47 | 6.41 | 7.97 |
| range [mm] | -0.41 | 0.00 | 15.79 | 3.95 | 15.79 | 35.53 |
| bearing [°] | +0.51 | 0.05 | 0.21 | 0.10 | 0.26 | 0.52 |

Valid up to 1.29 m and 51° of view angle; θ of the ArUco ignored if ambiguity < 1.5.

The robot pose obtained from a single ArUco (x, y, θ) inherits the error of marker orientation; (distance, bearing) is 6 times more precise at 1 m.For the EKF use distance and bearing to the ArUco (known position in the map) as measurement, and θ of the ArUco only close and unambiguous.

The bias of distance or bearing exceeds 2σ: correct the mounting or size of the ArUco (sections 2 and 3) and repeat the analysis; the Kalman filter assumes a zero-mean error.

### Odometry or perception? Camera weight K = P/(P+R)

Odometry: /home/puzzlebot/te3003b_ws/src/autonomous-warehouse-robot/main_ros/main_ros/navigation/calibration/motion/motion_model.yaml, straight-line travel at 0.15 m/s (σ of position = worst axis).
Distance–bearing measurement, ArUco in front; sigma of position = max(sigma_distance, r·sigma_heading). Columns: meters traveled since the last correction.

| dist ArUco | sigma pos | 0.25 m | 0.50 m | 1.00 m | 2.00 m | 4.00 m |
|---|---|---|---|---|---|---|
| 0.2 m | 1.0 mm | 0.91 | 0.97 | 1.00 | 1.00 | 1.00 |
| 0.4 m | 2.5 mm | 0.62 | 0.83 | 0.97 | 1.00 | 1.00 |
| 0.6 m | 5.7 mm | 0.25 | 0.49 | 0.88 | 0.98 | 1.00 |
| 0.8 m | 10.1 mm | 0.09 | 0.23 | 0.71 | 0.95 | 0.99 |
| 1.0 m | 15.8 mm | 0.04 | 0.11 | 0.50 | 0.89 | 0.98 |

Reading: > 0.5 the correction is more based on the camera; < 0.5, on the odometry. With large viewing angles the sigma grows by f(angle) and the weight decreases.
