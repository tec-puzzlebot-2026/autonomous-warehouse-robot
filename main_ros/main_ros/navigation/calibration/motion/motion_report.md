# Motion model error margin (EKF prediction)

Robot: r_R = 0.05110 m, r_L = 0.05110 m, L = 0.1791 m (from /ws/main_ros/main_ros/navigation/calibration/motion/motion_model.yaml). Data: /ws/main_ros/main_ros/navigation/calibration/motion/sweep_20261125_182446.csv

## 1. Steady-state noise due to commanded speed

Used sections: 84, discarded: 12. Startup ruled out: ≥ 1.0 s and until the 0.5 s moving average stabilizes. Encoder frequency ≈ 86 Hz.

| type | v cmd m/s | ω cmd rad/s | sections | start s | ωR media | σ ωR | ωL media | σ ωL | v media | σ v mm/s | ω media | σ ω rad/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| straight | 0.01 | 0.00 | 3 | 9.2 | 0.30 | 0.210 | 0.30 | 0.190 | 0.015 | 7.7 | 0.001 | 0.0671 |
| straight | 0.02 | 0.00 | 4 | 13.9 | 0.40 | 0.230 | 0.40 | 0.188 | 0.020 | 8.1 | 0.002 | 0.0713 |
| straight | 0.03 | 0.00 | 1 | 13.7 | 0.46 | 0.211 | 0.50 | 0.206 | 0.025 | 7.3 | 0.013 | 0.0790 |
| straight | 0.03 | 0.00 | 4 | 13.2 | 0.63 | 0.272 | 0.61 | 0.212 | 0.032 | 9.7 | 0.005 | 0.0799 |
| straight | 0.04 | 0.00 | 3 | 13.0 | 0.69 | 0.241 | 0.70 | 0.220 | 0.035 | 8.7 | 0.003 | 0.0818 |
| straight | 0.04 | 0.00 | 4 | 14.1 | 0.80 | 0.240 | 0.79 | 0.218 | 0.041 | 8.4 | 0.004 | 0.0854 |
| straight | 0.04 | 0.00 | 4 | 11.9 | 0.90 | 0.265 | 0.89 | 0.230 | 0.046 | 10.1 | 0.002 | 0.0802 |
| straight | 0.05 | 0.00 | 4 | 13.2 | 1.03 | 0.260 | 1.01 | 0.218 | 0.052 | 9.3 | 0.008 | 0.0826 |
| straight | 0.10 | 0.00 | 4 | 1.0 | 1.98 | 0.259 | 1.98 | 0.229 | 0.101 | 9.3 | 0.001 | 0.0863 |
| straight | 0.15 | 0.00 | 4 | 1.0 | 2.97 | 0.278 | 2.97 | 0.229 | 0.152 | 9.5 | 0.002 | 0.0938 |
| straight | 0.20 | 0.00 | 4 | 1.0 | 3.96 | 0.288 | 3.97 | 0.230 | 0.202 | 9.6 | 0.003 | 0.0975 |
| straight | 0.30 | 0.00 | 4 | 1.0 | 5.94 | 0.339 | 5.95 | 0.283 | 0.304 | 11.2 | 0.004 | 0.1194 |
| straight | 0.40 | 0.00 | 4 | 1.0 | 7.93 | 0.431 | 7.92 | 0.317 | 0.405 | 14.3 | 0.003 | 0.1375 |
| turn | 0.00 | 0.30 | 3 | 14.0 | 0.57 | 0.295 | 0.53 | 0.251 | 0.001 | 10.0 | 0.318 | 0.1050 |
| turn | 0.00 | 0.35 | 3 | 14.1 | 0.63 | 0.258 | 0.65 | 0.224 | 0.001 | 8.4 | 0.365 | 0.0987 |
| turn | 0.00 | 0.40 | 4 | 14.2 | 0.74 | 0.285 | 0.73 | 0.269 | 0.000 | 9.2 | 0.420 | 0.1161 |
| turn | 0.00 | 0.45 | 3 | 14.1 | 0.82 | 0.280 | 0.84 | 0.245 | 0.001 | 8.2 | 0.474 | 0.1154 |
| turn | 0.00 | 0.50 | 4 | 13.9 | 0.96 | 0.276 | 0.91 | 0.226 | 0.001 | 7.8 | 0.534 | 0.1119 |
| turn | 0.00 | 0.55 | 2 | 13.4 | 1.06 | 0.347 | 1.01 | 0.237 | 0.001 | 9.9 | 0.588 | 0.1250 |
| turn | 0.00 | 0.60 | 3 | 12.1 | 1.09 | 0.303 | 1.09 | 0.233 | 0.000 | 9.1 | 0.622 | 0.1111 |
| turn | 0.00 | 1.00 | 3 | 13.1 | 1.80 | 0.294 | 1.81 | 0.248 | 0.000 | 8.8 | 1.031 | 0.1153 |
| turn | 0.00 | 1.40 | 4 | 1.0 | 2.53 | 0.312 | 2.54 | 0.263 | 0.000 | 10.1 | 1.446 | 0.1126 |
| turn | 0.00 | 1.70 | 4 | 1.0 | 3.08 | 0.296 | 3.08 | 0.246 | 0.000 | 9.1 | 1.756 | 0.1122 |
| turn | 0.00 | 2.00 | 4 | 1.0 | 3.62 | 0.293 | 3.62 | 0.239 | 0.000 | 9.3 | 2.068 | 0.1058 |
- discarded straight v=0.01 ω=0.00: Didn't stabilize or window < 0.5 s
- discarded straight v=0.03 ω=0.00: Didn't stabilize or window < 0.5 s
- discarded straight v=0.03 ω=0.00: Didn't stabilize or window < 0.5 s
- discarded straight v=-0.03 ω=0.00: Didn't stabilize or window < 0.5 s
- discarded straight v=0.04 ω=0.00: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=-0.30: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=-0.35: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=0.45: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=0.55: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=0.55: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=-0.60: Didn't stabilize or window < 0.5 s
- discarded turn v=0.00 ω=-1.00: Didn't stabilize or window < 0.5 s

## 2. Noise vs. velocity (slope)

| signal | σ0 (ordered) | slope k | R² |
|---|---|---|---|
| right wheel σ(|ωR|) [rad/s] | 0.2469 | 0.0187 | 0.59 |
| left wheel σ(|ωL|) [rad/s] | 0.2150 | 0.0110 | 0.56 |
| v in straight lines σ(|v|) [m/s] | 0.0081 | 0.0129 | 0.77 |
| ω in turns σ(|ω|) [rad/s] | 0.1117 | 0.0000 | 0.00 |

The EKF uses the straight-line path for each wheel: σ = σ0 + k·|ω_wheel|, Σ_w = diag(σR², σL²) y Q_k = α·J Σ_w Jᵀ con J = (r·Δt/2)·[[cosθ, cosθ], [sinθ, sinθ], [2/L, −2/L]].

## 3. Validation vs. tape (runs from runs.csv)

| run | type | e_x m | e_y m | e_θ ° | σx pred mm | σy pred mm | σθ pred ° | NEES |
|---|---|---|---|---|---|---|---|---|
| 0 | straight | +0.011 | -0.003 | +0.95 | 3.8 | 26.4 | 2.36 | 9.5 |
| 1 | straight | -0.003 | +0.037 | -0.87 | 3.3 | 22.2 | 2.13 | 6.1 |
| 2 | straight | +0.031 | +0.053 | +1.81 | 4.9 | 59.6 | 2.85 | 46.4 |
| 3 | straight | -0.011 | -0.006 | +1.43 | 4.4 | 61.3 | 2.84 | 7.2 |
| 4 | straight | +0.013 | +0.016 | +0.31 | 3.5 | 23.4 | 2.18 | 14.1 |
| 5 | straight | -0.006 | -0.014 | +1.05 | 3.4 | 22.8 | 2.15 | 4.7 |
| 6 | turn | -0.001 | +0.000 | +20.52 | 2.7 | 2.0 | 2.14 | 92.8 |
| 7 | turn | +0.001 | +0.001 | -20.73 | 2.7 | 2.1 | 2.18 | 90.9 |
| 8 | turn | +0.001 | -0.000 | +19.00 | 2.6 | 2.3 | 2.19 | 75.5 |
| 9 | turn | +0.000 | -0.002 | -19.01 | 2.9 | 2.4 | 2.40 | 63.6 |
| 10 | square_ccw | +0.083 | -0.040 | +11.40 | 59.8 | 62.6 | 5.22 | 7.4 |
| 11 | square_cw | +0.217 | +0.127 | -20.27 | 55.9 | 52.3 | 4.65 | 20.5 |
| 12 | square_ccw | +0.109 | -0.078 | +21.50 | 28.8 | 28.5 | 4.62 | 22.8 |
| 13 | square_cw | +0.102 | +0.067 | -19.52 | 23.7 | 23.0 | 3.85 | 27.2 |
| 14 | straight | +0.010 | +0.005 | +0.39 | 3.5 | 25.9 | 2.28 | 8.1 |
| 15 | straight | -0.008 | +0.024 | -1.14 | 3.9 | 24.5 | 2.53 | 5.3 |
| 16 | straight | +0.026 | -0.021 | -0.69 | 4.8 | 62.4 | 3.00 | 31.3 |
| 17 | straight | -0.007 | -0.021 | +0.58 | 6.2 | 63.4 | 3.70 | 2.2 |
| 18 | straight | +0.009 | -0.008 | -0.38 | 3.5 | 22.9 | 2.26 | 6.8 |
| 19 | straight | -0.006 | +0.001 | -0.98 | 3.6 | 23.9 | 2.20 | 3.7 |
| 20 | turn | -0.001 | +0.000 | +18.32 | 2.6 | 2.1 | 2.13 | 74.3 |
| 21 | turn | +0.001 | -0.003 | -21.10 | 2.7 | 2.0 | 2.16 | 98.0 |
| 22 | turn | -0.002 | +0.002 | +19.33 | 2.6 | 2.3 | 2.25 | 75.8 |
| 23 | turn | +0.002 | -0.001 | -20.22 | 2.9 | 2.4 | 2.37 | 74.0 |
| 24 | square_ccw | +0.208 | -0.133 | +20.51 | 59.7 | 49.4 | 4.82 | 18.2 |
| 25 | square_cw | +0.204 | +0.126 | -20.37 | 58.3 | 54.0 | 4.73 | 19.5 |
| 26 | square_ccw | +0.113 | -0.059 | +18.96 | 26.0 | 24.2 | 4.17 | 23.7 |
| 27 | square_cw | +0.117 | +0.044 | -20.70 | 24.5 | 22.8 | 3.91 | 34.4 |


Straight lines: actual distance / odometry = 1.0087 (n=12) -> suggested wheel radius 0.0515 m (actual 0.0511).
Rotations: odometry / actual rotation = 0.9484 (n=8) -> suggested distance between wheels 0.1714 m (actual 0.1791; it already includes the radius correction).

Mean NEES = 34.4(consistent ≈ 3; 29% of runs below χ²₃(95 %) = 7.82).
Suggested factor for Q: α = 11.47 (Q_k = α·J Σ_w Jᵀ). First, correct r and L if the ratios above deviate from 1 by more than 1%: the bias also inflates the NEES.

α is not yet applicable: r or L have bias > 1 %. Enter the suggested values in config/puzzlebot.yaml and re-run this analysis (there is no need to repeat the test runs: the CSV files store the raw wheel speeds).

With this model, 1 m straight to 0.15 m/s leaves σx = 2.8 mm, σy = 17.8 mm, σθ = 1.77° (odometry only, without camera corrections).

Note: section 3 is superseded by `odom_calibrate` (start pose measured, ground-truth error included). The geometry and increment-noise keys of motion_model.yaml were kept.
