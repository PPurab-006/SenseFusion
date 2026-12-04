# SenseFusion — Gazebo Jetty (`DRONE_GAZEBO`) Held-Out Evaluation Report

- **Domain & Platform:** `DRONE_GAZEBO` (`3300` frames @ `10 Hz` collected in Gazebo Jetty `10.5.0` + ROS 2 Lyrical using an `x500` visual rig under a **kinematic controller**, NOT PX4 aerodynamic flight dynamics or real flight)
- **Sensors & Audio Proxy:** Real Gazebo camera (`/drone/camera`: `70.15%` DECF single-sensor acc; `81.82%` standalone MLP / `84.55%` RF alone), Gazebo IMU (`/drone/imu`: `53.33%` DECF; `69.70%` RF alone), Gazebo 180-ray GPU Lidar (`/drone/scan`: `72.73%` DECF; `87.42%` RF alone), plus **`SYNTHETIC_ROTOR_RPM_PROXY`** derived from odometry + IMU (not an independent microphone; `55.15%` DECF / `55.76%` RF alone)
- **Task & Evaluation Split Scope:** Frame-wise scene-state classification against deterministic geometric labeler `classify_gazebo_frame` across `30` episodes of the same `6` scripted trajectory templates with distinct motion seeds (`train`: eps `0–17`, `cal`: eps `18–23`, held-out `test`: eps `24–29`; `TIGHT_CORRIDOR` comes overwhelmingly — `36/37` test frames, `190/197` total — from `corridor_archway_pass`)
- **Approximate Coverage & Software-Injected Faults:** Because `660` calibration frames across `6` episodes are temporally autocorrelated (violating strict frame-level i.i.d. exchangeability), Mondrian CP **targets `90%` nominal coverage and measures an `89.09%` empirical worst-subset floor**. Recalibration metrics come from replaying recorded held-out Gazebo episodes through software-injected faults (`ChaosFaultInjector`), with hand-set drone Sentinel floor constant `nis_ref >= 28.0` in `train_drone_model.py`.

## 1. Episode Split & Class Distribution

| Split | Episodes | Total | CLEAR_FLIGHT | OBSTACLE_AHEAD | TIGHT_CORRIDOR | COLLISION_IMMINENT | TURBULENCE_INSTABILITY |
|---|---|---:|---:|---:|---:|---:|---:|
| `train` | 0–17 | 1980 | 707 | 170 | 123 | 253 | 727 |
| `cal` | 18–23 | 660 | 226 | 53 | 37 | 82 | 262 |
| `test` | 24–29 | 660 | 235 | 58 | 37 | 80 | 250 |

## 2. Held-Out Test Episode Benchmark (`DECF` vs `ModDrop MLP` vs `Naive`)

| Model / Method | Full 4-Sensor Acc | Mean 14-Partial Acc | Mean 15-Subset Cov | Worst-Subset Cov | Coverage Gap (Full vs Partial) |
|---|---:|---:|---:|---:|---:|
| **DECF + Mondrian CP (Ours)** | **90.76%** | **78.50%** | **90.56%** | **89.09%** | **0.54 pp** |
| ModDrop MLP (Matched Params + CE) | 92.12% | 76.44% | — | — | — |
| Naive Early Fusion (Zero-Impute) | 91.36% | 60.86% | — | — | — |
| Marginal Split-CP Baseline | — | — | 91.06% (full) | 78.82% (partial avg) | 12.24 pp |

## 3. Cross-Modal Reconstruction & Runtime Diagnostics (Held-Out Test)

- **Overall LOO Reconstruction RMSE Reduction (vs Zero-Impute):** `34.91%` (`DECF RMSE = 0.6503` vs `Zero = 0.9991`)
- **90% Conformal/Gaussian Prediction Interval Empirical Coverage:** `89.63%` (`r(|err|, sigma) = 0.5998`)
- **1-Sensor ModDrop MLP Overconfidence:** `65.9%` mean confidence vs `58.7%` accuracy (`+7.3 pp` overconfident)
- **Missing-Modality Vacuity Exactness ($u^{(m)}=1.0$):** max error `0.000000`
- **3-Stage Recalibration Handshake (Held-Out Test Ep):** `NONE -> QUARANTINE -> BIAS_AUDIT -> TRUST_RAMP -> NONE` (post-recovery bias RMSE reduction: `97.58%`, step jump cut: `98.68%`)
- **CPU Pipeline Latency (Drone Domain vs. Core Street Domain):** Drone pipeline p50 `7.449 ms` · p95 `17.121 ms` · mean `10.399 ms` on CPU (vs. core street pipeline `1.851 ms` p50 / `2.053 ms` p95 on CPU in `artifacts/benchmark_results.json`)

## 4. Disclosure Notes
- **Value vs. Matched ModDrop MLP:** Raw clean/partial accuracy is comparable (`90.76%` / `78.50%` DECF vs. `92.12%` / `76.44%` ModDrop MLP); DECF's contribution is subset-conditional conformal prediction sets, cross-modal uncertainty reconstruction, exact missing vacuity ($u^{(m)}=1.0$), and post-outage bias recalibration.
- **AI Tool Disclosure:** Scaffolding, verification harnesses, and audit hardening were assisted by Antigravity, Gemini, and Claude coding/audit tools; all datasets, checkpoints, and tests were executed locally.

### Per-Modality LOO Reconstruction

| Modality | DECF RMSE | Zero-Impute RMSE | RMSE Reduction | 90% Interval Cov |
|---|---:|---:|---:|---:|
| `vision` | 0.6905 | 1.0149 | 31.96% | 89.19% |
| `audio` | 0.7484 | 1.0130 | 26.12% | 86.39% |
| `vibration_imu` | 0.5361 | 0.9827 | 45.44% | 92.15% |
| `proximity_env` | 0.6261 | 0.9858 | 36.48% | 90.81% |
