# SenseFusion: Additive ROS 2 Lyrical + Gazebo Jetty (`10.5.0`) Live Sensor Bridge

Additive robotics integration connecting **Gazebo Jetty (`10.5.0`)** and **ROS 2 Lyrical** physics streams (`Image`, `Imu`, `LaserScan`, `Odometry`) into SenseFusion's `POST /api/live/ingest` endpoint at `10 Hz`, backed by a dedicated Gazebo-domain checkpoint (`DRONE_GAZEBO`) stored in [sim/gazebo_bridge/artifacts_drone/](artifacts_drone/).

---

## Honest Engineering Scope & Audited Boundaries

### Platform, Controller, and Sensors
- **Simulator & Kinematic Controller:** Runs a visual `x500` quadcopter model (`sensefusion_drone`) in Gazebo Jetty (`10.5.0`) + ROS 2 Lyrical driven by a **kinematic 6-DOF velocity controller** (`KinematicSlalomPilot` publishing `/drone/cmd_vel` to `gz-sim-velocity-control-system` with `<gravity>0</gravity>`). This setup validates closed-loop sensor perception rather than PX4 aerodynamic flight control or physical outdoor flight.
- **Physical Gazebo Streams vs. Synthetic Audio Proxy:**
  - **Vision (`GAZEBO CAMERA`, `/drone/camera`):** Real Gazebo `ogre2` RGB `640×480 @ 15 Hz` stream (`70.15%` DECF `[1,0,0,0]` single-sensor test accuracy; `81.82%` standalone MLP / `84.55%` Random Forest on held-out test episodes), demonstrating genuine visual signal.
  - **IMU (`GAZEBO IMU`, `/drone/imu`):** Real Gazebo `50 Hz` angular velocity and linear acceleration stream (`53.33%` DECF `[0,0,1,0]`; `69.70%` RF alone).
  - **Lidar (`GAZEBO LIDAR`, `/drone/scan`):** Real Gazebo `180`-ray forward GPU Lidar (`72.73%` DECF `[0,0,0,1]`; `87.42%` RF alone).
  - **Audio (`SYNTHETIC ROTOR PROXY`):** Gazebo has no acoustic simulator, so [features.py](features.py) synthesizes an explicitly tagged `SYNTHETIC_ROTOR_RPM_PROXY` 6D acoustic proxy from odometry speed/climb and IMU vibration (`55.15%` DECF `[0,1,0,0]`; `55.76%` RF alone). It is **not** an independent physical sensor.

### Task Definition & Held-Out Episode Evaluation
- **Geometric Scene-State Classification (Not Object Detection):** Ground-truth labels (`CLEAR_FLIGHT`, `OBSTACLE_AHEAD`, `TIGHT_CORRIDOR`, `COLLISION_IMMINENT`, `TURBULENCE_INSTABILITY`) are assigned per frame by a deterministic geometric rule labeler ([classify_gazebo_frame](pilot.py)) from Lidar cone clearances, closing velocity, and IMU angular rate / jerk.
- **Episode-Split Evaluation Scope:** Evaluated on `3,300` `10 Hz` Gazebo frames partitioned strictly by episode ID across **repeated episodes of the same `6` scripted flight templates** with distinct motion seeds (`train`: episodes `0–17` = `1,980` frames; `cal`: episodes `18–23` = `660` frames; held-out `test`: episodes `24–29` = `660` frames). Notably, `TIGHT_CORRIDOR` originates almost exclusively from a single corridor template (`190/197` total frames; `36/37` held-out test frames in `corridor_archway_pass`).
- **DECF vs. Matched-Capacity Baselines ([benchmark_results.json](artifacts_drone/benchmark_results.json)):**
  - **DECF + Mondrian CP (Ours):** **`90.76%`** full 4-sensor accuracy, **`78.50%`** mean 14-partial accuracy, **`90.56%`** mean 15-subset coverage, **`89.09%`** empirical worst-subset coverage floor (`0.54 pp` full-vs-partial coverage gap).
  - **ModDrop MLP (Matched Capacity):** `92.12%` full / `76.44%` mean 14-partial accuracy (`+7.3 pp` overconfident on 1-sensor subsets, with no conformal sets, missing-modality vacuity, or bias recalibration).
  - **Naive Early Fusion (Zero-Impute):** `91.36%` full / `60.86%` mean 14-partial accuracy.
  - **Marginal Split-CP Baseline:** `91.06%` full coverage vs. `78.82%` partial average (`12.24 pp` coverage gap).
  - As in the core domain, DECF's contribution is **calibrated subset-conditional conformal coverage, cross-modal reconstruction (`-34.91%` RMSE vs. zero-imputation), exact missing vacuity ($u^{(m)}=1.0$), and post-outage recalibration**—not higher clean-sensor classification accuracy over a matched `ModDrop MLP`.

### Statistical, Fault, and Runtime Disclosures
- **Approximate Conformal Coverage:** Mondrian quantiles are calibrated on `660` temporally autocorrelated frames across `6` episodes (`18–23`), which violates strict frame-level i.i.d. exchangeability. Therefore, conformal prediction **targets `90%` nominal coverage; measured `89.09%` empirical worst-subset floor** on held-out test episodes (never an unconditional finite-sample guarantee).
- **Software-Injected Faults & Replay Recalibration:** Both browser Chaos Deck actions (`Kill`, `Freeze`, `Noise`, `Drift`, `Conflict`, `Recover +1.5σ`) and bridge keyboard keys (`1–6`, `0`) are **software-injected** into the live Gazebo stream prior to Sentinel/DECF evaluation (not physical hardware failures). Reported recalibration metrics (**`97.58%`** post-recovery bias RMSE reduction and **`98.68%`** step-jump reduction through `QUARANTINE -> BIAS_AUDIT -> TRUST_RAMP`) are measured by replaying recorded held-out Gazebo episode frames through `ChaosFaultInjector`.
- **Hand-Set Drone Sentinel Threshold (`nis_ref = 28.0`):** [train_drone_model.py](train_drone_model.py#L389) floors cross-modal `nis_ref` at `28.0` (`max(empirical_nis_ref, 28.0)`) in the drone calibration config to accommodate real `10 Hz` kinematic slalom pillar encounters without false alarms while catching `≥ 3.4σ` injected drift/contradiction faults.
- **Separated CPU Pipeline Latencies (Measured on CPU, 0 LLM tokens/frame):**
  - Core street-domain pipeline ([benchmark_results.json](../../artifacts/benchmark_results.json)): **`1.851 ms` p50 / `2.053 ms` p95** (CPU).
  - Gazebo drone-domain pipeline ([artifacts_drone/benchmark_results.json](artifacts_drone/benchmark_results.json)): **`7.449 ms` (`7.4 ms`) p50 / `17.121 ms` (`17.1 ms`) p95** (CPU).

---

## Architecture & Topics

```text
Gazebo Jetty (`drone_arena.sdf` — `x500` kinematic rig, requires PX4 mesh dir or `GZ_SIM_RESOURCE_PATH`)
  ├── /drone/camera (640x480 @ 15 Hz, gz.msgs.Image -> FPV ImageDisplay) ──┐
  ├── /drone/imu    (50 Hz w/ noise, gz.msgs.IMU)                        ──┼─► ros_gz_bridge (GZ -> ROS 2)
  ├── /drone/scan   (180-ray 15 Hz, gz.msgs.LaserScan)                   ──┤        │
  └── /drone/odom   (KinematicSlalomPilot @ z=1.60m -> synthetic audio)  ──┘        ▼
                                                       sim/gazebo_bridge/bridge_node.py
                                                         · EMA smoothing + Chaos Fault Injector (keys 1-6, 0)
                                                         · 10 Hz POST /api/live/ingest -> FastAPI DRONE_GAZEBO
                                                                     │
                                                                     ▼
                                                 SenseFusion FastAPI (`DRONE_GAZEBO`) + Next.js Cockpit
```

---

## Quickstart

### Portable Asset Path Note
If PX4 Gazebo `x500_base` meshes are installed outside `$HOME/PX4-Autopilot/Tools/simulation/gz/models`, set `PX4_MODELS_DIR` or append the model directory to `GZ_SIM_RESOURCE_PATH` before launching. [drone_arena.sdf](worlds/drone_arena.sdf) references meshes via portable `model://x500_base/meshes/...` URIs.

### Terminal 1 — Start SenseFusion Backend + Frontend (`DRONE_GAZEBO`)
```bash
cd sensefusion
SENSEFUSION_ARTIFACTS_DIR=sim/gazebo_bridge/artifacts_drone ./run.sh
```

### Terminal 2 — Launch Gazebo Jetty + ROS 2 Bridge
```bash
cd sensefusion
./sim/gazebo_bridge/run_gazebo_demo.sh --viewer
```
Useful flags:
- `--viewer`: Opens a read-only Playwright Chromium Cockpit window synchronized to Gazebo at `10.0 Hz` with zero `20 Hz` dual-source fighting.
- `--headless`: Run Gazebo server without GUI (`gz sim -r -s`).
- `--external-sim`: Skip `gz sim` launch if connecting to your own external Gazebo world.
- `--scripted-demo`: Run the repeatable 45s scripted fault/recovery choreography.
- `--mock`: Run pure-Python Gazebo physics emulation without ROS 2 / Gazebo installed.

### Interactive Fault Controls
- **Browser Chaos Control Deck:** Click `Kill`, `Freeze`, `Noise`, `Drift`, `Conflict`, `Recover Clean`, `Recover +1.5σ`, or `Clear All Faults` directly in the web cockpit (`ChaosControlDeck` applies fault overrides directly inside `ingest_live_edge`).
- **Terminal 2 (`bridge_node.py`) Keyboard Controls:**
  - `1`: Vision Blackout (`HARD_DROPOUT` $\to$ `AI-INFERRED`)
  - `2`: IMU Freeze (`FROZEN_STALE`)
  - `3`: IMU Broadband Noise (`SNR_DEGRADED`)
  - `4`: Vision Recovery `+1.5σ` Bias (triggers `QUARANTINE -> BIAS_AUDIT -> TRUST_RAMP`)
  - `5`: Proximity / Lidar Dropout
  - `6`: Rotor Audio Proxy Mute (`HARD_DROPOUT`)
  - `0`: Recover All Clean
  - `q`: Quit cleanly

---

## AI Tool & Third-Party Disclosure (SNH'26)
- **Open-Source Stack:** ROS 2 Lyrical, Gazebo Jetty (`10.5.0`), `ros_gz_bridge`, PyTorch, NumPy, SciPy, scikit-learn, FastAPI, Uvicorn, Next.js, React, Playwright.
- **AI Tool Disclosure:** Bridge scaffolding, verification harnesses, and pre-submission hardening/documentation edits were assisted by Antigravity, Gemini, and Claude coding/audit agents. All Gazebo flight episodes, training/calibration runs ([train_drone_model.py](train_drone_model.py)), zero-mock live E2E verification ([verify_gazebo_e2e.py](verify_gazebo_e2e.py)), and pytest suites were executed and verified locally.
