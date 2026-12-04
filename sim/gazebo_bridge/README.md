# SenseFusion: Additive ROS 2 Lyrical + Gazebo Jetty (`10.5.0`) Live Sensor Bridge

Turnkey additive robotics integration connecting **Gazebo Jetty (`10.5.0`)** + **ROS 2 Lyrical** physics streams (`Image`, `Imu`, `LaserScan`, `Odometry`) into SenseFusion's live `POST /api/live/ingest` ingestion pipeline at `10 Hz`.

---

## Honest Engineering Scope (What This Integration Proves)

- **Proves in real Gazebo physics:**
  1. **5-Mode Sensor Health Detection:** Real Gazebo camera blackouts, IMU freezes (`FROZEN_STALE`), IMU broadband vibration spikes (`SNR_DEGRADED`), rangefinder dropouts, and rotor-audio dropouts are detected live on `10 Hz` simulator streams.
  2. **Cross-Modal Uncertainty Reconstruction (`AI-INFERRED`):** Dropped/degraded Gazebo streams flip cleanly from solid emerald `OBSERVED` to dashed amber `AI-INFERRED` inside 45°-hatched conformal uncertainty bands, with missing sensors pinning to exact vacuity $u^{(m)} = 1.000$.
  3. **3-Stage Bias-Canceling Recalibration:** Triggering `4` (Vision Recovery with `+1.5σ` Bias) or exiting the blackout phase in `--scripted-demo` runs the full `QUARANTINE → BIAS AUDIT → TRUST RAMP` handshake cleanly.
- **Explicit Synthetic & Domain Boundaries:**
  - **Synthetic Rotor-RPM Audio Proxy:** Because Gazebo does not simulate an acoustic microphone, `features.py` derives an explicitly labeled `SYNTHETIC_ROTOR_RPM_PROXY` 6D acoustic vector from drone velocity/climb (`Odometry`) + thrust vibration (`IMU`) so the 4th modality channel reflects live flight dynamics.
  - **Domain Class Labels:** `DECFNetwork` weights (`artifacts/decf_model.pt`) remain frozen and trained on SenseFusion's 5 street/perimeter hazard labels (`SAFE_CLEAR`, `APPROACHING_VEHICLE`, `CROWD_CONGESTION`, `OBSTACLE_IMPACT_RISK`, `EMERGENCY_SIREN_HAZARD`) — the bridge maps healthy Gazebo flight via a **20-frame hover anchor** onto `artifacts/dataset_stats.json` to demonstrate epistemic health, reconstruction, and recalibration rather than zero-shot drone taxonomy.

---

## Architecture & Topics

```text
Gazebo Jetty (`drone_arena.sdf` — PX4 `x500` + `mono_cam` + `gazebo_gui.config`)
  ├── /drone/camera (640x480 @ 15 Hz, gz.msgs.Image -> FPV ImageDisplay) ──┐
  ├── /drone/imu    (50 Hz w/ noise, gz.msgs.IMU)                        ──┼─► ros_gz_bridge (GZ -> ROS 2)
  ├── /drone/scan   (180-ray 15 Hz, gz.msgs.LaserScan)                   ──┤        │
  └── /drone/odom   (TrajectoryFollower 3D Slalom @ z=1.60m)             ──┘        ▼
                                                       sim/gazebo_bridge/bridge_node.py
                                                         · EMA smoothing + 20-frame hover anchor
                                                         · Interactive Fault Injector (keys 1-6, 0)
                                                         · 20 Hz browser/Gazebo rate-conflict detector
                                                         · 10 Hz POST /api/live/ingest
                                                                     │
                                                                     ▼
                                                 SenseFusion FastAPI + Read-Only Cockpit (`--viewer`)
```

*(Note: SenseFusion exposes `POST /api/live/ingest` — also aliased cleanly by `bridge_node.py` if `--endpoint /api/stream/live-input` is passed.)*

---

## Quickstart (Side-by-Side Live Demo, Zero 20 Hz Collision)

> **Why closing normal Chrome tabs (or using `--viewer`) matters:**
> In `frontend/src/lib/useLiveEdgeCapture.ts`, any regular Chrome tab open in `LIVE_EDGE` mode runs a `100 ms` interval that streams `live_input` frames to the backend even with camera/mic toggled off — racing Gazebo's `10 Hz` `bridge_node.py` at **`20.0 Hz`** and causing `SNR_DEGRADED` oscillation. Use `--viewer` below for a clean read-only Playwright Cockpit window that suppresses outbound browser `live_input` frames while rendering Gazebo's `10.0 Hz` telemetry live!

### Terminal 1 — Start SenseFusion Stack
```bash
cd sensefusion
./run.sh
```

### Terminal 2 — Launch Gazebo Jetty (`x500` Chase + FPV View) + ROS 2 Bridge
```bash
cd sensefusion
./sim/gazebo_bridge/run_gazebo_demo.sh --viewer
```
Useful flags:
- `--viewer`: Opens a read-only Playwright Chromium Cockpit window synchronized to Gazebo at `10.0 Hz` with zero `20 Hz` fighting.
- `--headless`: Run Gazebo server without GUI (`gz sim -r -s`).
- `--external-sim`: Skip `gz sim` launch if connecting to your own external Gazebo / Hovr world.
- `--scripted-demo`: Run the repeatable 45s demo choreography (`0–10s` healthy $\to$ `10–22s` Vision Blackout + Lidar Noise $\to$ `22–34s` Vision Recover `+1.5σ` bias $\to$ `34–45s` clean recovery).
- `--mock`: Run pure-Python Gazebo physics emulation without ROS 2 / Gazebo installed.

### Interactive Fault Controls (`bridge_node.py`)
Press keys directly in Terminal 2:
- `1`: **Vision Blackout** (dark/flat camera frame $\to$ `AI-INFERRED`)
- `2`: **IMU Freeze** (latch stale IMU packet $\to$ `FROZEN_STALE`)
- `3`: **IMU Broadband Noise** (vibration spike $\to$ `SNR_DEGRADED`)
- `4`: **Vision Recovery `+1.5σ` Bias** (triggers 3-Stage Recalibration Handshake)
- `5`: **Proximity / Lidar Dropout**
- `6`: **Rotor Audio Mute** (`audio=None` $\to$ `HARD_DROPOUT`)
- `0`: **Recover All Clean**
- `q`: **Quit cleanly**
