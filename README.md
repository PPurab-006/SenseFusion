# SenseFusion: Epistemic Shield (`SNH-AI-04`)

**Registration ID:** `SNH-NLHS684B` · **Demo Video (1080p):** [https://youtu.be/JC1iZXkP5S4](https://youtu.be/JC1iZXkP5S4)

**SenseFusion: Epistemic Shield** is a missing-sensor multimodal intelligence system built around **Degradation-Aware Evidential Conformal Fusion (DECF)**, delivering Mondrian conformal prediction sets targeting 90% coverage (empirical worst-case floor **88.60%** vs. **83.47%** under Marginal Split-CP) across all $2^4 - 1 = 15$ sensor subsets. Every real-time perception frame strictly distinguishes directly **observed** physical telemetry from **AI-inferred** cross-modal reconstructions and **recalibrating** streams.

---

## System Architecture

```text
  [4 Physical Modalities: Vision · Audio · Vibration/IMU · Proximity/Env]
        │  (CoupledEnvironmentSimulator @ 10 Hz  |  Webcam/Mic LIVE_EDGE  |  Gazebo Jetty x500)
        ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. 5-Mode Sensor Health Sentinel (GIML w_m ∈ [0,1] + DUAL-Health Guard) │
  │    Detects: HARD_DROPOUT · FROZEN_STALE · SNR · BIAS_DRIFT · CONFLICT   │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 2. 3-Stage Recalibration Handshake (RecalibrationManager)               │
  │    QUARANTINE (3f) ──► BIAS_AUDIT (3f, NIS < 3.5) ──► TRUST_RAMP (6f)   │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 3. PyTorch DECFNetwork (179,081 params, Strict w=0 Isolation)           │
  │    4 Residual Encoders ─► 4-Token Reliability-Biased MBT Bottleneck     │
  │    ├─► Heteroscedastic Gaussian NLL Reconstructors (μ̂, σ̂)              │
  │    └─► 4 Per-Modality + Global Dirichlet Heads ─► Dempster-Shafer Fusion│
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 4. 15-Subset Mondrian Conformal Calibrator + 3-Way TAO Operational Gate │
  │    AUTONOMOUS  |  INFERRED_ADVISORY  |  SAFE_DEFER  (0 LLM tok/frame)   │
  └───────────────────────────────┬─────────────────────────────────────────┘
                                  │
           FastAPI + 10 Hz WebSocket (/ws/stream) + On-Demand Narrator
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Next.js "Epistemic Honesty" Cockpit                                     │
  │  · Solid Emerald (OBSERVED) vs. Dashed Amber + 45° Hatch (AI-INFERRED)  │
  │  · Cyan Shrinking Band (RECALIBRATING) + White Ghost (Oracle Peek)      │
  │  · Chaos Control Deck · Live Webcam/Mic · Gazebo x500 · Benchmarks      │
  └─────────────────────────────────────────────────────────────────────────┘
```

---

## Measured Benchmark Results (Primary Street-Hazard Domain)

All metrics below are measured from [benchmark_results.json](artifacts/benchmark_results.json) and [llm_token_telemetry.json](artifacts/llm_token_telemetry.json) on `N = 1,500` held-out test samples (`PHYSICS_SEED = 42`, `PyTorch 2.14.0+cu130`). Trained on **NVIDIA GeForce RTX 3050 4GB Laptop GPU** (`45.83 MB` peak training memory); pipeline latency (`1.851 ms` p50 / `2.053 ms` p95) measured on **CPU**.

| Benchmark Metric | SenseFusion DECF | Baseline / Target | Improvement / Status |
| :--- | :---: | :---: | :--- |
| **Head-to-Head vs. `ModDrop MLP` (Matched Capacity)** | **92.04%** partial / **95.00%** full | 92.11% partial / 95.47% full (`ModDrop MLP`) | Same partial-modality accuracy; **only DECF** adds Mondrian conformal sets, cross-modal uncertainty recon, & 3-stage bias-canceling recalibration |
| **Partial-Modality Supporting Context (`Naive Early Fusion`)** | **92.04%** (14 subsets) | 57.65% (`Naive Early Fusion`) | **+34.40 pp** resilience gain (full `1111`: 95.00% vs. 96.93% Naive) |
| **15-Subset Mean Coverage** | **92.91%** | 90.0% nominal target | Calibrated across all 15 masks |
| **Worst-Case Subset Coverage Floor** | **88.60%** | 83.47% (Marginal Split-CP) | **Above 85% floor** (Marginal fails) |
| **Full-vs-Partial Coverage Gap** | **2.24%** | 2.96% (Marginal Split-CP) | `< 2.5%` target met |
| **Cross-Modal Reconstruction RMSE** | **0.3141** | 1.0073 (Zero-Impute) | **-68.82%** (`90% cov = 89.05%`, `r = 0.3922`) |
| **Monotonic Epistemic Vacuity ($u$)** | `0.0030 → 0.0090 → 0.0319 → 0.1425` | Strictly increasing `4→3→2→1` | Missing $u^{(m)} = 1.0000$ exact |
| **3-Stage Post-Outage Bias Reduction** | **0.2962** | 1.7203 (Naive Snap-Back) | **-82.78%** bias error |
| **3-Stage Re-Entry Step Jump Cut** | **0.9616** | 5.6786 (Naive Snap-Back) | **-83.07%** shock cut |
| **End-to-End CPU Inference Latency** | **1.851 ms** p50 / **2.053 ms** p95 (CPU) | `< 15.0 ms` target | **0 LLM tokens/frame** in live loop (GPU used only for training) |
| **On-Demand LLM Narrator (3 Scenarios)** | **873.67** mean tokens (`2348.19 ms` mean `live_api`) | Strictly on-demand | `gemini-2.5-flash` (`497.0` prompt + `376.67` output) |

See [LIMITATIONS.md](LIMITATIONS.md) for documented boundaries (synthetic coupled corpus, `LIVE_EDGE` synthetic companions, finite-sample conformal variance, and matched-capacity `ModDrop MLP` scope).

---

## Secondary Simulation: Gazebo Jetty (`10.5.0`) + ROS 2 Lyrical Bridge

To test domain portability beyond the primary street corpus without modifying any primary weights in `artifacts/`, SenseFusion includes an additive robotics bridge in [sim/gazebo_bridge/](sim/gazebo_bridge/README.md) with a separate drone-domain checkpoint (`sim/gazebo_bridge/artifacts_drone/`).

- **Honest Scope:** Runs a visual `x500` quadcopter model in **Gazebo Jetty (`10.5.0`) + ROS 2 Lyrical** driven by a **kinematic 6-DOF velocity controller** (not PX4 aerodynamic flight control or real outdoor flight), streaming live Gazebo RGB camera (`/drone/camera`), IMU (`/drone/imu`), and 180-ray GPU Lidar (`/drone/scan`) alongside an explicitly tagged **synthetic rotor-RPM audio proxy** derived from odometry and IMU (`SYNTHETIC_ROTOR_RPM_PROXY`; not an independent physical sensor).
- **Task & Evaluation Split:** 5-class **scene-state classification against a geometric rule labeler** (`classify_gazebo_frame` on Lidar clearances and IMU jerk; not general object detection), evaluated on `3,300` 10 Hz frames partitioned strictly by episode ID across repeated runs of `6` scripted flight templates with distinct seeds (`train`: episodes `0–17`, `cal`: `18–23`, `test`: `24–29`).
- **Audited Gazebo Metrics ([drone_eval_report.md](sim/gazebo_bridge/artifacts_drone/drone_eval_report.md)):**
  - **Accuracy:** DECF **`90.76%`** full / **`78.50%`** 14-partial (vs. matched `ModDrop MLP` `92.12%` / `76.44%` and `Naive` `91.36%` / `60.86%`; camera alone scores `81.82%` MLP / `84.55%` RF, confirming genuine visual signal).
  - **Approximate Conformal Coverage:** Calibrated on `660` autocorrelated frames across `6` episodes (violating strict frame-level exchangeability); **targets 90% nominal coverage, measured `89.09%` empirical worst-subset floor** (`90.56%` mean, vs. `78.82%` partial Marginal Split-CP).
  - **Faults, Threshold & Latency:** Faults are software-injected into live Gazebo streams (`97.58%` bias cut / `98.68%` jump cut on replay); hand-set `nis_ref = 28.0` is disclosed; Gazebo pipeline CPU latency is **`7.45 ms` p50 / `17.12 ms` p95** (kept separate from the `1.851 / 2.053 ms` primary street core).

See [sim/gazebo_bridge/README.md](sim/gazebo_bridge/README.md) for full topic maps, launch commands, and single-modality ablations.

---

## Quickstart

### Single-Command Full-Stack Launch (Primary Street Domain)
```bash
cd SenseFusion
./run.sh
```
- **Cockpit UI:** `http://localhost:8008`
- **FastAPI Docs:** `http://127.0.0.1:8000/docs`
- Development reload mode: `./run.sh --dev`
- Custom ports: `./run.sh --port-api 8014 --port-web 3014`
- Optional live Gemini narration: copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (when unset, SenseFusion seamlessly uses the deterministic rule-grounded epistemic synthesizer).

### Launch Secondary Gazebo Jetty `x500` Demo (Requires ROS 2 Lyrical + Gazebo Jetty)
```bash
# Terminal 1 — Start SenseFusion with the isolated drone-domain checkpoint
SENSEFUSION_ARTIFACTS_DIR=sim/gazebo_bridge/artifacts_drone ./run.sh

# Terminal 2 — Launch Gazebo Jetty + ros_gz_bridge + 10 Hz ROS 2 bridge
./sim/gazebo_bridge/run_gazebo_demo.sh --viewer
```

### Manual Verification & Reproduction
```bash
# 1. Run full unit & integration test suite (45 tests: 40 core + 5 Gazebo bridge)
.venv/bin/python -m pytest -v backend/tests sim/gazebo_bridge/test_gazebo_bridge.py

# 2. Run Gate 1–6 verification scripts
.venv/bin/python scripts/verify_batch1.py
.venv/bin/python scripts/verify_batch2.py
.venv/bin/python scripts/verify_batch3.py
.venv/bin/python scripts/verify_batch4.py
.venv/bin/python scripts/verify_batch5.py
.venv/bin/python scripts/verify_batch6.py

# 3. Retrain DECF + recalibrate conformal quantiles + regenerate benchmarks
.venv/bin/python -m backend.core.train
.venv/bin/python scripts/export_submission_metrics.py
```

---

## 5-Minute Demo Walkthrough

1. **Replay Cockpit & Occlusion (`camera_occlusion_recovery`):** Watch Vision flip from solid emerald (`OBSERVED`) to dashed amber (`AI-INFERRED`) with a 45° hatched $\pm 1.645\hat{\sigma}$ uncertainty envelope reconstructed from surviving Audio, IMU, and Proximity channels.
2. **Oracle Ground Truth Peek:** Toggle **Oracle Peek** in the header to overlay the hidden crisp white ground-truth trace directly inside the amber AI-inferred envelope.
3. **3-Stage Recalibration Handshake:** Click **Recover +1.5σ** in the Chaos Control Deck (or let the scenario reach step 150) to observe `QUARANTINE` $\to$ `BIAS AUDIT` $\to$ `TRUST RAMP` (cyan shrinking band) permanently canceling post-outage calibration bias.
4. **Gazebo Jetty `x500` Split-Screen:** Stream live Gazebo camera, IMU, and Lidar alongside the labeled synthetic rotor proxy; inject a software camera blackout and multi-sensor outage mid-flight to observe `AI-INFERRED`, `SAFE_DEFER`, and 3-stage recovery.
5. **Live Edge, 15-Subset Benchmarks & Operator Brief:** Enable **Live Edge** for real webcam/mic occlusion (with labeled synthetic IMU/proximity companions), inspect **15-Subset Benchmarks** vs. `ModDrop MLP` and Marginal Split-CP, and open the on-demand **Operator Brief** drawer separating `Directly Observed Facts` from `AI-Inferred Estimates`.

---

## AI & Third-Party Disclosure (SNH'26 Official Rules)
- **Open-Source Stack:** PyTorch, NumPy, SciPy, scikit-learn, Pydantic v2, FastAPI, Uvicorn, WebSockets, OpenCV (`opencv-python-headless`), Next.js, React, Tailwind CSS, ROS 2 Lyrical, Gazebo Jetty (`10.5.0`), and Google GenAI SDK (`google-genai`).
- **AI Tool Disclosure:** Architecture design, code scaffolding, and verification harnesses were developed with assistance from Gemini / Antigravity coding agents alongside an independent Claude pre-submission code audit. Every physical simulation parameter, PyTorch model weight (`artifacts/decf_model.pt` and `sim/gazebo_bridge/artifacts_drone/decf_model.pt`), Mondrian conformal quantile, and ablation metric was trained, executed, and verified locally.