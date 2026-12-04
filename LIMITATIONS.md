# Known Limitations & Honest Engineering Scope — SenseFusion: Epistemic Shield (`SNH-AI-04`)

This document states the exact operational boundaries, statistical assumptions, and hardware scope of **SenseFusion: Epistemic Shield**.

---

## 1. Synthetic Benchmark Corpus vs. Field Sensor Distributions
- **Coupled Physics Simulator (`CoupledEnvironmentSimulator`):** All 15-subset quantitative ablations (`N = 1,500` held-out frames across `5` hazard classes) are evaluated on our deterministic 4-modality physics simulator (`PHYSICS_SEED = 42`). While the simulator enforces cross-modal physical coupling (optical flow ↔ IMU jerk, acoustic siren energy ↔ proximity closing velocity, illumination ↔ entropy), real industrial or urban deployments introduce unmodeled lighting reflections, wind-buffeted microphones, and structural vibration resonances.
- **No Unseen Out-of-Distribution (OOD) Scene Guarantee:** Calibrated Mondrian conformal quantiles assume calibration and evaluation samples are exchangeable conditional on the active subset mask $\mathbf{s}$. Under covariate shift (e.g., an unmodeled hazard outside the 5 scene classes), empirical coverage can drift until Sentinel or recalibration triggers re-calibration.

## 2. Browser Live Edge Companion Channels (`LIVE_EDGE` Mode)
- **Physical Hardware:** In **Live Edge** mode, **Vision (Optical)** and **Audio (Acoustic)** are captured live at 10 Hz directly from the user's browser webcam (`MediaStreamTrack` canvas Luminance, Sobel Edge Density, Optical Flow) and microphone (`AnalyserNode` RMS dB, spectral band energies, spectral centroid, ZCR) using a 15-frame room baseline calibration.
- **Synthetic Companions:** Because standard laptops lack industrial 6-axis ground-vibration IMUs and short-range RF/thermal/barometric proximity arrays, **Vibration / IMU** and **Proximity / Env** run as explicitly labeled **`SYNTHETIC COMPANION`** streams when `mode === "LIVE_EDGE"`. Future hardware integration only requires streaming JSON frames from real SPI/I2C/CAN drivers into `POST /api/stream/live-input` or `/ws/stream`.

## 3. Finite-Sample Mondrian Conformal Coverage Variance
- With target miscoverage $\alpha = 0.10$ (**90% nominal target**) and `N = 1,500` test samples stratified across 15 sensor subsets, finite-sample concentration induces slight subset-to-subset variance: DECF achieves **92.91%** mean 15-subset coverage with an empirical worst-case subset floor of **88.60%** (`Audio` alone, `0100`, vs. `83.47%` under Marginal Split-CP on `0010`).
- Accordingly, SenseFusion explicitly reports **`90% NOMINAL TARGET (88.6% EMPIRICAL FLOOR)`** across the cockpit and benchmark views rather than claiming an exact finite-sample hard floor of $\ge 90.0\%$ on every isolated singleton subset.
- **Set-Size Adaptation on High-Uncertainty Masks:** Average conformal set size is `1.00` on 12 of 15 subsets (where multi-sensor accuracy—and Vision-only `1000`—already exceeds `90%`), so the conformal layer actively widens prediction sets on the 3 single-sensor subsets where uncertainty rises (`Audio` `0100`: `1.05`, `IMU` `0010`: `1.21`, `Proximity` `0001`: `1.02`).

## 4. Supervised Baseline Context (`ModDrop MLP`)
- In matched-capacity benchmarks (`backend/core/train.py`), a standard softmax MLP trained with the exact same `ModDrop` schedule (**`ModDrop MLP`**) matches raw partial-modality classification accuracy (**92.11%** vs. DECF **92.04%**, and **95.47%** vs. **95.00%** full).
- SenseFusion's architectural differentiation over `ModDrop MLP` is not higher clean accuracy, but **epistemic safety and physical state recovery**:
  1. Subset-conditional **Mondrian Conformal prediction sets** (`90% nominal / 88.6% floor`) vs. uncalibrated softmax confidences.
  2. **Cross-modal reconstruction** (`0.3141` RMSE, `-68.82%` vs. zero-imputation) with calibrated $90\%$ uncertainty envelopes (`89.05%` empirical interval coverage).
  3. **Exact missing-sensor vacuity** ($u^{(m)} = 1.0$) driving the 3-way **TAO Gate**.
  4. **3-Stage Recalibration Handshake** cutting post-outage bias RMSE by `-82.78%` and snap-back step jumps by `-83.07%`.

## 5. Frame-Wise Neural Core + Stateful Temporal Sentinel
- The `DECFNetwork` classifier and reconstructors operate frame-by-frame (`~1.85 ms` p50 CPU latency, 0 LLM tokens/frame), while temporal memory (frozen-buffer detection, rolling NIS drift windows, hysteresis, and `QUARANTINE → BIAS_AUDIT → TRUST_RAMP`) lives in the deterministic `SensorHealthSentinel` and `RecalibrationManager`. Temporal video/audio transformers could further tighten `r` between $\hat{\sigma}$ and reconstruction error in future revisions.
