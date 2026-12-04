# SNH'26 Submission Pack — SenseFusion: Epistemic Shield (SNH-AI-04)

> Generated directly from measured artifacts (`benchmark_results.json`, `llm_token_telemetry.json`, `dataset_stats.json`, `sentinel_calibration.json`, `conformal_quantiles.json`). Zero hardcoded estimates.

---

## Slide 01 — Basic Information
- **Full Name:** `Purab Sen`
- **Registration ID:** `[FILL FROM SNH CONFIRMATION EMAIL]`
- **Project ID:** `SNH-AI-04`
- **Track:** `AI Track — Missing-Sensor Multimodal Intelligence`
- **Project Title:** **SenseFusion: Epistemic Shield**

---

## Slide 02 — Problem & Context
- **Silent Sensor Failure vs. Hard Dropout:** Real edge deployments suffer frozen/stale buffers, broadband SNR noise, silent calibration drift, and cross-modal contradictions—not just clean cable disconnects.
- **The Data Trust Gap:** Standard multimodal models silently zero-impute missing streams or output overconfident softmax predictions on corrupted inputs, causing operator automation bias.
- **Overconfident Under-Coverage:** Marginal split conformal calibrated only on all-sensor data under-covers when sensors drop (`83.5%` worst-case vs. 90% target).
- **Post-Outage Re-Entry Shock:** Immediately snapping back to a recovering sensor injects thermal/calibration offsets and sharp state discontinuities into downstream control.

---

## Slide 03 — Solution Overview
SenseFusion: Epistemic Shield introduces a 4-stage real-time epistemic perception architecture:
1. **5-Mode Sensor Health Sentinel:** Continuous GIML reliability weighting $w_m(t) \in [0, 1]$ across `HARD_DROPOUT`, `FROZEN_STALE`, `SNR_DEGRADED`, `BIAS_DRIFT`, and `CONTRADICTION_SPIKE`, plus DUAL-Health pairwise leave-one-out consensus isolation to separate genuine scene shifts from single-sensor faults.
2. **PyTorch DECF Core (`DECFNetwork`):** Strict mask isolation ($w_m = 0 \implies$ zero leaked NaNs), 4-token MBT reliability-biased attention bottleneck, heteroscedastic Gaussian NLL reconstructors ($\hat{\mu}, \hat{\sigma}$), and Subjective Logic / Dempster-Shafer fusion where missing sensors act as exact vacuous identity elements ($u^{(m)} = 1.0$).
3. **15-Subset Mondrian Conformal + TAO Gate:** Subset-conditional quantiles $\hat{q}_{\mathbf{s}}$ over all $2^4 - 1 = 15$ non-empty masks (`alpha=0.1`, `lambda=0.25`) routing decisions to `AUTONOMOUS`, `INFERRED_ADVISORY`, or `SAFE_DEFER`.
4. **3-Stage Recalibration Handshake:** Safe sensor re-entry via `QUARANTINE` (3f) $\to$ `BIAS_AUDIT` (3f, $\text{NIS}_{\text{rec}} < 3.5$) $\to$ `TRUST_RAMP` (6f cosine blend) with persistent online bias cancellation.

- **Stack:** PyTorch `2.14.0+cu130`, FastAPI + 10 Hz WebSockets, Next.js 16 + TypeScript + Pure-SVG Epistemic Waveforms, OpenCV / WebAudio Live Edge Capture, Google GenAI SDK (`gemini-2.5-flash` on-demand narrator).
- **Built During SNH'26:** Coupled 4-modality physics simulator, 5-mode Sentinel, DECF PyTorch architecture + ModDrop trainer, 15-subset Mondrian calibrator, 3-stage Recalibration Manager, FastAPI/WS engine, Live Edge adapter, and Epistemic Honesty Cockpit UI.

---

## Slide 04 — AI Track-Specific Guidance & Mandatory Checklist

| AI Checklist Item | Measured Implementation Detail |
| :--- | :--- |
| **Models Used** | Custom `DECFNetwork` (`179,081` params) + `ModDropMLP` & `NaiveEarlyFusion` baselines + Ridge Cross-Modal Sentinel (4 modalities × 7 subsets) + On-Demand `EpistemicNarrator` (`gemini-2.5-flash` / `rule-grounded-v1`) |
| **Model / Provider** | Local PyTorch (`cuda`) + Optional Google GenAI SDK (`google-genai`) |
| **Datasets** | `CoupledEnvironmentSimulator` (`PHYSICS_SEED=42`, hash `fa46d4f6d43a...`): 4 modalities × 6 features (24D), 5 classes, `4000` train / `800` val / `1500` cal / `1500` test |
| **Training Details** | `45` epochs, AdamW (`lr=2e-3`), cosine LR, ModDrop (`p_keep=0.55`, 20% continuous GIML degradation), LOO heteroscedastic NLL (`0.4` weight), `33.505s` |
| **Token Usage (3 Scenarios)** | Live 10 Hz perception uses **0 LLM tokens/frame**. On-demand narrator mean: `497.0` prompt + `376.67` output = `873.67` total tokens (`mode=live_api`, `2348.191 ms` mean latency) |
| **End-to-End Latency** | Pipeline CPU `p50=1.851 ms`, `p95=2.053 ms` (mean `1.924 ms/frame`) |
| **Hardware & Memory** | Trained on `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`PyTorch 2.14.0+cu130`, `45.83 MB` peak training memory); pipeline latency (`1.851 ms` p50 / `2.053 ms` p95) measured on CPU |
| **Multimodal Pipeline** | 4 residual encoders $\to$ 4-token MBT bottleneck $\to$ heteroscedastic reconstructors $\to$ per-modality + global Dirichlet heads $\to$ exact Dempster-Shafer fusion $\to$ 15-subset Mondrian CP |

### 3-Scenario LLM Narrator Telemetry (`0` LLM tokens/frame in live 10 Hz loop)

| Scenario | Operational Gate | Prompt Tokens | Output Tokens | Total Tokens | Latency | Execution Mode |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `S1_FULL_SENSORS_NOMINAL` | `AUTONOMOUS` | 473 | 305 | 778 | 1761.612 ms | `live_api` |
| `S2_CAMERA_OCCLUDED_AUDIO_NOISY` | `INFERRED_ADVISORY` | 514 | 440 | 954 | 3395.145 ms | `live_api` |
| `S3_POST_OUTAGE_DRIFT_RECOVERY` | `INFERRED_ADVISORY` | 504 | 385 | 889 | 1887.817 ms | `live_api` |

### 15-Subset Ablation Matrix (`N=1500` test samples)

| Subset | Active | DECF Acc | ModDrop MLP | Naive Acc | DECF Cov | Marginal Cov | Avg \|C\| | Mean Vacuity |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V+A+I+P` (`1111`) | 4 | 95.0% | 95.5% | 96.9% | 95.0% | 95.0% | 1.00 | 0.0030 |
| `V+A+I` (`1110`) | 3 | 94.7% | 95.1% | 91.4% | 94.7% | 94.7% | 1.00 | 0.0080 |
| `V+A+P` (`1101`) | 3 | 94.9% | 94.7% | 77.7% | 94.9% | 94.9% | 1.00 | 0.0070 |
| `V+I+P` (`1011`) | 3 | 94.5% | 95.3% | 64.0% | 94.5% | 94.5% | 1.00 | 0.0088 |
| `A+I+P` (`0111`) | 3 | 93.9% | 93.9% | 73.3% | 93.9% | 93.9% | 1.00 | 0.0122 |
| `V+A` (`1100`) | 2 | 94.2% | 94.0% | 69.9% | 94.2% | 94.2% | 1.00 | 0.0227 |
| `V+I` (`1010`) | 2 | 94.3% | 94.1% | 54.2% | 94.3% | 94.3% | 1.00 | 0.0283 |
| `V+P` (`1001`) | 2 | 93.9% | 94.5% | 62.4% | 93.9% | 93.9% | 1.00 | 0.0244 |
| `A+I` (`0110`) | 2 | 92.6% | 92.9% | 59.3% | 92.6% | 92.6% | 1.00 | 0.0403 |
| `A+P` (`0101`) | 2 | 92.5% | 92.1% | 51.9% | 92.5% | 92.5% | 1.00 | 0.0348 |
| `I+P` (`0011`) | 2 | 92.4% | 92.3% | 49.3% | 92.4% | 92.4% | 1.00 | 0.0408 |
| `V` (`1000`) | 1 | 93.1% | 92.2% | 50.8% | 93.1% | 93.1% | 1.00 | 0.1068 |
| `A` (`0100`) | 1 | 85.9% | 86.7% | 26.7% | 88.6% | 85.9% | 1.05 | 0.1454 |
| `I` (`0010`) | 1 | 83.5% | 83.5% | 31.1% | 90.0% | 83.5% | 1.21 | 0.1733 |
| `P` (`0001`) | 1 | 88.3% | 88.1% | 45.1% | 89.0% | 88.3% | 1.02 | 0.1444 |

---

## Slide 05 — Impact & 5-Minute Demo Flow

### Key Quantitative Wins
- **Head-to-Head vs. Matched-Capacity `ModDrop MLP`:** DECF matches `ModDrop MLP` on partial-modality accuracy (`92.04%` vs. `92.11%`; 1-sensor `87.65%`) while adding calibrated 15-subset Mondrian conformal sets, cross-modal uncertainty reconstruction, and 3-stage bias-canceling recalibration (supporting context: **+34.40 pp** over Naive Early Fusion's `57.65%`).
- **15-Subset Coverage Target & Empirical Floor:** `92.91%` mean coverage (targets 90% nominal per mask), **88.6–95.0%** measured range (`88.60%` floor vs. `83.47%` Marginal Split-CP), full-vs-partial gap `2.24%`.
- **Cross-Modal Reconstruction:** `0.3141` RMSE vs. `1.0073` zero-impute (**-68.82%**), `89.05%` 90%-interval coverage ($r=0.3922$).
- **Monotonic Epistemic Vacuity:** $u(4)=0.0030 < u(3)=0.0090 < u(2)=0.0319 < u(1)=0.1425$; missing sensor exact $u^{(m)}=1.000$ (`max_err=0.0`).
- **3-Stage Recalibration Handshake:** Cuts post-outage bias error by **-82.78%** and re-entry max step jump by **-83.07%**.

### 5-Minute Live Demo Script
- **0:00 – 0:45 | Problem:** Introduce silent sensor failure and the data trust gap.
- **0:45 – 2:15 | Live Cockpit + Camera Occlusion + Oracle Peek:** Run `camera_occlusion_recovery`, watch Vision flip from solid emerald `OBSERVED` to dashed amber `AI-INFERRED` with 45° hatched `±1.645σ` bands, toggle **Oracle Peek** to reveal the white hidden ground-truth line tracked inside the conformal envelope.
- **2:15 – 3:15 | 3-Stage Recalibration Handshake:** Trigger recovery with `+1.5σ` post-outage bias; walk through `QUARANTINE -> BIAS AUDIT -> TRUST RAMP -> OBSERVED` with cyan shrinking bands.
- **3:15 – 4:05 | Live Browser Webcam Test:** Enable **Live Edge**, anchor 15 room baseline frames, cover the webcam with a hand (or click `Sim Occlusion`), and watch real-time `AI-INFERRED` reconstruction from surviving channels.
- **4:05 – 4:45 | 15-Subset Ablation & LLM Operator Brief:** Open **15-Subset Benchmarks** tab and **Operator Brief** slide-over drawer showing strictly separated `Directly Observed Facts` vs. `AI-Inferred Estimates`.
- **4:45 – 5:00 | Takeaways:** 90% nominal coverage (`88.6%` empirical floor) across all 15 modality subsets, 0 LLM tokens/frame in perception, `2.05 ms` p95 latency.

---

## Mandatory SNH'26 AI & Third-Party Disclosure
- **Open-Source Frameworks & Libraries:** PyTorch (`2.14.0+cu130`), NumPy, SciPy, scikit-learn, Pydantic v2, FastAPI, Uvicorn, WebSockets, OpenCV (`opencv-python-headless`), Next.js, React, Tailwind CSS, Google GenAI SDK (`google-genai`).
- **AI-Assisted Development Disclosure:** System architecture synthesis, implementation scaffolding, and verification scripting were accelerated using Gemini / Antigravity coding agents alongside an independent Claude pre-submission code audit; all physics models, DECF network weights, conformal calibration quantiles, and benchmark metrics were executed, trained, and verified locally on real code and test suites (full pytest suite + Gate 1–6 verification).
