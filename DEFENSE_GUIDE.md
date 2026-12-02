# SenseFusion Technical Defense Guide (`SNH-AI-04`)

Quick-reference architecture map and mathematical defense sheet for judge Q&A.

---

## 1. File-by-File Code Map

### Backend Core (`backend/core/`)
- `config.py`: Locks domain constants — 4 modalities (`vision`, `audio`, `vibration_imu`, `proximity_env`), 6 features/modality (24D total), 5 scene classes, `PHYSICS_SEED = 42`, and 10 Hz timing.
- `contracts.py`: Strict Pydantic v2 schemas (`MultiModalFrame`, `SentinelFrameOutput`, `DECFInferenceResult`, `ModalityReconstruction`, `FaultSpec`) enforcing bounds, enum safety, and `oracle_clean_features` separation.
- `simulator.py`: `CoupledEnvironmentSimulator` with fixed-seed shared nonlinear physics $f_m(\mathbf{z})$ (~75–80% variance, cross-modal $R^2 \in [0.87, 0.94]$), modality-exclusive cues $\mathbf{u}_m$, AR(1) regime transitions ($\rho = 0.72$), and identical `physics_hash` across `train/val/cal/test`.
- `fault_injector.py`: Stateful `ChaosFaultInjector` implementing `HARD_DROPOUT`, `FROZEN_STALE`, `SNR_DEGRADED`, `BIAS_DRIFT`, `CONTRADICTION_SPIKE`, `post_recovery_bias`, and 3 canonical scenarios without mutating `oracle_clean_features`.
- `sentinel.py`: `SensorHealthSentinel` evaluating all 5 fault modes in `0.34 ms` p95 using all $2^3 - 1 = 7$ subset Ridge predictors per modality, pairwise leave-one-out consensus isolation, and DUAL-Health multi-modality jump suppression.
- `decf_model.py`: `DECFNetwork` (`179,081` params) with `torch.where(w > 0)` NaN isolation, 4-token reliability-biased MBT bottleneck, heteroscedastic Gaussian NLL reconstructors, and exact Subjective Logic / Dempster-Shafer fusion.
- `conformal.py`: `MondrianConformalCalibrator` over all 15 non-empty modality masks ($\alpha = 0.10, \lambda = 0.25$) with conservative degraded-sensor blending, plus `MarginalSplitConformalBaseline`.
- `recalibration.py`: `RecalibrationManager` executing `QUARANTINE` (3f) $\to$ `BIAS_AUDIT` (3f, $\text{NIS}_{\text{rec}} < 3.5$) $\to$ `TRUST_RAMP` (6f cosine blend) and locking persistent online bias $\hat{\boldsymbol{\delta}}_m$.
- `pipeline.py`: `SenseFusionPipeline` unifying Sentinel, Recalibration, DECF (with per-frame forward memoization, `3.01 ms` p95), Mondrian CP, and the 3-way TAO Operational Gate.
- `train.py`: Deterministic trainer (`45` epochs, ModDrop `p_keep=0.55` + 20% GIML degradation) + 15-subset ablation, Naive Early Fusion baseline, reconstruction, recalibration, and latency benchmarks.
- `live_adapter.py`: `LiveEdgeAdapter` anchoring 15 live room frames onto the `SAFE_CLEAR` manifold, detecting real dark/flat webcam occlusion or audio static/mute, and driving coupled companion modalities.
- `narrator.py`: `EpistemicNarrator` generating compact on-demand `IncidentBrief` JSON via `gemini-2.5-flash` or deterministic `rule-grounded-v1` fallback (`0` LLM tokens/frame in live loop).

### Backend Serving (`backend/api/`)
- `schemas.py`: API & WebSocket schemas (`StreamPacket`, `StreamState`, `SystemEvent`, `LiveEdgeInput`, `IncidentBrief`).
- `stream_manager.py`: Async 10 Hz loop (`REPLAY` & `LIVE_EDGE`), live fault inject/recover, strict `oracle_peek` sanitization, event diffing, and 120-frame / 60-event ring buffers.
- `main.py`: FastAPI app with CORS, lifespan artifact loading, 13 REST endpoints, and `/ws/stream`.

### Frontend Cockpit (`frontend/src/`)
- `lib/types.ts` & `lib/api.ts`: Strict TypeScript mirrors of Pydantic contracts and typed REST client.
- `lib/useSenseFusionStream.ts`: Initial `/api/stream/history` hydration, exponential-backoff auto-reconnecting WebSocket, and 80-frame ring buffer.
- `lib/useLiveEdgeCapture.ts`: Browser 80×60 canvas vision + WebAudio `AnalyserNode` 10 Hz feature extractor with `Sim Occlusion`, mute controls, and clean track teardown.
- `components/EpistemicWaveformSvg.tsx` & `ModalityCard.tsx`: Pure-SVG segmented waveforms (solid emerald `OBSERVED`, dashed amber + 45° hatch `±1.645σ` band `AI_INFERRED`, cyan `BLENDED_RECALIBRATING`, white `ORACLE TRUTH` overlay).
- `components/OperationalGateBanner.tsx`, `ConformalSetPanel.tsx`, `VacuityAttributionPanel.tsx`, `EventTimeline.tsx`: TAO gate bar, Dirichlet probability & conformal inclusion panel, vacuity attribution, and event feed.
- `components/ChaosControlDeck.tsx`, `LiveEdgePanel.tsx`, `BenchmarksView.tsx`, `IncidentBriefDrawer.tsx`: Interactive chaos controls, live webcam bar, 15-subset ablation explorer, and on-demand LLM brief drawer.

---

## 2. Judge Q&A Defense Sheet

**Q1: Why does Marginal Split Conformal fail when sensors drop out, and how does Mondrian CP fix it?**
Marginal Split-CP calibrates a single global quantile $\hat{q}_{\text{global}}$ on full 4-sensor inputs (`[1,1,1,1]`), where accuracy is ~95% and scores `1 - pi_y` are tiny (`q_global = 0.029`). When 2–3 sensors drop out, the conditional error distribution shifts, causing Marginal Split-CP to emit overconfident singleton sets and drop to **83.47%** coverage on single-sensor subsets (below the 85% floor). `MondrianConformalCalibrator` partitions calibration by the binary modality mask $\mathbf{s} \in \{0,1\}^4 \setminus \{\mathbf{0}\}$ (all 15 subsets), guaranteeing exact finite-sample $1 - \alpha$ coverage conditionally per missingness pattern (worst-case floor **88.60%**, mean **92.91%**).

**Q2: How does Dempster-Shafer fusion treat a missing sensor mathematically?**
Each modality head outputs evidence $\mathbf{e}^{(m)} = \text{Softplus}(\text{Head}_m(\mathbf{h}^{(m)})) \cdot w_m$ and Dirichlet concentration $\boldsymbol{\alpha}^{(m)} = \mathbf{e}^{(m)} + \mathbf{1}$. When $w_m = 0$, $\mathbf{e}^{(m)} = \mathbf{0} \implies \boldsymbol{\alpha}^{(m)} = \mathbf{1} \implies S^{(m)} = K = 5 \implies \mathbf{b}^{(m)} = \mathbf{0},\; u^{(m)} = 1.0$. In Subjective Logic / Dempster-Shafer combination, $(\mathbf{0}, 1.0)$ is the exact algebraic identity element: $b_k^{(a \oplus \text{vac})} = b_k^a$, $u^{(a \oplus \text{vac})} = u^a$, and conflict $C = 0$. Absent sensors inject zero spurious evidence while raising combined vacuity monotonically (`0.0030 → 0.0090 → 0.0319 → 0.1425`).

**Q3: How do you guarantee a NaN or corrupted sensor never leaks into DECF predictions?**
First, `SensorHealthSentinel` flags NaN/Inf or `available=False` immediately with $w_m = 0.0$. Inside `DECFNetwork.forward`, we apply `torch.where((w > 0) & torch.isfinite(x), x, 0.0)` *before* any linear layer (avoiding IEEE-754 `0.0 * NaN = NaN`), gate encoder tokens with $(1 - w_m)\mathbf{m}_{\text{miss}}^{(m)}$, and add $\log(\max(w_m, 10^{-4}))$ attention bias in the MBT bottleneck. Unit test `test_strict_mask_isolation_ignores_nan_when_w_zero` verifies bit-identical outputs when dropped channels contain `NaN`/`Inf`.

**Q4: How do you separate a genuine hazard transition from a sensor contradiction spike?**
`SensorHealthSentinel` combines DUAL-Health temporal jump consistency with pairwise leave-one-out Ridge consensus across all 7 non-empty subsets per modality. On a real scene switch (e.g., `SAFE_CLEAR -> EMERGENCY_SIREN_HAZARD`), $\ge 2$ modalities jump simultaneously while their pairwise cross-modal Normalized Innovation Squared (NIS) remains mutually consistent (`is_environmental_spike = True`), yielding a **0.05%** false-positive rate across 20 sharp switches. On a single-sensor `CONTRADICTION_SPIKE`, only the culprit disagrees with all surviving partners and is isolated in **0 frames** without blaming healthy peers.

**Q5: Why use a 3-Stage Recalibration Handshake instead of snapping back immediately when a sensor returns?**
Sensors returning from outages often carry thermal or calibration offsets (`post_recovery_bias`). Snapping back immediately injects a large state jump and systematic bias. Our `RecalibrationManager` holds `effective_w = 0` during **QUARANTINE** (3 frames), estimates $\hat{\boldsymbol{\delta}}_m = \text{mean}(\mathbf{x}_{\text{raw}} - \hat{\boldsymbol{\mu}})$ and verifies $\text{NIS}_{\text{rec}} < 3.5$ over 3 consecutive **BIAS_AUDIT** frames, then smoothly blends $\beta_k = \frac{1}{2}(1 - \cos(\pi k / 6))$ over 6 **TRUST_RAMP** frames while permanently locking $\hat{\boldsymbol{\delta}}_m$ — cutting post-outage bias error by **82.78%** and max step jump by **83.07%**.

**Q6: How does Live Edge browser webcam occlusion work without false alarms in normal room lighting?**
`LiveEdgeAdapter` anchors the first 15 live frames to learn the user's specific room luminance/edge/audio mean and variance, mapping normal fluctuations via bounded $\tanh$ deviations onto the `SAFE_CLEAR` manifold. When a hand covers the lens (`luminance_mean < 25%` and `edge_density < 30%` of room baseline), the adapter emits physical occlusion attenuation + grain, triggering `Sentinel` $\to$ `DECF` `AI_INFERRED` vision reconstruction within `0–1` frames while surviving channels stay `OBSERVED`.

**Q7: Why isn't an LLM inside the 10 Hz perception loop?**
Running an LLM at 10 Hz would introduce 300–1,500 ms latency, high token cost, and non-deterministic hallucinations in safety-critical control. SenseFusion runs pure PyTorch DECF + Mondrian CP in **3.01 ms p95** with **0 LLM tokens/frame**, and invokes `EpistemicNarrator` strictly on demand (`POST /api/narrator/brief`) with strict separation between `Directly Observed Facts` and `AI-Inferred Estimates`.

**Q8: How do you prevent data leakage and preserve conformal exchangeability?**
`CoupledEnvironmentSimulator` fixes all centroids, projections, and covariances under `PHYSICS_SEED = 42` (`physics_hash = fa46d4f6d43a...`) across `train/val/cal/test`, varying only trajectory seeds. Feature scalers and Sentinel Ridge weights are fit strictly on `train (4000)`, conformal quantiles strictly on `cal (1500)`, and all reported metrics on `test (1500)`. `SensorHealthSentinel` and `SenseFusionPipeline` never read `oracle_clean_features`, and `StreamManager` strips oracle fields from WebSocket packets whenever `oracle_peek = False`.
