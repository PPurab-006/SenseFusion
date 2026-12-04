"""Async 10 Hz streaming engine managing REPLAY and LIVE_EDGE inference & WS broadcast."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterator, Optional

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

from backend.api.schemas import (
    EventSeverity,
    IncidentBrief,
    InjectFaultRequest,
    LiveEdgeInput,
    RecoverFaultRequest,
    ScenarioMetadata,
    StreamControlRequest,
    StreamMode,
    StreamPacket,
    StreamState,
    SystemEvent,
)
from backend.core.config import ARTIFACTS_DIR, MODALITIES, get_artifacts_dir
from backend.core.contracts import (
    DECFInferenceResult,
    FaultSpec,
    FaultType,
    ModalityName,
    MultiModalFrame,
    OperationalGate,
    RawModalitySample,
    RecalibrationStage,
    SensorStatus,
)
from backend.core.fault_injector import (
    ChaosFaultInjector,
    scenario_camera_occlusion_and_recovery,
    scenario_multi_degradation_cascade,
    scenario_silent_drift_and_contradiction,
)
from backend.core.live_adapter import LiveEdgeAdapter
from backend.core.narrator import EpistemicNarrator
from backend.core.pipeline import SenseFusionPipeline
from backend.core.simulator import CoupledEnvironmentSimulator

SCENARIOS: dict[str, ScenarioMetadata] = {
    "camera_occlusion_recovery": ScenarioMetadata(
        id="camera_occlusion_recovery",
        name="Camera Occlusion & Drift Recovery",
        description="Clean navigation -> Vision Hard Dropout -> Recovery with lingering post-outage bias caught by 3-Stage Handshake.",
        fault_timeline=[
            {
                "modality": "vision",
                "fault_type": "HARD_DROPOUT",
                "start_step": 60,
                "end_step": 149,
                "post_recovery_bias": 0.85,
            }
        ],
        demo_talking_points=[
            "Vision drops to 0.0 reliability; DECF reconstructs vision from surviving audio/IMU/proximity.",
            "Returning camera carries post-outage calibration bias caught by Quarantine -> Bias Audit -> Trust Ramp.",
        ],
    ),
    "multi_degradation_cascade": ScenarioMetadata(
        id="multi_degradation_cascade",
        name="Multi-Modality Degradation Cascade",
        description="Clean -> Audio SNR Noise Blast -> Vision Frozen Stale -> Simultaneous dual degradation -> Recovery.",
        fault_timeline=[
            {"modality": "audio", "fault_type": "SNR_DEGRADED", "start_step": 45, "end_step": 159},
            {"modality": "vision", "fault_type": "FROZEN_STALE", "start_step": 95, "end_step": 179},
        ],
        demo_talking_points=[
            "Continuous GIML reliability downweights noisy audio while keeping IMU/proximity observed.",
            "Mondrian conformal sets widen smoothly under dual sensor failure without under-covering.",
        ],
    ),
    "silent_drift_contradiction": ScenarioMetadata(
        id="silent_drift_contradiction",
        name="Silent Bias Drift & Contradiction Spike",
        description="Clean -> Proximity gradual Bias Drift -> IMU Contradiction Spike amidst genuine scene transitions.",
        fault_timeline=[
            {"modality": "proximity_env", "fault_type": "BIAS_DRIFT", "start_step": 50, "end_step": 139},
            {"modality": "vibration_imu", "fault_type": "CONTRADICTION_SPIKE", "start_step": 175, "end_step": 215},
        ],
        demo_talking_points=[
            "EWMA cross-modal residual detects silent progressive drift within <= 12 frames.",
            "Pairwise leave-one-out consensus isolates IMU contradiction without blaming healthy sensors.",
        ],
    ),
    "free_sandbox": ScenarioMetadata(
        id="free_sandbox",
        name="Free Sandbox (Manual Chaos)",
        description="Continuous clean multimodal stream with realistic regime transitions; inject or recover any fault live.",
        fault_timeline=[],
        demo_talking_points=[
            "Inject any of the 5 fault modes live on any modality and observe instant Sentinel isolation.",
            "Trigger recovery with post-recovery bias to inspect the live 3-Stage Recalibration Handshake.",
        ],
    ),
}


class StreamManager:
    """Thread/async-safe 10 Hz streaming engine for REPLAY and LIVE_EDGE modes."""

    def __init__(
        self,
        artifacts_dir: Optional[Path] = None,
        device: str = "cpu",
        episode_length: int = 300,
    ) -> None:
        self.artifacts_dir = artifacts_dir or get_artifacts_dir()
        self.episode_length = episode_length
        self.pipeline = SenseFusionPipeline.from_artifacts(self.artifacts_dir, device=device)
        self.simulator = CoupledEnvironmentSimulator()
        self.live_adapter = LiveEdgeAdapter(stats_path=self.artifacts_dir / "dataset_stats.json")
        self.narrator = EpistemicNarrator()

        bench_path = self.artifacts_dir / "benchmark_results.json"
        cov_floor = 88.6
        if bench_path.exists():
            try:
                bench_raw = json.loads(bench_path.read_text(encoding="utf-8"))
                min_cov = bench_raw.get("ablation", {}).get("summary", {}).get("min_subset_coverage")
                if min_cov is not None:
                    cov_floor = round(float(min_cov) * 100.0, 1)
            except Exception:
                pass
        self.coverage_floor_pct: float = cov_floor
        self.coverage_nominal_pct: float = round((1.0 - float(self.pipeline.conformal.alpha)) * 100.0, 1)

        self.mode: StreamMode = StreamMode.REPLAY
        self.scenario: str = "free_sandbox"
        self.running: bool = True
        self.speed: float = 1.0
        self.oracle_peek: bool = False
        self.step: int = 0
        self._episode_seed: int = 101

        self.active_source: str = "replay_sim"
        self.source_label: str = "REPLAY SIM"
        self.modality_origins: dict[str, str] = self._default_origins_for_source("replay_sim")
        self._last_external_ingest_t: float = 0.0
        self._last_gazebo_ingest_t: float = 0.0
        self._live_step_counter: int = 0
        self._last_packet: Optional[StreamPacket] = None

        if self.pipeline.domain_name == "DRONE_GAZEBO":
            self.injector = ChaosFaultInjector(
                [],
                channel_scales=self.pipeline.std_by_mod,
                channel_centers=self.pipeline.mean_by_mod,
            )
        else:
            self.injector = ChaosFaultInjector([])
        self._frame_iter: Iterator[MultiModalFrame] = self._build_episode_iter()

        self.history: deque[DECFInferenceResult] = deque(maxlen=120)
        self.events: deque[SystemEvent] = deque(maxlen=60)
        self._last_result: Optional[DECFInferenceResult] = None
        self._event_seq: int = 0

        self._tick_times: deque[float] = deque(maxlen=25)
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._loop_task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()

    async def switch_model_domain(self, domain: str) -> StreamState:
        """Hot-swap active DECF model domain between STREET_HAZARD and DRONE_GAZEBO."""
        repo_root = Path(__file__).resolve().parents[2]

        if domain == "DRONE_GAZEBO":
            if (time.monotonic() - self._last_gazebo_ingest_t) > 5.0:
                raise ValueError(
                    "Gazebo drone simulation not detected. Start Gazebo + bridge_node.py first."
                )
            target_dir = repo_root / "sim" / "gazebo_bridge" / "artifacts_drone"
        elif domain == "STREET_HAZARD":
            target_dir = repo_root / "artifacts"
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        if not (target_dir / "decf_model.pt").exists():
            raise ValueError(f"Model checkpoint not found in {target_dir}")

        async with self._lock:
            self.artifacts_dir = target_dir
            self.pipeline = SenseFusionPipeline.from_artifacts(
                self.artifacts_dir,
                device=str(self.pipeline.device),
            )
            self.live_adapter = LiveEdgeAdapter(stats_path=self.artifacts_dir / "dataset_stats.json")

            bench_path = self.artifacts_dir / "benchmark_results.json"
            cov_floor = 88.6
            if bench_path.exists():
                try:
                    bench_raw = json.loads(bench_path.read_text(encoding="utf-8"))
                    min_cov = bench_raw.get("ablation", {}).get("summary", {}).get("min_subset_coverage")
                    if min_cov is not None:
                        cov_floor = round(float(min_cov) * 100.0, 1)
                except Exception:
                    pass
            self.coverage_floor_pct = cov_floor
            self.coverage_nominal_pct = round((1.0 - float(self.pipeline.conformal.alpha)) * 100.0, 1)

            if self.pipeline.domain_name == "DRONE_GAZEBO":
                self.injector = ChaosFaultInjector(
                    [],
                    channel_scales=self.pipeline.std_by_mod,
                    channel_centers=self.pipeline.mean_by_mod,
                )
            else:
                self.injector = ChaosFaultInjector([])

            self.history.clear()
            self.step = 0
            self._live_step_counter = 0
            self._last_packet = None
            if self.pipeline.domain_name == "STREET_HAZARD":
                self.mode = StreamMode.REPLAY
                self._last_external_ingest_t = 0.0
                self.active_source = "replay_sim"
                self.source_label = "REPLAY SIM"
                self.modality_origins = self._default_origins_for_source("replay_sim")
            self._frame_iter = self._build_episode_iter()
            self._emit_event(
                self.step,
                0,
                "scenario_change",
                EventSeverity.INFO,
                f"Switched active model domain to {self.pipeline.domain_name}.",
            )
            return self.get_stream_state()

    def _scenario_faults(self, scenario_id: str) -> list[FaultSpec]:
        if scenario_id == "camera_occlusion_recovery":
            return scenario_camera_occlusion_and_recovery()
        if scenario_id == "multi_degradation_cascade":
            return scenario_multi_degradation_cascade()
        if scenario_id == "silent_drift_contradiction":
            return scenario_silent_drift_and_contradiction()
        return []

    def _build_episode_iter(self) -> Iterator[MultiModalFrame]:
        return self.simulator.stream_episode(
            length=self.episode_length,
            seed=self._episode_seed,
            scenario_name="default",
        )

    def _next_event_id(self) -> str:
        self._event_seq += 1
        return f"evt_{self._event_seq:05d}"

    def _emit_event(
        self,
        step: int,
        timestamp_ms: int,
        category: str,
        severity: EventSeverity,
        message: str,
        modality: Optional[str] = None,
    ) -> SystemEvent:
        ev = SystemEvent(
            id=self._next_event_id(),
            step=step,
            timestamp_ms=timestamp_ms,
            category=category,
            severity=severity,
            modality=modality,
            message=message,
        )
        self.events.append(ev)
        return ev

    def _diff_events(
        self,
        prev: Optional[DECFInferenceResult],
        curr: DECFInferenceResult,
    ) -> list[SystemEvent]:
        new_events: list[SystemEvent] = []
        if prev is None:
            return new_events

        for mod in MODALITIES:
            prev_st = prev.sensor_statuses[mod]
            curr_st = curr.sensor_statuses[mod]
            prev_flt = prev.detected_faults[mod]
            curr_flt = curr.detected_faults[mod]
            if prev_st != curr_st or prev_flt != curr_flt:
                if curr_st == SensorStatus.OBSERVED and prev_st != SensorStatus.OBSERVED:
                    new_events.append(
                        self._emit_event(
                            curr.step,
                            curr.timestamp_ms,
                            "fault_cleared",
                            EventSeverity.SUCCESS,
                            f"{mod} restored to OBSERVED (w={curr.reliability_weights[mod]:.2f}).",
                            modality=mod,
                        )
                    )
                elif curr_flt != FaultType.NONE and curr_st in (SensorStatus.MISSING, SensorStatus.DEGRADED):
                    sev = (
                        EventSeverity.CRITICAL
                        if curr_st == SensorStatus.MISSING
                        else EventSeverity.WARNING
                    )
                    new_events.append(
                        self._emit_event(
                            curr.step,
                            curr.timestamp_ms,
                            "fault_detected",
                            sev,
                            f"{mod} flagged {curr_st.value} ({curr_flt.value}, w={curr.reliability_weights[mod]:.2f}).",
                            modality=mod,
                        )
                    )

            prev_rec = prev.reconstructions[mod].recalibration_stage
            curr_rec = curr.reconstructions[mod].recalibration_stage
            if prev_rec != curr_rec:
                sev = (
                    EventSeverity.SUCCESS
                    if curr_rec == RecalibrationStage.NONE
                    else EventSeverity.INFO
                )
                new_events.append(
                    self._emit_event(
                        curr.step,
                        curr.timestamp_ms,
                        "recalibration_stage",
                        sev,
                        f"{mod} recalibration stage: {prev_rec.value} -> {curr_rec.value}.",
                        modality=mod,
                    )
                )

        if prev.operational_gate != curr.operational_gate:
            sev_map = {
                OperationalGate.AUTONOMOUS: EventSeverity.SUCCESS,
                OperationalGate.INFERRED_ADVISORY: EventSeverity.WARNING,
                OperationalGate.SAFE_DEFER: EventSeverity.CRITICAL,
            }
            new_events.append(
                self._emit_event(
                    curr.step,
                    curr.timestamp_ms,
                    "gate_transition",
                    sev_map[curr.operational_gate],
                    f"Operational gate switched: {prev.operational_gate.value} -> {curr.operational_gate.value}.",
                )
            )

        return new_events

    def _sanitize_for_peek(self, res: DECFInferenceResult) -> DECFInferenceResult:
        if self.oracle_peek:
            return res
        return res.model_copy(update={"oracle_clean_features": None, "true_label": None})

    def get_active_faults(self) -> list[FaultSpec]:
        active: list[FaultSpec] = []
        for spec in self.injector.faults:
            if spec.fault_type == FaultType.NONE:
                continue
            if spec.start_step <= self.step and (
                spec.end_step is None or self.step <= spec.end_step
            ):
                active.append(spec.model_copy(deep=True))
        return active

    @staticmethod
    def _default_origins_for_source(source_id: str) -> dict[str, str]:
        if source_id == "gazebo_x500":
            return {
                "vision": "GAZEBO CAMERA",
                "audio": "SYNTHETIC ROTOR PROXY",
                "vibration_imu": "GAZEBO IMU",
                "proximity_env": "GAZEBO LIDAR",
            }
        if source_id == "webcam_mic":
            return {
                "vision": "LIVE WEBCAM",
                "audio": "LIVE MICROPHONE",
                "vibration_imu": "SYNTHETIC COMPANION",
                "proximity_env": "SYNTHETIC COMPANION",
            }
        return {
            "vision": "SIMULATED STREAM",
            "audio": "SIMULATED STREAM",
            "vibration_imu": "SIMULATED STREAM",
            "proximity_env": "SIMULATED STREAM",
        }

    @staticmethod
    def _normalize_origins(raw_origins: Optional[dict[str, str]], fallback: dict[str, str]) -> dict[str, str]:
        out = dict(fallback)
        if not raw_origins:
            return out
        alias = {
            "vision": "vision",
            "audio": "audio",
            "imu": "vibration_imu",
            "vibration_imu": "vibration_imu",
            "proximity": "proximity_env",
            "proximity_env": "proximity_env",
        }
        for k, v in raw_origins.items():
            norm_k = alias.get(k)
            if norm_k and isinstance(v, str) and v.strip():
                out[norm_k] = v.strip()
        return out

    def get_stream_state(self) -> StreamState:
        fps = 0.0
        if len(self._tick_times) >= 2:
            span = self._tick_times[-1] - self._tick_times[0]
            if span > 1e-6:
                fps = float(len(self._tick_times) - 1) / span
        passthrough_live = (
            self.active_source == "gazebo_x500"
            and self.pipeline.domain_name == "DRONE_GAZEBO"
        )
        live_cal = True if passthrough_live else self.live_adapter.is_calibrated
        live_prog = 1.0 if passthrough_live else round(self.live_adapter.calibration_progress, 3)
        return StreamState(
            mode=self.mode,
            scenario=self.scenario,
            running=self.running,
            speed=self.speed,
            oracle_peek=self.oracle_peek,
            step=self.step,
            fps_actual=round(fps, 2),
            live_calibrated=live_cal,
            live_calibration_progress=live_prog,
            active_source=self.active_source,
            source_label=self.source_label,
            active_model_domain=self.pipeline.domain_name,
            modality_origins=dict(self.modality_origins),
            class_names=list(self.pipeline.class_names),
            coverage_floor_pct=self.coverage_floor_pct,
            coverage_nominal_pct=self.coverage_nominal_pct,
            gazebo_connected=(time.monotonic() - self._last_gazebo_ingest_t) <= 3.0,
        )

    def _build_packet(
        self,
        res: DECFInferenceResult,
        new_events: list[SystemEvent],
    ) -> StreamPacket:
        pkt = StreamPacket(
            type="frame",
            inference=self._sanitize_for_peek(res),
            stream_state=self.get_stream_state(),
            active_faults=self.get_active_faults(),
            new_events=new_events,
        )
        self._last_packet = pkt
        return pkt

    def _reset_internal(self, reset_live_cal: bool = False) -> None:
        self.pipeline.reset()
        self.injector.set_faults(self._scenario_faults(self.scenario))
        self.step = 0
        self._frame_iter = self._build_episode_iter()
        self.history.clear()
        self.events.clear()
        self._last_result = None
        self._tick_times.clear()
        self._live_step_counter = 0
        if self.mode == StreamMode.REPLAY:
            self.active_source = "replay_sim"
            self.source_label = "REPLAY SIM"
            self.modality_origins = self._default_origins_for_source("replay_sim")
        if reset_live_cal:
            self.live_adapter.reset_calibration()

    async def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._stop_event.clear()
            self._loop_task = asyncio.create_task(self._replay_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None

    async def register_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def unregister_ws(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def _broadcast_packet(self, packet: StreamPacket) -> None:
        if not self._clients:
            return
        text = packet.model_dump_json()
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(text)
            except (WebSocketDisconnect, RuntimeError, OSError) as exc:
                logger.debug("Removing closed WebSocket client during broadcast: %s", exc)
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def _step_replay_sync(self) -> StreamPacket:
        try:
            clean_frame = next(self._frame_iter)
        except StopIteration:
            # Loop cleanly to a fresh episode and clear prior-episode events
            self.pipeline.reset()
            self.injector.set_faults(self._scenario_faults(self.scenario))
            self._frame_iter = self._build_episode_iter()
            self.events.clear()
            self._last_result = None
            clean_frame = next(self._frame_iter)
            self._emit_event(
                clean_frame.step,
                clean_frame.timestamp_ms,
                "scenario_change",
                EventSeverity.INFO,
                f"Episode looped cleanly for scenario '{self.scenario}'.",
            )

        self.step = clean_frame.step
        corrupted = self.injector.apply(clean_frame)
        res = self.pipeline.process_frame(corrupted)
        self._tick_times.append(time.perf_counter())
        new_events = self._diff_events(self._last_result, res)
        self._last_result = res
        self.history.append(res)
        return self._build_packet(res, new_events)

    async def _replay_loop(self) -> None:
        next_deadline = time.monotonic()
        while not self._stop_event.is_set():
            ext_active = (time.monotonic() - self._last_external_ingest_t) < 1.0
            if self.running and self.mode == StreamMode.REPLAY and not ext_active:
                async with self._lock:
                    packet = self._step_replay_sync()
                await self._broadcast_packet(packet)
                interval = 0.1 / max(0.1, self.speed)
                next_deadline += interval
                now = time.monotonic()
                if next_deadline < now - interval:
                    next_deadline = now
                await asyncio.sleep(max(0.001, next_deadline - now))
            else:
                next_deadline = time.monotonic()
                await asyncio.sleep(0.05)

    async def apply_control(self, req: StreamControlRequest) -> StreamState:
        async with self._lock:
            action = req.action.lower().strip()
            if action == "start":
                self.running = True
            elif action == "pause":
                self.running = False
            elif action == "resume":
                self.running = True
            elif action == "reset":
                self._reset_internal(reset_live_cal=(self.mode == StreamMode.LIVE_EDGE))
                self._emit_event(
                    0,
                    0,
                    "scenario_change",
                    EventSeverity.INFO,
                    f"Stream reset ({self.mode.value} / {self.scenario}).",
                )
            elif action == "set_scenario":
                if req.scenario not in SCENARIOS:
                    raise ValueError(f"Unknown scenario '{req.scenario}'")
                self.scenario = req.scenario
                self.mode = StreamMode.REPLAY
                self._reset_internal()
                self._emit_event(
                    0,
                    0,
                    "scenario_change",
                    EventSeverity.INFO,
                    f"Switched scenario to '{self.scenario}'.",
                )
            elif action == "set_speed":
                if req.speed is not None:
                    self.speed = float(req.speed)
            elif action == "set_oracle_peek":
                if req.oracle_peek is not None:
                    self.oracle_peek = bool(req.oracle_peek)
            elif action == "set_mode":
                if req.mode is not None:
                    self.mode = req.mode
                    if self.mode == StreamMode.LIVE_EDGE:
                        self.pipeline.reset()
                        self.history.clear()
                        self._last_result = None
                        self.step = 0
                        self._live_step_counter = 0
                        if (time.monotonic() - self._last_gazebo_ingest_t) >= 1.2:
                            self.active_source = "webcam_mic"
                            self.source_label = "WEBCAM + MIC"
                            self.modality_origins = self._default_origins_for_source("webcam_mic")
                    else:
                        self._last_gazebo_ingest_t = 0.0
                        self._last_external_ingest_t = 0.0
                        self.active_source = "replay_sim"
                        self.source_label = "REPLAY SIM"
                        self.modality_origins = self._default_origins_for_source("replay_sim")
                        self._reset_internal()
                    self._emit_event(
                        self.step,
                        0,
                        "scenario_change",
                        EventSeverity.INFO,
                        f"Switched stream mode to {self.mode.value}.",
                    )
            else:
                raise ValueError(f"Unsupported control action '{req.action}'")
            return self.get_stream_state()

    async def inject_fault(self, req: InjectFaultRequest) -> dict[str, Any]:
        async with self._lock:
            # Keep faults targeting other modalities; replace any prior fault on req.modality
            remaining = [
                f for f in self.injector.faults if f.modality != req.modality
            ]
            start_s = self.step
            end_s = (
                start_s + req.duration_steps - 1
                if req.duration_steps is not None
                else None
            )
            new_spec = FaultSpec(
                modality=req.modality,
                fault_type=req.fault_type,
                severity=req.severity,
                start_step=start_s,
                end_step=end_s,
                post_recovery_bias=req.post_recovery_bias,
            )
            remaining.append(new_spec)
            self.injector.faults = remaining
            ev = self._emit_event(
                self.step,
                self.step * 100,
                "fault_detected",
                EventSeverity.WARNING,
                f"Manual fault injected on {req.modality.value}: {req.fault_type.value} (sev={req.severity:.2f}).",
                modality=req.modality.value,
            )
            return {
                "status": "injected",
                "fault": new_spec.model_dump(mode="json"),
                "event": ev.model_dump(mode="json"),
            }

    async def recover_fault(self, req: RecoverFaultRequest) -> dict[str, Any]:
        async with self._lock:
            found = False
            mod_name = req.modality.value
            for spec in self.injector.faults:
                if spec.modality == req.modality and (
                    spec.end_step is None or self.step <= spec.end_step
                ):
                    if self.step > spec.start_step:
                        spec.end_step = self.step - 1
                    else:
                        spec.end_step = spec.start_step
                    spec.post_recovery_bias = req.post_recovery_bias
                    found = True
            if not found:
                self.injector._post_recovery_offsets[mod_name] = float(req.post_recovery_bias)
                if req.post_recovery_bias == 0.0:
                    self.injector._frozen_latched[mod_name] = None
            elif req.post_recovery_bias == 0.0:
                self.injector._post_recovery_offsets[mod_name] = 0.0
                self.injector._frozen_latched[mod_name] = None
            ev = self._emit_event(
                self.step,
                self.step * 100,
                "fault_cleared",
                EventSeverity.INFO,
                f"Recovery triggered on {req.modality.value} (post_recovery_bias={req.post_recovery_bias:.2f}).",
                modality=req.modality.value,
            )
            return {
                "status": "recovered" if found else "no_active_fault",
                "modality": req.modality.value,
                "post_recovery_bias": req.post_recovery_bias,
                "event": ev.model_dump(mode="json"),
            }

    async def clear_all_faults(self) -> dict[str, Any]:
        async with self._lock:
            self.injector.set_faults([])
            ev = self._emit_event(
                self.step,
                self.step * 100,
                "fault_cleared",
                EventSeverity.INFO,
                "Cleared all active faults.",
            )
            return {"status": "cleared", "event": ev.model_dump(mode="json")}

    async def reset_live_calibration(self) -> StreamState:
        async with self._lock:
            self.live_adapter.reset_calibration()
            self.pipeline.reset()
            self._emit_event(
                self.step,
                self.step * 100,
                "live_calibration",
                EventSeverity.INFO,
                "Live room baseline calibration reset (collecting 15 baseline frames).",
            )
            return self.get_stream_state()

    def _adapt_direct_physical(self, payload: LiveEdgeInput) -> MultiModalFrame:
        """Build MultiModalFrame directly in domain physical units (for trained Gazebo/external models)."""
        step = self._live_step_counter
        self._live_step_counter += 1
        ts_ms = payload.timestamp_ms if payload.timestamp_ms is not None else int(time.time() * 1000)

        raw_inputs = {
            "vision": payload.vision,
            "audio": payload.audio,
            "vibration_imu": payload.vibration_imu,
            "proximity_env": payload.proximity_env,
        }
        samples: dict[str, RawModalitySample] = {}
        for mod in MODALITIES:
            vals = raw_inputs[mod]
            if mod == "vision" and payload.camera_occluded_hint:
                samples[mod] = RawModalitySample(
                    modality=ModalityName(mod),
                    timestamp_ms=ts_ms,
                    available=False,
                    values=None,
                )
            elif vals is not None and all(math.isfinite(x) for x in vals):
                samples[mod] = RawModalitySample(
                    modality=ModalityName(mod),
                    timestamp_ms=ts_ms,
                    available=True,
                    values=[float(v) for v in vals],
                )
            else:
                samples[mod] = RawModalitySample(
                    modality=ModalityName(mod),
                    timestamp_ms=ts_ms,
                    available=False,
                    values=None,
                )

        return MultiModalFrame(
            step=step,
            timestamp_ms=ts_ms,
            true_label=None,
            oracle_clean_features=None,
            samples=samples,
        )

    async def ingest_live_edge(
        self,
        payload: LiveEdgeInput,
        from_ws: bool = False,
    ) -> StreamPacket:
        should_broadcast = True
        async with self._lock:
            now_t = time.monotonic()
            req_source = payload.source_id or ("webcam_mic" if from_ws else "webcam_mic")

            if req_source == "gazebo_x500":
                self._last_gazebo_ingest_t = now_t
                if self.pipeline.domain_name != "DRONE_GAZEBO":
                    if self._last_packet is not None:
                        return self._last_packet
                    raise ValueError(
                        "Gazebo stream ignored while STREET_HAZARD is active."
                    )

            # Prevent 20 Hz dual-producer collision: ignore browser webcam/WS frames while Gazebo streams
            if (now_t - self._last_gazebo_ingest_t) < 1.2 and req_source != "gazebo_x500":
                if self._last_packet is not None:
                    return self._last_packet

            self._last_external_ingest_t = now_t

            self.active_source = req_source
            self.source_label = payload.source_label or (
                "GAZEBO X500 (ROS 2)" if req_source == "gazebo_x500" else "WEBCAM + MIC"
            )
            default_origins = self._default_origins_for_source(req_source)
            self.modality_origins = self._normalize_origins(payload.modality_origins, default_origins)

            was_cal = self.live_adapter.is_calibrated
            self.mode = StreamMode.LIVE_EDGE

            use_direct = payload.passthrough_raw or (
                req_source == "gazebo_x500" and self.pipeline.domain_name == "DRONE_GAZEBO"
            )
            if use_direct:
                frame = self._adapt_direct_physical(payload)
            else:
                frame = self.live_adapter.adapt(
                    vision=payload.vision,
                    audio=payload.audio,
                    vibration_imu=payload.vibration_imu,
                    proximity_env=payload.proximity_env,
                    camera_occluded_hint=payload.camera_occluded_hint,
                    timestamp_ms=payload.timestamp_ms,
                )
            # Apply active browser Chaos Control Deck overrides onto live/Gazebo stream
            frame = self.injector.apply(frame)
            self.step = frame.step
            res = self.pipeline.process_frame(frame)
            self._tick_times.append(time.perf_counter())
            new_events = self._diff_events(self._last_result, res)
            if not use_direct and not was_cal and self.live_adapter.is_calibrated:
                new_events.append(
                    self._emit_event(
                        res.step,
                        res.timestamp_ms,
                        "live_calibration",
                        EventSeverity.SUCCESS,
                        "Live 15-frame room baseline calibrated cleanly.",
                    )
                )
            self._last_result = res
            self.history.append(res)
            packet = self._build_packet(res, new_events)

        if should_broadcast:
            await self._broadcast_packet(packet)
        return packet

    async def get_history_snapshot(self, limit: int = 120) -> dict[str, Any]:
        async with self._lock:
            frames = [
                self._sanitize_for_peek(f).model_dump(mode="json")
                for f in list(self.history)[-limit:]
            ]
            evts = [e.model_dump(mode="json") for e in list(self.events)]
            return {
                "stream_state": self.get_stream_state().model_dump(mode="json"),
                "active_faults": [f.model_dump(mode="json") for f in self.get_active_faults()],
                "frames": frames,
                "events": evts,
            }

    async def generate_incident_brief(self, scenario_override: Optional[str] = None) -> IncidentBrief:
        async with self._lock:
            if not self.history:
                # Step once so there is always a live frame to narrate
                self._step_replay_sync()
            latest = self.history[-1]
            recent = list(self.history)[-15:]
            evts = list(self.events)[-10:]
            label = scenario_override or f"{self.mode.value}:{self.scenario}"

        # Run potentially blocking Gemini API call outside the asyncio lock
        return await asyncio.to_thread(
            self.narrator.generate_brief,
            latest,
            recent,
            evts,
            label,
        )
