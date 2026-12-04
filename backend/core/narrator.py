"""Thin on-demand LLM Epistemic Incident Narrator with deterministic fallback."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from google.genai.errors import APIError

logger = logging.getLogger(__name__)

from backend.api.schemas import IncidentBrief, NarratorTelemetry, SystemEvent
from backend.core.config import ARTIFACTS_DIR, MODALITIES
from backend.core.contracts import (
    DECFInferenceResult,
    FaultSpec,
    FaultType,
    ModalityName,
    OperationalGate,
    RecalibrationStage,
    SensorStatus,
)
from backend.core.fault_injector import ChaosFaultInjector
from backend.core.pipeline import SenseFusionPipeline
from backend.core.simulator import CoupledEnvironmentSimulator

_SYSTEM_INSTRUCTION = (
    "You are the SenseFusion Epistemic Incident Narrator. Summarize multimodal sensor health, "
    "clearly separating direct OBSERVED facts from AI_INFERRED / BLENDED_RECALIBRATING estimates, "
    "explaining conformal set width, vacuity, and why the TAO operational gate is active. "
    "Respond strictly as compact JSON with keys: headline, epistemic_summary, observed_facts (list[str]), "
    "inferred_estimates (list[str]), recommended_action (str)."
)


def _approx_tokens(text: str) -> int:
    # Compact JSON has few spaces, so approximate BPE tokenization via ~3.8 chars/token
    # (or word-based fallback if text is sparse).
    return max(1, int(round(max(len(text) / 3.8, len(text.split()) * 1.33))))


class EpistemicNarrator:
    """Generates structured IncidentBriefs strictly on-demand (0 tokens in 10 Hz loop)."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        allow_live: bool = True,
        timeout_ms: int = 20000,
    ) -> None:
        self.model_name = model_name
        self.allow_live = allow_live
        self.timeout_ms = timeout_ms

    def build_prompt_payload(
        self,
        latest: DECFInferenceResult,
        recent_frames: Sequence[DECFInferenceResult],
        recent_events: Sequence[SystemEvent],
        scenario_label: str,
    ) -> dict[str, Any]:
        """Compress inference state + 15-frame window + recent events into ~180-280 tokens."""
        win = list(recent_frames[-15:]) if recent_frames else [latest]
        mean_vac = sum(f.combined_vacuity for f in win) / float(len(win))
        mean_integrity = sum(f.epistemic_integrity for f in win) / float(len(win))

        modalities_compact: dict[str, dict[str, Any]] = {}
        for mod in MODALITIES:
            rec = latest.reconstructions[mod]
            modalities_compact[mod] = {
                "status": latest.sensor_statuses[mod].value,
                "origin": rec.origin.value,
                "w": round(latest.reliability_weights[mod], 3),
                "fault": latest.detected_faults[mod].value,
                "vacuity": round(latest.per_modality_vacuity[mod], 3),
                "recal_stage": rec.recalibration_stage.value,
                "recal_prog": round(rec.recalibration_progress, 2),
                "bias_norm": round(rec.estimated_bias_norm, 3),
                "donors": rec.source_modalities,
            }

        return {
            "scenario": scenario_label,
            "step": latest.step,
            "prediction": {
                "class": latest.predicted_label,
                "confidence": round(max(latest.class_probabilities), 3),
                "conformal_set": latest.conformal_labels,
                "set_size": latest.conformal_set_size,
            },
            "epistemic": {
                "gate": latest.operational_gate.value,
                "integrity_pct": round(latest.epistemic_integrity, 1),
                "vacuity": round(latest.combined_vacuity, 3),
                "conflict": round(latest.dempster_conflict, 3),
                "window_avg_vacuity": round(mean_vac, 3),
                "window_avg_integrity_pct": round(mean_integrity, 1),
            },
            "modalities": modalities_compact,
            "recent_events": [
                {"step": ev.step, "cat": ev.category, "mod": ev.modality, "msg": ev.message}
                for ev in list(recent_events)[-4:]
            ],
        }

    @staticmethod
    def _dominant_uncertainty_source(latest: DECFInferenceResult) -> str:
        compromised = [
            (mod, latest.per_modality_vacuity[mod], latest.detected_faults[mod].value)
            for mod in MODALITIES
            if latest.sensor_statuses[mod] != SensorStatus.OBSERVED
        ]
        if not compromised:
            return f"Nominal aleatoric spread (combined vacuity={latest.combined_vacuity:.3f})"
        compromised.sort(key=lambda item: (-item[1], item[0]))
        parts = [f"{m} ({fault}, u={u:.2f})" for m, u, fault in compromised]
        return "; ".join(parts)

    def _deterministic_brief(
        self,
        latest: DECFInferenceResult,
        payload: dict[str, Any],
        prompt_text: str,
        scenario_label: str,
        t0: float,
    ) -> IncidentBrief:
        observed_facts: list[str] = []
        inferred_estimates: list[str] = []

        for mod in MODALITIES:
            rec = latest.reconstructions[mod]
            st = latest.sensor_statuses[mod]
            fault = latest.detected_faults[mod]
            w = latest.reliability_weights[mod]
            u_m = latest.per_modality_vacuity[mod]
            if st == SensorStatus.OBSERVED and rec.origin.value == "OBSERVED":
                observed_facts.append(
                    f"{mod}: OBSERVED (w={w:.2f}, u={u_m:.2f}, fault={fault.value})."
                )
            elif rec.recalibration_stage != RecalibrationStage.NONE:
                inferred_estimates.append(
                    f"{mod}: {rec.origin.value} in {rec.recalibration_stage.value} "
                    f"({rec.recalibration_progress * 100:.0f}%, bias_norm={rec.estimated_bias_norm:.2f}) "
                    f"backed by {rec.source_modalities or ['survivors']}."
                )
            else:
                donors = ", ".join(rec.source_modalities) if rec.source_modalities else "surviving streams"
                inferred_estimates.append(
                    f"{mod}: {rec.origin.value} due to {fault.value} (w={w:.2f}, u={u_m:.2f}) "
                    f"reconstructed from [{donors}]."
                )

        if not observed_facts:
            observed_facts.append("No raw modalities currently meet OBSERVED reliability criteria.")
        if not inferred_estimates:
            inferred_estimates.append("All 4 physical channels are directly observed; zero AI imputation active.")

        gate = latest.operational_gate
        cset_str = ", ".join(latest.conformal_labels)
        if gate == OperationalGate.AUTONOMOUS:
            headline = f"Nominal Autonomous Operation: {latest.predicted_label} (Integrity {latest.epistemic_integrity:.1f}%)"
            action = "Maintain autonomous perception loop; no sensor intervention required."
        elif gate == OperationalGate.INFERRED_ADVISORY:
            headline = (
                f"Advisory Inference Active: {latest.predicted_label} "
                f"({len(inferred_estimates)}/4 compensated, Conformal Set={latest.conformal_set_size})"
            )
            action = (
                "Operate under advisory caution; monitor AI-reconstructed streams and "
                "allow recalibration handshake to complete before resuming full autonomy."
            )
        else:
            headline = (
                f"SAFE_DEFER Triggered: Ambiguous State [{cset_str}] "
                f"(Vacuity {latest.combined_vacuity:.2f})"
            )
            action = (
                "Halt autonomous actuation and defer to human/safe fallback until damaged "
                "sensors recover or conformal ambiguity narrows."
            )

        summary = (
            f"Scene classified as {latest.predicted_label} with Mondrian conformal prediction set "
            f"[{cset_str}] (size={latest.conformal_set_size}). Combined vacuity is "
            f"{latest.combined_vacuity:.3f} (conflict={latest.dempster_conflict:.3f}) at "
            f"{latest.epistemic_integrity:.1f}% epistemic integrity, routing to {gate.value}."
        )

        dom_source = self._dominant_uncertainty_source(latest)
        synth_json = json.dumps(
            {
                "headline": headline,
                "epistemic_summary": summary,
                "observed_facts": observed_facts,
                "inferred_estimates": inferred_estimates,
                "recommended_action": action,
            }
        )
        latency_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)
        p_tok = _approx_tokens(prompt_text)
        o_tok = _approx_tokens(synth_json)

        return IncidentBrief(
            scenario_label=scenario_label,
            headline=headline,
            epistemic_summary=summary,
            observed_facts=observed_facts,
            inferred_estimates=inferred_estimates,
            recommended_action=action,
            active_gate=gate,
            dominant_uncertainty_source=dom_source,
            telemetry=NarratorTelemetry(
                provider="local-epistemic-synthesizer",
                model="rule-grounded-v1",
                mode="deterministic_fallback",
                prompt_tokens=p_tok,
                output_tokens=o_tok,
                total_tokens=p_tok + o_tok,
                latency_ms=round(latency_ms, 3),
                timestamp_ms=latest.timestamp_ms,
            ),
        )

    def generate_brief(
        self,
        latest: DECFInferenceResult,
        recent_frames: Sequence[DECFInferenceResult] = (),
        recent_events: Sequence[SystemEvent] = (),
        scenario_label: str = "live_session",
    ) -> IncidentBrief:
        """Synthesize an IncidentBrief via Gemini 2.5 Flash if configured, else deterministic fallback."""
        t0 = time.perf_counter()
        payload = self.build_prompt_payload(latest, recent_frames, recent_events, scenario_label)
        prompt_text = f"{_SYSTEM_INSTRUCTION}\nSTATE:\n{json.dumps(payload, separators=(',', ':'))}"

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.allow_live and api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                        max_output_tokens=512,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                )
                parsed = json.loads(response.text)
                usage = getattr(response, "usage_metadata", None)
                p_tok = int(getattr(usage, "prompt_token_count", 0) or _approx_tokens(prompt_text))
                o_tok = int(getattr(usage, "candidates_token_count", 0) or _approx_tokens(response.text))
                tot_tok = int(getattr(usage, "total_token_count", 0) or (p_tok + o_tok))
                latency_ms = (time.perf_counter() - t0) * 1000.0

                return IncidentBrief(
                    scenario_label=scenario_label,
                    headline=str(parsed["headline"]),
                    epistemic_summary=str(parsed["epistemic_summary"]),
                    observed_facts=[str(x) for x in parsed.get("observed_facts", [])],
                    inferred_estimates=[str(x) for x in parsed.get("inferred_estimates", [])],
                    recommended_action=str(parsed["recommended_action"]),
                    active_gate=latest.operational_gate,
                    dominant_uncertainty_source=self._dominant_uncertainty_source(latest),
                    telemetry=NarratorTelemetry(
                        provider="google-genai",
                        model=self.model_name,
                        mode="live_api",
                        prompt_tokens=p_tok,
                        output_tokens=o_tok,
                        total_tokens=tot_tok,
                        latency_ms=round(latency_ms, 3),
                        timestamp_ms=latest.timestamp_ms,
                    ),
                )
            except (APIError, ImportError, ValueError, KeyError, RuntimeError, TimeoutError, OSError) as exc:
                # Fall back seamlessly without interrupting operational serving
                logger.debug("Gemini API call unavailable; falling back to local synthesizer: %s", exc)

        return self._deterministic_brief(latest, payload, prompt_text, scenario_label, t0)


def run_narrator_scenarios(
    artifacts_dir: Optional[Path] = None,
    allow_live: bool = True,
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run EpistemicNarrator across 3 canonical incident scenarios and save telemetry."""
    art_dir = artifacts_dir or ARTIFACTS_DIR
    pipeline = SenseFusionPipeline.from_artifacts(artifacts_dir=art_dir, device="cpu")
    sim = CoupledEnvironmentSimulator()
    narrator = EpistemicNarrator(allow_live=allow_live)

    scenarios_cfg = [
        {
            "id": "S1_FULL_SENSORS_NOMINAL",
            "faults": [],
            "target_step": 35,
            "seed": 111,
        },
        {
            "id": "S2_CAMERA_OCCLUDED_AUDIO_NOISY",
            "faults": [
                FaultSpec(
                    modality=ModalityName.vision,
                    fault_type=FaultType.HARD_DROPOUT,
                    severity=1.0,
                    start_step=20,
                    end_step=60,
                ),
                FaultSpec(
                    modality=ModalityName.audio,
                    fault_type=FaultType.SNR_DEGRADED,
                    severity=0.85,
                    start_step=25,
                    end_step=60,
                ),
            ],
            "target_step": 40,
            "seed": 222,
        },
        {
            "id": "S3_POST_OUTAGE_DRIFT_RECOVERY",
            "faults": [
                FaultSpec(
                    modality=ModalityName.vision,
                    fault_type=FaultType.HARD_DROPOUT,
                    severity=1.0,
                    start_step=15,
                    end_step=35,
                    post_recovery_bias=1.5,
                )
            ],
            "target_step": 41,  # lands cleanly inside BIAS_AUDIT / TRUST_RAMP
            "seed": 333,
        },
    ]

    briefs: list[dict[str, Any]] = []
    for cfg in scenarios_cfg:
        pipeline.reset()
        inj = ChaosFaultInjector(cfg["faults"])
        frames = list(inj.inject_stream(sim.stream_episode(length=cfg["target_step"] + 1, seed=cfg["seed"])))
        history: list[DECFInferenceResult] = []
        for f in frames:
            history.append(pipeline.process_frame(f))

        brief = narrator.generate_brief(
            latest=history[-1],
            recent_frames=history[-15:],
            recent_events=[],
            scenario_label=cfg["id"],
        )
        briefs.append(brief.model_dump(mode="json"))

    live_count = sum(1 for b in briefs if b["telemetry"]["mode"] == "live_api")
    out_payload = {
        "architecture_note": (
            "Real-time 10 Hz DECF perception loop uses 0 LLM tokens/frame. "
            "EpistemicNarrator executes strictly on-demand for incident summaries."
        ),
        "live_api_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "execution_mode": "live_api" if live_count == len(briefs) else "deterministic_fallback",
        "scenarios": briefs,
        "aggregate_telemetry": {
            "total_scenarios": len(briefs),
            "mean_prompt_tokens": round(
                sum(b["telemetry"]["prompt_tokens"] for b in briefs) / float(len(briefs)), 2
            ),
            "mean_output_tokens": round(
                sum(b["telemetry"]["output_tokens"] for b in briefs) / float(len(briefs)), 2
            ),
            "mean_total_tokens": round(
                sum(b["telemetry"]["total_tokens"] for b in briefs) / float(len(briefs)), 2
            ),
            "mean_latency_ms": round(
                sum(b["telemetry"]["latency_ms"] for b in briefs) / float(len(briefs)), 3
            ),
            "realtime_perception_tokens_per_frame": 0,
        },
    }

    out_path = output_path if output_path is not None else (art_dir / "llm_token_telemetry.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload
