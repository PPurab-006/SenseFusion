"""Unit tests for thin EpistemicNarrator and 3-scenario LLM token telemetry."""

from __future__ import annotations

import json
from pathlib import Path

from backend.api.schemas import IncidentBrief
from backend.core.config import ARTIFACTS_DIR
from backend.core.narrator import EpistemicNarrator, run_narrator_scenarios
from backend.core.pipeline import SenseFusionPipeline
from backend.core.simulator import CoupledEnvironmentSimulator


def test_narrator_deterministic_fallback_and_compact_prompt(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=20, seed=15))
    hist = [pipe.process_frame(f) for f in frames]

    narrator = EpistemicNarrator(allow_live=True)
    payload = narrator.build_prompt_payload(hist[-1], hist[-15:], [], "unit_test")
    assert payload["epistemic"]["gate"] == hist[-1].operational_gate.value
    assert len(payload["modalities"]) == 4

    brief = narrator.generate_brief(hist[-1], hist[-15:], [], "unit_test")
    assert isinstance(brief, IncidentBrief)
    assert brief.telemetry.mode == "deterministic_fallback"
    assert brief.telemetry.provider == "local-epistemic-synthesizer"
    assert brief.telemetry.prompt_tokens > 0
    assert brief.telemetry.output_tokens > 0
    assert brief.telemetry.total_tokens == brief.telemetry.prompt_tokens + brief.telemetry.output_tokens
    assert len(brief.observed_facts) >= 1
    assert len(brief.inferred_estimates) >= 1


def test_run_narrator_3_scenarios_saves_telemetry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # Copy artifacts pointer or run into real ARTIFACTS_DIR (safe idempotent overwrite)
    telemetry = run_narrator_scenarios(ARTIFACTS_DIR, allow_live=False)
    telem_file = ARTIFACTS_DIR / "llm_token_telemetry.json"
    assert telem_file.exists()

    loaded = json.loads(telem_file.read_text(encoding="utf-8"))
    assert loaded["aggregate_telemetry"]["realtime_perception_tokens_per_frame"] == 0
    assert loaded["aggregate_telemetry"]["total_scenarios"] == 3
    ids = [s["scenario_label"] for s in loaded["scenarios"]]
    assert ids == [
        "S1_FULL_SENSORS_NOMINAL",
        "S2_CAMERA_OCCLUDED_AUDIO_NOISY",
        "S3_POST_OUTAGE_DRIFT_RECOVERY",
    ]
    for s in loaded["scenarios"]:
        assert s["headline"]
        assert s["epistemic_summary"]
        assert s["telemetry"]["total_tokens"] > 0
    assert telemetry["execution_mode"] == "deterministic_fallback"
