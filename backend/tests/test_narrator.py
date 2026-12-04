"""Unit tests for thin EpistemicNarrator and 3-scenario LLM token telemetry."""

from __future__ import annotations

import json
import types
from pathlib import Path

from backend.api.schemas import IncidentBrief
from backend.core.config import ARTIFACTS_DIR
from backend.core.narrator import EpistemicNarrator, run_narrator_scenarios
from backend.core.pipeline import SenseFusionPipeline
from backend.core.simulator import CoupledEnvironmentSimulator

_FORBIDDEN_RAW_KEYS = {
    "raw_values",
    "reconstructed_values",
    "oracle_clean_features",
    "uncertainty_std",
    "pixels",
    "image",
    "frame_bytes",
    "pcm",
    "audio_samples",
    "vision",  # nested feature arrays — prompt uses modalities.{mod} metadata only
}


def _collect_all_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


def test_narrator_deterministic_fallback_and_compact_prompt(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=20, seed=15))
    hist = [pipe.process_frame(f) for f in frames]

    # Inject distinctive sentinel numbers into raw camera/mic features to verify zero leakage
    latest = hist[-1].model_copy(deep=True)
    latest.reconstructions["vision"].raw_values = [98.7654, 12.3456, 77.777, 1.0, 2.0, 3.0]
    latest.reconstructions["audio"].raw_values = [66.6666, 0.555, 0.444, 0.333, 1234.5, 0.111]

    narrator = EpistemicNarrator(allow_live=True)
    payload = narrator.build_prompt_payload(latest, hist[-15:], [], "unit_test")
    assert payload["epistemic"]["gate"] == latest.operational_gate.value
    assert len(payload["modalities"]) == 4

    # Verify narrator payload contains zero raw camera/mic arrays or feature keys
    payload_keys = _collect_all_keys(payload)
    assert payload_keys.isdisjoint({"raw_values", "reconstructed_values", "oracle_clean_features", "uncertainty_std"})
    assert set(payload["modalities"]["vision"].keys()) == {
        "status",
        "origin",
        "w",
        "fault",
        "vacuity",
        "recal_stage",
        "recal_prog",
        "bias_norm",
        "donors",
    }
    serialized = json.dumps(payload)
    assert "98.7654" not in serialized
    assert "1234.5" not in serialized

    brief = narrator.generate_brief(latest, hist[-15:], [], "unit_test")
    assert isinstance(brief, IncidentBrief)
    assert brief.telemetry.mode == "deterministic_fallback"
    assert brief.telemetry.provider == "local-epistemic-synthesizer"
    assert brief.telemetry.prompt_tokens > 0
    assert brief.telemetry.output_tokens > 0
    assert brief.telemetry.total_tokens == brief.telemetry.prompt_tokens + brief.telemetry.output_tokens
    assert len(brief.observed_facts) >= 1
    assert len(brief.inferred_estimates) >= 1


def test_narrator_live_client_never_transmits_raw_camera_or_mic_payload(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=10, seed=21))
    hist = [pipe.process_frame(f) for f in frames]
    latest = hist[-1].model_copy(deep=True)
    latest.reconstructions["vision"].raw_values = [91.4321, 0.876, 111.222, 0.3, 0.4, 4.1]
    latest.reconstructions["audio"].raw_values = [54.9876, 0.21, 0.34, 0.12, 1999.7, 0.09]

    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            captured["model"] = model
            captured["contents"] = contents
            return types.SimpleNamespace(
                text=json.dumps(
                    {
                        "headline": "Nominal telemetry summary",
                        "epistemic_summary": "All streams observed.",
                        "observed_facts": ["Vision and Audio OBSERVED"],
                        "inferred_estimates": ["None active"],
                        "recommended_action": "Continue nominal operation.",
                    }
                ),
                usage_metadata=types.SimpleNamespace(
                    prompt_token_count=410,
                    candidates_token_count=120,
                    total_token_count=530,
                ),
            )

    class _FakeClient:
        def __init__(self, *, api_key: str, http_options: object) -> None:
            self.models = _FakeModels()

    import google.genai as real_genai

    monkeypatch.setattr(real_genai, "Client", _FakeClient)
    brief = EpistemicNarrator(allow_live=True).generate_brief(latest, hist[-10:], [], "privacy_check")
    assert brief.telemetry.mode == "live_api"

    sent_prompt = str(captured["contents"])
    state_json = sent_prompt.split("STATE:\n", 1)[1]
    parsed_state = json.loads(state_json)
    assert _collect_all_keys(parsed_state).isdisjoint(_FORBIDDEN_RAW_KEYS - {"vision"})
    assert "91.4321" not in state_json
    assert "1999.7" not in state_json


def test_run_narrator_3_scenarios_saves_telemetry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    telem_file = tmp_path / "llm_token_telemetry.json"
    telemetry = run_narrator_scenarios(ARTIFACTS_DIR, allow_live=False, output_path=telem_file)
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
