"""FastAPI application and WebSocket streaming endpoints for SenseFusion."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.api.schemas import (
    IncidentBrief,
    InjectFaultRequest,
    LiveEdgeInput,
    NarratorBriefRequest,
    RecoverFaultRequest,
    ScenarioMetadata,
    StreamControlRequest,
    StreamPacket,
    StreamState,
    SwitchDomainRequest,
)
from backend.api.stream_manager import SCENARIOS, StreamManager
from backend.core.config import ARTIFACTS_DIR, get_artifacts_dir
from backend.core.narrator import run_narrator_scenarios


@asynccontextmanager
async def lifespan(app: FastAPI):
    art_dir = getattr(app.state, "artifacts_dir", get_artifacts_dir())
    manager = StreamManager(artifacts_dir=art_dir, device="cpu")
    app.state.stream_manager = manager

    telem_path = art_dir / "llm_token_telemetry.json"
    if not telem_path.exists():
        await asyncio.to_thread(run_narrator_scenarios, art_dir, True)

    await manager.start()
    try:
        yield
    finally:
        await manager.stop()


def create_app(artifacts_dir: Optional[Path] = None) -> FastAPI:
    app = FastAPI(
        title="SenseFusion: Epistemic Shield API",
        version="1.0.0",
        description="Real-time Degradation-Aware Evidential Conformal Fusion (DECF) streaming backend.",
        lifespan=lifespan,
    )
    app.state.artifacts_dir = artifacts_dir or get_artifacts_dir()

    default_origins = [
        "http://localhost:8008",
        "http://127.0.0.1:8008",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    extra_origins = [
        o.strip()
        for o in os.getenv("CORS_ALLOW_ORIGINS", "").split(",")
        if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=default_origins + extra_origins,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _mgr(request: Request) -> StreamManager:
        return request.app.state.stream_manager

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        art_dir = request.app.state.artifacts_dir
        param_count = sum(p.numel() for p in mgr.pipeline.model.parameters())
        artifact_files = [
            "dataset_stats.json",
            "sentinel_calibration.json",
            "decf_model.pt",
            "conformal_quantiles.json",
            "benchmark_results.json",
            "llm_token_telemetry.json",
        ]
        return {
            "status": "ok",
            "device": str(mgr.pipeline.device),
            "param_count": int(param_count),
            "stream_state": mgr.get_stream_state().model_dump(mode="json"),
            "artifacts": {f: (art_dir / f).exists() for f in artifact_files},
        }

    @app.get("/api/benchmarks")
    async def get_benchmarks(request: Request) -> dict[str, Any]:
        art_dir = request.app.state.artifacts_dir
        bench_path = art_dir / "benchmark_results.json"
        if not bench_path.exists():
            raise HTTPException(status_code=404, detail="benchmark_results.json not found")
        return json.loads(bench_path.read_text(encoding="utf-8"))

    @app.get("/api/telemetry/llm")
    async def get_llm_telemetry(request: Request) -> dict[str, Any]:
        art_dir = request.app.state.artifacts_dir
        telem_path = art_dir / "llm_token_telemetry.json"
        if not telem_path.exists():
            return await asyncio.to_thread(run_narrator_scenarios, art_dir, True)
        return json.loads(telem_path.read_text(encoding="utf-8"))

    @app.get("/api/scenarios", response_model=list[ScenarioMetadata])
    async def list_scenarios() -> list[ScenarioMetadata]:
        return list(SCENARIOS.values())

    @app.get("/api/stream/state")
    async def stream_state(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return {
            "stream_state": mgr.get_stream_state().model_dump(mode="json"),
            "active_faults": [f.model_dump(mode="json") for f in mgr.get_active_faults()],
            "recent_events": [e.model_dump(mode="json") for e in list(mgr.events)[-20:]],
        }

    @app.get("/api/stream/history")
    async def stream_history(
        request: Request,
        limit: int = Query(default=120, ge=1, le=120),
    ) -> dict[str, Any]:
        mgr = _mgr(request)
        return await mgr.get_history_snapshot(limit=limit)

    @app.post("/api/stream/control", response_model=StreamState)
    async def stream_control(request: Request, body: StreamControlRequest) -> StreamState:
        mgr = _mgr(request)
        try:
            return await mgr.apply_control(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/model/domain", response_model=StreamState)
    async def switch_model_domain(request: Request, body: SwitchDomainRequest) -> StreamState:
        mgr = _mgr(request)
        try:
            return await mgr.switch_model_domain(body.domain)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/faults/inject")
    async def inject_fault(request: Request, body: InjectFaultRequest) -> dict[str, Any]:
        mgr = _mgr(request)
        return await mgr.inject_fault(body)

    @app.post("/api/faults/recover")
    async def recover_fault(request: Request, body: RecoverFaultRequest) -> dict[str, Any]:
        mgr = _mgr(request)
        return await mgr.recover_fault(body)

    @app.post("/api/faults/clear-all")
    async def clear_all_faults(request: Request) -> dict[str, Any]:
        mgr = _mgr(request)
        return await mgr.clear_all_faults()

    @app.post("/api/live/reset-calibration", response_model=StreamState)
    async def reset_live_calibration(request: Request) -> StreamState:
        mgr = _mgr(request)
        return await mgr.reset_live_calibration()

    @app.post("/api/live/ingest", response_model=StreamPacket)
    async def ingest_live_edge(request: Request, body: LiveEdgeInput) -> StreamPacket:
        mgr = _mgr(request)
        return await mgr.ingest_live_edge(body)

    @app.post("/api/narrator/brief", response_model=IncidentBrief)
    async def narrator_brief(
        request: Request,
        body: Optional[NarratorBriefRequest] = None,
    ) -> IncidentBrief:
        mgr = _mgr(request)
        scenario_override = body.scenario if body else None
        return await mgr.generate_incident_brief(scenario_override=scenario_override)

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        mgr: StreamManager = websocket.app.state.stream_manager
        await mgr.register_ws(websocket)
        try:
            while True:
                raw_msg = await websocket.receive_text()
                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError:
                    await websocket.send_text(
                        json.dumps({"type": "error", "detail": "Invalid JSON message"})
                    )
                    continue

                msg_type = msg.get("type")
                payload = msg.get("payload", {})
                if msg_type == "live_input":
                    live_req = LiveEdgeInput.model_validate(payload)
                    await mgr.ingest_live_edge(live_req, from_ws=True)
                elif msg_type == "control":
                    ctrl_req = StreamControlRequest.model_validate(payload)
                    state = await mgr.apply_control(ctrl_req)
                    await websocket.send_text(
                        json.dumps({"type": "state", "stream_state": state.model_dump(mode="json")})
                    )
                elif msg_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
        except WebSocketDisconnect:
            pass
        finally:
            mgr.unregister_ws(websocket)

    return app


app = create_app()
