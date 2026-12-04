# Repair Prompt Log — SenseFusion (SNH-AI-04)

Log every off-plan fix-up prompt as one line: `| Batch | Issue | Resolution |`

| Batch | Issue | Resolution |
| :--- | :--- | :--- |
| Audit-1 | Live Edge room speech tripped SNR/contradiction | Added voice-band deadzone + variance floor in `backend/core/live_adapter.py` |
| Audit-2 | Wildcard CORS origin policy | Replaced `"*"` with explicit local origin allowlist + `CORS_ALLOW_ORIGINS` |
| Audit-3 | Need matched-capacity supervised baseline & scope | Added `ModDrop MLP` baseline in `backend/core/train.py` + `LIMITATIONS.md` |
| Audit-4 | Benchmark verification script trusted stale artifacts | Added `--recompute` live evaluation gate to `scripts/verify_batch2.py` |
| Audit-5 | 19 React Hook ESLint errors (`refs` / `set-state-in-effect`) | Refactored `useLiveEdgeCapture`, `LiveEdgePanel`, `IncidentBriefDrawer` (`npm run lint` -> 0 errors) |
| Audit-6 | Live Gemini `504` / `APIError` fallback, privacy & test isolation | Disabled `thinking_budget` + 20s timeout, caught `APIError`, added raw-sensor privacy test & `tmp_path` isolation in `test_narrator.py` |
| Audit-7 | Replay vs. Live badge honesty & doc metric sync | Restricted `LIVE SENSOR` to real Live Edge Vision/Audio, marked Replay streams `SIMULATED`, synced `2.053 ms` CPU latency & live `873.67` token telemetry |
