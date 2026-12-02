"""Optional 1-command refresher for live Gemini 2.5 Flash narrator telemetry."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import ARTIFACTS_DIR  # noqa: E402
from backend.core.narrator import run_narrator_scenarios  # noqa: E402
from scripts.export_submission_metrics import export_all  # noqa: E402


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def main() -> int:
    _load_dotenv(PROJECT_ROOT / ".env")
    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    print(f"GEMINI_API_KEY configured: {has_key}")

    telem = run_narrator_scenarios(ARTIFACTS_DIR, allow_live=True)
    print(f"Execution mode: {telem['execution_mode']}")
    print(f"{'Scenario':<32} | {'Mode':<22} | {'Tokens':<8} | {'Latency'}")
    print("-" * 80)
    for sc in telem["scenarios"]:
        t = sc["telemetry"]
        print(
            f"{sc['scenario_label']:<32} | {t['mode']:<22} | {t['total_tokens']:<8} | {t['latency_ms']:.3f} ms"
        )

    export_all(ARTIFACTS_DIR)
    print("Synchronized artifacts/SNH26_SUBMISSION_PACK.md and SVG charts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
