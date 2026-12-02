"""Final Gate 6 verification suite covering exports, docs, run.sh launcher, builds, and Gates 1-5."""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_submission_metrics import export_all  # noqa: E402


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _count_repairs(repairs_path: Path) -> int:
    if not repairs_path.exists():
        return -1
    count = 0
    for line in repairs_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and not stripped.startswith("| Batch") and not stripped.startswith("| :---"):
            count += 1
    return count


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = 180) -> tuple[bool, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, out.strip()


def main() -> int:
    checks: list[tuple[str, str, bool]] = []

    # 1. Submission Exporter Gate
    outs = export_all(ARTIFACTS_DIR)
    pack_txt = outs["submission_pack"].read_text(encoding="utf-8")
    svg1_txt = outs["fig_15subset_coverage"].read_text(encoding="utf-8")
    svg2_txt = outs["fig_vacuity_and_recalibration"].read_text(encoding="utf-8")

    svg1_ok = ET.fromstring(svg1_txt).tag.endswith("svg")
    svg2_ok = ET.fromstring(svg2_txt).tag.endswith("svg")
    # Verify metric tables contain real numbers and zero NaN/None/TBD placeholders
    metric_lines = [
        ln for ln in pack_txt.splitlines() if ln.strip().startswith("|") and "Slide" not in ln
    ]
    bad_tokens = any(
        re.search(r"\b(NaN|None|TBD)\b", ln) for ln in metric_lines
    )
    pack_ok = len(pack_txt) > 2000 and len(metric_lines) >= 18 and not bad_tokens
    checks.append(
        (
            "Submission Exporter & SVG Gate",
            f"pack={len(pack_txt)}B, svg1={svg1_ok}, svg2={svg2_ok}, clean_metrics={not bad_tokens}",
            pack_ok and svg1_ok and svg2_ok,
        )
    )

    # 2. Documentation & Hygiene Gate
    required_docs = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "DEFENSE_GUIDE.md",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / "REPAIRS.md",
    ]
    docs_exist = all(p.exists() and p.stat().st_size > 20 for p in required_docs)
    readme_txt = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    has_disclosure = "Disclosure" in readme_txt and "Antigravity" in readme_txt
    model_size_mb = (ARTIFACTS_DIR / "decf_model.pt").stat().st_size / (1024.0 * 1024.0)
    checks.append(
        (
            "Docs, Hygiene & Checkpoint Size Gate",
            f"docs_ok={docs_exist}, disclosure={has_disclosure}, pt={model_size_mb:.2f}MB (<5MB)",
            docs_exist and has_disclosure and model_size_mb < 5.0,
        )
    )

    # 3. Launcher Syntax & Live Smoke Gate (./run.sh --port-api 8014 --port-web 3014)
    syntax_ok, _ = _run_cmd(["bash", "-n", "run.sh"], cwd=PROJECT_ROOT)
    exec_ok = os.access(PROJECT_ROOT / "run.sh", os.X_OK)

    launcher_proc = subprocess.Popen(
        ["./run.sh", "--port-api", "8014", "--port-web", "3014"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    be_200 = False
    fe_200 = False
    try:
        for _ in range(60):
            if launcher_proc.poll() is not None:
                break
            if not be_200:
                try:
                    if httpx.get("http://127.0.0.1:8014/api/health", timeout=1.0).status_code == 200:
                        be_200 = True
                except Exception:
                    pass
            if be_200 and not fe_200:
                try:
                    r_fe = httpx.get("http://127.0.0.1:3014/", timeout=1.5)
                    if r_fe.status_code == 200 and "SENSEFUSION" in r_fe.text:
                        fe_200 = True
                        break
                except Exception:
                    pass
            time.sleep(0.25)
    finally:
        if launcher_proc.poll() is None:
            launcher_proc.send_signal(signal.SIGINT)
            try:
                launcher_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(launcher_proc.pid), signal.SIGKILL)
                launcher_proc.wait(timeout=5)
        time.sleep(0.5)

    ports_clean = _port_is_free(8014) and _port_is_free(3014)
    checks.append(
        (
            "Launcher run.sh Live Smoke & SIGINT Gate",
            f"syntax={syntax_ok and exec_ok}, api200={be_200}, web200={fe_200}, ports_free={ports_clean}",
            syntax_ok and exec_ok and be_200 and fe_200 and ports_clean,
        )
    )

    # 4. Frontend TypeScript & Production Build Gate
    tsc_ok, _ = _run_cmd(["npx", "tsc", "--noEmit"], cwd=FRONTEND_DIR)
    build_ok, _ = _run_cmd(["npm", "run", "build"], cwd=FRONTEND_DIR)
    checks.append(
        (
            "Frontend tsc & Production Build Gate",
            f"tsc={tsc_ok}, next_build={build_ok}",
            tsc_ok and build_ok,
        )
    )

    # 5. Full Pytest Suite
    py_exe = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    pytest_ok, pytest_out = _run_cmd([py_exe, "-m", "pytest", "-v"], cwd=PROJECT_ROOT)
    passed_line = [ln for ln in pytest_out.splitlines() if "passed" in ln]
    pytest_summary = passed_line[-1] if passed_line else ("PASS" if pytest_ok else "FAIL")
    checks.append(("Full Pytest Regression Suite", pytest_summary[:48], pytest_ok))

    # 6. Gates 1 through 5 Matrix
    for idx in range(1, 6):
        script_path = PROJECT_ROOT / "scripts" / f"verify_batch{idx}.py"
        g_ok, g_out = _run_cmd([py_exe, str(script_path)], cwd=PROJECT_ROOT)
        checks.append(
            (
                f"Gate {idx} Verification (verify_batch{idx}.py)",
                "ALL PASSED" if g_ok else g_out.splitlines()[-1][:46],
                g_ok,
            )
        )

    repair_count = _count_repairs(PROJECT_ROOT / "REPAIRS.md")

    print("\n" + "=" * 106)
    print(f"{'Gate 6 Check':<42} | {'Measured Result':<50} | {'Status'}")
    print("-" * 106)
    all_ok = True
    for name, detail, ok in checks:
        all_ok = all_ok and ok
        print(f"{name:<42} | {detail:<50} | {'PASS' if ok else 'FAIL'}")
    print("=" * 106)
    print(f"Experiment Audit — Logged Repair Prompts in REPAIRS.md: {repair_count}")
    print(f"Batch 6 Gate Overall (Gates 1-6): {'ALL PASSED' if all_ok else 'FAILED'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
