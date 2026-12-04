#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

EXTERNAL_SIM=false
HEADLESS=false
SCRIPTED_DEMO=false
MOCK_MODE=false
OPEN_VIEWER=false
BACKEND_URL="http://127.0.0.1:8000"
WEB_URL="http://127.0.0.1:8008"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --external-sim)
      EXTERNAL_SIM=true
      shift
      ;;
    --headless)
      HEADLESS=true
      shift
      ;;
    --scripted-demo)
      SCRIPTED_DEMO=true
      shift
      ;;
    --mock)
      MOCK_MODE=true
      shift
      ;;
    --viewer)
      OPEN_VIEWER=true
      shift
      ;;
    --backend-url)
      BACKEND_URL="$2"
      shift 2
      ;;
    --web-url)
      WEB_URL="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: ./sim/gazebo_bridge/run_gazebo_demo.sh [--external-sim] [--headless] [--scripted-demo] [--mock] [--viewer] [--backend-url URL] [--web-url URL]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"
export SENSEFUSION_ARTIFACTS_DIR="${SENSEFUSION_ARTIFACTS_DIR:-sim/gazebo_bridge/artifacts_drone}"

PX4_MODELS_DIR="${PX4_MODELS_DIR:-${HOME}/PX4-Autopilot/Tools/simulation/gz/models}"
if [[ -d "$PX4_MODELS_DIR" ]]; then
  export GZ_SIM_RESOURCE_PATH="${PX4_MODELS_DIR}${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
fi

if [[ -f /opt/ros/lyrical/setup.bash ]] && [[ "$MOCK_MODE" == false ]]; then
  set +u
  # shellcheck disable=SC1091
  source /opt/ros/lyrical/setup.bash
  set -u
fi

PID_GZ=""
PID_ROS_BRIDGE=""
PID_VIEWER=""

cleanup() {
  trap - INT TERM EXIT
  echo ""
  echo "[SenseFusion Gazebo Demo] Shutting down child processes..."
  for pid in "$PID_VIEWER" "$PID_ROS_BRIDGE" "$PID_GZ"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup INT TERM EXIT

BRIDGE_ARGS=(--backend-url "$BACKEND_URL")
if [[ "$SCRIPTED_DEMO" == true ]]; then
  BRIDGE_ARGS+=(--scripted-demo)
fi

if [[ "$OPEN_VIEWER" == true ]]; then
  PY_BIN="$PROJECT_ROOT/.venv/bin/python"
  [[ -x "$PY_BIN" ]] || PY_BIN="python3"
  setsid "$PY_BIN" "$SCRIPT_DIR/viewer.py" --url "$WEB_URL" >/tmp/sensefusion_gazebo_viewer.log 2>&1 &
  PID_VIEWER=$!
  sleep 1.2
else
  echo ""
  echo "[PRE-FLIGHT NOTICE] Two-Terminal Gazebo Drone Stack (Locked @ 10.0 Hz):"
  echo "  Terminal 1: SENSEFUSION_ARTIFACTS_DIR=sim/gazebo_bridge/artifacts_drone ./run.sh"
  echo "  Terminal 2: ./sim/gazebo_bridge/run_gazebo_demo.sh (or add --viewer for Cockpit window)"
  echo "  Note: Backend automatically deduplicates browser webcam frames when GAZEBO X500 is active!"
  echo ""
fi

if [[ "$MOCK_MODE" == true ]]; then
  BRIDGE_ARGS+=(--mock)
  PY_BIN="$PROJECT_ROOT/.venv/bin/python"
  [[ -x "$PY_BIN" ]] || PY_BIN="python3"
  exec "$PY_BIN" "$SCRIPT_DIR/bridge_node.py" "${BRIDGE_ARGS[@]}"
fi

if [[ "$EXTERNAL_SIM" == false ]]; then
  GZ_FLAGS=(-r)
  if [[ "$HEADLESS" == true ]]; then
    GZ_FLAGS+=(-s)
  else
    GZ_FLAGS+=(--gui-config "$SCRIPT_DIR/worlds/gazebo_gui.config")
  fi
  echo "[SenseFusion Gazebo Demo] Launching gz sim ${GZ_FLAGS[*]} sim/gazebo_bridge/worlds/drone_arena.sdf..."
  setsid gz sim "${GZ_FLAGS[@]}" "$SCRIPT_DIR/worlds/drone_arena.sdf" >/tmp/sensefusion_gz_sim.log 2>&1 &
  PID_GZ=$!
  sleep 3.0
fi

echo "[SenseFusion Gazebo Demo] Launching ros_gz_bridge parameter_bridge (GZ -> ROS 2)..."
setsid ros2 run ros_gz_bridge parameter_bridge \
  /drone/camera@sensor_msgs/msg/Image[gz.msgs.Image \
  /drone/imu@sensor_msgs/msg/Imu[gz.msgs.IMU \
  /drone/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan \
  /drone/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /drone/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
  >/tmp/sensefusion_ros_gz_bridge.log 2>&1 &
PID_ROS_BRIDGE=$!
sleep 1.5

echo "[SenseFusion Gazebo Demo] Starting ROS 2 -> SenseFusion bridge node (Ctrl+C or 'q' to stop)..."
if [[ -r /dev/tty ]]; then
  python3 "$SCRIPT_DIR/bridge_node.py" "${BRIDGE_ARGS[@]}" </dev/tty
else
  python3 "$SCRIPT_DIR/bridge_node.py" "${BRIDGE_ARGS[@]}"
fi
