"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchScenarios,
  fetchStreamHistory,
  getWsBaseUrl,
  sendStreamControl,
} from "./api";
import type {
  DECFInferenceResult,
  FaultSpec,
  ScenarioMetadata,
  StreamMode,
  StreamPacket,
  StreamState,
  SystemEvent,
} from "./types";

const MAX_HISTORY_FRAMES = 80;
const MAX_EVENTS = 60;

const DEFAULT_STREAM_STATE: StreamState = {
  mode: "REPLAY",
  scenario: "free_sandbox",
  running: true,
  speed: 1.0,
  oracle_peek: false,
  step: 0,
  fps_actual: 0,
  live_calibrated: false,
  live_calibration_progress: 0,
  active_source: "replay_sim",
  source_label: "REPLAY SIM",
  active_model_domain: "STREET_HAZARD",
  modality_origins: {
    vision: "SIMULATED STREAM",
    audio: "SIMULATED STREAM",
    vibration_imu: "SIMULATED STREAM",
    proximity_env: "SIMULATED STREAM",
  },
  class_names: [
    "SAFE_CLEAR",
    "APPROACHING_VEHICLE",
    "CROWD_CONGESTION",
    "OBSTACLE_IMPACT_RISK",
    "EMERGENCY_SIREN_HAZARD",
  ],
  coverage_floor_pct: 88.6,
  coverage_nominal_pct: 90.0,
};

export interface UseSenseFusionStreamResult {
  connected: boolean;
  error: string | null;
  streamState: StreamState;
  latestInference: DECFInferenceResult | null;
  historyFrames: DECFInferenceResult[];
  activeFaults: FaultSpec[];
  events: SystemEvent[];
  scenarios: ScenarioMetadata[];
  togglePlayPause: () => Promise<void>;
  resetStream: () => Promise<void>;
  toggleOraclePeek: () => Promise<void>;
  setScenario: (scenario: string) => Promise<void>;
  setSpeed: (speed: number) => Promise<void>;
  setMode: (mode: StreamMode) => Promise<void>;
  sendWsMessage: (msg: Record<string, unknown>) => boolean;
}

export function useSenseFusionStream(): UseSenseFusionStreamResult {
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [streamState, setStreamState] = useState<StreamState>(DEFAULT_STREAM_STATE);
  const [historyFrames, setHistoryFrames] = useState<DECFInferenceResult[]>([]);
  const [activeFaults, setActiveFaults] = useState<FaultSpec[]>([]);
  const [events, setEvents] = useState<SystemEvent[]>([]);
  const [scenarios, setScenarios] = useState<ScenarioMetadata[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const retryDelayRef = useRef<number>(500);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const unmountedRef = useRef<boolean>(false);
  const lastStepRef = useRef<number | null>(null);

  const mergeEvents = useCallback((incoming: SystemEvent[]) => {
    if (!incoming || incoming.length === 0) return;
    setEvents((prev) => {
      const seen = new Set(prev.map((e) => e.id));
      const next = [...prev];
      for (const ev of incoming) {
        if (!seen.has(ev.id)) {
          seen.add(ev.id);
          next.push(ev);
        }
      }
      if (next.length > MAX_EVENTS) {
        return next.slice(next.length - MAX_EVENTS);
      }
      return next;
    });
  }, []);

  // Hydrate initial history & scenario catalog on mount
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [hist, scens] = await Promise.all([
          fetchStreamHistory(MAX_HISTORY_FRAMES),
          fetchScenarios(),
        ]);
        if (!active) return;
        setStreamState(hist.stream_state);
        setActiveFaults(hist.active_faults);
        setHistoryFrames(hist.frames.slice(-MAX_HISTORY_FRAMES));
        setEvents(hist.events.slice(-MAX_EVENTS));
        setScenarios(scens);
        setError(null);
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to hydrate backend");
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  // Auto-reconnecting WebSocket client (500ms -> 3s exponential backoff)
  useEffect(() => {
    unmountedRef.current = false;

    const connect = () => {
      if (unmountedRef.current) return;
      try {
        const ws = new WebSocket(getWsBaseUrl());
        wsRef.current = ws;

        ws.onopen = () => {
          if (unmountedRef.current) return;
          retryDelayRef.current = 500;
          setConnected(true);
          setError(null);
        };

        ws.onmessage = (evt) => {
          if (unmountedRef.current) return;
          try {
            const parsed = JSON.parse(evt.data as string) as
              | StreamPacket
              | { type: "state"; stream_state: StreamState }
              | { type: string };

            if (parsed.type === "frame" && "inference" in parsed) {
              const pkt = parsed as StreamPacket;
              const prevStep = lastStepRef.current;
              const wrapped = prevStep !== null && pkt.inference.step < prevStep;
              lastStepRef.current = pkt.inference.step;

              setStreamState(pkt.stream_state);
              setActiveFaults(pkt.active_faults);
              setHistoryFrames((prev) => {
                const base = wrapped ? [] : prev;
                const next = [...base, pkt.inference];
                return next.length > MAX_HISTORY_FRAMES
                  ? next.slice(next.length - MAX_HISTORY_FRAMES)
                  : next;
              });
              if (wrapped) {
                setEvents(pkt.new_events.slice(-MAX_EVENTS));
              } else {
                mergeEvents(pkt.new_events);
              }
            } else if (parsed.type === "state" && "stream_state" in parsed) {
              setStreamState(
                (parsed as { type: "state"; stream_state: StreamState }).stream_state
              );
            }
          } catch {
            // Ignore malformed non-JSON messages cleanly
          }
        };

        ws.onerror = () => {
          if (!unmountedRef.current) {
            setConnected(false);
          }
        };

        ws.onclose = () => {
          if (unmountedRef.current) return;
          setConnected(false);
          wsRef.current = null;
          const delay = retryDelayRef.current;
          retryDelayRef.current = Math.min(3000, Math.round(delay * 1.5));
          reconnectTimerRef.current = setTimeout(connect, delay);
        };
      } catch {
        setConnected(false);
        const delay = retryDelayRef.current;
        retryDelayRef.current = Math.min(3000, Math.round(delay * 1.5));
        reconnectTimerRef.current = setTimeout(connect, delay);
      }
    };

    connect();

    return () => {
      unmountedRef.current = true;
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [mergeEvents]);

  const sendWsMessage = useCallback((msg: Record<string, unknown>): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(msg));
    return true;
  }, []);

  const togglePlayPause = useCallback(async () => {
    const action = streamState.running ? "pause" : "resume";
    const next = await sendStreamControl({ action });
    setStreamState(next);
  }, [streamState.running]);

  const resetStream = useCallback(async () => {
    const next = await sendStreamControl({ action: "reset" });
    setStreamState(next);
    setHistoryFrames([]);
    setEvents([]);
    setActiveFaults([]);
  }, []);

  const toggleOraclePeek = useCallback(async () => {
    const next = await sendStreamControl({
      action: "set_oracle_peek",
      oracle_peek: !streamState.oracle_peek,
    });
    setStreamState(next);
  }, [streamState.oracle_peek]);

  const setScenario = useCallback(async (scenario: string) => {
    const next = await sendStreamControl({
      action: "set_scenario",
      scenario,
    });
    setStreamState(next);
    setHistoryFrames([]);
    setEvents([]);
  }, []);

  const setSpeed = useCallback(async (speed: number) => {
    const next = await sendStreamControl({ action: "set_speed", speed });
    setStreamState(next);
  }, []);

  const setMode = useCallback(async (mode: StreamMode) => {
    const next = await sendStreamControl({ action: "set_mode", mode });
    setStreamState(next);
    setHistoryFrames([]);
  }, []);

  const latestInference =
    historyFrames.length > 0 ? historyFrames[historyFrames.length - 1] : null;

  return {
    connected,
    error,
    streamState,
    latestInference,
    historyFrames,
    activeFaults,
    events,
    scenarios,
    togglePlayPause,
    resetStream,
    toggleOraclePeek,
    setScenario,
    setSpeed,
    setMode,
    sendWsMessage,
  };
}
