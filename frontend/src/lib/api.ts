import type {
  BenchmarkResults,
  HealthResponse,
  IncidentBrief,
  InjectFaultRequest,
  LiveEdgeInput,
  LlmTokenTelemetry,
  RecoverFaultRequest,
  ScenarioMetadata,
  StreamControlRequest,
  StreamHistoryResponse,
  StreamPacket,
  StreamState,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export const WS_BASE_URL =
  process.env.NEXT_PUBLIC_WS_URL ??
  API_BASE_URL.replace(/^http/, "ws") + "/ws/stream";

export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    const param = new URLSearchParams(window.location.search).get("api");
    if (param && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(param)) {
      return param;
    }
  }
  return API_BASE_URL;
}

export function getWsBaseUrl(): string {
  if (typeof window !== "undefined") {
    const param = new URLSearchParams(window.location.search).get("api");
    if (param && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(param)) {
      return param.replace(/^http/, "ws") + "/ws/stream";
    }
  }
  return WS_BASE_URL;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    const txt = await res.text().catch(() => res.statusText);
    throw new Error(`API ${path} failed (${res.status}): ${txt}`);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchStreamHistory(limit = 80): Promise<StreamHistoryResponse> {
  return requestJson<StreamHistoryResponse>(`/api/stream/history?limit=${limit}`);
}

export function fetchScenarios(): Promise<ScenarioMetadata[]> {
  return requestJson<ScenarioMetadata[]>("/api/scenarios");
}

export function sendStreamControl(
  body: StreamControlRequest
): Promise<StreamState> {
  return requestJson<StreamState>("/api/stream/control", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function injectFault(
  body: InjectFaultRequest
): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>("/api/faults/inject", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function recoverFault(
  body: RecoverFaultRequest
): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>("/api/faults/recover", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function clearAllFaults(): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>("/api/faults/clear-all", {
    method: "POST",
  });
}

export function ingestLiveEdge(body: LiveEdgeInput): Promise<StreamPacket> {
  return requestJson<StreamPacket>("/api/live/ingest", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function resetLiveCalibration(): Promise<StreamState> {
  return requestJson<StreamState>("/api/live/reset-calibration", {
    method: "POST",
  });
}

export function fetchBenchmarks(): Promise<BenchmarkResults> {
  return requestJson<BenchmarkResults>("/api/benchmarks");
}

export function fetchLlmTelemetry(): Promise<LlmTokenTelemetry> {
  return requestJson<LlmTokenTelemetry>("/api/telemetry/llm");
}

export function requestIncidentBrief(
  scenario?: string
): Promise<IncidentBrief> {
  return requestJson<IncidentBrief>("/api/narrator/brief", {
    method: "POST",
    body: JSON.stringify(scenario ? { scenario } : {}),
  });
}


export function switchModelDomain(
  domain: "STREET_HAZARD" | "DRONE_GAZEBO"
): Promise<StreamState> {
  return requestJson<StreamState>("/api/model/domain", {
    method: "POST",
    body: JSON.stringify({ domain }),
  });
}
