"use client";

import React from "react";
import type {
  DECFInferenceResult,
  ScenarioMetadata,
  StreamMode,
  StreamState,
} from "@/lib/types";

export type CockpitViewTab = "cockpit" | "benchmarks";

interface HeaderBarProps {
  connected: boolean;
  streamState: StreamState;
  latestInference: DECFInferenceResult | null;
  scenarios: ScenarioMetadata[];
  activeTab: CockpitViewTab;
  onSelectTab: (tab: CockpitViewTab) => void;
  onTogglePlayPause: () => void;
  onReset: () => void;
  onToggleOraclePeek: () => void;
  onSelectScenario: (scenario: string) => void;
  onSelectSpeed: (speed: number) => void;
  onToggleLiveEdge: () => void;
  onOpenBrief: () => void;
}

const SPEED_OPTIONS = [0.5, 1.0, 2.0];

export function HeaderBar({
  connected,
  streamState,
  latestInference,
  scenarios,
  activeTab,
  onSelectTab,
  onTogglePlayPause,
  onReset,
  onToggleOraclePeek,
  onSelectScenario,
  onSelectSpeed,
  onToggleLiveEdge,
  onOpenBrief,
}: HeaderBarProps) {
  const latencyMs = latestInference?.inference_latency_ms ?? 0;
  const isLiveEdge = streamState.mode === "LIVE_EDGE";

  return (
    <header className="sticky top-0 z-30 border-b border-[#27272A] bg-[#09090B]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        {/* Left: Brand + View Tabs */}
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded border border-emerald-500/40 bg-emerald-500/10">
              <span className="h-2.5 w-2.5 rounded-sm bg-emerald-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-[#FAFAFA]">
                  SENSEFUSION
                </span>
                <span className="rounded border border-[#27272A] bg-[#18181B] px-1.5 py-0.5 text-[10px] font-medium tracking-wider text-zinc-400">
                  EPISTEMIC SHIELD
                </span>
              </div>
              <p className="text-[10px] text-zinc-500">
                DECF · Mondrian Conformal · 3-Stage Recalibration
              </p>
            </div>
          </div>

          <nav
            aria-label="Primary views"
            className="flex items-center gap-1 rounded border border-[#27272A] bg-[#111114] p-0.5"
          >
            <button
              type="button"
              onClick={() => onSelectTab("cockpit")}
              className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                activeTab === "cockpit"
                  ? "bg-[#18181B] text-[#FAFAFA]"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              Live Cockpit
            </button>
            <button
              type="button"
              onClick={() => onSelectTab("benchmarks")}
              className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                activeTab === "benchmarks"
                  ? "bg-[#18181B] text-[#FAFAFA]"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              15-Subset Benchmarks
            </button>
          </nav>

          <button
            type="button"
            onClick={onToggleLiveEdge}
            aria-pressed={isLiveEdge}
            className={`flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs font-semibold transition-colors ${
              isLiveEdge
                ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                : "border-[#27272A] bg-[#111114] text-zinc-300 hover:border-cyan-500/50 hover:text-cyan-200"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isLiveEdge ? "bg-cyan-400 animate-pulse" : "bg-zinc-500"
              }`}
            />
            {isLiveEdge ? "Live Edge ON" : "Live Edge"}
          </button>
        </div>

        {/* Center: Scenario, Playback, Oracle Peek, & Operator Brief */}
        <div className="flex flex-wrap items-center gap-2">
          {!isLiveEdge && (
            <>
              <select
                aria-label="Replay scenario selector"
                value={streamState.scenario}
                onChange={(e) => onSelectScenario(e.target.value)}
                className="rounded border border-[#27272A] bg-[#18181B] px-2.5 py-1.5 text-xs text-zinc-200 outline-none focus:border-zinc-500"
              >
                {scenarios.length > 0 ? (
                  scenarios.map((sc) => (
                    <option key={sc.id} value={sc.id}>
                      {sc.name}
                    </option>
                  ))
                ) : (
                  <option value={streamState.scenario}>
                    {streamState.scenario}
                  </option>
                )}
              </select>

              <button
                type="button"
                onClick={onTogglePlayPause}
                className={`rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  streamState.running
                    ? "border-[#27272A] bg-[#18181B] text-zinc-200 hover:border-zinc-600"
                    : "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                }`}
              >
                {streamState.running ? "Pause" : "Resume"}
              </button>

              <button
                type="button"
                onClick={onReset}
                className="rounded border border-[#27272A] bg-[#18181B] px-2.5 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-600 hover:text-[#FAFAFA]"
              >
                Reset
              </button>

              <div className="flex items-center rounded border border-[#27272A] bg-[#111114] p-0.5">
                {SPEED_OPTIONS.map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => onSelectSpeed(sp)}
                    className={`font-mono-tabular rounded px-2 py-1 text-[11px] font-medium transition-colors ${
                      Math.abs(streamState.speed - sp) < 0.05
                        ? "bg-[#18181B] text-[#FAFAFA]"
                        : "text-zinc-500 hover:text-zinc-200"
                    }`}
                  >
                    {sp}x
                  </button>
                ))}
              </div>
            </>
          )}

          <button
            type="button"
            onClick={onToggleOraclePeek}
            aria-pressed={streamState.oracle_peek}
            className={`flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              streamState.oracle_peek
                ? "border-zinc-200 bg-zinc-100 text-zinc-950"
                : "border-[#27272A] bg-[#18181B] text-zinc-300 hover:border-zinc-600"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                streamState.oracle_peek ? "bg-zinc-950" : "bg-zinc-500"
              }`}
            />
            Oracle Peek
          </button>

          <button
            type="button"
            onClick={onOpenBrief}
            className="rounded border border-amber-500/45 bg-amber-500/10 px-2.5 py-1.5 text-xs font-semibold text-amber-200 transition-colors hover:bg-amber-500/20"
          >
            Operator Brief
          </button>
        </div>

        {/* Right: WS Pulse + 10 Hz FPS + Latency */}
        <div className="font-mono-tabular flex items-center gap-3 text-[11px]">
          <div className="flex items-center gap-1.5 rounded border border-[#27272A] bg-[#111114] px-2 py-1">
            <span
              className={`h-2 w-2 rounded-full ${
                connected ? "bg-emerald-400 animate-pulse" : "bg-rose-500"
              }`}
            />
            <span className={connected ? "text-emerald-400" : "text-rose-400"}>
              {connected ? "WS LIVE" : "RECONNECTING"}
            </span>
          </div>

          <div className="hidden items-center gap-2.5 text-zinc-400 sm:flex">
            <span>
              STEP <strong className="text-zinc-100">{streamState.step}</strong>
            </span>
            <span className="text-zinc-700">|</span>
            <span>
              RATE{" "}
              <strong className="text-zinc-100">
                {streamState.fps_actual.toFixed(1)} Hz
              </strong>
            </span>
            <span className="text-zinc-700">|</span>
            <span>
              LAT{" "}
              <strong className="text-zinc-100">
                {latencyMs.toFixed(2)} ms
              </strong>
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
