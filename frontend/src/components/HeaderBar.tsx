"use client";

import React from "react";
import { switchModelDomain } from "@/lib/api";
import type { ScenarioMetadata, StreamState } from "@/lib/types";

export type CockpitViewTab = "cockpit" | "benchmarks";

interface HeaderBarProps {
  connected: boolean;
  streamState: StreamState;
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
  onDomainNotice?: (msg: string | null) => void;
}

const SPEED_OPTIONS = [0.5, 1.0, 2.0];

export function HeaderBar({
  connected,
  streamState,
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
  onDomainNotice,
}: HeaderBarProps) {
  const isLiveEdge = streamState.mode === "LIVE_EDGE";
  const activeSource =
    streamState.active_source ?? (isLiveEdge ? "webcam_mic" : "replay_sim");
  const isGazebo = activeSource === "gazebo_x500";
  const sourceLabel =
    streamState.source_label ??
    (isGazebo ? "GAZEBO X500 (ROS 2)" : isLiveEdge ? "WEBCAM + MIC" : "REPLAY SIM");
  const modelDomain = streamState.active_model_domain ?? "STREET_HAZARD";
  const sourceBadgeClass = isGazebo
    ? "border-cyan-500/45 bg-cyan-500/10 text-cyan-300"
    : activeSource === "webcam_mic" && isLiveEdge
      ? "border-emerald-500/45 bg-emerald-500/10 text-emerald-300"
      : "border-white/[0.10] bg-[#121215] text-zinc-300";
  const breadcrumbLeaf =
    activeTab === "benchmarks"
      ? "15-Subset Benchmarks"
      : isGazebo
        ? "Gazebo X500 (ROS 2)"
        : isLiveEdge
          ? "Live Edge Hardware"
          : "Live Cockpit";

  return (
    <header className="sticky top-0 z-30 flex min-h-12 items-center border-b border-white/[0.08] bg-[#09090B]/95 px-4 py-1.5 backdrop-blur-sm">
      <div className="mx-auto flex w-full max-w-[1520px] flex-wrap items-center justify-between gap-3">
        {/* Left: Vercel Breadcrumb + Explicit Source & Model Badges */}
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2 text-xs">
            <span className="font-semibold tracking-tight text-zinc-400">
              SenseFusion
            </span>
            <span className="text-zinc-600">/</span>
            <span className="heading-tight font-medium text-[#FAFAFA]">
              {breadcrumbLeaf}
            </span>
          </div>

          <span className="font-mono-tabular hidden items-center gap-1.5 rounded border border-white/[0.08] bg-[#121215] px-2 py-0.5 text-[10px] text-zinc-400 sm:inline-flex">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                connected ? "bg-[#10B981]" : "bg-[#F43F5E]"
              }`}
            />
            {isLiveEdge
              ? `LIVE · ${streamState.fps_actual.toFixed(1)} Hz`
              : `REPLAY · ${streamState.fps_actual.toFixed(1)} Hz · STEP ${streamState.step}`}
          </span>

          <span
            data-testid="badge-active-source"
            className={`font-mono-tabular hidden items-center rounded border px-2 py-0.5 text-[10px] font-semibold tracking-wide md:inline-flex ${sourceBadgeClass}`}
          >
            SOURCE: {sourceLabel}
          </span>

          <select
            data-testid="badge-model-domain"
            aria-label="Active model domain"
            value={modelDomain === "DRONE_GAZEBO" ? "DRONE_GAZEBO" : "STREET_HAZARD"}
            onChange={(e) => {
              const next = e.target.value as "STREET_HAZARD" | "DRONE_GAZEBO";
              void (async () => {
                try {
                  onDomainNotice?.(null);
                  await switchModelDomain(next);
                } catch {
                  onDomainNotice?.(
                    "No Gazebo instance detected. Please start Gazebo using ./sim/gazebo_bridge/run_gazebo_demo.sh."
                  );
                }
              })();
            }}
            className={`font-mono-tabular cursor-pointer rounded border px-2 py-0.5 text-[10px] font-semibold tracking-wide outline-none transition-colors ${
              modelDomain === "DRONE_GAZEBO"
                ? "border-indigo-500/45 bg-indigo-500/10 text-indigo-300 hover:border-indigo-400/70"
                : "border-white/[0.08] bg-[#121215] text-zinc-300 hover:border-white/[0.2]"
            }`}
          >
            <option value="STREET_HAZARD" className="bg-[#121215] text-zinc-200">
              MODEL: STREET_HAZARD
            </option>
            <option value="DRONE_GAZEBO" className="bg-[#121215] text-indigo-200">
              MODEL: DRONE_GAZEBO
            </option>
          </select>

          {/* Compact Mobile Nav Fallback (< lg screens) */}
          <div className="flex items-center gap-1 rounded border border-white/[0.08] bg-[#0C0C0E] p-0.5 lg:hidden">
            <button
              type="button"
              onClick={() => onSelectTab("cockpit")}
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                activeTab === "cockpit" && !isLiveEdge
                  ? "bg-[#16161A] text-[#FAFAFA]"
                  : "text-zinc-400"
              }`}
            >
              Cockpit
            </button>
            <button
              type="button"
              onClick={() => onSelectTab("benchmarks")}
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                activeTab === "benchmarks"
                  ? "bg-[#16161A] text-[#FAFAFA]"
                  : "text-zinc-400"
              }`}
            >
              Benchmarks
            </button>
            <button
              type="button"
              onClick={onToggleLiveEdge}
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                isLiveEdge ? "bg-cyan-500/20 text-cyan-200" : "text-zinc-400"
              }`}
            >
              Live
            </button>
          </div>
        </div>

        {/* Right: Scenario Selector, Playback Controls, Oracle Peek, Operator Brief */}
        <div className="flex flex-wrap items-center gap-2">
          {!isLiveEdge && (
            <>
              <select
                data-testid="scenario-select"
                aria-label="Replay scenario selector"
                value={streamState.scenario}
                onChange={(e) => onSelectScenario(e.target.value)}
                className="h-8 rounded-md border border-white/[0.08] bg-[#121215] px-2.5 text-xs text-zinc-200 outline-none transition-colors hover:border-white/[0.16] focus:border-white/[0.24]"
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
                className={`h-8 rounded-md border px-2.5 text-xs font-medium transition-colors ${
                  streamState.running
                    ? "border-white/[0.08] bg-[#121215] text-zinc-200 hover:border-white/[0.16] hover:bg-[#16161A]"
                    : "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                }`}
              >
                {streamState.running ? "Pause" : "Resume"}
              </button>

              <button
                type="button"
                onClick={onReset}
                className="h-8 rounded-md border border-white/[0.08] bg-[#121215] px-2.5 text-xs font-medium text-zinc-300 transition-colors hover:border-white/[0.16] hover:bg-[#16161A] hover:text-[#FAFAFA]"
              >
                Reset
              </button>

              <div className="flex h-8 items-center rounded-md border border-white/[0.08] bg-[#0C0C0E] p-0.5">
                {SPEED_OPTIONS.map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => onSelectSpeed(sp)}
                    className={`font-mono-tabular rounded px-2 py-1 text-[11px] font-medium transition-colors ${
                      Math.abs(streamState.speed - sp) < 0.05
                        ? "bg-[#16161A] text-[#FAFAFA]"
                        : "text-zinc-500 hover:text-zinc-200"
                    }`}
                  >
                    {sp}×
                  </button>
                ))}
              </div>
            </>
          )}

          <button
            type="button"
            data-testid="btn-oracle-peek"
            onClick={onToggleOraclePeek}
            aria-pressed={streamState.oracle_peek}
            className={`flex h-8 items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition-colors ${
              streamState.oracle_peek
                ? "border-[#FAFAFA] bg-[#FAFAFA] text-[#000000] hover:bg-zinc-200"
                : "border-white/[0.12] bg-[#121215] text-zinc-200 hover:border-white/[0.20] hover:bg-[#16161A]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                streamState.oracle_peek ? "bg-[#000000]" : "bg-zinc-500"
              }`}
            />
            Oracle Peek
          </button>

          <button
            type="button"
            data-testid="btn-operator-brief"
            onClick={onOpenBrief}
            className="h-8 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 text-xs font-medium text-amber-300 transition-colors hover:border-amber-500/60 hover:bg-amber-500/15"
          >
            Operator Brief
          </button>
        </div>
      </div>
    </header>
  );
}
