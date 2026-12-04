"use client";

import React from "react";
import type { DECFInferenceResult, StreamState } from "@/lib/types";
import type { CockpitViewTab } from "./HeaderBar";

interface SidebarNavProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  activeTab: CockpitViewTab;
  isLiveEdge: boolean;
  connected: boolean;
  streamState: StreamState;
  latestInference: DECFInferenceResult | null;
  onSelectOverview: () => void;
  onSelectLiveEdge: () => void;
  onSelectBenchmarks: () => void;
  onFocusChaosLab: () => void;
  onOpenBrief: () => void;
}

export function SidebarNav({
  collapsed,
  onToggleCollapse,
  activeTab,
  isLiveEdge,
  connected,
  streamState,
  latestInference,
  onSelectOverview,
  onSelectLiveEdge,
  onSelectBenchmarks,
  onFocusChaosLab,
  onOpenBrief,
}: SidebarNavProps) {
  const latencyMs = latestInference?.inference_latency_ms ?? 0;
  const integrity = latestInference?.epistemic_integrity ?? 100;
  const inferredPct = Math.max(0, 100 - integrity);

  const navItemClass = (active: boolean) =>
    `group flex w-full items-center gap-2.5 rounded-md border px-2.5 py-2 text-xs font-medium transition-colors ${
      active
        ? "border-white/[0.14] bg-[#16161A] text-[#FAFAFA]"
        : "border-transparent text-zinc-400 hover:border-white/[0.08] hover:bg-[#121215] hover:text-zinc-100"
    }`;

  return (
    <aside
      aria-label="Workspace Navigation"
      className={`sticky top-0 hidden h-screen shrink-0 flex-col justify-between border-r border-white/[0.08] bg-[#09090B] transition-[width] duration-150 lg:flex ${
        collapsed ? "w-16" : "w-[232px]"
      }`}
    >
      {/* Top Workspace Switcher + Nav */}
      <div className="flex flex-col gap-5 p-3">
        <div className="flex items-center justify-between gap-2 px-1 pt-0.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-white/[0.12] bg-[#121215]">
              <svg
                width="14"
                height="14"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M8 1.5L14 5V11L8 14.5L2 11V5L8 1.5Z"
                  stroke="#FAFAFA"
                  strokeWidth="1.35"
                />
                <circle cx="8" cy="8" r="2.1" fill="#10B981" />
              </svg>
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="heading-tight truncate text-sm font-semibold text-[#FAFAFA]">
                    SenseFusion
                  </span>
                  <span className="font-mono-tabular rounded border border-white/[0.08] bg-[#121215] px-1.5 py-0.5 text-[9px] font-medium text-zinc-400">
                    v1.0
                  </span>
                </div>
                <div className="truncate text-[9px] font-medium uppercase tracking-widest text-[#71717A]">
                  SENSEFUSION · EPISTEMIC
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded border border-white/[0.08] bg-[#121215] text-[11px] text-zinc-400 transition-colors hover:border-white/[0.16] hover:text-[#FAFAFA]"
          >
            {collapsed ? "»" : "«"}
          </button>
        </div>

        {/* OBSERVABILITY */}
        <div className="flex flex-col gap-1">
          {!collapsed && (
            <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-widest text-[#52525B]">
              OBSERVABILITY
            </div>
          )}
          <button
            type="button"
            data-testid="nav-cockpit"
            onClick={onSelectOverview}
            className={navItemClass(activeTab === "cockpit" && !isLiveEdge)}
            title="Overview (Live Cockpit)"
          >
            <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
            {!collapsed && <span>Overview</span>}
          </button>

          <button
            type="button"
            data-testid="nav-live-edge"
            onClick={onSelectLiveEdge}
            className={navItemClass(activeTab === "cockpit" && isLiveEdge)}
            title="Live Edge Hardware"
          >
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                isLiveEdge ? "bg-cyan-400 animate-pulse" : "bg-cyan-500/70"
              }`}
            />
            {!collapsed && <span>Live Edge Hardware</span>}
          </button>
        </div>

        {/* EXPERIMENT */}
        <div className="flex flex-col gap-1">
          {!collapsed && (
            <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-widest text-[#52525B]">
              EXPERIMENT
            </div>
          )}
          <button
            type="button"
            data-testid="nav-benchmarks"
            onClick={onSelectBenchmarks}
            className={navItemClass(activeTab === "benchmarks")}
            title="15-Subset Benchmarks"
          >
            <span className="h-1.5 w-1.5 shrink-0 rounded-sm bg-zinc-300" />
            {!collapsed && <span>15-Subset Benchmarks</span>}
          </button>

          <button
            type="button"
            data-testid="nav-chaos-lab"
            onClick={onFocusChaosLab}
            className={navItemClass(false)}
            title="Chaos Control Lab"
          >
            <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber-400" />
            {!collapsed && <span>Chaos Control Lab</span>}
          </button>
        </div>

        {/* DIAGNOSTICS */}
        <div className="flex flex-col gap-1">
          {!collapsed && (
            <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-widest text-[#52525B]">
              DIAGNOSTICS
            </div>
          )}
          <button
            type="button"
            data-testid="nav-operator-brief"
            onClick={onOpenBrief}
            className={navItemClass(false)}
            title="Operator Brief"
          >
            <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber-300" />
            {!collapsed && <span>Operator Brief</span>}
          </button>
        </div>
      </div>

      {/* Bottom Firecrawl-style Pinned Telemetry Card */}
      <div className="p-3">
        {collapsed ? (
          <div
            className="flex flex-col items-center gap-2 rounded-lg border border-white/[0.08] bg-[#0C0C0E] py-2.5"
            title={`Stream ${connected ? (isLiveEdge ? "LIVE" : "REPLAY") : "RECONNECTING"} · ${streamState.fps_actual.toFixed(1)} Hz`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                connected ? "bg-emerald-400 animate-pulse" : "bg-rose-500"
              }`}
            />
            <span className="font-mono-tabular text-[9px] text-zinc-400">
              {integrity.toFixed(0)}%
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-2.5 rounded-lg border border-white/[0.08] bg-[#0C0C0E] p-3">
            <div className="flex items-center justify-between text-[10px]">
              <div className="font-mono-tabular flex items-center gap-1.5 font-semibold">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    connected ? "bg-emerald-400 animate-pulse" : "bg-rose-500"
                  }`}
                />
                <span className={connected ? "text-emerald-400" : "text-rose-400"}>
                  {connected
                    ? `${isLiveEdge ? "LIVE" : "REPLAY"} · ${streamState.fps_actual.toFixed(1)} Hz`
                    : "RECONNECTING"}
                </span>
              </div>
              <span className="font-mono-tabular text-[#71717A]">
                STEP {streamState.step}
              </span>
            </div>

            <div className="flex flex-col gap-1">
              <div className="font-mono-tabular flex items-center justify-between gap-1 text-[9px]">
                <span className="text-[#71717A]">SOURCE</span>
                <span
                  className={`truncate font-semibold ${
                    streamState.active_source === "gazebo_x500"
                      ? "text-cyan-300"
                      : isLiveEdge
                        ? "text-emerald-300"
                        : "text-zinc-300"
                  }`}
                >
                  {streamState.source_label ??
                    (streamState.active_source === "gazebo_x500"
                      ? "GAZEBO X500 (ROS 2)"
                      : isLiveEdge
                        ? "WEBCAM + MIC"
                        : "REPLAY SIM")}
                </span>
              </div>
              <div className="font-mono-tabular flex items-center justify-between gap-1 text-[9px]">
                <span className="text-[#71717A]">MODEL</span>
                <span className="truncate font-semibold text-zinc-200">
                  {streamState.active_model_domain ?? "STREET_HAZARD"}
                </span>
              </div>
            </div>

            <div className="font-mono-tabular grid grid-cols-2 gap-2 rounded border border-white/[0.06] bg-[#121215] px-2.5 py-1.5 text-[10px]">
              <div>
                <div className="text-[9px] text-[#71717A]">LATENCY</div>
                <div className="font-semibold text-zinc-200">
                  {latencyMs.toFixed(2)} ms
                </div>
              </div>
              <div>
                <div className="text-[9px] text-[#71717A]">WEIGHTS</div>
                <div className="font-semibold text-zinc-200">0.72 MB</div>
              </div>
            </div>

            <div className="flex flex-col gap-1">
              <div className="font-mono-tabular flex items-center justify-between text-[10px]">
                <span className="text-[#71717A]">INTEGRITY</span>
                <span className="font-semibold text-zinc-200">
                  {integrity.toFixed(0)}% OBS
                </span>
              </div>
              <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-[#121215]">
                <div
                  className="h-full bg-[#10B981] transition-all duration-150"
                  style={{ width: `${integrity}%` }}
                />
                <div
                  className="h-full bg-[#F59E0B] transition-all duration-150"
                  style={{ width: `${inferredPct}%` }}
                />
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
