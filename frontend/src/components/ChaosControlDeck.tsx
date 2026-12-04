"use client";

import React, { useState } from "react";
import { clearAllFaults, injectFault, recoverFault } from "@/lib/api";
import {
  MODALITIES,
  MODALITY_META,
  type DECFInferenceResult,
  type FaultSpec,
  type FaultType,
  type ModalityName,
  type ScenarioMetadata,
  type StreamMode,
  type StreamState,
} from "@/lib/types";

interface ChaosControlDeckProps {
  streamState: StreamState;
  latestInference: DECFInferenceResult | null;
  activeFaults: FaultSpec[];
  scenarios: ScenarioMetadata[];
  onSelectScenario: (scenario: string) => Promise<void>;
  onSwitchMode: (mode: StreamMode) => Promise<void>;
}

const FAULT_BUTTONS: Array<{ type: FaultType; label: string }> = [
  { type: "HARD_DROPOUT", label: "Kill" },
  { type: "FROZEN_STALE", label: "Freeze" },
  { type: "SNR_DEGRADED", label: "Noise" },
  { type: "BIAS_DRIFT", label: "Drift" },
  { type: "CONTRADICTION_SPIKE", label: "Conflict" },
];

export function ChaosControlDeck({
  streamState,
  latestInference,
  activeFaults,
  scenarios,
  onSelectScenario,
  onSwitchMode,
}: ChaosControlDeckProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [severity, setSeverity] = useState(0.85);
  const [postBias, setPostBias] = useState(1.5);
  const [busyMod, setBusyMod] = useState<string | null>(null);

  const activeByMod = new Map<ModalityName, FaultSpec>();
  for (const f of activeFaults) {
    const isCurrentlyFiring =
      f.start_step <= streamState.step &&
      (f.end_step === null || streamState.step <= f.end_step);
    if (isCurrentlyFiring) {
      activeByMod.set(f.modality, f);
    }
  }

  const activeScenarioMeta = scenarios.find((s) => s.id === streamState.scenario);

  const handlePresetClick = async (scenarioId: string) => {
    if (streamState.mode !== "REPLAY") {
      await onSwitchMode("REPLAY");
    }
    await onSelectScenario(scenarioId);
  };

  const handleInject = async (mod: ModalityName, faultType: FaultType) => {
    setBusyMod(mod);
    try {
      await injectFault({
        modality: mod,
        fault_type: faultType,
        severity,
      });
    } finally {
      setBusyMod(null);
    }
  };

  const handleRecover = async (mod: ModalityName, bias: number) => {
    setBusyMod(mod);
    try {
      await recoverFault({
        modality: mod,
        post_recovery_bias: bias,
      });
    } finally {
      setBusyMod(null);
    }
  };

  const handleClearAll = async () => {
    setBusyMod("all");
    try {
      await clearAllFaults();
    } finally {
      setBusyMod(null);
    }
  };

  return (
    <section
      aria-label="Chaos Control Deck"
      className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]"
    >
      {/* Deck Header + Global Sliders */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#F59E0B]" />
          <div>
            <h2 className="heading-tight text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
              Chaos Control Deck
            </h2>
            <p className="text-[11px] text-[#A1A1AA]">
              {activeScenarioMeta?.demo_talking_points?.[0] ??
                "Inject live sensor faults or replay canonical degradation stories."}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="font-mono-tabular flex items-center gap-2 text-[11px] text-zinc-300">
            <span className="text-zinc-500">SEVERITY</span>
            <input
              type="range"
              min={0.3}
              max={1.0}
              step={0.05}
              value={severity}
              onChange={(e) => setSeverity(Number(e.target.value))}
              className="h-1 w-20 accent-amber-400"
            />
            <span className="w-8 text-right">{severity.toFixed(2)}</span>
          </label>

          <label className="font-mono-tabular flex items-center gap-2 text-[11px] text-zinc-300">
            <span className="text-zinc-500">POST-BIAS</span>
            <input
              type="range"
              min={0.0}
              max={2.0}
              step={0.1}
              value={postBias}
              onChange={(e) => setPostBias(Number(e.target.value))}
              className="h-1 w-20 accent-cyan-400"
            />
            <span className="w-8 text-right">{postBias.toFixed(1)}σ</span>
          </label>

          <button
            type="button"
            data-testid="chaos-clear-all"
            disabled={busyMod === "all"}
            onClick={() => void handleClearAll()}
            className="rounded-md border border-white/[0.08] bg-[#121215] px-2.5 py-1 text-[11px] font-medium text-zinc-200 transition-colors hover:border-white/[0.16] hover:bg-[#16161A] disabled:opacity-50"
          >
            Clear All Faults
          </button>

          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            className="rounded-md border border-white/[0.08] bg-[#09090B] px-2 py-1 text-[11px] text-zinc-400 hover:border-white/[0.16] hover:text-zinc-200"
          >
            {collapsed ? "Expand" : "Collapse"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="mt-3 flex flex-col gap-3 border-t border-white/[0.08] pt-3">
          {/* 4 Demo Story Presets */}
          {scenarios.length > 0 && (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
              {scenarios.map((sc) => {
                const selected =
                  streamState.mode === "REPLAY" && streamState.scenario === sc.id;
                return (
                  <button
                    key={sc.id}
                    type="button"
                    onClick={() => void handlePresetClick(sc.id)}
                    className={`flex flex-col gap-0.5 rounded-md border px-2.5 py-2 text-left transition-colors ${
                      selected
                        ? "border-emerald-500/40 bg-emerald-500/10"
                        : "border-white/[0.08] bg-[#121215] hover:border-white/[0.16] hover:bg-[#16161A]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-[#FAFAFA]">
                        {sc.name}
                      </span>
                      {selected && (
                        <span className="font-mono-tabular text-[9px] font-bold text-emerald-400">
                          ACTIVE
                        </span>
                      )}
                    </div>
                    <p className="line-clamp-1 text-[10px] text-zinc-400">
                      {sc.demo_talking_points[0] ?? sc.description}
                    </p>
                  </button>
                );
              })}
            </div>
          )}

          {/* Per-Modality Live Fault Matrix */}
          <div className="grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-4">
            {MODALITIES.map((mod) => {
              const spec = activeByMod.get(mod);
              const detectedFault = latestInference?.detected_faults[mod] ?? "NONE";
              const status = latestInference?.sensor_statuses[mod] ?? "OBSERVED";
              const activeFaultType = spec?.fault_type ?? (detectedFault !== "NONE" ? detectedFault : null);
              const hasActiveOrDetected = Boolean(spec) || status !== "OBSERVED";
              const modKey =
                mod === "vibration_imu"
                  ? "imu"
                  : mod === "proximity_env"
                    ? "proximity"
                    : mod;

              return (
                <div
                  key={mod}
                  className="flex flex-col gap-2 rounded-lg border border-white/[0.08] bg-[#121215] p-3"
                >
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-zinc-200">
                      {MODALITY_META[mod].shortLabel}
                    </span>
                    <span
                      className={`font-mono-tabular text-[10px] ${
                        hasActiveOrDetected ? "text-rose-400" : "text-emerald-400"
                      }`}
                    >
                      {activeFaultType ?? "NOMINAL"}
                    </span>
                  </div>

                  <div className="flex flex-wrap gap-1">
                    {FAULT_BUTTONS.map((btn) => {
                      const isActive = activeFaultType === btn.type;
                      return (
                        <button
                          key={btn.type}
                          type="button"
                          data-testid={`chaos-${modKey}-${btn.label.toLowerCase()}`}
                          disabled={busyMod === mod}
                          onClick={() => void handleInject(mod, btn.type)}
                          className={`rounded border px-2 py-0.5 text-[10px] font-medium transition-colors ${
                            isActive
                              ? "border-rose-500/40 bg-rose-500/10 text-rose-400"
                              : "border-white/[0.08] bg-[#0C0C0E] text-zinc-300 hover:border-white/[0.16] hover:bg-[#16161A]"
                          }`}
                        >
                          {btn.label}
                        </button>
                      );
                    })}
                  </div>

                  {hasActiveOrDetected && (
                    <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                      <button
                        type="button"
                        data-testid={`chaos-${modKey}-recover-clean`}
                        disabled={busyMod === mod}
                        onClick={() => void handleRecover(mod, 0.0)}
                        className="rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-1 text-[10px] font-semibold text-emerald-300 hover:bg-emerald-500/15"
                      >
                        Recover Clean
                      </button>
                      <button
                        type="button"
                        data-testid={`chaos-${modKey}-recover-bias`}
                        disabled={busyMod === mod}
                        onClick={() => void handleRecover(mod, postBias)}
                        className="font-mono-tabular rounded border border-cyan-500/35 bg-cyan-500/10 px-2 py-1 text-[10px] font-semibold text-cyan-300 hover:bg-cyan-500/15"
                      >
                        Recover +{postBias.toFixed(1)}σ
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
