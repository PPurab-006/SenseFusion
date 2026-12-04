"use client";

import React, { useCallback, useEffect, useState } from "react";
import { fetchLlmTelemetry, requestIncidentBrief } from "@/lib/api";
import type { IncidentBrief, LlmTokenTelemetry } from "@/lib/types";

interface IncidentBriefDrawerProps {
  open: boolean;
  onClose: () => void;
}

const GATE_BADGE = {
  AUTONOMOUS: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300",
  INFERRED_ADVISORY: "border-amber-500/50 bg-amber-500/15 text-amber-300",
  SAFE_DEFER: "border-rose-500/50 bg-rose-500/15 text-rose-300",
} as const;

export function IncidentBriefDrawer({
  open,
  onClose,
}: IncidentBriefDrawerProps) {
  const [brief, setBrief] = useState<IncidentBrief | null>(null);
  const [telemetry, setTelemetry] = useState<LlmTokenTelemetry | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showLog, setShowLog] = useState(false);

  const loadBrief = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [b, t] = await Promise.all([
        requestIncidentBrief(),
        fetchLlmTelemetry().catch(() => null),
      ]);
      setBrief(b);
      if (t) setTelemetry(t);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate brief");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    Promise.all([
      requestIncidentBrief(),
      fetchLlmTelemetry().catch(() => null),
    ])
      .then(([b, t]) => {
        if (cancelled) return;
        setBrief(b);
        if (t) setTelemetry(t);
        setError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to generate brief");
      });
    return () => {
      cancelled = true;
    };
  }, [open]);

  const isLoading = loading || (open && brief === null && error === null);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="On-Demand LLM Epistemic Operator Brief"
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[1px]"
    >
      <div className="flex h-full w-full max-w-lg flex-col border-l border-white/[0.08] bg-[#09090B] text-[#FAFAFA]">
        {/* Drawer Header */}
        <div className="flex items-center justify-between border-b border-white/[0.08] px-4 py-3">
          <div>
            <h2 className="heading-tight text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
              On-Demand Epistemic Operator Brief
            </h2>
            <p className="text-[10px] text-[#71717A]">
              Thin Narrator · 0 LLM tokens/frame in 10 Hz perception loop
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isLoading}
              onClick={() => void loadBrief()}
              className="rounded-md border border-white/[0.08] bg-[#121215] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-white/[0.16] hover:bg-[#16161A] disabled:opacity-50"
            >
              {isLoading ? "Synthesizing..." : "Refresh Brief"}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-md border border-white/[0.08] bg-[#0C0C0E] px-2 py-1 text-[11px] text-zinc-400 hover:border-white/[0.16] hover:text-zinc-100"
            >
              Close
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex flex-1 flex-col gap-3.5 overflow-y-auto p-4">
          {error && (
            <div className="rounded border border-rose-500/40 bg-rose-950/20 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          )}

          {isLoading && !brief ? (
            <div className="flex flex-col gap-3">
              <div className="h-14 animate-pulse rounded border border-[#27272A] bg-[#18181B]" />
              <div className="h-24 animate-pulse rounded border border-[#27272A] bg-[#18181B]" />
              <div className="h-24 animate-pulse rounded border border-[#27272A] bg-[#18181B]" />
            </div>
          ) : (
            brief && (
              <>
                {/* Gate + Headline + Summary */}
                <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span
                      className={`font-mono-tabular rounded border px-2 py-0.5 text-[10px] font-bold ${
                        GATE_BADGE[brief.active_gate]
                      }`}
                    >
                      {brief.active_gate}
                    </span>
                    <span className="font-mono-tabular text-[10px] text-zinc-500">
                      {brief.scenario_label}
                    </span>
                  </div>
                  <h3 className="mt-2 text-sm font-semibold text-[#FAFAFA]">
                    {brief.headline}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
                    {brief.epistemic_summary}
                  </p>
                </div>

                {/* Emerald Block: Directly Observed Facts */}
                <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/15 p-3">
                  <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-emerald-400">
                    <span className="h-2 w-2 rounded-full bg-emerald-400" />
                    Directly Observed Facts
                  </div>
                  <ul className="flex flex-col gap-1 text-xs text-emerald-100/90">
                    {brief.observed_facts.map((fact, idx) => (
                      <li key={idx} className="font-mono-tabular text-[11px]">
                        • {fact}
                      </li>
                    ))}
                  </ul>
                </div>

                {/* Amber Hatched Block: AI-Inferred Estimates */}
                <div
                  className="rounded-lg border border-amber-500/45 p-3"
                  style={{
                    backgroundImage:
                      "repeating-linear-gradient(45deg, rgba(245,158,11,0.08), rgba(245,158,11,0.08) 6px, rgba(9,9,11,0.9) 6px, rgba(9,9,11,0.9) 12px)",
                  }}
                >
                  <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-amber-300">
                    <span className="h-2 w-2 rounded-full bg-amber-400" />
                    AI-Inferred Estimates
                  </div>
                  <ul className="flex flex-col gap-1 text-xs text-amber-100/90">
                    {brief.inferred_estimates.map((est, idx) => (
                      <li key={idx} className="font-mono-tabular text-[11px]">
                        • {est}
                      </li>
                    ))}
                  </ul>
                </div>

                {/* Driver & Recommended Operator Action */}
                <div className="flex flex-col gap-2 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-3 text-xs">
                  <div>
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      Dominant Uncertainty Driver
                    </span>
                    <p className="font-mono-tabular mt-0.5 text-[11px] text-amber-200">
                      {brief.dominant_uncertainty_source}
                    </p>
                  </div>
                  <div className="border-t border-white/[0.06] pt-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      Recommended Operator Action
                    </span>
                    <p className="mt-0.5 text-xs text-zinc-200">
                      {brief.recommended_action}
                    </p>
                  </div>
                </div>

                {/* Live Telemetry Strip */}
                <div className="font-mono-tabular grid grid-cols-3 gap-2 rounded-lg border border-white/[0.08] bg-[#121215] p-2.5 text-[10px]">
                  <div>
                    <span className="text-zinc-500">PROVIDER</span>
                    <div className="truncate text-zinc-200">
                      {brief.telemetry.provider}
                    </div>
                  </div>
                  <div>
                    <span className="text-zinc-500">MODEL / MODE</span>
                    <div className="truncate text-zinc-200">
                      {brief.telemetry.model} ({brief.telemetry.mode})
                    </div>
                  </div>
                  <div>
                    <span className="text-zinc-500">TOKENS / LATENCY</span>
                    <div className="text-emerald-300">
                      {brief.telemetry.prompt_tokens}+{brief.telemetry.output_tokens}=
                      {brief.telemetry.total_tokens} · {brief.telemetry.latency_ms.toFixed(1)} ms
                    </div>
                  </div>
                </div>
              </>
            )
          )}

          {/* Collapsible 3-Scenario SNH'26 Token Log */}
          {telemetry && (
            <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E]">
              <button
                type="button"
                onClick={() => setShowLog((v) => !v)}
                className="flex w-full items-center justify-between px-3 py-2 text-left text-[11px] font-semibold text-zinc-300 hover:text-[#FAFAFA]"
              >
                <span>3-Scenario SNH&apos;26 Token Log</span>
                <span className="font-mono-tabular text-[10px] text-zinc-500">
                  mean {telemetry.aggregate_telemetry.mean_total_tokens} tok ·{" "}
                  {showLog ? "Hide" : "Show"}
                </span>
              </button>

              {showLog && (
                <div className="flex flex-col gap-2 border-t border-[#27272A] p-3">
                  {telemetry.scenarios.map((sc) => (
                    <div
                      key={sc.scenario_label}
                      className="rounded border border-[#27272A] bg-[#111114] p-2 text-[11px]"
                    >
                      <div className="font-mono-tabular flex items-center justify-between text-[10px]">
                        <span className="font-semibold text-zinc-200">
                          {sc.scenario_label}
                        </span>
                        <span className="text-emerald-400">
                          {sc.telemetry.total_tokens} tok · {sc.telemetry.latency_ms.toFixed(2)} ms
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-zinc-400">
                        {sc.headline}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
