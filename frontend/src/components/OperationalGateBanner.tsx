"use client";

import React from "react";
import type { DECFInferenceResult } from "@/lib/types";

interface OperationalGateBannerProps {
  latest: DECFInferenceResult | null;
  classNames?: string[];
  coverageFloorPct?: number;
  coverageNominalPct?: number;
}

const GATE_STYLES = {
  AUTONOMOUS: {
    border: "border-white/[0.08]",
    badge: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
    dot: "bg-[#10B981]",
    label: "AUTONOMOUS",
  },
  INFERRED_ADVISORY: {
    border: "border-amber-500/35",
    badge: "border-amber-500/40 bg-amber-500/10 text-amber-300",
    dot: "bg-[#F59E0B]",
    label: "INFERRED ADVISORY",
  },
  SAFE_DEFER: {
    border: "border-rose-500/45",
    badge: "border-rose-500/40 bg-rose-500/10 text-rose-300",
    dot: "bg-[#F43F5E]",
    label: "SAFE DEFER",
  },
} as const;

export function OperationalGateBanner({
  latest,
  classNames,
  coverageFloorPct = 88.6,
  coverageNominalPct = 90.0,
}: OperationalGateBannerProps) {
  const gate = latest?.operational_gate ?? "AUTONOMOUS";
  const st = GATE_STYLES[gate];
  const integrity = latest?.epistemic_integrity ?? 100;
  const inferredPct = Math.max(0, 100 - integrity);
  const csetLabels = latest?.conformal_labels ?? [classNames?.[0] ?? "INITIALIZING"];
  const predictedLabel = latest?.predicted_label ?? "INITIALIZING";
  const reason = latest?.gate_reason ?? "Connecting to 10 Hz DECF perception stream...";

  return (
    <section
      aria-label="Operational Gate and Epistemic Integrity"
      className={`grid grid-cols-1 gap-4 rounded-xl border ${st.border} bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16] lg:grid-cols-12 lg:items-center`}
    >
      {/* Left: 3-Way TAO Gate Badge + Reason */}
      <div className="flex flex-col gap-1.5 lg:col-span-4">
        <div className="flex items-center gap-2">
          <span className="text-[10px] font-semibold uppercase tracking-widest text-zinc-500">
            TAO Operational Gate
          </span>
        </div>
        <div className="flex items-center gap-2.5">
          <span
            className={`inline-flex items-center gap-2 rounded border px-2.5 py-1 text-xs font-bold tracking-wider ${st.badge}`}
          >
            <span className={`h-2 w-2 rounded-full ${st.dot}`} />
            {st.label}
          </span>
          <span className="font-mono-tabular text-xs font-semibold text-[#FAFAFA]">
            {predictedLabel}
          </span>
        </div>
        <p className="text-xs text-zinc-400">{reason}</p>
      </div>

      {/* Center: Mondrian Conformal Prediction Set C(x, s) */}
      <div className="flex flex-col gap-1.5 border-y border-white/[0.08] py-3 lg:col-span-5 lg:border-x lg:border-y-0 lg:px-5 lg:py-0">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[10px] font-semibold uppercase tracking-widest text-zinc-500">
            Mondrian Conformal Set C(x, s)
          </span>
          <span
            data-testid="coverage-floor-pill"
            className="font-mono-tabular rounded border border-white/[0.08] bg-[#121215] px-1.5 py-0.5 text-[10px] text-zinc-300"
          >
            {coverageNominalPct.toFixed(0)}% NOMINAL · {coverageFloorPct.toFixed(1)}% FLOOR · |C|={csetLabels.length}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {csetLabels.map((lbl) => {
            const isTop = lbl === predictedLabel;
            return (
              <span
                key={lbl}
                className={`font-mono-tabular rounded border px-2 py-1 text-[11px] font-semibold ${
                  isTop
                    ? "border-white/[0.16] bg-[#16161A] text-[#FAFAFA]"
                    : "border-amber-500/35 bg-amber-500/10 text-amber-300"
                }`}
              >
                {lbl}
              </span>
            );
          })}
        </div>
      </div>

      {/* Right: Epistemic Integrity Gauge */}
      <div className="flex flex-col gap-1.5 lg:col-span-3">
        <div className="flex items-baseline justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-widest text-zinc-500">
            Epistemic Integrity
          </span>
          <span className="font-mono-tabular text-xl font-bold text-[#FAFAFA]">
            {integrity.toFixed(1)}%
          </span>
        </div>

        <div className="flex h-2 w-full overflow-hidden rounded-full border border-white/[0.08] bg-[#121215]">
          <div
            className="h-full bg-emerald-500 transition-all duration-150"
            style={{ width: `${integrity}%` }}
            title={`Observed: ${integrity.toFixed(1)}%`}
          />
          <div
            className="h-full bg-amber-500/80 transition-all duration-150"
            style={{ width: `${inferredPct}%` }}
            title={`AI-Inferred / Compensated: ${inferredPct.toFixed(1)}%`}
          />
        </div>

        <div className="font-mono-tabular flex items-center justify-between text-[10px] text-zinc-400">
          <span className="text-emerald-400">
            OBSERVED {integrity.toFixed(0)}%
          </span>
          <span className="text-amber-400">
            COMPENSATED {inferredPct.toFixed(0)}%
          </span>
        </div>
      </div>
    </section>
  );
}
