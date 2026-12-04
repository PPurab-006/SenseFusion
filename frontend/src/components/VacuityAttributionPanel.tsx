"use client";

import React from "react";
import {
  MODALITIES,
  MODALITY_META,
  type DECFInferenceResult,
} from "@/lib/types";

interface VacuityAttributionPanelProps {
  latest: DECFInferenceResult | null;
}

export function VacuityAttributionPanel({
  latest,
}: VacuityAttributionPanelProps) {
  const combinedVacuity = latest?.combined_vacuity ?? 0;
  const conflict = latest?.dempster_conflict ?? 0;

  // Identify dominant / tied drivers of epistemic vacuity
  let driverCallout = "All 4 streams observed — epistemic vacuity near floor.";
  if (latest) {
    const sorted = [...MODALITIES].sort(
      (a, b) =>
        (latest.per_modality_vacuity[b] ?? 0) -
        (latest.per_modality_vacuity[a] ?? 0)
    );
    const top = sorted[0];
    const topU = latest.per_modality_vacuity[top] ?? 0;
    const tied = MODALITIES.filter(
      (m) =>
        Math.abs((latest.per_modality_vacuity[m] ?? 0) - topU) <= 1e-3 &&
        (latest.sensor_statuses[m] !== "OBSERVED" || topU >= 0.45)
    );

    if (tied.length === 1) {
      const m = tied[0];
      const st = latest.sensor_statuses[m];
      const fault = latest.detected_faults[m];
      driverCallout = `${MODALITY_META[m].label} is the primary uncertainty driver (u=${topU.toFixed(3)}, ${st}${fault !== "NONE" ? ` · ${fault}` : ""}).`;
    } else if (tied.length > 1) {
      const names = tied.map((m) => MODALITY_META[m].label).join(" + ");
      const details = tied
        .map((m) => {
          const fault = latest.detected_faults[m];
          return `${MODALITY_META[m].shortLabel}:${latest.sensor_statuses[m]}${fault !== "NONE" ? `/${fault}` : ""}`;
        })
        .join(", ");
      driverCallout = `${names} are tied primary uncertainty drivers (u=${topU.toFixed(3)} · ${details}).`;
    }
  }

  return (
    <section className="flex flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="heading-tight text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
            Vacuity & Dempster Attribution
          </h2>
          <p className="text-[10px] text-[#71717A]">
            Subjective Logic Dirichlet uncertainty (u = K / S)
          </p>
        </div>
        <div className="font-mono-tabular text-right">
          <div className="text-[10px] text-zinc-500">COMBINED u / C</div>
          <div className="text-xs font-semibold text-[#FAFAFA]">
            u={combinedVacuity.toFixed(3)}{" "}
            <span className="text-zinc-500">/</span>{" "}
            <span className={conflict > 0.25 ? "text-amber-300" : "text-zinc-300"}>
              C={conflict.toFixed(3)}
            </span>
          </div>
        </div>
      </div>

      {/* Per-modality attribution bars */}
      <div className="flex flex-col gap-2">
        {MODALITIES.map((mod) => {
          const u = latest?.per_modality_vacuity[mod] ?? 0;
          const st = latest?.sensor_statuses[mod] ?? "OBSERVED";
          const pct = Math.round(u * 100);
          const barColor =
            u >= 0.99
              ? "bg-rose-500"
              : u >= 0.45
                ? "bg-amber-500"
                : "bg-emerald-500";
          return (
            <div key={mod} className="flex flex-col gap-1">
              <div className="font-mono-tabular flex items-center justify-between text-[11px]">
                <span className="text-zinc-300">
                  {MODALITY_META[mod].shortLabel}{" "}
                  <span className="text-[10px] text-zinc-500">({st})</span>
                </span>
                <span
                  className={
                    u >= 0.99
                      ? "font-semibold text-rose-400"
                      : u >= 0.45
                        ? "text-amber-300"
                        : "text-zinc-300"
                  }
                >
                  {u.toFixed(3)}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#121215]">
                <div
                  className={`h-full transition-all duration-150 ${barColor}`}
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Primary Driver Callout */}
      <div className="rounded-md border border-white/[0.06] bg-[#121215] px-2.5 py-2 text-[11px] text-zinc-300">
        <span className="font-semibold text-zinc-100">Driver: </span>
        {driverCallout}
      </div>
    </section>
  );
}
