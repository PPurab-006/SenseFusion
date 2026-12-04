"use client";

import React, { useState } from "react";
import {
  MODALITY_FEATURES,
  MODALITY_META,
  type DECFInferenceResult,
  type ModalityName,
} from "@/lib/types";
import { EpistemicWaveformSvg } from "./EpistemicWaveformSvg";

interface ModalityCardProps {
  modality: ModalityName;
  latest: DECFInferenceResult | null;
  frames: DECFInferenceResult[];
  oraclePeek: boolean;
  isLiveEdge?: boolean;
  modalityOrigin?: string;
}

const STATUS_BADGE_MAP = {
  OBSERVED: "border-emerald-500/40 bg-emerald-500/10 text-emerald-400",
  DEGRADED: "border-amber-500/40 bg-amber-500/10 text-amber-400",
  MISSING: "border-rose-500/40 bg-rose-500/10 text-rose-400",
  RECALIBRATING: "border-cyan-500/40 bg-cyan-500/10 text-cyan-400",
} as const;

const RECAL_STEPS = [
  { key: "QUARANTINE", label: "1. QUARANTINE" },
  { key: "BIAS_AUDIT", label: "2. BIAS AUDIT" },
  { key: "TRUST_RAMP", label: "3. TRUST RAMP" },
] as const;

export function ModalityCard({
  modality,
  latest,
  frames,
  oraclePeek,
  isLiveEdge = false,
  modalityOrigin,
}: ModalityCardProps) {
  const meta = MODALITY_META[modality];
  const featureNames = MODALITY_FEATURES[modality];
  const [channelIdx, setChannelIdx] = useState<number>(meta.defaultChannelIdx);

  const rec = latest?.reconstructions[modality] ?? null;
  const status = latest?.sensor_statuses[modality] ?? "OBSERVED";
  const fault = latest?.detected_faults[modality] ?? "NONE";
  const reliability = latest?.reliability_weights[modality] ?? 1.0;
  const vacuity = latest?.per_modality_vacuity[modality] ?? 0.0;
  const origin = rec?.origin ?? "OBSERVED";
  const recalStage = rec?.recalibration_stage ?? "NONE";

  const borderAccent =
    origin === "AI_INFERRED"
      ? "border-amber-500/35"
      : origin === "BLENDED_RECALIBRATING"
        ? "border-cyan-500/35"
        : status === "DEGRADED"
          ? "border-amber-500/30"
          : "border-white/[0.08]";

  const reliabilityBarColor =
    reliability >= 0.75
      ? "bg-emerald-500"
      : reliability >= 0.25
        ? "bg-amber-500"
        : "bg-rose-500";

  const activeSigma = rec ? rec.uncertainty_std[channelIdx] : 0;
  const bandHalfWidth = (1.645 * activeSigma).toFixed(2);

  return (
    <div
      className={`flex flex-col gap-3 rounded-xl border ${borderAccent} bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]`}
    >
      {/* Top Row: Title + Status + Origin + Fault */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full ${
              origin === "OBSERVED"
                ? "bg-emerald-400"
                : origin === "BLENDED_RECALIBRATING"
                  ? "bg-cyan-400"
                  : "bg-amber-400"
            }`}
          />
          <div>
            <h3 className="heading-tight text-xs font-semibold text-[#FAFAFA]">
              {meta.label}
            </h3>
            <p className="text-[10px] text-[#71717A]">{meta.subtitle}</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {modalityOrigin && (
            <span
              className={`rounded border px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-wider ${
                modalityOrigin.includes("GAZEBO")
                  ? "border-cyan-500/40 bg-[#121215] text-cyan-300"
                  : modalityOrigin.includes("SYNTHETIC")
                    ? "border-white/[0.08] bg-[#121215] text-zinc-400"
                    : "border-white/[0.08] bg-[#121215] text-zinc-300"
              }`}
            >
              {modalityOrigin}
            </span>
          )}
          {!modalityOrigin &&
            isLiveEdge &&
            (modality === "vibration_imu" || modality === "proximity_env") && (
              <span className="rounded border border-white/[0.08] bg-[#121215] px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-wider text-zinc-400">
                SYNTHETIC COMPANION
              </span>
            )}
          {fault !== "NONE" && (
            <span className="font-mono-tabular rounded border border-rose-500/40 bg-[#121215] px-1.5 py-0.5 text-[10px] font-medium text-rose-400">
              {fault}
            </span>
          )}

          <span
            className={`font-mono-tabular rounded border px-1.5 py-0.5 text-[10px] font-semibold ${STATUS_BADGE_MAP[status]}`}
          >
            {status}
          </span>

          {origin === "OBSERVED" &&
            !modalityOrigin &&
            isLiveEdge &&
            (modality === "vision" || modality === "audio") && (
              <span className="rounded border border-emerald-500/35 bg-[#121215] px-1.5 py-0.5 text-[10px] font-medium text-emerald-400">
                LIVE SENSOR
              </span>
            )}
          {origin === "OBSERVED" && !modalityOrigin && !isLiveEdge && (
            <span className="rounded border border-white/[0.08] bg-[#121215] px-1.5 py-0.5 text-[10px] font-medium text-zinc-400">
              SIMULATED
            </span>
          )}
          {origin === "AI_INFERRED" && (
            <span className="rounded border border-amber-500/45 bg-[#121215] px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
              AI-INFERRED
            </span>
          )}
          {origin === "BLENDED_RECALIBRATING" && (
            <span className="rounded border border-cyan-500/45 bg-[#121215] px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300">
              RECALIBRATING
            </span>
          )}
        </div>
      </div>

      {/* Reliability Bar & Per-Modality Vacuity */}
      <div className="flex items-center gap-3 text-[11px]">
        <div className="flex flex-1 items-center gap-2">
          <span className="text-[10px] uppercase tracking-wider text-zinc-400">
            Rel
          </span>
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#121215]">
            <div
              className={`h-full transition-all duration-150 ${reliabilityBarColor}`}
              style={{ width: `${Math.round(reliability * 100)}%` }}
            />
          </div>
          <span className="font-mono-tabular w-14 text-right text-[11px] font-medium text-zinc-200">
            w={reliability.toFixed(2)}
          </span>
        </div>

        <div className="h-3 w-px bg-zinc-800" />

        <div className="font-mono-tabular flex items-center gap-1 text-[11px]">
          <span className="text-[10px] uppercase tracking-wider text-zinc-400">
            u
          </span>
          <span
            className={
              vacuity >= 0.99
                ? "font-semibold text-rose-400"
                : vacuity >= 0.4
                  ? "text-amber-300"
                  : "text-zinc-300"
            }
          >
            {vacuity.toFixed(3)}
          </span>
        </div>
      </div>

      {/* Channel Selector + Waveform Viewport */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-[10px]">
          <span className="uppercase tracking-wider text-zinc-500">
            10 Hz Stream · Channel
          </span>
          <select
            aria-label={`${meta.label} feature channel`}
            value={channelIdx}
            onChange={(e) => setChannelIdx(Number(e.target.value))}
            className="font-mono-tabular rounded border border-white/[0.08] bg-[#121215] px-1.5 py-0.5 text-[10px] text-zinc-200 outline-none focus:border-white/[0.20]"
          >
            {featureNames.map((fname, idx) => (
              <option key={fname} value={idx}>
                {fname}
              </option>
            ))}
          </select>
        </div>

        <EpistemicWaveformSvg
          frames={frames}
          modality={modality}
          channelIdx={channelIdx}
          oraclePeek={oraclePeek}
        />
      </div>

      {/* 6-Feature Mini Readout Strip */}
      <div className="grid grid-cols-3 gap-1.5">
        {featureNames.map((fname, idx) => {
          const val = rec?.raw_values?.[idx] ?? 0;
          const isSelected = idx === channelIdx;
          return (
            <button
              key={fname}
              type="button"
              onClick={() => setChannelIdx(idx)}
              className={`flex items-center justify-between rounded border px-2 py-1 text-left transition-colors ${
                isSelected
                  ? "border-white/[0.16] bg-[#16161A]"
                  : "border-white/[0.06] bg-[#121215]/75 hover:border-white/[0.14]"
              }`}
            >
              <span className="truncate text-[9px] text-zinc-400">{fname}</span>
              <span
                className={`font-mono-tabular ml-1 text-[10px] font-medium ${
                  origin === "AI_INFERRED"
                    ? "text-amber-300"
                    : origin === "BLENDED_RECALIBRATING"
                      ? "text-cyan-300"
                      : "text-emerald-300"
                }`}
              >
                {Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2)}
              </span>
            </button>
          );
        })}
      </div>

      {/* Epistemic Provenance / 3-Stage Recalibration Footer */}
      {recalStage !== "NONE" && rec ? (
        <div className="rounded border border-cyan-500/40 bg-cyan-950/20 px-2.5 py-1.5">
          <div className="mb-1 flex items-center justify-between text-[10px]">
            <span className="font-semibold tracking-wider text-cyan-300">
              RECALIBRATION HANDSHAKE
            </span>
            <span className="font-mono-tabular text-cyan-200">
              {(rec.recalibration_progress * 100).toFixed(0)}% · |δ̂|={rec.estimated_bias_norm.toFixed(2)}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {RECAL_STEPS.map((st) => {
              const active = recalStage === st.key;
              return (
                <div
                  key={st.key}
                  className={`font-mono-tabular rounded border px-1 py-0.5 text-center text-[9px] ${
                    active
                      ? "border-cyan-400 bg-cyan-500/20 font-semibold text-cyan-200"
                      : "border-zinc-800 bg-[#09090B]/70 text-zinc-500"
                  }`}
                >
                  {st.label}
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="flex items-center justify-between border-t border-white/[0.06] pt-2 text-[10px]">
          {origin === "OBSERVED" ? (
            <span className="text-zinc-400">
              Direct physical observation ·{" "}
              <span className="text-emerald-400">0% inferred</span>
            </span>
          ) : (
            <span className="truncate text-amber-300/90">
              Reconstructed from:{" "}
              <span className="font-mono-tabular font-semibold">
                {rec?.source_modalities.length
                  ? rec.source_modalities
                      .map((m) => MODALITY_META[m as ModalityName]?.shortLabel ?? m.toUpperCase())
                      .join(" · ")
                  : "SURVIVING STREAMS"}
              </span>
            </span>
          )}
          {origin !== "OBSERVED" && (
            <span className="font-mono-tabular ml-2 shrink-0 text-amber-300">
              ±1.645σ={bandHalfWidth}
            </span>
          )}
        </div>
      )}
    </div>
  );
}
