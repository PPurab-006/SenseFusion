"use client";

import React, { useId, useMemo } from "react";
import type {
  DataOrigin,
  DECFInferenceResult,
  ModalityName,
} from "@/lib/types";

interface EpistemicWaveformSvgProps {
  frames: DECFInferenceResult[];
  modality: ModalityName;
  channelIdx: number;
  oraclePeek: boolean;
  maxSlots?: number;
}

interface PlotPoint {
  idx: number;
  val: number;
  sigma: number;
  origin: DataOrigin;
  oracleVal: number | null;
}

interface OriginSegment {
  origin: DataOrigin;
  points: PlotPoint[];
}

const VIEW_W = 420;
const VIEW_H = 128;
const PAD_L = 40;
const PAD_R = 8;
const PAD_T = 12;
const PAD_B = 16;

export function EpistemicWaveformSvg({
  frames,
  modality,
  channelIdx,
  oraclePeek,
  maxSlots = 80,
}: EpistemicWaveformSvgProps) {
  const uid = useId().replace(/:/g, "");
  const amberHatchId = `hatch-amber-${uid}`;
  const cyanHatchId = `hatch-cyan-${uid}`;

  const {
    segments,
    oraclePath,
    yMin,
    yMax,
    gridLines,
    hasOracleOverlay,
    plotPoints,
  } = useMemo(() => {
    const windowFrames = frames.slice(-maxSlots);
    const pts: PlotPoint[] = windowFrames.map((fr, i) => {
      const rec = fr.reconstructions[modality];
      const val = rec?.raw_values?.[channelIdx] ?? 0;
      const sigma = rec?.uncertainty_std?.[channelIdx] ?? 0;
      const origin: DataOrigin = rec?.origin ?? "OBSERVED";
      const oracleVal =
        oraclePeek && fr.oracle_clean_features?.[modality]
          ? fr.oracle_clean_features[modality][channelIdx]
          : null;
      return { idx: i, val, sigma, origin, oracleVal };
    });

    if (pts.length === 0) {
      return {
        segments: [] as OriginSegment[],
        oraclePath: "",
        yMin: -1,
        yMax: 1,
        gridLines: [0],
        hasOracleOverlay: false,
        plotPoints: pts,
      };
    }

    let minV = Infinity;
    let maxV = -Infinity;
    for (const p of pts) {
      const band = p.origin === "OBSERVED" ? 0 : 1.645 * p.sigma;
      minV = Math.min(minV, p.val - band);
      maxV = Math.max(maxV, p.val + band);
      if (p.oracleVal !== null && Number.isFinite(p.oracleVal)) {
        minV = Math.min(minV, p.oracleVal);
        maxV = Math.max(maxV, p.oracleVal);
      }
    }

    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
      minV = -1;
      maxV = 1;
    }
    const span = Math.max(maxV - minV, 0.25);
    const pad = span * 0.14;
    const lo = minV - pad;
    const hi = maxV + pad;

    // Split contiguous runs strictly by DataOrigin
    const segs: OriginSegment[] = [];
    let curOrigin: DataOrigin = pts[0].origin;
    let curPts: PlotPoint[] = [pts[0]];
    for (let i = 1; i < pts.length; i++) {
      const p = pts[i];
      if (p.origin === curOrigin) {
        curPts.push(p);
      } else {
        segs.push({ origin: curOrigin, points: curPts });
        // Anchor continuity at boundary without mixing stroke styles
        curOrigin = p.origin;
        curPts = [pts[i - 1], p];
      }
    }
    segs.push({ origin: curOrigin, points: curPts });

    const oracleNonObsPts = pts.filter(
      (p) => p.origin !== "OBSERVED" && p.oracleVal !== null
    );
    const hasOracle = oraclePeek && oracleNonObsPts.length > 0;

    return {
      segments: segs,
      oraclePath: hasOracle ? "ready" : "",
      yMin: lo,
      yMax: hi,
      gridLines: [lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.5, lo + (hi - lo) * 0.75],
      hasOracleOverlay: hasOracle,
      plotPoints: pts,
    };
  }, [frames, modality, channelIdx, oraclePeek, maxSlots]);

  const innerW = VIEW_W - PAD_L - PAD_R;
  const innerH = VIEW_H - PAD_T - PAD_B;
  const denom = Math.max(1, Math.min(maxSlots, Math.max(plotPoints.length, 2)) - 1);

  const toX = (idx: number) => PAD_L + (idx / denom) * innerW;
  const toY = (v: number) => {
    const ratio = (v - yMin) / Math.max(yMax - yMin, 1e-6);
    return PAD_T + innerH * (1 - Math.min(1, Math.max(0, ratio)));
  };

  const formatTick = (v: number) => {
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
  };

  const oracleRuns = useMemo(() => {
    if (!hasOracleOverlay) return [] as Array<{ key: string; points: Array<{ x: number; y: number }> }>;
    const runs: Array<{ key: string; points: Array<{ x: number; y: number }> }> = [];
    let current: Array<{ x: number; y: number }> = [];
    let startIdx = 0;

    for (const p of plotPoints) {
      if (p.origin !== "OBSERVED" && p.oracleVal !== null) {
        if (current.length === 0) startIdx = p.idx;
        current.push({ x: toX(p.idx), y: toY(p.oracleVal) });
      } else if (current.length > 0) {
        runs.push({ key: `oracle-${startIdx}`, points: current });
        current = [];
      }
    }
    if (current.length > 0) {
      runs.push({ key: `oracle-${startIdx}`, points: current });
    }
    return runs;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasOracleOverlay, plotPoints, yMin, yMax]);

  return (
    <div className="relative w-full overflow-hidden rounded-lg border border-white/[0.08] bg-[#09090B]">
      {hasOracleOverlay && (
        <div className="pointer-events-none absolute right-2 top-1.5 z-10 flex items-center gap-1.5 rounded border border-white/[0.12] bg-[#09090B]/95 px-1.5 py-0.5 text-[9px] font-medium tracking-wider text-[#FAFAFA]">
          <span className="inline-block h-[1.5px] w-3 bg-[#FAFAFA]" />
          ORACLE TRUTH
        </div>
      )}

      <svg
        viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
        className="block h-[128px] w-full select-none"
        preserveAspectRatio="none"
      >
        <defs>
          <pattern
            id={amberHatchId}
            width="6"
            height="6"
            patternTransform="rotate(45 0 0)"
            patternUnits="userSpaceOnUse"
          >
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="6"
              stroke="#F59E0B"
              strokeWidth="1.5"
              strokeOpacity="0.42"
            />
          </pattern>
          <pattern
            id={cyanHatchId}
            width="6"
            height="6"
            patternTransform="rotate(45 0 0)"
            patternUnits="userSpaceOnUse"
          >
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="6"
              stroke="#06B6D4"
              strokeWidth="1.5"
              strokeOpacity="0.40"
            />
          </pattern>
        </defs>

        {/* Horizontal Gridlines & Y-axis labels */}
        {gridLines.map((gv, i) => {
          const gy = toY(gv);
          return (
            <g key={i}>
              <line
                x1={PAD_L}
                y1={gy}
                x2={VIEW_W - PAD_R}
                y2={gy}
                stroke="#1C1C21"
                strokeWidth="1"
              />
              <text
                x={PAD_L - 4}
                y={gy + 3}
                textAnchor="end"
                fill="#71717A"
                fontSize="8.5"
                className="font-mono-tabular"
              >
                {formatTick(gv)}
              </text>
            </g>
          );
        })}

        {/* Top/Bottom scale ticks */}
        <text
          x={PAD_L - 4}
          y={PAD_T + 5}
          textAnchor="end"
          fill="#52525B"
          fontSize="8"
          className="font-mono-tabular"
        >
          {formatTick(yMax)}
        </text>
        <text
          x={PAD_L - 4}
          y={VIEW_H - PAD_B + 2}
          textAnchor="end"
          fill="#52525B"
          fontSize="8"
          className="font-mono-tabular"
        >
          {formatTick(yMin)}
        </text>

        {/* Segmented Origin Waveforms + Uncertainty Envelopes */}
        {segments.map((seg, sIdx) => {
          const lineCoords = seg.points
            .map((p) => `${toX(p.idx).toFixed(1)},${toY(p.val).toFixed(1)}`)
            .join(" ");

          if (seg.origin === "OBSERVED") {
            return (
              <g key={`seg-${sIdx}`}>
                {seg.points.length > 1 ? (
                  <polyline
                    fill="none"
                    stroke="#10B981"
                    strokeWidth="2"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    points={lineCoords}
                  />
                ) : (
                  <circle
                    cx={toX(seg.points[0].idx)}
                    cy={toY(seg.points[0].val)}
                    r="2.5"
                    fill="#10B981"
                  />
                )}
              </g>
            );
          }

          const isInferred = seg.origin === "AI_INFERRED";
          const strokeColor = isInferred ? "#F59E0B" : "#06B6D4";
          const dashArray = isInferred ? "6 4" : "3 3";
          const bandFill = isInferred
            ? "rgba(245, 158, 11, 0.14)"
            : "rgba(6, 182, 212, 0.16)";
          const hatchUrl = isInferred
            ? `url(#${amberHatchId})`
            : `url(#${cyanHatchId})`;

          const upper = seg.points.map(
            (p) =>
              `${toX(p.idx).toFixed(1)},${toY(p.val + 1.645 * p.sigma).toFixed(1)}`
          );
          const lower = [...seg.points]
            .reverse()
            .map(
              (p) =>
                `${toX(p.idx).toFixed(1)},${toY(p.val - 1.645 * p.sigma).toFixed(1)}`
            );
          const polyPoints = [...upper, ...lower].join(" ");

          return (
            <g key={`seg-${sIdx}`}>
              {seg.points.length > 1 && (
                <>
                  <polygon points={polyPoints} fill={bandFill} />
                  <polygon points={polyPoints} fill={hatchUrl} />
                </>
              )}
              {seg.points.length > 1 ? (
                <polyline
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth="2"
                  strokeDasharray={dashArray}
                  strokeLinejoin="round"
                  points={lineCoords}
                />
              ) : (
                <circle
                  cx={toX(seg.points[0].idx)}
                  cy={toY(seg.points[0].val)}
                  r="2.5"
                  fill={strokeColor}
                />
              )}
            </g>
          );
        })}

        {/* Oracle Ground Truth White Ghost Trace (inferred & recalibrating segments only) */}
        {oraclePath &&
          oracleRuns.map((run) =>
            run.points.length > 1 ? (
              <polyline
                key={run.key}
                fill="none"
                stroke="#FAFAFA"
                strokeWidth="1.45"
                strokeOpacity="0.90"
                strokeLinejoin="round"
                points={run.points
                  .map((pt) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
                  .join(" ")}
              />
            ) : (
              <circle
                key={run.key}
                cx={run.points[0].x}
                cy={run.points[0].y}
                r="2"
                fill="#FAFAFA"
                fillOpacity="0.90"
              />
            )
          )}

        {/* Waiting placeholder if empty */}
        {plotPoints.length === 0 && (
          <text
            x={VIEW_W / 2 + 12}
            y={VIEW_H / 2 + 3}
            textAnchor="middle"
            fill="#52525B"
            fontSize="10"
            className="font-mono-tabular"
          >
            Awaiting telemetry stream...
          </text>
        )}
      </svg>
    </div>
  );
}
