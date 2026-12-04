"use client";

import React, { useEffect, useMemo, useState } from "react";
import { fetchBenchmarks, fetchLlmTelemetry } from "@/lib/api";
import {
  MODALITIES,
  MODALITY_META,
  type BenchmarkResults,
  type LlmTokenTelemetry,
  type SubsetBenchmarkRow,
} from "@/lib/types";

type SortKey = "sensors" | "decf_cov" | "decf_acc" | "vacuity";

const SUBSET_LABELS: Record<string, string> = {
  "1111": "V+A+I+P",
  "1110": "V+A+I",
  "1101": "V+A+P",
  "1011": "V+I+P",
  "0111": "A+I+P",
  "1100": "V+A",
  "1010": "V+I",
  "1001": "V+P",
  "0110": "A+I",
  "0101": "A+P",
  "0011": "I+P",
  "1000": "V",
  "0100": "A",
  "0010": "I",
  "0001": "P",
};

export function BenchmarksView() {
  const [benchmarks, setBenchmarks] = useState<BenchmarkResults | null>(null);
  const [llmTelem, setLlmTelem] = useState<LlmTokenTelemetry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string>("1111");
  const [sortBy, setSortBy] = useState<SortKey>("sensors");

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [b, t] = await Promise.all([
          fetchBenchmarks(),
          fetchLlmTelemetry(),
        ]);
        if (!active) return;
        setBenchmarks(b);
        setLlmTelem(t);
        setError(null);
      } catch (err) {
        if (!active) return;
        setError(
          err instanceof Error ? err.message : "Failed to load benchmarks"
        );
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const subsetEntries = useMemo(() => {
    if (!benchmarks) return [] as Array<[string, SubsetBenchmarkRow]>;
    const entries = Object.entries(benchmarks.ablation.per_subset);
    entries.sort(([ka, a], [kb, b]) => {
      if (sortBy === "decf_cov") return a.decf_coverage - b.decf_coverage;
      if (sortBy === "decf_acc") return b.decf_accuracy - a.decf_accuracy;
      if (sortBy === "vacuity") return b.mean_vacuity - a.mean_vacuity;
      if (b.active_sensors !== a.active_sensors) {
        return b.active_sensors - a.active_sensors;
      }
      return kb.localeCompare(ka);
    });
    return entries;
  }, [benchmarks, sortBy]);

  const testSampleTotal = useMemo(() => {
    if (!benchmarks) return 1500;
    const testSplit = benchmarks.split_counts?.test;
    if (testSplit) {
      return Object.values(testSplit).reduce((acc, v) => acc + v, 0);
    }
    return benchmarks.domain === "DRONE_GAZEBO" ? 660 : 1500;
  }, [benchmarks]);

  if (error) {
    return (
      <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 p-6 text-xs text-rose-200">
        Unable to load benchmark artifacts: {error}
      </div>
    );
  }

  if (!benchmarks) {
    return (
      <div className="rounded-lg border border-[#27272A] bg-[#111114] p-8 text-center text-xs text-zinc-400">
        Loading 15-subset ablation & hardware telemetry...
      </div>
    );
  }

  const { summary, reconstruction } = benchmarks.ablation;
  const { recalibration, latency, training_telemetry } = benchmarks;
  const marginalWorst = Math.min(
    ...Object.values(benchmarks.ablation.per_subset).map(
      (r) => r.marginal_cp_coverage
    )
  );
  const inspectedRow =
    benchmarks.ablation.per_subset[hoveredKey] ??
    Object.values(benchmarks.ablation.per_subset)[0];

  // Ordered keys for SVG bar chart (4 -> 3 -> 2 -> 1)
  const chartEntries = Object.entries(benchmarks.ablation.per_subset).sort(
    ([ka, a], [kb, b]) =>
      b.active_sensors !== a.active_sensors
        ? b.active_sensors - a.active_sensors
        : kb.localeCompare(ka)
  );

  const chartW = 860;
  const chartH = 210;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;
  const minY = 0.7;
  const maxY = 1.0;
  const toY = (v: number) => {
    const r = (v - minY) / (maxY - minY);
    return padT + plotH * (1 - Math.min(1, Math.max(0, r)));
  };

  return (
    <div className="flex flex-col gap-4">
      {/* Top 5 KPI Cards */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Partial-Modality Accuracy
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono-tabular text-2xl font-bold text-emerald-400">
              {(summary.decf_mean_partial_accuracy * 100).toFixed(1)}%
            </span>
            <span className="font-mono-tabular rounded border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
              +{summary.partial_accuracy_gain_pp.toFixed(1)} pp
            </span>
          </div>
          <p className="font-mono-tabular mt-1 text-[11px] text-zinc-400">
            vs Naive {(summary.naive_mean_partial_accuracy * 100).toFixed(1)}%
            {summary.moddrop_mlp_partial_accuracy !== undefined && (
              <>
                {" "}
                · ModDrop {(summary.moddrop_mlp_partial_accuracy * 100).toFixed(1)}% (uncalibrated)
              </>
            )}
          </p>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            15-Subset Coverage Floor
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono-tabular text-2xl font-bold text-[#FAFAFA]">
              {(summary.min_subset_coverage * 100).toFixed(1)}%
            </span>
            <span className="font-mono-tabular text-[11px] text-emerald-400">
              mean {(summary.marginal_15subset_coverage * 100).toFixed(1)}%
            </span>
          </div>
          <p className="font-mono-tabular mt-1 text-[11px] text-zinc-400">
            90% nominal target · Split-CP worst:{" "}
            <span className="text-rose-400">{(marginalWorst * 100).toFixed(1)}%</span>
          </p>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Cross-Modal Recon RMSE
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono-tabular text-2xl font-bold text-amber-300">
              {reconstruction.mean_decf_rmse.toFixed(3)}
            </span>
            <span className="font-mono-tabular rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
              -{reconstruction.overall_rmse_reduction_pct.toFixed(1)}%
            </span>
          </div>
          <p className="font-mono-tabular mt-1 text-[11px] text-zinc-400">
            90% Interval Cov:{" "}
            {(reconstruction.overall_interval_90_coverage * 100).toFixed(1)}% · r=
            {reconstruction.overall_error_sigma_pearson_r.toFixed(2)}
          </p>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Recalibration Handshake
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono-tabular text-2xl font-bold text-cyan-300">
              -{recalibration.post_recovery_bias_reduction_pct.toFixed(1)}%
            </span>
            <span className="text-[10px] text-zinc-400">bias err</span>
          </div>
          <p className="font-mono-tabular mt-1 text-[11px] text-zinc-400">
            Snap-back step jump cut: -{recalibration.step_jump_reduction_pct.toFixed(1)}%
          </p>
        </div>

        <div className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
            Runtime & Footprint
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono-tabular text-2xl font-bold text-[#FAFAFA]">
              {latency.p95_latency_ms.toFixed(2)} ms
            </span>
            <span className="font-mono-tabular rounded border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
              0 LLM tok/frame
            </span>
          </div>
          <p className="font-mono-tabular mt-1 text-[11px] text-zinc-400">
            {(training_telemetry.param_count / 1000).toFixed(1)}K params ·{" "}
            {training_telemetry.peak_memory_mb.toFixed(1)} MB VRAM
          </p>
        </div>
      </section>

      {/* Interactive 15-Subset Coverage Chart + Hover Inspector */}
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16] xl:col-span-9">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
                15-Subset Mondrian Conformal Coverage vs. Marginal Split-CP
              </h2>
              <p className="text-[11px] text-zinc-400">
                Empirical test coverage (N={testSampleTotal.toLocaleString()}) across every non-empty modality combination · 90% nominal target ({(summary.min_subset_coverage * 100).toFixed(1)}% empirical floor · {benchmarks.domain ?? "STREET_HAZARD"})
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="flex items-center gap-1.5 text-emerald-300">
                <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" />
                DECF Mondrian
              </span>
              <span className="flex items-center gap-1.5 text-zinc-400">
                <span className="h-2.5 w-2.5 rounded-sm bg-zinc-600" />
                Marginal Split-CP
              </span>
              <span className="flex items-center gap-1.5 text-rose-400">
                <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" />
                Under-covering (&lt;85%)
              </span>
            </div>
          </div>

          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full select-none"
          >
            {[0.75, 0.8, 0.85, 0.9, 0.95, 1.0].map((gv) => {
              const y = toY(gv);
              const isTarget = Math.abs(gv - 0.9) < 1e-4;
              const isFloor = Math.abs(gv - 0.85) < 1e-4;
              return (
                <g key={gv}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={chartW - padR}
                    y2={y}
                    stroke={
                      isTarget ? "#FAFAFA" : isFloor ? "#F43F5E" : "#1C1C21"
                    }
                    strokeWidth={isTarget || isFloor ? "1" : "1"}
                    strokeDasharray={isTarget ? "4 3" : isFloor ? "2 3" : undefined}
                    strokeOpacity={isTarget ? 0.65 : isFloor ? 0.55 : 1}
                  />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    fill={isTarget ? "#FAFAFA" : isFloor ? "#FB7185" : "#71717A"}
                    fontSize="9"
                    className="font-mono-tabular"
                  >
                    {(gv * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}

            {chartEntries.map(([key, row], idx) => {
              const slotW = plotW / chartEntries.length;
              const cx = padL + idx * slotW + slotW / 2;
              const barW = Math.min(16, slotW * 0.34);
              const yDecf = toY(row.decf_coverage);
              const yMarg = toY(row.marginal_cp_coverage);
              const baseY = toY(minY);
              const isHovered = hoveredKey === key;
              const margUnder = row.marginal_cp_coverage < 0.85;

              return (
                <g
                  key={key}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredKey(key)}
                >
                  {isHovered && (
                    <rect
                      x={padL + idx * slotW + 2}
                      y={padT}
                      width={slotW - 4}
                      height={plotH}
                      fill="#18181B"
                      rx="3"
                    />
                  )}
                  <rect
                    x={cx - barW - 1}
                    y={yDecf}
                    width={barW}
                    height={Math.max(1, baseY - yDecf)}
                    fill="#10B981"
                    rx="1.5"
                  />
                  <rect
                    x={cx + 1}
                    y={yMarg}
                    width={barW}
                    height={Math.max(1, baseY - yMarg)}
                    fill={margUnder ? "#F43F5E" : "#52525B"}
                    rx="1.5"
                  />
                  <text
                    x={cx}
                    y={chartH - 12}
                    textAnchor="middle"
                    fill={isHovered ? "#FAFAFA" : "#A1A1AA"}
                    fontSize="8.5"
                    className="font-mono-tabular"
                  >
                    {SUBSET_LABELS[key] ?? key}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Inline Subset Inspector */}
        <div className="flex flex-col justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16] xl:col-span-3">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              Subset Inspector
            </div>
            <div className="mt-1 flex items-center justify-between">
              <span className="font-mono-tabular text-lg font-bold text-[#FAFAFA]">
                {SUBSET_LABELS[hoveredKey] ?? hoveredKey}
              </span>
              <span className="font-mono-tabular rounded border border-[#27272A] bg-[#18181B] px-1.5 py-0.5 text-[10px] text-zinc-300">
                mask={hoveredKey}
              </span>
            </div>

            <div className="mt-3 flex flex-col gap-2 border-t border-[#27272A] pt-3 text-xs">
              <div className="font-mono-tabular flex justify-between">
                <span className="text-zinc-400">Active Sensors</span>
                <span className="text-[#FAFAFA]">{inspectedRow.active_sensors} / 4</span>
              </div>
              <div className="font-mono-tabular flex justify-between">
                <span className="text-zinc-400">DECF Coverage</span>
                <span className="font-semibold text-emerald-400">
                  {(inspectedRow.decf_coverage * 100).toFixed(2)}%
                </span>
              </div>
              <div className="font-mono-tabular flex justify-between">
                <span className="text-zinc-400">Marginal CP Cov</span>
                <span
                  className={
                    inspectedRow.marginal_cp_coverage < 0.85
                      ? "font-semibold text-rose-400"
                      : "text-zinc-200"
                  }
                >
                  {(inspectedRow.marginal_cp_coverage * 100).toFixed(2)}%
                </span>
              </div>
              <div className="font-mono-tabular flex justify-between">
                <span className="text-zinc-400">DECF Set Size</span>
                <span className="text-[#FAFAFA]">
                  {inspectedRow.decf_avg_set_size.toFixed(3)}
                </span>
              </div>
              <div className="font-mono-tabular flex justify-between">
                <span className="text-zinc-400">DECF vs Naive Acc</span>
                <span className="text-emerald-300">
                  {(inspectedRow.decf_accuracy * 100).toFixed(1)}% vs{" "}
                  {(inspectedRow.naive_accuracy * 100).toFixed(1)}%
                </span>
              </div>
              {inspectedRow.moddrop_mlp_accuracy !== undefined && (
                <div className="font-mono-tabular flex justify-between">
                  <span className="text-zinc-400">ModDrop MLP Acc</span>
                  <span className="text-zinc-200">
                    {(inspectedRow.moddrop_mlp_accuracy * 100).toFixed(1)}%{" "}
                    <span className="text-zinc-500">(no CP/recon)</span>
                  </span>
                </div>
              )}
              <div className="font-mono-tabular flex justify-between">
                <span className="text-zinc-400">Mean Vacuity u</span>
                <span className="text-amber-300">
                  {inspectedRow.mean_vacuity.toFixed(4)}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded border border-[#27272A] bg-[#09090B] p-2.5 text-[11px] text-zinc-400">
            Vacuity scales monotonically as sensors drop:{" "}
            <span className="font-mono-tabular text-zinc-200">
              {summary.vacuity_by_sensor_count["4"].toFixed(3)} →{" "}
              {summary.vacuity_by_sensor_count["3"].toFixed(3)} →{" "}
              {summary.vacuity_by_sensor_count["2"].toFixed(3)} →{" "}
              {summary.vacuity_by_sensor_count["1"].toFixed(3)}
            </span>
          </div>
        </div>
      </section>

      {/* 15-Subset Breakdown Table */}
      <section className="rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
            Full 15-Subset Ablation Matrix
          </h2>
          <div className="flex items-center gap-1.5 text-[11px]">
            <span className="text-zinc-500">Sort:</span>
            {(
              [
                ["sensors", "Sensors"],
                ["decf_cov", "DECF Cov"],
                ["decf_acc", "DECF Acc"],
                ["vacuity", "Vacuity"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setSortBy(k)}
                className={`rounded border px-2 py-0.5 text-[11px] ${
                  sortBy === k
                    ? "border-zinc-500 bg-[#18181B] text-[#FAFAFA]"
                    : "border-[#27272A] bg-[#09090B] text-zinc-400"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="font-mono-tabular w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#27272A] text-[10px] uppercase tracking-wider text-zinc-500">
                <th className="py-2 pr-3">Subset</th>
                <th className="py-2 pr-3">Active (V·A·I·P)</th>
                <th className="py-2 pr-3">Sensors</th>
                <th className="py-2 pr-3">DECF Acc</th>
                <th className="py-2 pr-3">ModDrop MLP</th>
                <th className="py-2 pr-3">Naive Acc</th>
                <th className="py-2 pr-3">DECF Cov</th>
                <th className="py-2 pr-3">Marginal Cov</th>
                <th className="py-2 pr-3">Avg |C|</th>
                <th className="py-2">Mean Vacuity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#27272A]/60">
              {subsetEntries.map(([key, row]) => (
                <tr
                  key={key}
                  onMouseEnter={() => setHoveredKey(key)}
                  className={`transition-colors ${
                    hoveredKey === key ? "bg-[#18181B]" : "hover:bg-[#18181B]/60"
                  }`}
                >
                  <td className="py-1.5 pr-3 font-semibold text-zinc-200">
                    {SUBSET_LABELS[key] ?? key}
                  </td>
                  <td className="py-1.5 pr-3">
                    <div className="flex items-center gap-1">
                      {row.mask.map((bit, idx) => (
                        <span
                          key={idx}
                          className={`inline-block h-2 w-2 rounded-full ${
                            bit === 1 ? "bg-emerald-400" : "bg-zinc-700"
                          }`}
                        />
                      ))}
                    </div>
                  </td>
                  <td className="py-1.5 pr-3 text-zinc-300">{row.active_sensors}</td>
                  <td className="py-1.5 pr-3 text-emerald-300">
                    {(row.decf_accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-1.5 pr-3 text-zinc-200">
                    {row.moddrop_mlp_accuracy !== undefined
                      ? `${(row.moddrop_mlp_accuracy * 100).toFixed(1)}%`
                      : "—"}
                  </td>
                  <td className="py-1.5 pr-3 text-zinc-400">
                    {(row.naive_accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-1.5 pr-3 font-semibold text-emerald-400">
                    {(row.decf_coverage * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`py-1.5 pr-3 ${
                      row.marginal_cp_coverage < 0.85
                        ? "font-semibold text-rose-400"
                        : "text-zinc-300"
                    }`}
                  >
                    {(row.marginal_cp_coverage * 100).toFixed(1)}%
                  </td>
                  <td className="py-1.5 pr-3 text-zinc-300">
                    {row.decf_avg_set_size.toFixed(2)}
                  </td>
                  <td className="py-1.5 text-amber-300">
                    {row.mean_vacuity.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Hardware, Per-Modality Reconstruction, & 3-Scenario LLM Token Telemetry */}
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16] xl:col-span-5">
          <h2 className="heading-tight text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
            Training Hardware & Cross-Modal Reconstruction
          </h2>
          <div className="font-mono-tabular grid grid-cols-2 gap-2 rounded-lg border border-white/[0.06] bg-[#121215] p-3 text-[11px]">
            <div>
              <span className="text-zinc-500">DEVICE</span>
              <div className="text-zinc-200">{training_telemetry.gpu_name}</div>
            </div>
            <div>
              <span className="text-zinc-500">STACK</span>
              <div className="text-zinc-200">PyTorch {training_telemetry.pytorch_version}</div>
            </div>
            <div>
              <span className="text-zinc-500">TRAIN TIME</span>
              <div className="text-zinc-200">{training_telemetry.training_time_sec}s ({training_telemetry.epochs} ep)</div>
            </div>
            <div>
              <span className="text-zinc-500">PEAK MEMORY</span>
              <div className="text-zinc-200">{training_telemetry.peak_memory_mb} MB</div>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="font-mono-tabular w-full text-left text-[11px]">
              <thead>
                <tr className="border-b border-[#27272A] text-[10px] text-zinc-500">
                  <th className="py-1.5">Dropped Modality</th>
                  <th className="py-1.5">DECF RMSE</th>
                  <th className="py-1.5">Zero RMSE</th>
                  <th className="py-1.5">Cut</th>
                  <th className="py-1.5">90% Cov</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#27272A]/60">
                {MODALITIES.map((mod) => {
                  const rm = reconstruction.per_modality[mod];
                  return (
                    <tr key={mod}>
                      <td className="py-1.5 text-zinc-200">{MODALITY_META[mod].shortLabel}</td>
                      <td className="py-1.5 text-amber-300">{rm.decf_rmse.toFixed(4)}</td>
                      <td className="py-1.5 text-zinc-400">{rm.zero_impute_rmse.toFixed(4)}</td>
                      <td className="py-1.5 text-emerald-400">-{rm.rmse_reduction_pct.toFixed(1)}%</td>
                      <td className="py-1.5 text-zinc-200">{(rm.interval_90_coverage * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="flex flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16] xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
                SNH&apos;26 LLM Narrator Token & Latency Telemetry
              </h2>
              <p className="text-[11px] text-zinc-400">
                {llmTelem?.architecture_note ??
                  "Real-time 10 Hz DECF perception uses 0 LLM tokens/frame."}
              </p>
            </div>
            <span className="font-mono-tabular rounded border border-[#27272A] bg-[#18181B] px-2 py-0.5 text-[10px] text-zinc-300">
              mode: {llmTelem?.execution_mode ?? "loading"}
            </span>
          </div>

          {llmTelem && (
            <div className="overflow-x-auto">
              <table className="font-mono-tabular w-full text-left text-[11px]">
                <thead>
                  <tr className="border-b border-[#27272A] text-[10px] text-zinc-500">
                    <th className="py-1.5 pr-3">Scenario</th>
                    <th className="py-1.5 pr-3">Gate</th>
                    <th className="py-1.5 pr-3">Prompt Tok</th>
                    <th className="py-1.5 pr-3">Output Tok</th>
                    <th className="py-1.5 pr-3">Total Tok</th>
                    <th className="py-1.5">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#27272A]/60">
                  {llmTelem.scenarios.map((sc) => (
                    <tr key={sc.scenario_label}>
                      <td className="py-2 pr-3 font-semibold text-zinc-200">
                        {sc.scenario_label}
                      </td>
                      <td className="py-2 pr-3 text-amber-300">{sc.active_gate}</td>
                      <td className="py-2 pr-3 text-zinc-300">{sc.telemetry.prompt_tokens}</td>
                      <td className="py-2 pr-3 text-zinc-300">{sc.telemetry.output_tokens}</td>
                      <td className="py-2 pr-3 font-semibold text-[#FAFAFA]">
                        {sc.telemetry.total_tokens}
                      </td>
                      <td className="py-2 text-emerald-400">
                        {sc.telemetry.latency_ms.toFixed(2)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
