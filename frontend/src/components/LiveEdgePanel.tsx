"use client";

import React from "react";
import type { StreamState } from "@/lib/types";
import type { UseLiveEdgeCaptureResult } from "@/lib/useLiveEdgeCapture";

interface LiveEdgePanelProps {
  streamState: StreamState;
  capture: UseLiveEdgeCaptureResult;
  onReturnToReplay: () => Promise<void>;
}

export function LiveEdgePanel({
  streamState,
  capture,
  onReturnToReplay,
}: LiveEdgePanelProps) {
  const calPct = Math.round(streamState.live_calibration_progress * 100);
  const frameCountEst = Math.min(
    15,
    Math.round(streamState.live_calibration_progress * 15)
  );

  const videoTag = !capture.cameraEnabled
    ? "MUTED"
    : capture.simulateOcclusion
      ? "OCCLUDED"
      : capture.hasVideoTrack
        ? "WEBCAM LIVE"
        : "SYNTHETIC";

  return (
    <section
      aria-label="Live Edge Webcam and Microphone Bar"
      className="flex flex-col gap-3 rounded-lg border border-cyan-500/40 bg-[#111114] p-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        {/* Left: Video Preview + Mic Meter */}
        <div className="flex items-center gap-3.5">
          <div className="relative h-[90px] w-[120px] shrink-0 overflow-hidden rounded border border-[#27272A] bg-[#09090B]">
            <video
              ref={capture.videoRef}
              muted
              playsInline
              className={`h-full w-full object-cover ${
                !capture.cameraEnabled || capture.simulateOcclusion || !capture.hasVideoTrack
                  ? "opacity-20 grayscale"
                  : ""
              }`}
            />
            <span
              className={`font-mono-tabular absolute left-1.5 top-1.5 rounded border px-1 py-0.5 text-[9px] font-semibold ${
                videoTag === "WEBCAM LIVE"
                  ? "border-emerald-500/50 bg-emerald-950/80 text-emerald-300"
                  : videoTag === "OCCLUDED"
                    ? "border-amber-500/50 bg-amber-950/80 text-amber-300"
                    : "border-zinc-700 bg-zinc-900/90 text-zinc-300"
              }`}
            >
              {videoTag}
            </span>
          </div>

          <div className="flex flex-col gap-2">
            <div>
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
                  Live Edge Hardware Stream (10 Hz)
                </h2>
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-400">
                Cover your laptop webcam with your hand to trigger live{" "}
                <span className="font-semibold text-amber-300">
                  AI-Inferred Vision
                </span>{" "}
                reconstruction, then uncover to watch the 3-Stage Recalibration Handshake.
              </p>
            </div>

            {/* Mic Level & Room Calibration Progress */}
            <div className="flex flex-wrap items-center gap-4 text-[11px]">
              <div className="flex items-center gap-2">
                <span className="font-mono-tabular text-[10px] text-zinc-400">
                  {capture.micEnabled ? "MIC LIVE" : "MIC MUTED"}
                </span>
                <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[#09090B]">
                  <div
                    className={`h-full transition-all duration-100 ${
                      capture.micEnabled ? "bg-emerald-400" : "bg-zinc-700"
                    }`}
                    style={{ width: `${Math.round(capture.micLevel * 100)}%` }}
                  />
                </div>
              </div>

              <div className="flex items-center gap-2">
                {streamState.live_calibrated ? (
                  <span className="font-mono-tabular rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                    ROOM ANCHORED · READY
                  </span>
                ) : (
                  <span className="font-mono-tabular rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium text-cyan-300">
                    Calibrating room baseline: {frameCountEst}/15 frames ({calPct}%)
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => capture.setCameraEnabled(!capture.cameraEnabled)}
            className={`rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              capture.cameraEnabled
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/40 bg-rose-500/10 text-rose-300"
            }`}
          >
            Camera {capture.cameraEnabled ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => capture.setMicEnabled(!capture.micEnabled)}
            className={`rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              capture.micEnabled
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/40 bg-rose-500/10 text-rose-300"
            }`}
          >
            Mic {capture.micEnabled ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => capture.setSimulateOcclusion(!capture.simulateOcclusion)}
            className={`rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              capture.simulateOcclusion
                ? "border-amber-500/60 bg-amber-500/20 text-amber-200"
                : "border-[#27272A] bg-[#18181B] text-zinc-300 hover:border-zinc-500"
            }`}
          >
            {capture.simulateOcclusion ? "Lens Cover Active" : "Sim Occlusion"}
          </button>

          <button
            type="button"
            onClick={() => void capture.recalibrateRoom()}
            className="rounded border border-[#27272A] bg-[#18181B] px-2.5 py-1.5 text-xs font-medium text-zinc-300 hover:border-zinc-500"
          >
            Recalibrate Room
          </button>

          <button
            type="button"
            onClick={() => void onReturnToReplay()}
            className="rounded border border-[#27272A] bg-[#09090B] px-2.5 py-1.5 text-xs font-medium text-zinc-200 hover:border-zinc-500"
          >
            Return to Replay
          </button>
        </div>
      </div>

      {capture.hardwareNotice && (
        <div className="rounded border border-zinc-800 bg-[#09090B] px-2.5 py-1.5 text-[11px] text-zinc-400">
          {capture.hardwareNotice}
        </div>
      )}
    </section>
  );
}
