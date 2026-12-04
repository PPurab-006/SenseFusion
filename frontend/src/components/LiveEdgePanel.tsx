"use client";

import React from "react";
import type { StreamState } from "@/lib/types";

interface LiveEdgePanelProps {
  streamState: StreamState;
  bindVideoRef: (el: HTMLVideoElement | null) => void;
  cameraEnabled: boolean;
  micEnabled: boolean;
  simulateOcclusion: boolean;
  hasVideoTrack: boolean;
  micLevel: number;
  hardwareNotice: string | null;
  onSetCameraEnabled: (v: boolean) => void;
  onSetMicEnabled: (v: boolean) => void;
  onSetSimulateOcclusion: (v: boolean) => void;
  onRecalibrateRoom: () => Promise<void>;
  onReturnToReplay: () => Promise<void>;
}

export function LiveEdgePanel({
  streamState,
  bindVideoRef,
  cameraEnabled,
  micEnabled,
  simulateOcclusion,
  hasVideoTrack,
  micLevel,
  hardwareNotice,
  onSetCameraEnabled,
  onSetMicEnabled,
  onSetSimulateOcclusion,
  onRecalibrateRoom,
  onReturnToReplay,
}: LiveEdgePanelProps) {
  const isGazeboSource = streamState.active_source === "gazebo_x500";
  if (isGazeboSource) {
    return (
      <section
        aria-label="Live Gazebo X500 ROS 2 Telemetry Bar"
        className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-cyan-500/40 bg-[#0C0C0E] p-4"
      >
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
              Gazebo Jetty X500 (ROS 2 Lyrical) · 10 Hz Live Telemetry
            </h2>
          </div>
          <p className="text-[11px] text-zinc-400">
            Streaming live Gazebo camera, IMU, and GPU lidar physics vectors directly from{" "}
            <span className="font-mono-tabular text-cyan-300">bridge_node.py</span>{" "}
            (audio derived via{" "}
            <span className="font-mono-tabular text-zinc-300">SYNTHETIC ROTOR PROXY</span>).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="font-mono-tabular rounded border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[10px] font-semibold text-cyan-300">
            MODEL: {streamState.active_model_domain ?? "DRONE_GAZEBO"}
          </span>
          <button
            type="button"
            onClick={() => void onReturnToReplay()}
            className="rounded border border-white/[0.12] bg-[#121215] px-2.5 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:border-white/[0.20] hover:text-[#FAFAFA]"
          >
            Return to Replay
          </button>
        </div>
      </section>
    );
  }

  const calPct = Math.round(streamState.live_calibration_progress * 100);
  const frameCountEst = Math.min(
    15,
    Math.round(streamState.live_calibration_progress * 15)
  );

  const videoTag = !cameraEnabled
    ? "MUTED"
    : simulateOcclusion
      ? "OCCLUDED"
      : hasVideoTrack
        ? "WEBCAM LIVE"
        : "SYNTHETIC";

  return (
    <section
      aria-label="Live Edge Webcam and Microphone Bar"
      className="flex flex-col gap-3 rounded-xl border border-cyan-500/35 bg-[#0C0C0E] p-4 transition-colors hover:border-cyan-500/50"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        {/* Left: Video Preview + Mic Meter */}
        <div className="flex items-center gap-3.5">
          <div className="relative h-[90px] w-[120px] shrink-0 overflow-hidden rounded-lg border border-white/[0.08] bg-[#09090B]">
            <video
              ref={bindVideoRef}
              muted
              playsInline
              className={`h-full w-full object-cover ${
                !cameraEnabled || simulateOcclusion || !hasVideoTrack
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
                IMU &amp; Proximity run as physics-coupled synthetic companions.
              </p>
            </div>

            {/* Mic Level & Room Calibration Progress */}
            <div className="flex flex-wrap items-center gap-4 text-[11px]">
              <div className="flex items-center gap-2">
                <span className="font-mono-tabular text-[10px] text-zinc-400">
                  {micEnabled ? "MIC LIVE" : "MIC MUTED"}
                </span>
                <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[#121215]">
                  <div
                    className={`h-full transition-all duration-100 ${
                      micEnabled ? "bg-emerald-400" : "bg-zinc-700"
                    }`}
                    style={{ width: `${Math.round(micLevel * 100)}%` }}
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
            onClick={() => onSetCameraEnabled(!cameraEnabled)}
            className={`rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              cameraEnabled
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/40 bg-rose-500/10 text-rose-300"
            }`}
          >
            Camera {cameraEnabled ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => onSetMicEnabled(!micEnabled)}
            className={`rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              micEnabled
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/40 bg-rose-500/10 text-rose-300"
            }`}
          >
            Mic {micEnabled ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => onSetSimulateOcclusion(!simulateOcclusion)}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
              simulateOcclusion
                ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                : "border-white/[0.08] bg-[#121215] text-zinc-300 hover:border-white/[0.16] hover:bg-[#16161A]"
            }`}
          >
            {simulateOcclusion ? "Lens Cover Active" : "Sim Occlusion"}
          </button>

          <button
            type="button"
            onClick={() => void onRecalibrateRoom()}
            className="rounded-md border border-white/[0.08] bg-[#121215] px-2.5 py-1.5 text-xs font-medium text-zinc-300 hover:border-white/[0.16] hover:bg-[#16161A]"
          >
            Recalibrate Room
          </button>

          <button
            type="button"
            onClick={() => void onReturnToReplay()}
            className="rounded-md border border-white/[0.08] bg-[#09090B] px-2.5 py-1.5 text-xs font-medium text-zinc-200 hover:border-white/[0.16] hover:bg-[#16161A]"
          >
            Return to Replay
          </button>
        </div>
      </div>

      {hardwareNotice && (
        <div className="rounded border border-zinc-800 bg-[#09090B] px-2.5 py-1.5 text-[11px] text-zinc-400">
          {hardwareNotice}
        </div>
      )}
    </section>
  );
}
