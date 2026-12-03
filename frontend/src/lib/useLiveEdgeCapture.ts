"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ingestLiveEdge, resetLiveCalibration } from "./api";
import type { LiveEdgeInput } from "./types";

const CAP_W = 80;
const CAP_H = 60;

export interface UseLiveEdgeCaptureOptions {
  active: boolean;
  sendWsMessage: (msg: Record<string, unknown>) => boolean;
}

export interface UseLiveEdgeCaptureResult {
  bindVideoRef: (el: HTMLVideoElement | null) => void;
  cameraEnabled: boolean;
  micEnabled: boolean;
  simulateOcclusion: boolean;
  hasVideoTrack: boolean;
  hasAudioTrack: boolean;
  micLevel: number;
  hardwareNotice: string | null;
  setCameraEnabled: (v: boolean) => void;
  setMicEnabled: (v: boolean) => void;
  setSimulateOcclusion: (v: boolean) => void;
  recalibrateRoom: () => Promise<void>;
}

function extractVisionFromCanvas(
  ctx: CanvasRenderingContext2D,
  video: HTMLVideoElement,
  prevGray: Float32Array | null
): { features: number[]; gray: Float32Array } {
  ctx.drawImage(video, 0, 0, CAP_W, CAP_H);
  const img = ctx.getImageData(0, 0, CAP_W, CAP_H).data;
  const nPix = CAP_W * CAP_H;
  const gray = new Float32Array(nPix);
  const bins = new Float64Array(16);

  let sum = 0;
  for (let i = 0; i < nPix; i++) {
    const o = i * 4;
    const g = 0.299 * img[o] + 0.587 * img[o + 1] + 0.114 * img[o + 2];
    gray[i] = g;
    sum += g;
    const bin = Math.min(15, Math.max(0, Math.floor(g / 16)));
    bins[bin] += 1;
  }

  const lumMean = sum / nPix;
  let sqSum = 0;
  let flowSum = 0;
  for (let i = 0; i < nPix; i++) {
    const d = gray[i] - lumMean;
    sqSum += d * d;
    if (prevGray) {
      flowSum += Math.abs(gray[i] - prevGray[i]);
    }
  }
  const lumStd = Math.sqrt(sqSum / nPix);
  const lumMod = lumStd / Math.max(lumMean, 1.0);
  const opticalFlowMag = prevGray ? flowSum / nPix : 0.0;

  // Sobel-like gradient edge density + center crop loom proxy
  let edgeCount = 0;
  let centerEdgeCount = 0;
  let centerTotal = 0;
  for (let y = 1; y < CAP_H - 1; y++) {
    for (let x = 1; x < CAP_W - 1; x++) {
      const idx = y * CAP_W + x;
      const gx = Math.abs(gray[idx + 1] - gray[idx - 1]);
      const gy = Math.abs(gray[idx + CAP_W] - gray[idx - CAP_W]);
      const isEdge = gx + gy > 28;
      if (isEdge) edgeCount++;
      if (y >= 15 && y < 45 && x >= 20 && x < 60) {
        centerTotal++;
        if (isEdge) centerEdgeCount++;
      }
    }
  }
  const innerPix = (CAP_W - 2) * (CAP_H - 2);
  const edgeDensity = edgeCount / Math.max(1, innerPix);
  const centerEdge = centerEdgeCount / Math.max(1, centerTotal);
  const loomRate = prevGray
    ? (centerEdge / Math.max(edgeDensity, 1e-4)) * (opticalFlowMag / 25.0)
    : 0.0;

  let entropy = 0;
  for (let b = 0; b < 16; b++) {
    if (bins[b] > 0) {
      const p = bins[b] / nPix;
      entropy -= p * Math.log2(p);
    }
  }

  return {
    features: [
      opticalFlowMag,
      edgeDensity,
      lumMean,
      lumMod,
      loomRate,
      entropy,
    ],
    gray,
  };
}

function extractAudioFromAnalyser(
  analyser: AnalyserNode,
  sampleRate: number,
  timeBuf: Float32Array<ArrayBuffer>,
  freqBuf: Uint8Array<ArrayBuffer>
): { features: number[]; level: number } {
  analyser.getFloatTimeDomainData(timeBuf);
  analyser.getByteFrequencyData(freqBuf);

  let sq = 0;
  let zcr = 0;
  for (let i = 0; i < timeBuf.length; i++) {
    sq += timeBuf[i] * timeBuf[i];
    if (i > 0 && timeBuf[i] >= 0 !== timeBuf[i - 1] >= 0) {
      zcr++;
    }
  }
  const rms = Math.sqrt(sq / Math.max(1, timeBuf.length));
  const rmsDb = 20 * Math.log10(Math.max(rms, 1e-5)) + 90;
  const zeroCrossingRate = zcr / Math.max(1, timeBuf.length - 1);

  const nyquist = sampleRate / 2;
  const binHz = nyquist / Math.max(1, freqBuf.length);
  let low = 0;
  let mid = 0;
  let high = 0;
  let totalSpec = 0;
  let weightedHz = 0;

  for (let i = 0; i < freqBuf.length; i++) {
    const val = freqBuf[i] / 255.0;
    const hz = i * binHz;
    totalSpec += val;
    weightedHz += val * hz;
    if (hz < 500) low += val;
    else if (hz < 2500) mid += val;
    else high += val;
  }

  const norm = Math.max(totalSpec, 1e-5);
  const lowBand = low / norm;
  const midSpeech = mid / norm;
  const highSiren = high / norm;
  const centroid = totalSpec > 1e-4 ? weightedHz / norm : 900.0;

  return {
    features: [
      rmsDb,
      lowBand,
      midSpeech,
      highSiren,
      centroid,
      zeroCrossingRate,
    ],
    level: Math.min(1, Math.max(0, rms * 6.0)),
  };
}

export function useLiveEdgeCapture({
  active,
  sendWsMessage,
}: UseLiveEdgeCaptureOptions): UseLiveEdgeCaptureResult {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraEnabled, setCameraEnabled] = useState(true);
  const [micEnabled, setMicEnabled] = useState(true);
  const [simulateOcclusion, setSimulateOcclusion] = useState(false);
  const [hasVideoTrack, setHasVideoTrack] = useState(false);
  const [hasAudioTrack, setHasAudioTrack] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [hardwareNotice, setHardwareNotice] = useState<string | null>(null);

  const bindVideoRef = useCallback((el: HTMLVideoElement | null) => {
    videoRef.current = el;
    if (el && streamRef.current && el.srcObject !== streamRef.current) {
      el.srcObject = streamRef.current;
      void el.play().catch(() => undefined);
    }
  }, []);

  const cameraEnabledRef = useRef(cameraEnabled);
  const micEnabledRef = useRef(micEnabled);
  const simOcclusionRef = useRef(simulateOcclusion);

  useEffect(() => {
    cameraEnabledRef.current = cameraEnabled;
  }, [cameraEnabled]);

  useEffect(() => {
    micEnabledRef.current = micEnabled;
  }, [micEnabled]);

  useEffect(() => {
    simOcclusionRef.current = simulateOcclusion;
  }, [simulateOcclusion]);

  const recalibrateRoom = useCallback(async () => {
    await resetLiveCalibration();
  }, []);

  useEffect(() => {
    if (!active) {
      return;
    }

    let cancelled = false;
    let stream: MediaStream | null = null;
    let audioCtx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let timerId: ReturnType<typeof setInterval> | null = null;
    let prevGray: Float32Array | null = null;
    let tick = 0;

    const canvas = document.createElement("canvas");
    canvas.width = CAP_W;
    canvas.height = CAP_H;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    let timeBuf: Float32Array<ArrayBuffer> | null = null;
    let freqBuf: Uint8Array<ArrayBuffer> | null = null;

    const cleanup = () => {
      if (timerId) {
        clearInterval(timerId);
        timerId = null;
      }
      if (stream) {
        for (const tr of stream.getTracks()) {
          tr.stop();
        }
        stream = null;
      }
      streamRef.current = null;
      if (audioCtx) {
        void audioCtx.close().catch(() => undefined);
        audioCtx = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    };

    const startHardware = async () => {
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        setHardwareNotice(
          "Browser mediaDevices unavailable — streaming synthetic room baseline (use Sim Occlusion or Mute toggles)."
        );
      } else {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 160, height: 120, frameRate: 15 },
            audio: true,
          });
        } catch {
          // Graceful degradation: try video-only if mic denied/missing
          try {
            stream = await navigator.mediaDevices.getUserMedia({
              video: { width: 160, height: 120, frameRate: 15 },
              audio: false,
            });
            setHardwareNotice("Microphone unavailable; using synthetic room audio baseline.");
          } catch {
            setHardwareNotice(
              "Camera/mic permission denied or absent — running synthetic room baseline (toggle Sim Occlusion / Mute to test)."
            );
          }
        }
      }

      if (cancelled) {
        cleanup();
        return;
      }

      streamRef.current = stream;
      const vTracks = stream?.getVideoTracks() ?? [];
      const aTracks = stream?.getAudioTracks() ?? [];
      setHasVideoTrack(vTracks.length > 0);
      setHasAudioTrack(aTracks.length > 0);

      if (vTracks.length > 0 && videoRef.current && stream) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }

      if (aTracks.length > 0 && stream) {
        try {
          const AudioCtx =
            window.AudioContext ||
            (window as unknown as { webkitAudioContext: typeof AudioContext })
              .webkitAudioContext;
          audioCtx = new AudioCtx();
          const src = audioCtx.createMediaStreamSource(stream);
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 512;
          src.connect(analyser);
          timeBuf = new Float32Array(analyser.fftSize);
          freqBuf = new Uint8Array(analyser.frequencyBinCount);
        } catch {
          analyser = null;
        }
      }

      timerId = setInterval(() => {
        if (cancelled) return;
        tick += 1;

        let visionPayload: number[] | null = null;
        const camOn = cameraEnabledRef.current;
        const occOn = simOcclusionRef.current;

        if (!camOn) {
          visionPayload = null;
        } else if (occOn) {
          visionPayload = [0.04, 0.008, 2.0, 0.015, 0.0, 0.35];
        } else if (
          vTracks.length > 0 &&
          videoRef.current &&
          ctx &&
          videoRef.current.readyState >= 2
        ) {
          const res = extractVisionFromCanvas(ctx, videoRef.current, prevGray);
          visionPayload = res.features;
          prevGray = res.gray;
        } else {
          // Nominal room fallback when running headless without physical webcam
          const jitter = Math.sin(tick * 0.25) * 0.12;
          visionPayload = [1.5 + jitter, 0.14, 122.0 + jitter * 4, 0.22, 0.05, 4.1];
        }

        let audioPayload: number[] | null = null;
        if (!micEnabledRef.current) {
          audioPayload = null;
          setMicLevel(0);
        } else if (analyser && audioCtx && timeBuf && freqBuf) {
          const res = extractAudioFromAnalyser(
            analyser,
            audioCtx.sampleRate,
            timeBuf,
            freqBuf
          );
          audioPayload = res.features;
          setMicLevel(res.level);
        } else {
          const jitter = Math.cos(tick * 0.2) * 0.4;
          audioPayload = [52.0 + jitter, 0.30, 0.35, 0.10, 950.0, 0.12];
          setMicLevel(0.18 + Math.abs(jitter) * 0.15);
        }

        const payload: LiveEdgeInput = {
          vision: visionPayload,
          audio: audioPayload,
          camera_occluded_hint: occOn,
          timestamp_ms: Date.now(),
        };

        const sent = sendWsMessage({ type: "live_input", payload });
        if (!sent) {
          void ingestLiveEdge(payload).catch(() => undefined);
        }
      }, 100);
    };

    void startHardware();

    return () => {
      cancelled = true;
      cleanup();
    };
  }, [active, sendWsMessage]);

  return {
    bindVideoRef,
    cameraEnabled,
    micEnabled,
    simulateOcclusion,
    hasVideoTrack: active && hasVideoTrack,
    hasAudioTrack: active && hasAudioTrack,
    micLevel: active ? micLevel : 0,
    hardwareNotice: active ? hardwareNotice : null,
    setCameraEnabled,
    setMicEnabled,
    setSimulateOcclusion,
    recalibrateRoom,
  };
}
