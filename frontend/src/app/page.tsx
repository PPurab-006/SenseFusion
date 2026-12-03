"use client";

import React, { useState } from "react";
import { BenchmarksView } from "@/components/BenchmarksView";
import { ChaosControlDeck } from "@/components/ChaosControlDeck";
import { ConformalSetPanel } from "@/components/ConformalSetPanel";
import { EventTimeline } from "@/components/EventTimeline";
import { HeaderBar, type CockpitViewTab } from "@/components/HeaderBar";
import { IncidentBriefDrawer } from "@/components/IncidentBriefDrawer";
import { LiveEdgePanel } from "@/components/LiveEdgePanel";
import { ModalityCard } from "@/components/ModalityCard";
import { OperationalGateBanner } from "@/components/OperationalGateBanner";
import { VacuityAttributionPanel } from "@/components/VacuityAttributionPanel";
import { MODALITIES } from "@/lib/types";
import { useLiveEdgeCapture } from "@/lib/useLiveEdgeCapture";
import { useSenseFusionStream } from "@/lib/useSenseFusionStream";

export default function SenseFusionCockpitPage() {
  const [activeTab, setActiveTab] = useState<CockpitViewTab>("cockpit");
  const [briefOpen, setBriefOpen] = useState(false);

  const {
    connected,
    error,
    streamState,
    latestInference,
    historyFrames,
    activeFaults,
    events,
    scenarios,
    togglePlayPause,
    resetStream,
    toggleOraclePeek,
    setScenario,
    setSpeed,
    setMode,
    sendWsMessage,
  } = useSenseFusionStream();

  const isLiveEdge = streamState.mode === "LIVE_EDGE";
  const liveCapture = useLiveEdgeCapture({
    active: isLiveEdge,
    sendWsMessage,
  });

  const handleToggleLiveEdge = async () => {
    setActiveTab("cockpit");
    await setMode(isLiveEdge ? "REPLAY" : "LIVE_EDGE");
  };

  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA]">
      <HeaderBar
        connected={connected}
        streamState={streamState}
        latestInference={latestInference}
        scenarios={scenarios}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onTogglePlayPause={() => void togglePlayPause()}
        onReset={() => void resetStream()}
        onToggleOraclePeek={() => void toggleOraclePeek()}
        onSelectScenario={(sc) => void setScenario(sc)}
        onSelectSpeed={(sp) => void setSpeed(sp)}
        onToggleLiveEdge={() => void handleToggleLiveEdge()}
        onOpenBrief={() => setBriefOpen(true)}
      />

      <main className="mx-auto flex max-w-[1600px] flex-col gap-4 px-4 py-4">
        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 px-3.5 py-2 text-xs text-rose-200">
            Backend connection notice: {error}
          </div>
        )}

        {activeTab === "cockpit" ? (
          <>
            {isLiveEdge && (
              <LiveEdgePanel
                streamState={streamState}
                bindVideoRef={liveCapture.bindVideoRef}
                cameraEnabled={liveCapture.cameraEnabled}
                micEnabled={liveCapture.micEnabled}
                simulateOcclusion={liveCapture.simulateOcclusion}
                hasVideoTrack={liveCapture.hasVideoTrack}
                micLevel={liveCapture.micLevel}
                hardwareNotice={liveCapture.hardwareNotice}
                onSetCameraEnabled={liveCapture.setCameraEnabled}
                onSetMicEnabled={liveCapture.setMicEnabled}
                onSetSimulateOcclusion={liveCapture.setSimulateOcclusion}
                onRecalibrateRoom={liveCapture.recalibrateRoom}
                onReturnToReplay={() => setMode("REPLAY")}
              />
            )}

            {/* Row 1: Operational Gate, Mondrian Conformal Set, & Epistemic Integrity */}
            <OperationalGateBanner latest={latestInference} />

            {/* Row 2: 12-Column Cockpit Split */}
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
              {/* Left 8 Cols: 2x2 Synchronized Modality Waveforms + Chaos Deck */}
              <div className="flex flex-col gap-4 xl:col-span-8">
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {MODALITIES.map((mod) => (
                    <ModalityCard
                      key={mod}
                      modality={mod}
                      latest={latestInference}
                      frames={historyFrames}
                      oraclePeek={streamState.oracle_peek}
                      isLiveEdge={isLiveEdge}
                    />
                  ))}
                </div>

                {!isLiveEdge && (
                  <ChaosControlDeck
                    streamState={streamState}
                    latestInference={latestInference}
                    activeFaults={activeFaults}
                    scenarios={scenarios}
                    onSelectScenario={setScenario}
                    onSwitchMode={setMode}
                  />
                )}
              </div>

              {/* Right 4 Cols: Conformal Set, Vacuity Attribution, & Event Log */}
              <div className="flex flex-col gap-4 xl:col-span-4">
                <ConformalSetPanel latest={latestInference} />
                <VacuityAttributionPanel latest={latestInference} />
                <EventTimeline events={events} />
              </div>
            </div>
          </>
        ) : (
          <BenchmarksView />
        )}
      </main>

      <IncidentBriefDrawer
        open={briefOpen}
        onClose={() => setBriefOpen(false)}
      />
    </div>
  );
}
