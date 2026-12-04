"use client";

import React, { useRef, useState } from "react";
import { BenchmarksView } from "@/components/BenchmarksView";
import { ChaosControlDeck } from "@/components/ChaosControlDeck";
import { ConformalSetPanel } from "@/components/ConformalSetPanel";
import { HeaderBar, type CockpitViewTab } from "@/components/HeaderBar";
import { IncidentBriefDrawer } from "@/components/IncidentBriefDrawer";
import { LiveEdgePanel } from "@/components/LiveEdgePanel";
import { ModalityCard } from "@/components/ModalityCard";
import { OperationalGateBanner } from "@/components/OperationalGateBanner";
import { SidebarNav } from "@/components/SidebarNav";
import { VacuityAttributionPanel } from "@/components/VacuityAttributionPanel";
import { EventTimeline } from "@/components/EventTimeline";
import { MODALITIES } from "@/lib/types";
import { useLiveEdgeCapture } from "@/lib/useLiveEdgeCapture";
import { useSenseFusionStream } from "@/lib/useSenseFusionStream";

export default function SenseFusionCockpitPage() {
  const [activeTab, setActiveTab] = useState<CockpitViewTab>("cockpit");
  const [briefOpen, setBriefOpen] = useState(false);
  const [domainNotice, setDomainNotice] = useState<string | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const chaosDeckRef = useRef<HTMLDivElement | null>(null);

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
  const isGazeboSource = streamState.active_source === "gazebo_x500";
  const liveCapture = useLiveEdgeCapture({
    active: isLiveEdge && !isGazeboSource,
    sendWsMessage,
  });

  const handleSelectOverview = async () => {
    setActiveTab("cockpit");
    if (isLiveEdge) {
      await setMode("REPLAY");
    }
  };

  const handleSelectLiveEdge = async () => {
    setActiveTab("cockpit");
    if (!isLiveEdge) {
      await setMode("LIVE_EDGE");
    }
  };

  const handleToggleLiveEdge = async () => {
    setActiveTab("cockpit");
    await setMode(isLiveEdge ? "REPLAY" : "LIVE_EDGE");
  };

  const handleFocusChaosLab = async () => {
    setActiveTab("cockpit");
    if (isLiveEdge && !isGazeboSource) {
      await setMode("REPLAY");
    }
    requestAnimationFrame(() => {
      chaosDeckRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    });
  };

  return (
    <div className="flex min-h-screen bg-[#000000] text-[#FAFAFA]">
      <SidebarNav
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((v) => !v)}
        activeTab={activeTab}
        isLiveEdge={isLiveEdge}
        connected={connected}
        streamState={streamState}
        latestInference={latestInference}
        onSelectOverview={() => void handleSelectOverview()}
        onSelectLiveEdge={() => void handleSelectLiveEdge()}
        onSelectBenchmarks={() => setActiveTab("benchmarks")}
        onFocusChaosLab={() => void handleFocusChaosLab()}
        onOpenBrief={() => setBriefOpen(true)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <HeaderBar
          connected={connected}
          streamState={streamState}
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
          onDomainNotice={setDomainNotice}
        />

        {(domainNotice ||
          (streamState.active_model_domain === "DRONE_GAZEBO" &&
            streamState.gazebo_connected === false)) && (
          <div
            role="status"
            data-testid="gazebo-status-banner"
            className="flex items-center justify-between gap-3 border-b border-amber-500/35 bg-amber-500/10 px-4 py-2 text-xs text-amber-200"
          >
            <span className="font-mono-tabular">
              {domainNotice ??
                "Gazebo instance killed. To audit drone, please restart the Gazebo instance (./sim/gazebo_bridge/run_gazebo_demo.sh) or switch back to STREET_HAZARD."}
            </span>
            {domainNotice && (
              <button
                type="button"
                onClick={() => setDomainNotice(null)}
                className="rounded px-2 py-0.5 text-[11px] font-semibold text-amber-300 hover:bg-amber-500/20"
              >
                Dismiss
              </button>
            )}
          </div>
        )}

        <main className="mx-auto flex w-full max-w-[1520px] flex-1 flex-col gap-4 px-4 py-4 md:px-6 md:py-5">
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
              <OperationalGateBanner
                latest={latestInference}
                classNames={streamState.class_names}
                coverageFloorPct={streamState.coverage_floor_pct}
                coverageNominalPct={streamState.coverage_nominal_pct}
              />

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
                        modalityOrigin={streamState.modality_origins?.[mod]}
                      />
                    ))}
                  </div>

                  {(!isLiveEdge || isGazeboSource) && (
                    <div ref={chaosDeckRef} id="chaos-control-deck">
                      <ChaosControlDeck
                        streamState={streamState}
                        latestInference={latestInference}
                        activeFaults={activeFaults}
                        scenarios={scenarios}
                        onSelectScenario={setScenario}
                        onSwitchMode={setMode}
                      />
                    </div>
                  )}
                </div>

                {/* Right 4 Cols: Conformal Set, Vacuity Attribution, & Event Log */}
                <div className="flex flex-col gap-4 xl:col-span-4">
                  <ConformalSetPanel
                    latest={latestInference}
                    classNames={streamState.class_names}
                  />
                  <VacuityAttributionPanel latest={latestInference} />
                  <EventTimeline events={events} />
                </div>
              </div>
            </>
          ) : (
            <BenchmarksView />
          )}
        </main>
      </div>

      <IncidentBriefDrawer
        open={briefOpen}
        onClose={() => setBriefOpen(false)}
      />
    </div>
  );
}
