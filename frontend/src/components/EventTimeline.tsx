"use client";

import React from "react";
import type { EventSeverity, SystemEvent } from "@/lib/types";

interface EventTimelineProps {
  events: SystemEvent[];
}

const SEVERITY_DOT: Record<EventSeverity, string> = {
  INFO: "bg-cyan-400",
  WARNING: "bg-amber-400",
  CRITICAL: "bg-rose-500",
  SUCCESS: "bg-emerald-400",
};

export function EventTimeline({ events }: EventTimelineProps) {
  const reversed = [...events].reverse();

  return (
    <section className="flex flex-col gap-2.5 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
      <div className="flex items-center justify-between">
        <h2 className="heading-tight text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
          System Event Timeline
        </h2>
        <span className="font-mono-tabular text-[10px] text-[#71717A]">
          {events.length} events
        </span>
      </div>

      <div className="flex max-h-[240px] flex-col gap-1.5 overflow-y-auto pr-1">
        {reversed.length === 0 ? (
          <div className="rounded-md border border-dashed border-white/[0.08] px-3 py-4 text-center text-[11px] text-[#71717A]">
            No fault or gate transitions yet.
          </div>
        ) : (
          reversed.map((ev) => (
            <div
              key={ev.id}
              className="flex items-start gap-2 rounded-md border border-white/[0.06] bg-[#121215] px-2.5 py-1.5 text-[11px]"
            >
              <span
                className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${
                  SEVERITY_DOT[ev.severity] ?? "bg-zinc-400"
                }`}
              />
              <div className="min-w-0 flex-1">
                <div className="font-mono-tabular flex items-center justify-between gap-2 text-[10px] text-zinc-500">
                  <span>
                    STEP {ev.step}
                    {ev.modality ? ` · ${ev.modality.toUpperCase()}` : ""}
                  </span>
                  <span>{ev.category}</span>
                </div>
                <p className="text-zinc-200">{ev.message}</p>
              </div>
            </div>
          ))
        )}
      </div>
    </section>
  );
}
