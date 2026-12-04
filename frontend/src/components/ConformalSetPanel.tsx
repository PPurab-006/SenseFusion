"use client";

import React from "react";
import { SCENE_CLASSES, type DECFInferenceResult } from "@/lib/types";

interface ConformalSetPanelProps {
  latest: DECFInferenceResult | null;
  classNames?: string[];
}

export function ConformalSetPanel({ latest, classNames }: ConformalSetPanelProps) {
  const activeClasses =
    classNames && classNames.length === SCENE_CLASSES.length
      ? classNames
      : SCENE_CLASSES;
  const probs = latest?.class_probabilities ?? [1, 0, 0, 0, 0];
  const cset = new Set(latest?.conformal_prediction_set ?? [0]);
  const predClass = latest?.predicted_class ?? 0;

  return (
    <section className="flex flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#0C0C0E] p-4 transition-colors hover:border-white/[0.16]">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="heading-tight text-xs font-semibold uppercase tracking-wider text-[#FAFAFA]">
            Dirichlet Probs & Conformal Set
          </h2>
          <p className="text-[10px] text-[#71717A]">
            Classes satisfying 1 - π_k + λ·u ≤ q̂_s
          </p>
        </div>
        <span className="font-mono-tabular rounded border border-white/[0.08] bg-[#121215] px-2 py-0.5 text-[11px] font-semibold text-zinc-200">
          |C(x,s)| = {cset.size}
        </span>
      </div>

      <div className="flex flex-col gap-2">
        {activeClasses.map((clsName, k) => {
          const prob = probs[k] ?? 0;
          const pct = Math.round(prob * 100);
          const inSet = cset.has(k);
          const isPred = k === predClass;

          return (
            <div key={clsName} className="flex flex-col gap-1">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-1.5 truncate">
                  <span
                    className={`font-mono-tabular inline-flex h-4 w-4 shrink-0 items-center justify-center rounded border text-[9px] font-bold ${
                      inSet
                        ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                        : "border-zinc-800 bg-[#09090B] text-zinc-600"
                    }`}
                    title={inSet ? "Included in C(x, s)" : "Excluded from C(x, s)"}
                  >
                    {inSet ? "✓" : "·"}
                  </span>
                  <span
                    className={`truncate font-medium ${
                      isPred
                        ? "text-[#FAFAFA]"
                        : inSet
                          ? "text-amber-200"
                          : "text-zinc-500"
                    }`}
                  >
                    {clsName}
                  </span>
                </div>
                <span className="font-mono-tabular shrink-0 text-zinc-300">
                  {(prob * 100).toFixed(1)}%
                </span>
              </div>

              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#121215]">
                <div
                  className={`h-full transition-all duration-150 ${
                    isPred
                      ? "bg-emerald-500"
                      : inSet
                        ? "bg-amber-500"
                        : "bg-zinc-700"
                  }`}
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
