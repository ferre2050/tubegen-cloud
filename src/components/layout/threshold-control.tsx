"use client";

import * as React from "react";
import { Timer } from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Tooltip } from "@/components/ui/tooltip";
import { useAppStore, DEFAULT_PRESETS } from "@/store/useAppStore";
import { cn } from "@/lib/utils";

/** Adjustable idle threshold — changing it recalculates everything instantly. */
export function ThresholdControl({ compact = false }: { compact?: boolean }) {
  const threshold = useAppStore((s) => s.threshold);
  const setThreshold = useAppStore((s) => s.setThreshold);

  if (compact) {
    return (
      <Tooltip content="Idle threshold — gaps at or above this count as idle">
        <div className="flex items-center gap-2 rounded-md border border-border bg-background px-3 h-10">
          <Timer className="h-4 w-4 text-primary" />
          <span className="text-sm font-medium tabular-nums">{threshold}m</span>
          <div className="w-24">
            <Slider
              aria-label="Idle threshold minutes"
              value={threshold}
              min={0}
              max={30}
              step={1}
              onChange={setThreshold}
            />
          </div>
        </div>
      </Tooltip>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-medium">
          <Timer className="h-4 w-4 text-primary" />
          Idle Threshold
        </div>
        <span className="rounded-md bg-primary/10 px-2 py-0.5 text-sm font-semibold text-primary tabular-nums">
          {threshold} min
        </span>
      </div>
      <Slider aria-label="Idle threshold minutes" value={threshold} min={0} max={30} step={1} onChange={setThreshold} />
      <div className="flex flex-wrap gap-1.5">
        {DEFAULT_PRESETS.map((p) => (
          <button
            key={p.value}
            onClick={() => setThreshold(p.value)}
            className={cn(
              "rounded-full border px-2.5 py-1 text-xs transition-colors",
              threshold === p.value
                ? "border-primary bg-primary/10 text-primary"
                : "border-border text-muted-foreground hover:bg-accent",
            )}
          >
            {p.label}
          </button>
        ))}
      </div>
    </div>
  );
}
