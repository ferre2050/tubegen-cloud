"use client";

import * as React from "react";
import { Tooltip } from "@/components/ui/tooltip";
import type { IdleEvent } from "@/types";
import { hourOf } from "@/lib/time";
import { cn } from "@/lib/utils";

/** Hour-by-hour heatmap of accumulated idle minutes for one associate. */
export function IdleHeatmap({ events }: { events: IdleEvent[] }) {
  const buckets = React.useMemo(() => {
    const arr = new Array(24).fill(0);
    for (const e of events) if (e.isIdle) arr[hourOf(e.currentTimestamp)] += e.idleMinutes;
    return arr;
  }, [events]);

  const max = Math.max(1, ...buckets);

  function intensity(v: number): string {
    if (v <= 0) return "bg-muted";
    const ratio = v / max;
    if (ratio < 0.25) return "bg-warning/25";
    if (ratio < 0.5) return "bg-warning/50";
    if (ratio < 0.75) return "bg-warning/75";
    return "bg-danger/80";
  }

  return (
    <div>
      <div className="grid grid-cols-12 gap-1.5">
        {buckets.map((v, h) => (
          <Tooltip key={h} content={`${String(h).padStart(2, "0")}:00 — ${Math.round(v)}m idle`}>
            <div
              className={cn("flex aspect-square items-center justify-center rounded-md text-[10px] font-medium", intensity(v))}
            >
              {h}
            </div>
          </Tooltip>
        ))}
      </div>
      <div className="mt-3 flex items-center gap-2 text-[10px] text-muted-foreground">
        <span>Less</span>
        <span className="h-3 w-3 rounded bg-muted" />
        <span className="h-3 w-3 rounded bg-warning/25" />
        <span className="h-3 w-3 rounded bg-warning/50" />
        <span className="h-3 w-3 rounded bg-warning/75" />
        <span className="h-3 w-3 rounded bg-danger/80" />
        <span>More idle</span>
      </div>
    </div>
  );
}
