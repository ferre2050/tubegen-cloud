// ============================================================================
// Derived analytics hooks.
//
// These wrap the pure engine in `lib/analysis` with React memoization so that
// heavy aggregation only re-runs when the underlying records, threshold or
// filters actually change — keeping the UI responsive on large datasets.
// ============================================================================

"use client";

import { useMemo } from "react";
import { useAppStore } from "@/store/useAppStore";
import {
  computeAssociateSummaries,
  computeIdleEvents,
  computeKpis,
  distinctPickProcesses,
  idleEventDistribution,
  idleMinutesByHour,
  pickVolumeByHour,
} from "@/lib/analysis";
import { hourOf } from "@/lib/time";
import type { FilterState, PickRecord } from "@/types";

/** Apply the global filter state to the raw record list. */
function applyFilters(records: PickRecord[], filters: FilterState): PickRecord[] {
  const search = filters.search.trim().toLowerCase();
  return records.filter((r) => {
    if (filters.username && r.username !== filters.username) return false;
    if (filters.pickProcess && r.pickProcess !== filters.pickProcess) return false;
    if (filters.hour != null && hourOf(r.timestamp) !== filters.hour) return false;
    if (filters.timeRange) {
      const [start, end] = filters.timeRange;
      if (r.timestamp < start || r.timestamp > end) return false;
    }
    if (search) {
      const haystack = `${r.username} ${r.tote} ${r.bin} ${r.pickProcess}`.toLowerCase();
      if (!haystack.includes(search)) return false;
    }
    return true;
  });
}

/** The filtered record set (shared by every downstream computation). */
export function useFilteredRecords(): PickRecord[] {
  const records = useAppStore((s) => s.records);
  const filters = useAppStore((s) => s.filters);
  return useMemo(() => applyFilters(records, filters), [records, filters]);
}

/** Everything the dashboard needs, computed once from filtered records. */
export function useAnalytics() {
  const filtered = useFilteredRecords();
  const threshold = useAppStore((s) => s.threshold);
  const filters = useAppStore((s) => s.filters);

  const events = useMemo(() => computeIdleEvents(filtered, threshold), [filtered, threshold]);

  const summariesRaw = useMemo(
    () => computeAssociateSummaries(filtered, threshold),
    [filtered, threshold],
  );

  // Post-summary filters (min/max idle) operate on the aggregate level.
  const summaries = useMemo(() => {
    return summariesRaw.filter((s) => {
      if (filters.minIdle != null && s.idleMinutes < filters.minIdle) return false;
      if (filters.maxIdle != null && s.idleMinutes > filters.maxIdle) return false;
      return true;
    });
  }, [summariesRaw, filters.minIdle, filters.maxIdle]);

  const kpis = useMemo(() => computeKpis(summaries, threshold), [summaries, threshold]);

  const byHour = useMemo(() => idleMinutesByHour(events), [events]);
  const pickVolume = useMemo(() => pickVolumeByHour(filtered), [filtered]);
  const distribution = useMemo(() => idleEventDistribution(events, threshold), [events, threshold]);
  const processes = useMemo(() => distinctPickProcesses(filtered), [filtered]);

  return { filtered, events, summaries, kpis, byHour, pickVolume, distribution, processes, threshold };
}

/** Summary for a single associate (detail page). */
export function useAssociate(username: string) {
  const records = useAppStore((s) => s.records);
  const threshold = useAppStore((s) => s.threshold);

  return useMemo(() => {
    const own = records.filter((r) => r.username === username).sort((a, b) => a.timestamp - b.timestamp);
    const summary = computeAssociateSummaries(own, threshold)[0] ?? null;
    const events = computeIdleEvents(own, threshold);
    const byHour = idleMinutesByHour(events);
    const pickVolume = pickVolumeByHour(own);
    return { records: own, summary, events, byHour, pickVolume };
  }, [records, username, threshold]);
}
