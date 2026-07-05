// ============================================================================
// Idle-time analysis engine.
//
// Pure, dependency-free functions so the same code can run on the main thread
// OR inside a Web Worker for very large datasets. Everything is designed to be
// memoized by the caller: given the same (records, threshold) it always returns
// the same result.
//
// Business rules (from the spec):
//   * For every Username, sort picks by Pick Time ascending.
//   * Idle Time = currentPick - previousPick (minutes).
//   * The FIRST pick of each associate has idle time 0.
//   * A gap counts as an "idle event" only when idleMinutes >= threshold.
// ============================================================================

import type {
  AssociateStatus,
  AssociateSummary,
  DashboardKpis,
  IdleEvent,
  PickRecord,
  ProductivityBand,
} from "@/types";
import { hourOf } from "./time";

const MS_PER_MINUTE = 60_000;

/** Group records by username, preserving insertion but returning ordered map. */
function groupByUser(records: PickRecord[]): Map<string, PickRecord[]> {
  const groups = new Map<string, PickRecord[]>();
  for (const rec of records) {
    let list = groups.get(rec.username);
    if (!list) {
      list = [];
      groups.set(rec.username, list);
    }
    list.push(rec);
  }
  return groups;
}

/**
 * Compute every idle gap for every associate.
 * This is threshold-independent for the raw minutes; `isIdle` is the only
 * field that depends on the threshold, so recomputation on threshold change is
 * cheap — but we keep it here for a single source of truth.
 */
export function computeIdleEvents(records: PickRecord[], threshold: number): IdleEvent[] {
  const groups = groupByUser(records);
  const events: IdleEvent[] = [];

  for (const [username, picks] of groups) {
    // Sort a copy ascending by timestamp; stable enough for equal stamps.
    const ordered = [...picks].sort((a, b) => a.timestamp - b.timestamp);
    for (let i = 1; i < ordered.length; i++) {
      const prev = ordered[i - 1];
      const cur = ordered[i];
      const idleMinutes = (cur.timestamp - prev.timestamp) / MS_PER_MINUTE;
      events.push({
        username,
        sequence: i,
        previousTimestamp: prev.timestamp,
        currentTimestamp: cur.timestamp,
        idleMinutes,
        isIdle: idleMinutes >= threshold,
        tote: cur.tote,
        bin: cur.bin,
        pickProcess: cur.pickProcess,
      });
    }
  }

  return events;
}

/**
 * Productivity score (0–100). Higher is better.
 * Considers: idle ratio (idle time vs active span), pick volume, longest gap,
 * and idle frequency. Weighted blend, clamped to [0, 100].
 */
export function computeProductivityScore(input: {
  idleMinutes: number;
  activeSpanMinutes: number;
  totalPicks: number;
  longestIdle: number;
  idleEvents: number;
  threshold: number;
}): number {
  const { idleMinutes, activeSpanMinutes, totalPicks, longestIdle, idleEvents, threshold } = input;

  // 1. Idle ratio component (50%): fraction of active time NOT spent idle.
  const idleRatio = activeSpanMinutes > 0 ? Math.min(idleMinutes / activeSpanMinutes, 1) : 0;
  const idleScore = (1 - idleRatio) * 50;

  // 2. Volume component (20%): saturating reward for pick count.
  //    ~60 picks reaches full marks; diminishing returns beyond.
  const volumeScore = Math.min(totalPicks / 60, 1) * 20;

  // 3. Longest-gap component (15%): penalise big single stalls.
  //    A gap of 3x threshold or more zeroes this component.
  const gapPenalty = threshold > 0 ? Math.min(longestIdle / (threshold * 3), 1) : 0;
  const gapScore = (1 - gapPenalty) * 15;

  // 4. Idle frequency component (15%): fewer idle events per pick is better.
  const idleFreq = totalPicks > 0 ? Math.min(idleEvents / totalPicks, 1) : 0;
  const freqScore = (1 - idleFreq) * 15;

  const total = idleScore + volumeScore + gapScore + freqScore;
  return Math.max(0, Math.min(100, Math.round(total)));
}

export function bandForScore(score: number): ProductivityBand {
  if (score >= 85) return "Excellent";
  if (score >= 70) return "Good";
  if (score >= 50) return "Average";
  return "Needs Attention";
}

/**
 * Status is driven by idle minutes relative to active span.
 * < 15% idle -> Active, < 35% -> Moderate, otherwise High.
 */
export function statusForAssociate(idleMinutes: number, activeSpanMinutes: number): AssociateStatus {
  if (activeSpanMinutes <= 0) return "Active";
  const ratio = idleMinutes / activeSpanMinutes;
  if (ratio < 0.15) return "Active";
  if (ratio < 0.35) return "Moderate Idle";
  return "High Idle";
}

/** Build the full per-associate summary table. */
export function computeAssociateSummaries(
  records: PickRecord[],
  threshold: number,
): AssociateSummary[] {
  const groups = groupByUser(records);
  const summaries: AssociateSummary[] = [];

  for (const [username, picks] of groups) {
    const ordered = [...picks].sort((a, b) => a.timestamp - b.timestamp);
    const totalPicks = ordered.length;
    const firstPick = ordered[0]?.timestamp ?? NaN;
    const lastPick = ordered[ordered.length - 1]?.timestamp ?? NaN;
    const activeSpanMinutes = Number.isFinite(firstPick) && Number.isFinite(lastPick)
      ? (lastPick - firstPick) / MS_PER_MINUTE
      : 0;

    let idleMinutes = 0;
    let totalGapMinutes = 0;
    let longestIdle = 0;
    let idleEvents = 0;

    for (let i = 1; i < ordered.length; i++) {
      const gap = (ordered[i].timestamp - ordered[i - 1].timestamp) / MS_PER_MINUTE;
      totalGapMinutes += gap;
      if (gap > longestIdle) longestIdle = gap;
      if (gap >= threshold) {
        idleMinutes += gap;
        idleEvents += 1;
      }
    }

    const averageIdle = idleEvents > 0 ? idleMinutes / idleEvents : 0;
    const picksPerHour = activeSpanMinutes > 0 ? (totalPicks / activeSpanMinutes) * 60 : 0;

    const productivityScore = computeProductivityScore({
      idleMinutes,
      activeSpanMinutes,
      totalPicks,
      longestIdle,
      idleEvents,
      threshold,
    });

    summaries.push({
      username,
      totalPicks,
      firstPick,
      lastPick,
      idleMinutes,
      totalGapMinutes,
      averageIdle,
      longestIdle,
      idleEvents,
      activeSpanMinutes,
      productivityScore,
      productivityBand: bandForScore(productivityScore),
      status: statusForAssociate(idleMinutes, activeSpanMinutes),
      picksPerHour,
    });
  }

  return summaries;
}

/** Roll the per-associate summaries up into the dashboard KPI figures. */
export function computeKpis(summaries: AssociateSummary[], threshold: number): DashboardKpis {
  const totalAssociates = summaries.length;
  let totalPicks = 0;
  let totalIdleMinutes = 0;
  let totalIdleEvents = 0;
  let longestIdleGap = 0;

  for (const s of summaries) {
    totalPicks += s.totalPicks;
    totalIdleMinutes += s.idleMinutes;
    totalIdleEvents += s.idleEvents;
    if (s.longestIdle > longestIdleGap) longestIdleGap = s.longestIdle;
  }

  return {
    totalAssociates,
    totalPicks,
    totalIdleMinutes,
    averageIdleMinutes: totalIdleEvents > 0 ? totalIdleMinutes / totalIdleEvents : 0,
    totalIdleEvents,
    averagePicksPerAssociate: totalAssociates > 0 ? totalPicks / totalAssociates : 0,
    longestIdleGap,
    threshold,
  };
}

// ---------------------------------------------------------------------------
// Chart aggregations
// ---------------------------------------------------------------------------

/** Idle minutes bucketed by hour of day (0–23). */
export function idleMinutesByHour(events: IdleEvent[]): { hour: number; idleMinutes: number; label: string }[] {
  const buckets = new Array(24).fill(0);
  for (const e of events) {
    if (e.isIdle) buckets[hourOf(e.currentTimestamp)] += e.idleMinutes;
  }
  return buckets.map((idleMinutes, hour) => ({
    hour,
    idleMinutes: Math.round(idleMinutes),
    label: `${String(hour).padStart(2, "0")}:00`,
  }));
}

/** Pick volume bucketed by hour of day. */
export function pickVolumeByHour(records: PickRecord[]): { hour: number; picks: number; label: string }[] {
  const buckets = new Array(24).fill(0);
  for (const r of records) buckets[hourOf(r.timestamp)] += 1;
  return buckets.map((picks, hour) => ({
    hour,
    picks,
    label: `${String(hour).padStart(2, "0")}:00`,
  }));
}

/** Distribution of idle-event durations into named buckets. */
export function idleEventDistribution(events: IdleEvent[], threshold: number): { range: string; count: number }[] {
  const idle = events.filter((e) => e.isIdle).map((e) => e.idleMinutes);
  const buckets = [
    { range: `${threshold}-10m`, min: threshold, max: 10, count: 0 },
    { range: "10-20m", min: 10, max: 20, count: 0 },
    { range: "20-30m", min: 20, max: 30, count: 0 },
    { range: "30-60m", min: 30, max: 60, count: 0 },
    { range: "60m+", min: 60, max: Infinity, count: 0 },
  ];
  for (const m of idle) {
    const bucket = buckets.find((b) => m >= b.min && m < b.max) ?? buckets[buckets.length - 1];
    bucket.count += 1;
  }
  return buckets.map(({ range, count }) => ({ range, count }));
}

/** Distinct sorted list of pick processes present in the data. */
export function distinctPickProcesses(records: PickRecord[]): string[] {
  return Array.from(new Set(records.map((r) => r.pickProcess).filter(Boolean))).sort();
}
