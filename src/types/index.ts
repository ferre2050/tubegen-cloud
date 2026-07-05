// ============================================================================
// Core domain types for the Warehouse Idle Time Analytics platform.
// ============================================================================

/** A single raw pick event, normalized after Excel parsing. */
export interface PickRecord {
  /** Stable id for the row (used by tables / virtualization). */
  id: string;
  username: string;
  tote: string;
  bin: string;
  pickProcess: string;
  /** Original raw pick-time string as it appeared in the sheet. */
  pickTimeRaw: string;
  /** Milliseconds since epoch. Parsed from pickTimeRaw + optional date. */
  timestamp: number;
  /** Source file name this record came from (supports multi-file uploads). */
  source: string;
}

/** A single computed idle gap between two consecutive picks for one associate. */
export interface IdleEvent {
  username: string;
  /** Index of this pick within the associate's ordered pick list. */
  sequence: number;
  previousTimestamp: number;
  currentTimestamp: number;
  /** Idle duration in minutes (fractional). */
  idleMinutes: number;
  /** True when idleMinutes >= active threshold. */
  isIdle: boolean;
  tote: string;
  bin: string;
  pickProcess: string;
}

/** Productivity rating buckets derived from the 0–100 score. */
export type ProductivityBand = "Excellent" | "Good" | "Average" | "Needs Attention";

/** Traffic-light status derived from idle behaviour vs. threshold. */
export type AssociateStatus = "Active" | "Moderate Idle" | "High Idle";

/** Fully aggregated per-associate analytics. */
export interface AssociateSummary {
  username: string;
  totalPicks: number;
  firstPick: number;
  lastPick: number;
  /** Sum of idle minutes across all gaps that met the threshold. */
  idleMinutes: number;
  /** Sum of ALL gap minutes regardless of threshold (span, roughly). */
  totalGapMinutes: number;
  averageIdle: number;
  longestIdle: number;
  idleEvents: number;
  /** Total shift span in minutes (last - first). */
  activeSpanMinutes: number;
  productivityScore: number;
  productivityBand: ProductivityBand;
  status: AssociateStatus;
  /** Picks per hour of active span. */
  picksPerHour: number;
}

/** Column mapping from sheet headers → canonical fields. */
export interface ColumnMapping {
  username: string;
  tote: string;
  bin: string;
  pickProcess: string;
  pickTime: string;
}

export type CanonicalField = keyof ColumnMapping;

/** Result of parsing one or more Excel files. */
export interface ParseResult {
  records: PickRecord[];
  headers: string[];
  mapping: ColumnMapping;
  sourceFiles: string[];
  rowCount: number;
  skippedRows: number;
  warnings: string[];
}

/** A saved analysis session (persisted to localStorage). */
export interface AnalysisSession {
  id: string;
  name: string;
  createdAt: number;
  recordCount: number;
  sourceFiles: string[];
  threshold: number;
  records: PickRecord[];
}

/** Global dashboard filter state. */
export interface FilterState {
  search: string;
  username: string | null;
  pickProcess: string | null;
  hour: number | null;
  minIdle: number | null;
  maxIdle: number | null;
  /** [startTimestamp, endTimestamp] or null. */
  timeRange: [number, number] | null;
}

/** Aggregated KPI figures for the summary cards. */
export interface DashboardKpis {
  totalAssociates: number;
  totalPicks: number;
  totalIdleMinutes: number;
  averageIdleMinutes: number;
  totalIdleEvents: number;
  averagePicksPerAssociate: number;
  longestIdleGap: number;
  threshold: number;
}
