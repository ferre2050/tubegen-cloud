// ============================================================================
// Export service — CSV, Excel and (print-based) PDF.
//
// PDF export uses the browser print pipeline (window.print with a print
// stylesheet) rather than bundling a heavy PDF library, which keeps the client
// bundle small and produces vector-quality output for the dashboard/report.
// ============================================================================

import * as XLSX from "xlsx";
import type { AssociateSummary, DashboardKpis, IdleEvent } from "@/types";
import { formatMinutes, formatTime, round1 } from "@/lib/time";

function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function toCsv(rows: (string | number)[][]): string {
  return rows
    .map((row) =>
      row
        .map((cell) => {
          const s = String(cell ?? "");
          return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
        })
        .join(","),
    )
    .join("\n");
}

const ASSOCIATE_HEADERS = [
  "Username",
  "Total Picks",
  "First Pick",
  "Last Pick",
  "Idle Minutes",
  "Average Idle",
  "Longest Idle",
  "Idle Events",
  "Productivity Score",
  "Band",
  "Status",
];

function associateRow(s: AssociateSummary): (string | number)[] {
  return [
    s.username,
    s.totalPicks,
    formatTime(s.firstPick),
    formatTime(s.lastPick),
    round1(s.idleMinutes),
    round1(s.averageIdle),
    round1(s.longestIdle),
    s.idleEvents,
    s.productivityScore,
    s.productivityBand,
    s.status,
  ];
}

export function exportAssociatesCsv(summaries: AssociateSummary[]) {
  const rows = [ASSOCIATE_HEADERS, ...summaries.map(associateRow)];
  download(new Blob([toCsv(rows)], { type: "text/csv;charset=utf-8;" }), "associates.csv");
}

export function exportIdleEventsCsv(events: IdleEvent[]) {
  const headers = ["Username", "Sequence", "Previous Pick", "Current Pick", "Idle Minutes", "Counted Idle", "Tote", "Bin", "Pick Process"];
  const rows = [
    headers,
    ...events.map((e) => [
      e.username,
      e.sequence,
      formatTime(e.previousTimestamp),
      formatTime(e.currentTimestamp),
      round1(e.idleMinutes),
      e.isIdle ? "Yes" : "No",
      e.tote,
      e.bin,
      e.pickProcess,
    ]),
  ];
  download(new Blob([toCsv(rows)], { type: "text/csv;charset=utf-8;" }), "idle-events.csv");
}

/** Full multi-sheet Excel workbook: Summary KPIs + Associates + Idle Log. */
export function exportWorkbook(
  kpis: DashboardKpis,
  summaries: AssociateSummary[],
  events: IdleEvent[],
) {
  const wb = XLSX.utils.book_new();

  const kpiSheet = XLSX.utils.aoa_to_sheet([
    ["Metric", "Value"],
    ["Total Associates", kpis.totalAssociates],
    ["Total Picks", kpis.totalPicks],
    ["Total Idle Minutes", round1(kpis.totalIdleMinutes)],
    ["Average Idle (min)", round1(kpis.averageIdleMinutes)],
    ["Total Idle Events", kpis.totalIdleEvents],
    ["Avg Picks / Associate", round1(kpis.averagePicksPerAssociate)],
    ["Longest Idle Gap (min)", round1(kpis.longestIdleGap)],
    ["Idle Threshold (min)", kpis.threshold],
    ["Generated", new Date().toLocaleString()],
  ]);
  XLSX.utils.book_append_sheet(wb, kpiSheet, "Summary");

  const assocSheet = XLSX.utils.aoa_to_sheet([ASSOCIATE_HEADERS, ...summaries.map(associateRow)]);
  XLSX.utils.book_append_sheet(wb, assocSheet, "Associates");

  const idleSheet = XLSX.utils.aoa_to_sheet([
    ["Username", "Sequence", "Previous Pick", "Current Pick", "Idle Minutes", "Counted Idle", "Tote", "Bin", "Pick Process"],
    ...events.map((e) => [
      e.username,
      e.sequence,
      formatTime(e.previousTimestamp),
      formatTime(e.currentTimestamp),
      round1(e.idleMinutes),
      e.isIdle ? "Yes" : "No",
      e.tote,
      e.bin,
      e.pickProcess,
    ]),
  ]);
  XLSX.utils.book_append_sheet(wb, idleSheet, "Idle Log");

  XLSX.writeFile(wb, "warehouse-idle-report.xlsx");
}

/** Trigger the browser print dialog (Save as PDF) for the current report view. */
export function exportPdf() {
  window.print();
}

// Silence unused-import warning in environments that tree-shake aggressively.
void formatMinutes;
