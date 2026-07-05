// ============================================================================
// Excel parsing service (SheetJS / xlsx).
//
// Responsibilities:
//   * Read one or more .xlsx/.xls/.csv files.
//   * Auto-detect which columns map to the canonical fields.
//   * Normalize each row into a PickRecord (parsing pick time to epoch ms).
//   * Report skipped rows / warnings without throwing on bad rows.
// ============================================================================

import * as XLSX from "xlsx";
import type { ColumnMapping, ParseResult, PickRecord } from "@/types";
import { parsePickTime } from "@/lib/time";

/** Synonyms used to auto-detect columns (case/space/underscore-insensitive). */
const FIELD_SYNONYMS: Record<keyof ColumnMapping, string[]> = {
  username: ["username", "user", "associate", "employee", "picker", "name", "userid", "operator", "login"],
  tote: ["tote", "toteid", "totebarcode", "container", "cart"],
  bin: ["bin", "binlocation", "location", "slot", "aisle", "position"],
  pickProcess: ["pickprocess", "process", "activity", "action", "task", "operation", "type"],
  pickTime: ["picktime", "time", "timestamp", "pickdatetime", "datetime", "eventtime", "scantime", "date"],
};

function normalizeHeader(h: string): string {
  return h.toLowerCase().replace(/[\s_\-./]/g, "");
}

/** Auto-detect a column mapping from a list of raw headers. */
export function detectMapping(headers: string[]): ColumnMapping {
  const normalized = headers.map((h) => ({ raw: h, norm: normalizeHeader(h) }));
  const mapping: Partial<ColumnMapping> = {};

  (Object.keys(FIELD_SYNONYMS) as (keyof ColumnMapping)[]).forEach((field) => {
    const synonyms = FIELD_SYNONYMS[field];
    // Prefer exact normalized match, then "contains" match.
    let match = normalized.find((h) => synonyms.includes(h.norm));
    if (!match) {
      match = normalized.find((h) => synonyms.some((s) => h.norm.includes(s)));
    }
    if (match) mapping[field] = match.raw;
  });

  return {
    username: mapping.username ?? "",
    tote: mapping.tote ?? "",
    bin: mapping.bin ?? "",
    pickProcess: mapping.pickProcess ?? "",
    pickTime: mapping.pickTime ?? "",
  };
}

interface RawSheet {
  headers: string[];
  rows: Record<string, unknown>[];
  fileName: string;
}

/** Read a single file into header + row objects. */
async function readSheet(file: File): Promise<RawSheet> {
  const buffer = await file.arrayBuffer();
  const workbook = XLSX.read(buffer, { type: "array", cellDates: true });
  const firstSheetName = workbook.SheetNames[0];
  const worksheet = workbook.Sheets[firstSheetName];
  if (!worksheet) {
    return { headers: [], rows: [], fileName: file.name };
  }
  const rows = XLSX.utils.sheet_to_json<Record<string, unknown>>(worksheet, {
    defval: "",
    raw: true,
  });
  const headers = rows.length > 0 ? Object.keys(rows[0] as object) : [];
  return { headers, rows, fileName: file.name };
}

/**
 * Convert raw rows into normalized PickRecords using the supplied mapping.
 * Rows with an unparseable pick time or missing username are skipped.
 */
export function rowsToRecords(
  rows: Record<string, unknown>[],
  mapping: ColumnMapping,
  source: string,
  idOffset = 0,
): { records: PickRecord[]; skipped: number } {
  const records: PickRecord[] = [];
  let skipped = 0;

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const username = String(row[mapping.username] ?? "").trim();
    const rawTime = row[mapping.pickTime] as string | number | Date;
    const timestamp = parsePickTime(rawTime);

    if (!username || Number.isNaN(timestamp)) {
      skipped += 1;
      continue;
    }

    records.push({
      id: `r${idOffset + i}`,
      username,
      tote: String(row[mapping.tote] ?? "").trim(),
      bin: String(row[mapping.bin] ?? "").trim(),
      pickProcess: String(row[mapping.pickProcess] ?? "Pick").trim() || "Pick",
      pickTimeRaw: rawTime instanceof Date ? rawTime.toISOString() : String(rawTime ?? ""),
      timestamp,
      source,
    });
  }

  return { records, skipped };
}

/**
 * Parse a batch of files, returning a single merged ParseResult.
 * `onProgress` is called with a 0–1 fraction after each file.
 */
export async function parseFiles(
  files: File[],
  onProgress?: (fraction: number) => void,
  overrideMapping?: ColumnMapping,
): Promise<ParseResult> {
  const allRecords: PickRecord[] = [];
  const warnings: string[] = [];
  const sourceFiles: string[] = [];
  let totalRows = 0;
  let skippedRows = 0;
  let headers: string[] = [];
  let mapping: ColumnMapping | null = overrideMapping ?? null;
  let idOffset = 0;

  for (let f = 0; f < files.length; f++) {
    const sheet = await readSheet(files[f]);
    sourceFiles.push(sheet.fileName);
    totalRows += sheet.rows.length;

    if (sheet.rows.length === 0) {
      warnings.push(`${sheet.fileName}: no data rows found.`);
      onProgress?.((f + 1) / files.length);
      continue;
    }

    if (headers.length === 0) headers = sheet.headers;
    if (!mapping) mapping = detectMapping(sheet.headers);

    const missing = (Object.entries(mapping) as [keyof ColumnMapping, string][])
      .filter(([field, col]) => (field === "username" || field === "pickTime") && !col)
      .map(([field]) => field);
    if (missing.length > 0) {
      warnings.push(`${sheet.fileName}: could not auto-detect ${missing.join(", ")}. Use manual mapping.`);
    }

    const { records, skipped } = rowsToRecords(sheet.rows, mapping, sheet.fileName, idOffset);
    allRecords.push(...records);
    skippedRows += skipped;
    idOffset += sheet.rows.length;
    if (skipped > 0) {
      warnings.push(`${sheet.fileName}: skipped ${skipped} row(s) with missing user or bad time.`);
    }

    onProgress?.((f + 1) / files.length);
  }

  return {
    records: allRecords,
    headers,
    mapping: mapping ?? detectMapping(headers),
    sourceFiles,
    rowCount: totalRows,
    skippedRows,
    warnings,
  };
}
