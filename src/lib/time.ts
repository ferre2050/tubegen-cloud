// ============================================================================
// Time parsing & formatting helpers.
//
// Warehouse exports store "Pick Time" in a variety of shapes:
//   - "08:01:15"            (HH:mm:ss)
//   - "08:06"               (HH:mm)
//   - "2026-07-05 08:01:15" (full datetime)
//   - Excel serial numbers  (e.g. 0.334201 for a time-of-day)
//   - ISO strings
// parsePickTime() normalizes all of these to a millisecond epoch so idle math
// is a plain subtraction.
// ============================================================================

/** Excel's epoch is 1899-12-30 (accounting for the 1900 leap-year bug). */
const EXCEL_EPOCH_MS = Date.UTC(1899, 11, 30);
const MS_PER_DAY = 86_400_000;

/**
 * Parse an Excel serial number into an epoch millisecond value.
 * Values < 1 are treated as time-of-day fractions on a shared reference day
 * so associates can still be compared against one another.
 */
export function excelSerialToMs(serial: number): number {
  return EXCEL_EPOCH_MS + Math.round(serial * MS_PER_DAY);
}

const TIME_ONLY_RE = /^(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?$/i;

/**
 * Parse a single pick-time cell into epoch milliseconds.
 * Returns NaN when the value is unparseable.
 */
export function parsePickTime(raw: string | number | Date | null | undefined): number {
  if (raw == null || raw === "") return NaN;

  if (raw instanceof Date) return raw.getTime();

  if (typeof raw === "number") {
    // Heuristic: small serials are Excel dates; large ones are already epochs.
    if (raw > 1e12) return raw; // already ms epoch
    if (raw > 1e9) return raw * 1000; // seconds epoch
    return excelSerialToMs(raw);
  }

  const value = String(raw).trim();

  // Pure time-of-day (most common warehouse export shape).
  const timeMatch = value.match(TIME_ONLY_RE);
  if (timeMatch) {
    let hours = parseInt(timeMatch[1], 10);
    const minutes = parseInt(timeMatch[2], 10);
    const seconds = timeMatch[3] ? parseInt(timeMatch[3], 10) : 0;
    const meridiem = timeMatch[4]?.toLowerCase();
    if (meridiem === "pm" && hours < 12) hours += 12;
    if (meridiem === "am" && hours === 12) hours = 0;
    // Anchor to a fixed reference day so cross-associate math is consistent.
    return Date.UTC(2000, 0, 1, hours, minutes, seconds);
  }

  // Fall back to the JS date parser for ISO / datetime strings.
  const parsed = Date.parse(value.replace(" ", "T"));
  if (!Number.isNaN(parsed)) return parsed;

  const parsed2 = Date.parse(value);
  return Number.isNaN(parsed2) ? NaN : parsed2;
}

/** Format an epoch ms value as HH:mm:ss (24h). */
export function formatTime(ms: number): string {
  if (!Number.isFinite(ms)) return "—";
  const d = new Date(ms);
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  const ss = String(d.getUTCSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

/** Format an epoch ms value as HH:mm (24h). */
export function formatTimeShort(ms: number): string {
  if (!Number.isFinite(ms)) return "—";
  const d = new Date(ms);
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  return `${hh}:${mm}`;
}

/** Return the 0–23 hour bucket for an epoch ms value. */
export function hourOf(ms: number): number {
  return new Date(ms).getUTCHours();
}

/**
 * Format a minutes value (may be fractional) as a human string.
 * 0 -> "0m", 5.5 -> "5m 30s", 72 -> "1h 12m".
 */
export function formatMinutes(minutes: number): string {
  if (!Number.isFinite(minutes) || minutes <= 0) return "0m";
  const totalSeconds = Math.round(minutes * 60);
  const h = Math.floor(totalSeconds / 3600);
  const m = Math.floor((totalSeconds % 3600) / 60);
  const s = totalSeconds % 60;
  const parts: string[] = [];
  if (h > 0) parts.push(`${h}h`);
  if (m > 0) parts.push(`${m}m`);
  if (h === 0 && s > 0) parts.push(`${s}s`);
  return parts.join(" ") || "0m";
}

/** Round to one decimal place for display. */
export function round1(n: number): number {
  return Math.round(n * 10) / 10;
}
