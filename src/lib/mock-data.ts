// ============================================================================
// Deterministic-ish mock warehouse pick data generator.
// Used by the in-app "Load sample data" button and the CLI sample generator.
// ============================================================================

import type { PickRecord } from "@/types";

const NAMES = [
  "John", "Sarah", "Miguel", "Aisha", "Chen", "Priya", "Diego", "Emma",
  "Kwame", "Yuki", "Omar", "Lena", "Tariq", "Sofia", "Noah", "Mei",
  "Ravi", "Zoe", "Andre", "Nadia",
];

const PROCESSES = ["Pick", "Pick", "Pick", "Replen", "Count", "Stow"];

/** Mulberry32 PRNG for reproducible sample data. */
function rng(seed: number) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pad(n: number): string {
  return String(n).padStart(2, "0");
}

export interface MockOptions {
  associates?: number;
  /** Approx picks per associate. */
  picksPer?: number;
  seed?: number;
  /** Shift start hour (24h). */
  startHour?: number;
}

/** Generate an array of PickRecords simulating a shift of warehouse activity. */
export function generateMockRecords(opts: MockOptions = {}): PickRecord[] {
  const { associates = 12, picksPer = 55, seed = 42, startHour = 6 } = opts;
  const rand = rng(seed);
  const records: PickRecord[] = [];
  let id = 0;

  const chosen = NAMES.slice(0, Math.min(associates, NAMES.length));

  chosen.forEach((name, idx) => {
    // Each associate has a "diligence" factor affecting idle gaps.
    const diligence = 0.4 + rand() * 0.6; // 0.4 (sloppy) .. 1.0 (tight)
    let clock = startHour * 3600 + Math.floor(rand() * 600); // seconds into day
    const count = Math.max(5, Math.round(picksPer * (0.6 + rand() * 0.8)));

    for (let i = 0; i < count; i++) {
      const h = Math.floor(clock / 3600) % 24;
      const m = Math.floor((clock % 3600) / 60);
      const s = clock % 60;
      const pickTimeRaw = `${pad(h)}:${pad(m)}:${pad(s)}`;
      const timestamp = Date.UTC(2000, 0, 1, h, m, s);

      records.push({
        id: `mock-${id++}`,
        username: name,
        tote: `TS${100 + idx}${pad(i % 100)}`,
        bin: `${String.fromCharCode(65 + (i % 6))}${pad((i * 7) % 40)}`,
        pickProcess: PROCESSES[Math.floor(rand() * PROCESSES.length)],
        pickTimeRaw,
        timestamp,
        source: "sample-data.xlsx",
      });

      // Advance clock: usually a short pick, occasionally a long idle gap.
      const base = 30 + rand() * 120; // 0.5–2.5 min normal cadence
      const stall = rand() > diligence * 0.95 ? (2 + rand() * 18) * 60 : 0; // idle spikes
      clock += Math.round(base + stall);
    }
  });

  return records;
}

/** Rows in plain header→value shape (for building a real .xlsx sample). */
export function mockAsRows(records: PickRecord[]): Record<string, string>[] {
  return records.map((r) => ({
    Username: r.username,
    Tote: r.tote,
    Bin: r.bin,
    "Pick Process": r.pickProcess,
    "Pick Time": r.pickTimeRaw,
  }));
}
