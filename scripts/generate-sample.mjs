// Generate a realistic sample warehouse pick-history .xlsx file.
// Usage: npm run gen:sample  ->  writes public/sample-data.xlsx
import * as XLSX from "xlsx";
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));

const NAMES = [
  "John", "Sarah", "Miguel", "Aisha", "Chen", "Priya", "Diego", "Emma",
  "Kwame", "Yuki", "Omar", "Lena", "Tariq", "Sofia", "Noah", "Mei",
];
const PROCESSES = ["Pick", "Pick", "Pick", "Replen", "Count", "Stow"];

function rng(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pad = (n) => String(n).padStart(2, "0");

const rand = rng(42);
const rows = [];

NAMES.forEach((name, idx) => {
  const diligence = 0.4 + rand() * 0.6;
  let clock = 6 * 3600 + Math.floor(rand() * 600);
  const count = Math.max(5, Math.round(58 * (0.6 + rand() * 0.8)));
  for (let i = 0; i < count; i++) {
    const h = Math.floor(clock / 3600) % 24;
    const m = Math.floor((clock % 3600) / 60);
    const s = clock % 60;
    rows.push({
      Username: name,
      Tote: `TS${100 + idx}${pad(i % 100)}`,
      Bin: `${String.fromCharCode(65 + (i % 6))}${pad((i * 7) % 40)}`,
      "Pick Process": PROCESSES[Math.floor(rand() * PROCESSES.length)],
      "Pick Time": `${pad(h)}:${pad(m)}:${pad(s)}`,
    });
    const base = 30 + rand() * 120;
    const stall = rand() > diligence * 0.95 ? (2 + rand() * 18) * 60 : 0;
    clock += Math.round(base + stall);
  }
});

const ws = XLSX.utils.json_to_sheet(rows);
const wb = XLSX.utils.book_new();
XLSX.utils.book_append_sheet(wb, ws, "PickHistory");

const outDir = resolve(__dirname, "..", "public");
mkdirSync(outDir, { recursive: true });
const outPath = resolve(outDir, "sample-data.xlsx");
const buf = XLSX.write(wb, { type: "buffer", bookType: "xlsx" });
writeFileSync(outPath, buf);

console.log(`Wrote ${rows.length} rows for ${NAMES.length} associates -> ${outPath}`);
