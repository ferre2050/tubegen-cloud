import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** Merge conditional class names with Tailwind conflict resolution. */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/** Format a number with thousands separators. */
export function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return "—";
  return new Intl.NumberFormat("en-US").format(Math.round(n));
}

/** Format a possibly-fractional number to `decimals` places with separators. */
export function formatDecimal(n: number, decimals = 1): string {
  if (!Number.isFinite(n)) return "—";
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(n);
}

/** Simple stable id generator (good enough for row keys). */
let _seq = 0;
export function nextId(prefix = "id"): string {
  _seq += 1;
  return `${prefix}-${_seq.toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}
