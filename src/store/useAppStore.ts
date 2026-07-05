// ============================================================================
// Central application store (Zustand).
//
// Holds raw records + UI state (threshold, filters). Derived analytics
// (idle events, summaries, KPIs) are computed by selector hooks with
// memoization so changing the threshold or a filter recomputes instantly
// without re-uploading. Sessions are persisted to localStorage.
// ============================================================================

"use client";

import { create } from "zustand";
import type { AnalysisSession, FilterState, ParseResult, PickRecord } from "@/types";

const SESSIONS_KEY = "wid.sessions.v1";
const SETTINGS_KEY = "wid.settings.v1";

interface ThresholdPreset {
  label: string;
  value: number;
}

export const DEFAULT_PRESETS: ThresholdPreset[] = [
  { label: "Strict (2m)", value: 2 },
  { label: "Standard (5m)", value: 5 },
  { label: "Relaxed (10m)", value: 10 },
  { label: "Lenient (15m)", value: 15 },
];

const EMPTY_FILTERS: FilterState = {
  search: "",
  username: null,
  pickProcess: null,
  hour: null,
  minIdle: null,
  maxIdle: null,
  timeRange: null,
};

interface AppState {
  // Data
  records: PickRecord[];
  sourceFiles: string[];
  parseResult: ParseResult | null;
  hasData: boolean;

  // Settings
  threshold: number;
  presets: ThresholdPreset[];

  // Filters (+ undo history)
  filters: FilterState;
  filterHistory: FilterState[];

  // Sessions
  sessions: AnalysisSession[];

  // Actions
  loadParseResult: (result: ParseResult) => void;
  clearData: () => void;
  setThreshold: (t: number) => void;
  setFilters: (patch: Partial<FilterState>) => void;
  resetFilters: () => void;
  undoFilters: () => void;
  saveSession: (name: string) => void;
  loadSession: (id: string) => void;
  deleteSession: (id: string) => void;
  hydrate: () => void;
}

function persistSessions(sessions: AnalysisSession[]) {
  try {
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
  } catch {
    /* storage may be full or unavailable */
  }
}

function persistSettings(threshold: number) {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify({ threshold }));
  } catch {
    /* ignore */
  }
}

export const useAppStore = create<AppState>((set, get) => ({
  records: [],
  sourceFiles: [],
  parseResult: null,
  hasData: false,

  threshold: 5,
  presets: DEFAULT_PRESETS,

  filters: EMPTY_FILTERS,
  filterHistory: [],

  sessions: [],

  loadParseResult: (result) =>
    set({
      records: result.records,
      sourceFiles: result.sourceFiles,
      parseResult: result,
      hasData: result.records.length > 0,
      filters: EMPTY_FILTERS,
      filterHistory: [],
    }),

  clearData: () =>
    set({
      records: [],
      sourceFiles: [],
      parseResult: null,
      hasData: false,
      filters: EMPTY_FILTERS,
      filterHistory: [],
    }),

  setThreshold: (t) => {
    const clamped = Math.max(0, Math.min(240, t));
    persistSettings(clamped);
    set({ threshold: clamped });
  },

  setFilters: (patch) =>
    set((state) => ({
      filters: { ...state.filters, ...patch },
      filterHistory: [...state.filterHistory, state.filters].slice(-25),
    })),

  resetFilters: () =>
    set((state) => ({
      filters: EMPTY_FILTERS,
      filterHistory: [...state.filterHistory, state.filters].slice(-25),
    })),

  undoFilters: () =>
    set((state) => {
      if (state.filterHistory.length === 0) return state;
      const history = [...state.filterHistory];
      const previous = history.pop()!;
      return { filters: previous, filterHistory: history };
    }),

  saveSession: (name) => {
    const { records, sourceFiles, threshold, sessions } = get();
    if (records.length === 0) return;
    const session: AnalysisSession = {
      id: `s-${Date.now().toString(36)}`,
      name: name.trim() || `Analysis ${new Date().toLocaleString()}`,
      createdAt: Date.now(),
      recordCount: records.length,
      sourceFiles,
      threshold,
      records,
    };
    const next = [session, ...sessions].slice(0, 20);
    persistSessions(next);
    set({ sessions: next });
  },

  loadSession: (id) => {
    const session = get().sessions.find((s) => s.id === id);
    if (!session) return;
    set({
      records: session.records,
      sourceFiles: session.sourceFiles,
      hasData: session.records.length > 0,
      threshold: session.threshold,
      filters: EMPTY_FILTERS,
      filterHistory: [],
      parseResult: null,
    });
  },

  deleteSession: (id) => {
    const next = get().sessions.filter((s) => s.id !== id);
    persistSessions(next);
    set({ sessions: next });
  },

  hydrate: () => {
    try {
      const rawSessions = localStorage.getItem(SESSIONS_KEY);
      const rawSettings = localStorage.getItem(SETTINGS_KEY);
      const sessions: AnalysisSession[] = rawSessions ? JSON.parse(rawSessions) : [];
      const settings = rawSettings ? JSON.parse(rawSettings) : { threshold: 5 };
      set({ sessions, threshold: settings.threshold ?? 5 });
    } catch {
      /* ignore malformed storage */
    }
  },
}));
