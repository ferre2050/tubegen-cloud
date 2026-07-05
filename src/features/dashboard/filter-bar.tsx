"use client";

import * as React from "react";
import { Filter, RotateCcw, Undo2 } from "lucide-react";
import { Input, Label, Select } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { useAppStore } from "@/store/useAppStore";
import { useAnalytics } from "@/hooks/useAnalytics";

/** Compact, responsive filter toolbar wired to the global filter state. */
export function FilterBar() {
  const filters = useAppStore((s) => s.filters);
  const setFilters = useAppStore((s) => s.setFilters);
  const resetFilters = useAppStore((s) => s.resetFilters);
  const undoFilters = useAppStore((s) => s.undoFilters);
  const canUndo = useAppStore((s) => s.filterHistory.length > 0);
  const { processes, summaries } = useAnalytics();

  const usernames = React.useMemo(
    () => [...summaries.map((s) => s.username)].sort(),
    [summaries],
  );

  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-medium">
          <Filter className="h-4 w-4 text-primary" /> Filters
        </div>
        <div className="flex gap-2">
          <Button size="sm" variant="ghost" onClick={undoFilters} disabled={!canUndo}>
            <Undo2 className="h-3.5 w-3.5" /> Undo
          </Button>
          <Button size="sm" variant="ghost" onClick={resetFilters}>
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="space-y-1">
          <Label>Search</Label>
          <Input
            value={filters.search}
            onChange={(e) => setFilters({ search: e.target.value })}
            placeholder="Any field…"
          />
        </div>
        <div className="space-y-1">
          <Label>Associate</Label>
          <Select
            value={filters.username ?? ""}
            onChange={(e) => setFilters({ username: e.target.value || null })}
          >
            <option value="">All</option>
            {usernames.map((u) => (
              <option key={u} value={u}>
                {u}
              </option>
            ))}
          </Select>
        </div>
        <div className="space-y-1">
          <Label>Pick Process</Label>
          <Select
            value={filters.pickProcess ?? ""}
            onChange={(e) => setFilters({ pickProcess: e.target.value || null })}
          >
            <option value="">All</option>
            {processes.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </Select>
        </div>
        <div className="space-y-1">
          <Label>Hour</Label>
          <Select
            value={filters.hour ?? ""}
            onChange={(e) => setFilters({ hour: e.target.value === "" ? null : Number(e.target.value) })}
          >
            <option value="">All</option>
            {Array.from({ length: 24 }, (_, h) => (
              <option key={h} value={h}>
                {String(h).padStart(2, "0")}:00
              </option>
            ))}
          </Select>
        </div>
        <div className="space-y-1">
          <Label>Min Idle (m)</Label>
          <Input
            type="number"
            min={0}
            value={filters.minIdle ?? ""}
            onChange={(e) => setFilters({ minIdle: e.target.value === "" ? null : Number(e.target.value) })}
            placeholder="0"
          />
        </div>
        <div className="space-y-1">
          <Label>Max Idle (m)</Label>
          <Input
            type="number"
            min={0}
            value={filters.maxIdle ?? ""}
            onChange={(e) => setFilters({ maxIdle: e.target.value === "" ? null : Number(e.target.value) })}
            placeholder="∞"
          />
        </div>
      </div>
    </div>
  );
}
