"use client";

import { useAppStore } from "@/store/useAppStore";
import { useAnalytics } from "@/hooks/useAnalytics";
import { EmptyState } from "@/components/empty-state";
import { FilterBar } from "@/features/dashboard/filter-bar";
import { AssociateTable } from "@/features/associates/associate-table";
import { ExportBar } from "@/features/reports/export-bar";
import { formatNumber } from "@/lib/utils";

export default function AssociatesPage() {
  const hasData = useAppStore((s) => s.hasData);
  const { summaries } = useAnalytics();

  if (!hasData) return <EmptyState />;

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold">Associates</h2>
          <p className="text-sm text-muted-foreground">
            {formatNumber(summaries.length)} associates · click a row for a full activity breakdown
          </p>
        </div>
        <ExportBar />
      </div>
      <FilterBar />
      <AssociateTable data={summaries} />
    </div>
  );
}
