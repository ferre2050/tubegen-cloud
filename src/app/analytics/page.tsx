"use client";

import { useAppStore } from "@/store/useAppStore";
import { useAnalytics } from "@/hooks/useAnalytics";
import { EmptyState } from "@/components/empty-state";
import { FilterBar } from "@/features/dashboard/filter-bar";
import { ExportBar } from "@/features/reports/export-bar";
import {
  ComparisonChart,
  DistributionChart,
  IdleByHourChart,
  LongestGapsChart,
  PickVolumeChart,
  ProductivityChart,
  TopIdleChart,
  TrendChart,
} from "@/features/analytics/charts";

export default function AnalyticsPage() {
  const hasData = useAppStore((s) => s.hasData);
  const { summaries, events, filtered, threshold } = useAnalytics();

  if (!hasData) return <EmptyState />;

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold">Analytics</h2>
          <p className="text-sm text-muted-foreground">
            Interactive charts — every visual updates instantly when you change filters or threshold.
          </p>
        </div>
        <ExportBar />
      </div>

      <FilterBar />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <TopIdleChart summaries={summaries} />
        <ProductivityChart summaries={summaries} />
        <IdleByHourChart events={events} />
        <PickVolumeChart records={filtered} />
        <DistributionChart events={events} threshold={threshold} />
        <LongestGapsChart summaries={summaries} />
        <ComparisonChart summaries={summaries} />
        <TrendChart records={filtered} events={events} />
      </div>
    </div>
  );
}
