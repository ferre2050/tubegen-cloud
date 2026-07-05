"use client";

import * as React from "react";
import Link from "next/link";
import {
  Activity,
  AlarmClock,
  Gauge,
  Hourglass,
  Layers,
  Timer,
  TrendingUp,
  Users,
} from "lucide-react";
import { useAppStore } from "@/store/useAppStore";
import { useAnalytics } from "@/hooks/useAnalytics";
import { EmptyState } from "@/components/empty-state";
import { KpiCard } from "@/features/dashboard/kpi-card";
import { ThresholdControl } from "@/components/layout/threshold-control";
import { ExportBar } from "@/features/reports/export-bar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { StatusBadge } from "@/components/ui/badge";
import { IdleByHourChart, TopIdleChart, PickVolumeChart } from "@/features/analytics/charts";
import { formatNumber, formatDecimal } from "@/lib/utils";
import { formatMinutes } from "@/lib/time";

export default function DashboardPage() {
  const hasData = useAppStore((s) => s.hasData);
  const { kpis, summaries, events, filtered } = useAnalytics();

  if (!hasData) return <EmptyState />;

  const topIdle = [...summaries].sort((a, b) => b.idleMinutes - a.idleMinutes).slice(0, 6);

  const cards = [
    { label: "Total Associates", value: formatNumber(kpis.totalAssociates), icon: Users, tone: "primary" as const, hint: "Distinct associates in the current view" },
    { label: "Total Picks", value: formatNumber(kpis.totalPicks), icon: Layers, tone: "primary" as const, hint: "All pick events after filters" },
    { label: "Total Idle Minutes", value: formatDecimal(kpis.totalIdleMinutes, 0), icon: Hourglass, tone: "warning" as const, hint: "Sum of gaps at or above threshold" },
    { label: "Avg Idle Minutes", value: formatDecimal(kpis.averageIdleMinutes), icon: Timer, tone: "warning" as const, hint: "Average length of an idle event" },
    { label: "Total Idle Events", value: formatNumber(kpis.totalIdleEvents), icon: AlarmClock, tone: "danger" as const, hint: "Count of gaps meeting the threshold" },
    { label: "Avg Picks / Associate", value: formatDecimal(kpis.averagePicksPerAssociate, 0), icon: Activity, tone: "success" as const, hint: "Mean pick volume per associate" },
    { label: "Longest Idle Gap", value: formatMinutes(kpis.longestIdleGap), icon: TrendingUp, tone: "danger" as const, hint: "Biggest single stall across all associates" },
    { label: "Current Threshold", value: `${kpis.threshold} min`, icon: Gauge, tone: "primary" as const, hint: "Gaps at or above this count as idle" },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-bold">Operations Overview</h2>
          <p className="text-sm text-muted-foreground">
            Analyzing {formatNumber(filtered.length)} pick records · {kpis.totalAssociates} associates
          </p>
        </div>
        <ExportBar />
      </div>

      {/* KPI grid */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-4">
        {cards.map((c, i) => (
          <KpiCard key={c.label} {...c} index={i} />
        ))}
      </div>

      {/* Threshold + top idle snapshot */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Idle Threshold</CardTitle>
          </CardHeader>
          <CardContent>
            <ThresholdControl />
            <p className="mt-4 text-xs text-muted-foreground">
              Adjusting the threshold instantly recalculates every metric, table and chart — no
              re-upload needed.
            </p>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader className="flex-row items-center justify-between pb-3">
            <CardTitle className="text-base">Highest Idle Associates</CardTitle>
            <Link href="/associates" className="text-xs font-medium text-primary hover:underline">
              View all →
            </Link>
          </CardHeader>
          <CardContent className="space-y-2">
            {topIdle.map((s) => (
              <Link
                key={s.username}
                href={`/associates/${encodeURIComponent(s.username)}`}
                className="flex items-center justify-between rounded-lg border border-border bg-background p-3 transition-colors hover:bg-accent/50"
              >
                <div className="flex items-center gap-3">
                  <span className="flex h-9 w-9 items-center justify-center rounded-full bg-primary/10 text-sm font-semibold text-primary">
                    {s.username.slice(0, 2).toUpperCase()}
                  </span>
                  <div>
                    <div className="text-sm font-medium">{s.username}</div>
                    <div className="text-xs text-muted-foreground">
                      {s.totalPicks} picks · {s.idleEvents} idle events
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <div className="text-right">
                    <div className="text-sm font-semibold tabular-nums text-[hsl(var(--warning))]">
                      {formatMinutes(s.idleMinutes)}
                    </div>
                    <div className="text-[10px] text-muted-foreground">idle</div>
                  </div>
                  <StatusBadge status={s.status} />
                </div>
              </Link>
            ))}
          </CardContent>
        </Card>
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <TopIdleChart summaries={summaries} />
        <IdleByHourChart events={events} />
      </div>
      <PickVolumeChart records={filtered} />
    </div>
  );
}
