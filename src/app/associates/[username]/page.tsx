"use client";

import * as React from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  AlarmClock,
  ArrowLeft,
  Clock,
  Hourglass,
  Layers,
  Timer,
} from "lucide-react";
import { useAppStore } from "@/store/useAppStore";
import { useAssociate } from "@/hooks/useAnalytics";
import { EmptyState } from "@/components/empty-state";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge, BandBadge, StatusBadge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { IdleByHourChart, PickVolumeChart } from "@/features/analytics/charts";
import { IdleHeatmap } from "@/features/associates/idle-heatmap";
import { exportIdleEventsCsv } from "@/services/export";
import { formatTime, formatMinutes, round1 } from "@/lib/time";
import { formatNumber } from "@/lib/utils";

const MS_PER_MINUTE = 60_000;

export default function AssociateDetailPage() {
  const params = useParams();
  const username = decodeURIComponent(String(params.username));
  const hasData = useAppStore((s) => s.hasData);
  const threshold = useAppStore((s) => s.threshold);
  const { records, summary, events, byHour, pickVolume } = useAssociate(username);

  void byHour;
  void pickVolume;

  if (!hasData) return <EmptyState />;

  if (!summary) {
    return (
      <EmptyState
        title="Associate not found"
        description={`No pick records for "${username}" in the current dataset.`}
      />
    );
  }

  // Build the per-pick timeline (each pick with idle gap to previous).
  const timeline = records.map((rec, i) => {
    const prev = i > 0 ? records[i - 1] : null;
    const gap = prev ? (rec.timestamp - prev.timestamp) / MS_PER_MINUTE : 0;
    return {
      rec,
      prevTimestamp: prev?.timestamp ?? null,
      gap,
      isIdle: prev ? gap >= threshold : false,
    };
  });

  const stats = [
    { label: "Total Picks", value: formatNumber(summary.totalPicks), icon: Layers },
    { label: "Idle Minutes", value: formatMinutes(summary.idleMinutes), icon: Hourglass },
    { label: "Idle Events", value: formatNumber(summary.idleEvents), icon: AlarmClock },
    { label: "Longest Idle", value: formatMinutes(summary.longestIdle), icon: Timer },
  ];

  return (
    <div className="space-y-6">
      <Link href="/associates" className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground">
        <ArrowLeft className="h-4 w-4" /> Back to associates
      </Link>

      {/* Header card */}
      <Card>
        <CardContent className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-4">
            <span className="flex h-14 w-14 items-center justify-center rounded-xl bg-primary/10 text-lg font-bold text-primary">
              {username.slice(0, 2).toUpperCase()}
            </span>
            <div>
              <h2 className="text-2xl font-bold">{username}</h2>
              <div className="mt-1 flex flex-wrap items-center gap-2">
                <StatusBadge status={summary.status} />
                <BandBadge band={summary.productivityBand} />
                <Badge tone="muted">
                  <Clock className="h-3 w-3" />
                  {formatTime(summary.firstPick)}–{formatTime(summary.lastPick)}
                </Badge>
              </div>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <div className="text-center">
              <div className="text-3xl font-bold text-primary tabular-nums">{summary.productivityScore}</div>
              <div className="text-xs text-muted-foreground">Productivity</div>
            </div>
            <div className="w-28">
              <Progress value={summary.productivityScore} />
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Stat cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {stats.map(({ label, value, icon: Icon }) => (
          <div key={label} className="rounded-lg border border-border bg-card p-4">
            <div className="flex items-center justify-between">
              <span className="text-xs text-muted-foreground">{label}</span>
              <Icon className="h-4 w-4 text-muted-foreground" />
            </div>
            <div className="mt-2 text-xl font-bold tabular-nums">{value}</div>
          </div>
        ))}
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <IdleByHourChart events={events} />
        <PickVolumeChart records={records} />
      </div>

      {/* Heatmap */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-base">Idle Heatmap by Hour</CardTitle>
        </CardHeader>
        <CardContent>
          <IdleHeatmap events={events} />
        </CardContent>
      </Card>

      {/* Timeline table */}
      <Card>
        <CardHeader className="flex-row items-center justify-between pb-3">
          <CardTitle className="text-base">Pick Timeline</CardTitle>
          <Button size="sm" variant="outline" onClick={() => exportIdleEventsCsv(events)}>
            Export idle log
          </Button>
        </CardHeader>
        <CardContent className="p-0">
          <div className="max-h-[60vh] overflow-auto">
            <table className="w-full text-sm">
              <thead className="sticky top-0 z-10 bg-card">
                <tr className="border-b border-border text-xs uppercase tracking-wide text-muted-foreground">
                  <th className="px-4 py-3 text-left">#</th>
                  <th className="px-4 py-3 text-left">Pick Time</th>
                  <th className="px-4 py-3 text-left">Previous</th>
                  <th className="px-4 py-3 text-left">Gap</th>
                  <th className="px-4 py-3 text-left">Tote</th>
                  <th className="px-4 py-3 text-left">Bin</th>
                  <th className="px-4 py-3 text-left">Process</th>
                  <th className="px-4 py-3 text-left">Idle?</th>
                </tr>
              </thead>
              <tbody>
                {timeline.map((t, i) => (
                  <tr key={t.rec.id} className="border-b border-border/60 last:border-0 hover:bg-accent/30">
                    <td className="px-4 py-2 tabular-nums text-muted-foreground">{i + 1}</td>
                    <td className="px-4 py-2 font-medium tabular-nums">{formatTime(t.rec.timestamp)}</td>
                    <td className="px-4 py-2 tabular-nums text-muted-foreground">
                      {t.prevTimestamp ? formatTime(t.prevTimestamp) : "—"}
                    </td>
                    <td className="px-4 py-2 tabular-nums">
                      <span className={t.isIdle ? "font-semibold text-[hsl(var(--warning))]" : "text-muted-foreground"}>
                        {i === 0 ? "—" : `${round1(t.gap)}m`}
                      </span>
                    </td>
                    <td className="px-4 py-2 text-muted-foreground">{t.rec.tote || "—"}</td>
                    <td className="px-4 py-2 text-muted-foreground">{t.rec.bin || "—"}</td>
                    <td className="px-4 py-2 text-muted-foreground">{t.rec.pickProcess}</td>
                    <td className="px-4 py-2">
                      {t.isIdle ? (
                        <Badge tone="danger">Idle · {formatMinutes(t.gap)}</Badge>
                      ) : i === 0 ? (
                        <Badge tone="muted">First</Badge>
                      ) : (
                        <Badge tone="success">Active</Badge>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
