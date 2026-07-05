"use client";

import * as React from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Radar,
  RadarChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { AssociateSummary, IdleEvent, PickRecord } from "@/types";
import { idleMinutesByHour, pickVolumeByHour, idleEventDistribution } from "@/lib/analysis";
import { round1 } from "@/lib/time";

// Theme-aware color palette (single consistent system, WCAG-friendly).
const COLORS = {
  primary: "#3b82f6",
  primaryDim: "#60a5fa",
  success: "#22c55e",
  warning: "#f59e0b",
  danger: "#ef4444",
  purple: "#8b5cf6",
  cyan: "#06b6d4",
  grid: "hsl(var(--border))",
  axis: "hsl(var(--muted-foreground))",
};

const CATEGORICAL = [
  COLORS.primary,
  COLORS.success,
  COLORS.warning,
  COLORS.purple,
  COLORS.cyan,
  COLORS.danger,
];

function ChartTooltip({ active, payload, label, unit }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-card px-3 py-2 text-xs shadow-lg">
      {label != null && <div className="mb-1 font-medium">{label}</div>}
      {payload.map((p: any, i: number) => (
        <div key={i} className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color || p.fill }} />
          <span className="text-muted-foreground">{p.name}:</span>
          <span className="font-medium tabular-nums">
            {typeof p.value === "number" ? round1(p.value) : p.value}
            {unit ?? ""}
          </span>
        </div>
      ))}
    </div>
  );
}

function ChartFrame({
  title,
  description,
  children,
  className,
}: {
  title: string;
  description?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <Card className={`print-break ${className ?? ""}`}>
      <CardHeader className="pb-2">
        <CardTitle className="text-base">{title}</CardTitle>
        {description && <CardDescription>{description}</CardDescription>}
      </CardHeader>
      <CardContent className="pt-2">{children}</CardContent>
    </Card>
  );
}

const AXIS_PROPS = {
  stroke: COLORS.axis,
  fontSize: 11,
  tickLine: false,
  axisLine: false,
};

/** Top 10 associates by idle time (horizontal bars). */
export function TopIdleChart({ summaries }: { summaries: AssociateSummary[] }) {
  const data = React.useMemo(
    () =>
      [...summaries]
        .sort((a, b) => b.idleMinutes - a.idleMinutes)
        .slice(0, 10)
        .map((s) => ({ name: s.username, idle: round1(s.idleMinutes) })),
    [summaries],
  );
  return (
    <ChartFrame title="Top 10 by Idle Time" description="Associates with the most accumulated idle minutes">
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
          <CartesianGrid horizontal={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis type="number" {...AXIS_PROPS} />
          <YAxis type="category" dataKey="name" width={64} {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip unit="m" />} cursor={{ fill: "hsl(var(--accent))" }} />
          <Bar dataKey="idle" name="Idle" radius={[0, 4, 4, 0]} fill={COLORS.danger} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Idle minutes by hour of day (area). */
export function IdleByHourChart({ events }: { events: IdleEvent[] }) {
  const data = React.useMemo(() => idleMinutesByHour(events), [events]);
  return (
    <ChartFrame title="Idle Minutes by Hour" description="When idle time accumulates across the shift">
      <ResponsiveContainer width="100%" height={280}>
        <AreaChart data={data} margin={{ left: 0, right: 8 }}>
          <defs>
            <linearGradient id="idleGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={COLORS.warning} stopOpacity={0.5} />
              <stop offset="100%" stopColor={COLORS.warning} stopOpacity={0.05} />
            </linearGradient>
          </defs>
          <CartesianGrid vertical={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis dataKey="label" interval={2} {...AXIS_PROPS} />
          <YAxis {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip unit="m" />} />
          <Area
            type="monotone"
            dataKey="idleMinutes"
            name="Idle minutes"
            stroke={COLORS.warning}
            strokeWidth={2}
            fill="url(#idleGrad)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Pick volume by hour (bars). */
export function PickVolumeChart({ records }: { records: PickRecord[] }) {
  const data = React.useMemo(() => pickVolumeByHour(records), [records]);
  return (
    <ChartFrame title="Hourly Pick Volume" description="Total picks completed each hour">
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={data} margin={{ left: 0, right: 8 }}>
          <CartesianGrid vertical={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis dataKey="label" interval={2} {...AXIS_PROPS} />
          <YAxis {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip />} cursor={{ fill: "hsl(var(--accent))" }} />
          <Bar dataKey="picks" name="Picks" radius={[4, 4, 0, 0]} fill={COLORS.primary} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Distribution of idle-event durations (bars, colored ramp). */
export function DistributionChart({ events, threshold }: { events: IdleEvent[]; threshold: number }) {
  const data = React.useMemo(() => idleEventDistribution(events, threshold), [events, threshold]);
  return (
    <ChartFrame title="Idle Events Distribution" description="How long idle gaps tend to last">
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={data} margin={{ left: 0, right: 8 }}>
          <CartesianGrid vertical={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis dataKey="range" {...AXIS_PROPS} />
          <YAxis {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip />} cursor={{ fill: "hsl(var(--accent))" }} />
          <Bar dataKey="count" name="Events" radius={[4, 4, 0, 0]}>
            {data.map((_, i) => (
              <Cell key={i} fill={CATEGORICAL[i % CATEGORICAL.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Productivity ranking (top 10 by score). */
export function ProductivityChart({ summaries }: { summaries: AssociateSummary[] }) {
  const data = React.useMemo(
    () =>
      [...summaries]
        .sort((a, b) => b.productivityScore - a.productivityScore)
        .slice(0, 10)
        .map((s) => ({ name: s.username, score: s.productivityScore })),
    [summaries],
  );
  return (
    <ChartFrame title="Productivity Ranking" description="Top associates by productivity score">
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
          <CartesianGrid horizontal={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis type="number" domain={[0, 100]} {...AXIS_PROPS} />
          <YAxis type="category" dataKey="name" width={64} {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip />} cursor={{ fill: "hsl(var(--accent))" }} />
          <Bar dataKey="score" name="Score" radius={[0, 4, 4, 0]} fill={COLORS.success} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Longest idle gaps per associate (top 10). */
export function LongestGapsChart({ summaries }: { summaries: AssociateSummary[] }) {
  const data = React.useMemo(
    () =>
      [...summaries]
        .sort((a, b) => b.longestIdle - a.longestIdle)
        .slice(0, 10)
        .map((s) => ({ name: s.username, gap: round1(s.longestIdle) })),
    [summaries],
  );
  return (
    <ChartFrame title="Longest Idle Gaps" description="Single largest stall per associate (minutes)">
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
          <CartesianGrid horizontal={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis type="number" {...AXIS_PROPS} />
          <YAxis type="category" dataKey="name" width={64} {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip unit="m" />} cursor={{ fill: "hsl(var(--accent))" }} />
          <Bar dataKey="gap" name="Longest gap" radius={[0, 4, 4, 0]} fill={COLORS.purple} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Compare up to 6 associates across normalized metrics (radar). */
export function ComparisonChart({ summaries }: { summaries: AssociateSummary[] }) {
  const data = React.useMemo(() => {
    const top = [...summaries].sort((a, b) => b.totalPicks - a.totalPicks).slice(0, 5);
    const maxPicks = Math.max(1, ...top.map((s) => s.totalPicks));
    const maxIdle = Math.max(1, ...top.map((s) => s.idleMinutes));
    const maxGap = Math.max(1, ...top.map((s) => s.longestIdle));
    return {
      series: top.map((s) => s.username),
      metrics: [
        { metric: "Picks", ...Object.fromEntries(top.map((s) => [s.username, Math.round((s.totalPicks / maxPicks) * 100)])) },
        { metric: "Productivity", ...Object.fromEntries(top.map((s) => [s.username, s.productivityScore])) },
        { metric: "Low Idle", ...Object.fromEntries(top.map((s) => [s.username, Math.round((1 - s.idleMinutes / maxIdle) * 100)])) },
        { metric: "Short Gaps", ...Object.fromEntries(top.map((s) => [s.username, Math.round((1 - s.longestIdle / maxGap) * 100)])) },
      ],
    };
  }, [summaries]);

  return (
    <ChartFrame title="Associate Comparison" description="Normalized profile of the 5 busiest associates">
      <ResponsiveContainer width="100%" height={340}>
        <RadarChart data={data.metrics} outerRadius="72%">
          <PolarGrid stroke={COLORS.grid} />
          <PolarAngleAxis dataKey="metric" tick={{ fill: COLORS.axis, fontSize: 11 }} />
          <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
          {data.series.map((name, i) => (
            <Radar
              key={name}
              name={name}
              dataKey={name}
              stroke={CATEGORICAL[i % CATEGORICAL.length]}
              fill={CATEGORICAL[i % CATEGORICAL.length]}
              fillOpacity={0.12}
              strokeWidth={2}
            />
          ))}
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <RTooltip content={<ChartTooltip />} />
        </RadarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

/** Cumulative idle vs pick trend over the shift (dual line). */
export function TrendChart({ records, events }: { records: PickRecord[]; events: IdleEvent[] }) {
  const data = React.useMemo(() => {
    const picks = pickVolumeByHour(records);
    const idle = idleMinutesByHour(events);
    return picks.map((p, i) => ({ label: p.label, picks: p.picks, idle: Math.round(idle[i].idleMinutes) }));
  }, [records, events]);

  return (
    <ChartFrame title="Daily Trends" description="Pick volume and idle minutes across the day">
      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={data} margin={{ left: 0, right: 8 }}>
          <CartesianGrid vertical={false} stroke={COLORS.grid} strokeDasharray="3 3" />
          <XAxis dataKey="label" interval={2} {...AXIS_PROPS} />
          <YAxis {...AXIS_PROPS} />
          <RTooltip content={<ChartTooltip />} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Line type="monotone" dataKey="picks" name="Picks" stroke={COLORS.primary} strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="idle" name="Idle min" stroke={COLORS.warning} strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
