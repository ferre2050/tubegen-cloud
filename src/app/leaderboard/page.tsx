"use client";

import * as React from "react";
import Link from "next/link";
import { Award, Crown, Medal, Trophy } from "lucide-react";
import { useAppStore } from "@/store/useAppStore";
import { useAnalytics } from "@/hooks/useAnalytics";
import { EmptyState } from "@/components/empty-state";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { BandBadge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { formatMinutes, round1 } from "@/lib/time";
import type { AssociateSummary } from "@/types";

type RankKey = "productivity" | "lowestIdle" | "mostPicks" | "leastEvents";

const RANKINGS: { key: RankKey; label: string; describe: (s: AssociateSummary) => string; sort: (a: AssociateSummary, b: AssociateSummary) => number }[] = [
  {
    key: "productivity",
    label: "Highest Productivity",
    describe: (s) => `${s.productivityScore} score`,
    sort: (a, b) => b.productivityScore - a.productivityScore,
  },
  {
    key: "lowestIdle",
    label: "Lowest Idle Time",
    describe: (s) => `${formatMinutes(s.idleMinutes)} idle`,
    sort: (a, b) => a.idleMinutes - b.idleMinutes,
  },
  {
    key: "mostPicks",
    label: "Highest Picks",
    describe: (s) => `${s.totalPicks} picks`,
    sort: (a, b) => b.totalPicks - a.totalPicks,
  },
  {
    key: "leastEvents",
    label: "Least Idle Events",
    describe: (s) => `${s.idleEvents} events`,
    sort: (a, b) => a.idleEvents - b.idleEvents,
  },
];

const MEDAL = ["text-yellow-500", "text-slate-400", "text-amber-700"];

export default function LeaderboardPage() {
  const hasData = useAppStore((s) => s.hasData);
  const { summaries } = useAnalytics();
  const [ranking, setRanking] = React.useState<RankKey>("productivity");

  if (!hasData) return <EmptyState />;

  const active = RANKINGS.find((r) => r.key === ranking)!;
  const ranked = [...summaries].sort(active.sort);
  const podium = ranked.slice(0, 3);
  const rest = ranked.slice(3, 20);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold">Leaderboard</h2>
        <p className="text-sm text-muted-foreground">Rank associates by the metric that matters to your shift.</p>
      </div>

      {/* Ranking selector */}
      <div className="flex flex-wrap gap-2">
        {RANKINGS.map((r) => (
          <button
            key={r.key}
            onClick={() => setRanking(r.key)}
            className={cn(
              "rounded-full border px-3.5 py-1.5 text-sm font-medium transition-colors",
              ranking === r.key
                ? "border-primary bg-primary/10 text-primary"
                : "border-border text-muted-foreground hover:bg-accent",
            )}
          >
            {r.label}
          </button>
        ))}
      </div>

      {/* Podium */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {podium.map((s, i) => (
          <Link key={s.username} href={`/associates/${encodeURIComponent(s.username)}`}>
            <Card
              className={cn(
                "relative overflow-hidden transition-transform hover:-translate-y-0.5",
                i === 0 && "sm:order-2 ring-2 ring-yellow-500/40",
                i === 1 && "sm:order-1 sm:mt-6",
                i === 2 && "sm:order-3 sm:mt-6",
              )}
            >
              <CardContent className="flex flex-col items-center p-6 text-center">
                {i === 0 ? (
                  <Crown className={cn("h-7 w-7", MEDAL[0])} />
                ) : (
                  <Medal className={cn("h-6 w-6", MEDAL[i])} />
                )}
                <span className="mt-3 flex h-14 w-14 items-center justify-center rounded-full bg-primary/10 text-lg font-bold text-primary">
                  {s.username.slice(0, 2).toUpperCase()}
                </span>
                <div className="mt-2 font-semibold">{s.username}</div>
                <div className="text-sm text-muted-foreground">{active.describe(s)}</div>
                <div className="mt-2">
                  <BandBadge band={s.productivityBand} />
                </div>
              </CardContent>
            </Card>
          </Link>
        ))}
      </div>

      {/* Remaining ranks */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <Trophy className="h-4 w-4 text-primary" /> Full ranking
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-1.5">
          {rest.map((s, i) => (
            <Link
              key={s.username}
              href={`/associates/${encodeURIComponent(s.username)}`}
              className="flex items-center justify-between rounded-lg border border-border bg-background p-3 transition-colors hover:bg-accent/40"
            >
              <div className="flex items-center gap-3">
                <span className="w-6 text-center text-sm font-semibold text-muted-foreground tabular-nums">
                  {i + 4}
                </span>
                <span className="flex h-8 w-8 items-center justify-center rounded-full bg-primary/10 text-xs font-semibold text-primary">
                  {s.username.slice(0, 2).toUpperCase()}
                </span>
                <span className="text-sm font-medium">{s.username}</span>
              </div>
              <div className="flex items-center gap-3 text-sm">
                <span className="tabular-nums text-muted-foreground">{active.describe(s)}</span>
                <Award className="h-4 w-4 text-muted-foreground/50" />
              </div>
            </Link>
          ))}
          {rest.length === 0 && (
            <p className="py-6 text-center text-sm text-muted-foreground">
              Only {podium.length} associate(s) in the current view.
            </p>
          )}
        </CardContent>
      </Card>

      <p className="text-xs text-muted-foreground">
        Productivity score (0–100) blends idle ratio, pick volume, longest gap and idle frequency.
        Showing top {ranked.length > 20 ? 20 : ranked.length} of {ranked.length}. Value:{" "}
        {round1(ranked[0]?.productivityScore ?? 0)}.
      </p>
    </div>
  );
}
