"use client";

import * as React from "react";
import { motion } from "framer-motion";
import type { LucideIcon } from "lucide-react";
import { Tooltip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

export interface KpiCardProps {
  label: string;
  value: string;
  icon: LucideIcon;
  hint?: string;
  tone?: "primary" | "success" | "warning" | "danger";
  index?: number;
}

const TONES = {
  primary: "text-primary bg-primary/10",
  success: "text-success bg-success/10",
  warning: "text-[hsl(var(--warning))] bg-warning/10",
  danger: "text-danger bg-danger/10",
};

export function KpiCard({ label, value, icon: Icon, hint, tone = "primary", index = 0 }: KpiCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.04, duration: 0.3 }}
      className="print-break rounded-lg border border-border bg-card p-4 shadow-sm transition-shadow hover:shadow-md"
    >
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
          {label}
          {hint && (
            <Tooltip content={hint}>
              <span className="cursor-help text-muted-foreground/60">ⓘ</span>
            </Tooltip>
          )}
        </div>
        <span className={cn("flex h-8 w-8 items-center justify-center rounded-lg", TONES[tone])}>
          <Icon className="h-4 w-4" />
        </span>
      </div>
      <div className="mt-3 text-2xl font-bold tabular-nums tracking-tight">{value}</div>
    </motion.div>
  );
}
