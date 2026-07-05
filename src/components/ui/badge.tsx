import * as React from "react";
import { cn } from "@/lib/utils";
import type { AssociateStatus, ProductivityBand } from "@/types";

type Tone = "default" | "success" | "warning" | "danger" | "muted" | "primary";

const tones: Record<Tone, string> = {
  default: "bg-secondary text-secondary-foreground",
  primary: "bg-primary/15 text-primary",
  success: "bg-success/15 text-success",
  warning: "bg-warning/15 text-[hsl(var(--warning))]",
  danger: "bg-danger/15 text-danger",
  muted: "bg-muted text-muted-foreground",
};

export function Badge({
  tone = "default",
  className,
  children,
}: {
  tone?: Tone;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium",
        tones[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

const STATUS_TONE: Record<AssociateStatus, Tone> = {
  Active: "success",
  "Moderate Idle": "warning",
  "High Idle": "danger",
};

const STATUS_DOT: Record<AssociateStatus, string> = {
  Active: "bg-success",
  "Moderate Idle": "bg-[hsl(var(--warning))]",
  "High Idle": "bg-danger",
};

export function StatusBadge({ status }: { status: AssociateStatus }) {
  return (
    <Badge tone={STATUS_TONE[status]}>
      <span className={cn("h-1.5 w-1.5 rounded-full", STATUS_DOT[status])} />
      {status}
    </Badge>
  );
}

const BAND_TONE: Record<ProductivityBand, Tone> = {
  Excellent: "success",
  Good: "primary",
  Average: "warning",
  "Needs Attention": "danger",
};

export function BandBadge({ band }: { band: ProductivityBand }) {
  return <Badge tone={BAND_TONE[band]}>{band}</Badge>;
}
