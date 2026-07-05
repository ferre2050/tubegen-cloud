"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

/** Lightweight CSS tooltip — no external dependency, keyboard accessible. */
export function Tooltip({
  content,
  children,
  className,
}: {
  content: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span className={cn("group/tt relative inline-flex", className)} tabIndex={0}>
      {children}
      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-50 mb-2 -translate-x-1/2 whitespace-nowrap rounded-md bg-foreground px-2.5 py-1.5 text-xs font-medium text-background opacity-0 shadow-lg transition-opacity duration-150 group-hover/tt:opacity-100 group-focus/tt:opacity-100"
      >
        {content}
      </span>
    </span>
  );
}
