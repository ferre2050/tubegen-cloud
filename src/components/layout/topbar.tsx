"use client";

import * as React from "react";
import { usePathname, useRouter } from "next/navigation";
import { Menu, Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { ThemeToggle } from "./theme-toggle";
import { ThresholdControl } from "./threshold-control";
import { useAppStore } from "@/store/useAppStore";

const TITLES: Record<string, string> = {
  "/": "Operations Dashboard",
  "/associates": "Associates",
  "/analytics": "Analytics",
  "/leaderboard": "Leaderboard",
  "/upload": "Upload & Data",
};

export function Topbar({ onMenu }: { onMenu: () => void }) {
  const pathname = usePathname();
  const router = useRouter();
  const search = useAppStore((s) => s.filters.search);
  const setFilters = useAppStore((s) => s.setFilters);
  const hasData = useAppStore((s) => s.hasData);
  const inputRef = React.useRef<HTMLInputElement>(null);

  const title =
    TITLES[pathname] ?? (pathname.startsWith("/associates/") ? "Associate Detail" : "IdleTrack");

  // Keyboard shortcuts: "/" focus search, "t" theme (handled in toggle), "u" upload
  React.useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "/") {
        e.preventDefault();
        inputRef.current?.focus();
      } else if (e.key.toLowerCase() === "u") {
        router.push("/upload");
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [router]);

  return (
    <header className="sticky top-0 z-20 border-b border-border bg-background/80 backdrop-blur no-print">
      <div className="flex h-16 items-center gap-3 px-4 lg:px-6">
        <button className="lg:hidden" onClick={onMenu} aria-label="Open menu">
          <Menu className="h-5 w-5" />
        </button>

        <h1 className="text-base font-semibold sm:text-lg">{title}</h1>

        <div className="ml-auto flex items-center gap-2 sm:gap-3">
          <div className="relative hidden sm:block">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              ref={inputRef}
              value={search}
              onChange={(e) => setFilters({ search: e.target.value })}
              placeholder="Search associates…  ( / )"
              className="w-44 pl-9 md:w-64"
              disabled={!hasData}
            />
          </div>
          <div className="hidden md:block">
            <ThresholdControl compact />
          </div>
          <ThemeToggle />
        </div>
      </div>

      {/* Mobile search + threshold */}
      <div className="flex items-center gap-2 px-4 pb-3 sm:hidden">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={search}
            onChange={(e) => setFilters({ search: e.target.value })}
            placeholder="Search…"
            className="pl-9"
            disabled={!hasData}
          />
        </div>
      </div>
    </header>
  );
}
