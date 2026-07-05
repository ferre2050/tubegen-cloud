"use client";

import * as React from "react";
import { ThemeProvider } from "next-themes";
import { useAppStore } from "@/store/useAppStore";

/** Hydrates persisted sessions/settings on first mount. */
function StoreHydrator() {
  const hydrate = useAppStore((s) => s.hydrate);
  React.useEffect(() => {
    hydrate();
  }, [hydrate]);
  return null;
}

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <ThemeProvider attribute="class" defaultTheme="dark" enableSystem={false} disableTransitionOnChange>
      <StoreHydrator />
      {children}
    </ThemeProvider>
  );
}
