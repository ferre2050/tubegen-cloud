"use client";

import * as React from "react";
import { Download, FileDown, FileSpreadsheet, Printer } from "lucide-react";
import { Button } from "@/components/ui/button";
import { exportAssociatesCsv, exportPdf, exportWorkbook } from "@/services/export";
import { useAnalytics } from "@/hooks/useAnalytics";

/** Reusable export toolbar wired to the current filtered analytics. */
export function ExportBar() {
  const { kpis, summaries, events } = useAnalytics();
  const [open, setOpen] = React.useState(false);

  return (
    <div className="relative no-print">
      <Button variant="outline" size="sm" onClick={() => setOpen((o) => !o)}>
        <Download className="h-4 w-4" /> Export
      </Button>
      {open && (
        <>
          <div className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
          <div className="absolute right-0 z-20 mt-2 w-52 overflow-hidden rounded-lg border border-border bg-card shadow-lg">
            <button
              className="flex w-full items-center gap-2 px-3 py-2.5 text-sm hover:bg-accent"
              onClick={() => {
                exportWorkbook(kpis, summaries, events);
                setOpen(false);
              }}
            >
              <FileSpreadsheet className="h-4 w-4 text-success" /> Excel workbook
            </button>
            <button
              className="flex w-full items-center gap-2 px-3 py-2.5 text-sm hover:bg-accent"
              onClick={() => {
                exportAssociatesCsv(summaries);
                setOpen(false);
              }}
            >
              <FileDown className="h-4 w-4 text-primary" /> Associates CSV
            </button>
            <button
              className="flex w-full items-center gap-2 px-3 py-2.5 text-sm hover:bg-accent"
              onClick={() => {
                exportPdf();
                setOpen(false);
              }}
            >
              <Printer className="h-4 w-4 text-muted-foreground" /> Print / PDF
            </button>
          </div>
        </>
      )}
    </div>
  );
}
