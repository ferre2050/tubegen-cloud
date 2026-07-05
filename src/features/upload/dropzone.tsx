"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { FileSpreadsheet, FileUp, Loader2, Sparkles, UploadCloud } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import { parseFiles } from "@/services/excel-parser";
import { generateMockRecords } from "@/lib/mock-data";
import { detectMapping } from "@/services/excel-parser";
import { useAppStore } from "@/store/useAppStore";
import { useRouter } from "next/navigation";
import type { ParseResult } from "@/types";

const ACCEPTED = [".xlsx", ".xls", ".csv"];

function isAccepted(file: File) {
  const lower = file.name.toLowerCase();
  return ACCEPTED.some((ext) => lower.endsWith(ext));
}

export function Dropzone({ onParsed }: { onParsed: (result: ParseResult) => void }) {
  const router = useRouter();
  const loadParseResult = useAppStore((s) => s.loadParseResult);
  const [dragging, setDragging] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const [progress, setProgress] = React.useState(0);
  const [error, setError] = React.useState<string | null>(null);
  const inputRef = React.useRef<HTMLInputElement>(null);

  const handleFiles = React.useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList).filter(isAccepted);
      if (files.length === 0) {
        setError("Unsupported file type. Please upload .xlsx, .xls or .csv files.");
        return;
      }
      setError(null);
      setBusy(true);
      setProgress(0);
      try {
        const result = await parseFiles(files, (f) => setProgress(Math.round(f * 100)));
        if (result.records.length === 0) {
          setError(
            result.warnings[0] ??
              "No valid rows found. Check that Username and Pick Time columns exist.",
          );
          setBusy(false);
          return;
        }
        onParsed(result);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to parse file.");
      } finally {
        setBusy(false);
      }
    },
    [onParsed],
  );

  const loadSample = React.useCallback(() => {
    setBusy(true);
    setError(null);
    // Simulate a brief processing pass for realism.
    setTimeout(() => {
      const records = generateMockRecords({ associates: 14, picksPer: 60 });
      const mapping = detectMapping(["Username", "Tote", "Bin", "Pick Process", "Pick Time"]);
      const result: ParseResult = {
        records,
        headers: ["Username", "Tote", "Bin", "Pick Process", "Pick Time"],
        mapping,
        sourceFiles: ["sample-data.xlsx"],
        rowCount: records.length,
        skippedRows: 0,
        warnings: [],
      };
      loadParseResult(result);
      setBusy(false);
      router.push("/");
    }, 400);
  }, [loadParseResult, router]);

  return (
    <div className="space-y-4">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
        className={cn(
          "relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-10 text-center transition-colors",
          dragging ? "border-primary bg-primary/5" : "border-border hover:border-primary/50 hover:bg-accent/40",
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".xlsx,.xls,.csv"
          multiple
          className="hidden"
          onChange={(e) => e.target.files && handleFiles(e.target.files)}
        />
        <motion.div
          initial={{ scale: 0.9, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          className="flex h-16 w-16 items-center justify-center rounded-full bg-primary/10 text-primary"
        >
          {busy ? <Loader2 className="h-7 w-7 animate-spin" /> : <UploadCloud className="h-7 w-7" />}
        </motion.div>
        <h3 className="mt-4 text-lg font-semibold">
          {busy ? "Processing…" : "Drag & drop Excel files"}
        </h3>
        <p className="mt-1 max-w-md text-sm text-muted-foreground">
          Upload one or more warehouse pick-history exports (.xlsx, .xls, .csv). Columns are
          auto-detected; you can remap them after parsing.
        </p>
        {!busy && (
          <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
            <Button size="sm">
              <FileUp className="h-4 w-4" /> Browse files
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={(e) => {
                e.stopPropagation();
                loadSample();
              }}
            >
              <Sparkles className="h-4 w-4" /> Load sample data
            </Button>
          </div>
        )}

        {busy && (
          <div className="mt-5 w-full max-w-xs">
            <Progress value={progress} />
            <p className="mt-2 text-xs text-muted-foreground">{progress}%</p>
          </div>
        )}
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-danger/30 bg-danger/10 p-3 text-sm text-danger">
          <FileSpreadsheet className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
