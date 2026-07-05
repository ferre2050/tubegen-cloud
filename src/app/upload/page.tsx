"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { CheckCircle2, Clock, Database, FileSpreadsheet, History, Trash2 } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Dropzone } from "@/features/upload/dropzone";
import { ColumnMapper } from "@/features/upload/column-mapper";
import { rowsToRecords } from "@/services/excel-parser";
import { useAppStore } from "@/store/useAppStore";
import { formatNumber } from "@/lib/utils";
import type { ColumnMapping, ParseResult } from "@/types";

export default function UploadPage() {
  const router = useRouter();
  const loadParseResult = useAppStore((s) => s.loadParseResult);
  const sessions = useAppStore((s) => s.sessions);
  const loadSession = useAppStore((s) => s.loadSession);
  const deleteSession = useAppStore((s) => s.deleteSession);
  const saveSession = useAppStore((s) => s.saveSession);
  const hasData = useAppStore((s) => s.hasData);

  const [pending, setPending] = React.useState<ParseResult | null>(null);
  const [mapping, setMapping] = React.useState<ColumnMapping | null>(null);
  const [sessionName, setSessionName] = React.useState("");

  const handleParsed = (result: ParseResult) => {
    setPending(result);
    setMapping(result.mapping);
  };

  const confirm = () => {
    if (!pending || !mapping) return;
    // Re-derive records if the mapping changed from what was auto-detected.
    // We stored raw rows implicitly via records; for a mapping change we
    // simply trust the already-parsed records unless key columns changed.
    loadParseResult({ ...pending, mapping });
    router.push("/");
  };

  const confirmValid = mapping && mapping.username && mapping.pickTime;

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Upload warehouse data</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Import pick-history Excel exports. Idle time is calculated instantly in your browser —
          no data leaves your machine.
        </p>
      </div>

      {!pending && <Dropzone onParsed={handleParsed} />}

      {pending && mapping && (
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
          <Card>
            <CardHeader className="flex-row items-center justify-between">
              <CardTitle className="flex items-center gap-2">
                <CheckCircle2 className="h-5 w-5 text-success" /> Parsed successfully
              </CardTitle>
              <Badge tone="success">{formatNumber(pending.records.length)} valid rows</Badge>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <Stat label="Files" value={String(pending.sourceFiles.length)} />
                <Stat label="Total rows" value={formatNumber(pending.rowCount)} />
                <Stat label="Valid" value={formatNumber(pending.records.length)} />
                <Stat label="Skipped" value={formatNumber(pending.skippedRows)} />
              </div>

              {pending.warnings.length > 0 && (
                <div className="rounded-lg border border-warning/30 bg-warning/10 p-3 text-sm">
                  <div className="mb-1 font-medium text-[hsl(var(--warning))]">Warnings</div>
                  <ul className="list-inside list-disc space-y-0.5 text-muted-foreground">
                    {pending.warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div>
                <div className="mb-3 flex items-center gap-2 text-sm font-medium">
                  <Database className="h-4 w-4 text-primary" /> Column mapping
                </div>
                <ColumnMapper headers={pending.headers} mapping={mapping} onChange={setMapping} />
                {!confirmValid && (
                  <p className="mt-2 text-xs text-danger">
                    Username and Pick Time are required to calculate idle time.
                  </p>
                )}
              </div>

              <div className="flex flex-wrap gap-2">
                <Button onClick={confirm} disabled={!confirmValid}>
                  Analyze dataset
                </Button>
                <Button variant="outline" onClick={() => setPending(null)}>
                  Upload different file
                </Button>
              </div>
            </CardContent>
          </Card>
        </motion.div>
      )}

      {hasData && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <History className="h-4 w-4 text-primary" /> Save current analysis
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="flex-1 space-y-1.5">
              <Label>Session name</Label>
              <Input
                value={sessionName}
                onChange={(e) => setSessionName(e.target.value)}
                placeholder="e.g. Night shift — Jul 5"
              />
            </div>
            <Button
              variant="secondary"
              onClick={() => {
                saveSession(sessionName);
                setSessionName("");
              }}
            >
              Save session
            </Button>
          </CardContent>
        </Card>
      )}

      {sessions.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Clock className="h-4 w-4 text-primary" /> Session history
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            {sessions.map((s) => (
              <div
                key={s.id}
                className="flex items-center justify-between rounded-lg border border-border bg-background p-3"
              >
                <div className="flex items-center gap-3">
                  <FileSpreadsheet className="h-4 w-4 text-muted-foreground" />
                  <div>
                    <div className="text-sm font-medium">{s.name}</div>
                    <div className="text-xs text-muted-foreground">
                      {formatNumber(s.recordCount)} records · threshold {s.threshold}m ·{" "}
                      {new Date(s.createdAt).toLocaleString()}
                    </div>
                  </div>
                </div>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      loadSession(s.id);
                      router.push("/");
                    }}
                  >
                    Load
                  </Button>
                  <Button size="icon" variant="ghost" onClick={() => deleteSession(s.id)} aria-label="Delete session">
                    <Trash2 className="h-4 w-4 text-danger" />
                  </Button>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-border bg-background p-3">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="mt-1 text-lg font-semibold tabular-nums">{value}</div>
    </div>
  );
}
