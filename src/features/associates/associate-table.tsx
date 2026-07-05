"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import {
  type ColumnDef,
  type SortingState,
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, ChevronsUpDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { BandBadge, StatusBadge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import type { AssociateSummary } from "@/types";
import { formatTime, formatMinutes, round1 } from "@/lib/time";
import { cn } from "@/lib/utils";

const columns: ColumnDef<AssociateSummary>[] = [
  {
    accessorKey: "username",
    header: "Username",
    cell: ({ row }) => (
      <div className="flex items-center gap-2.5">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-semibold text-primary">
          {row.original.username.slice(0, 2).toUpperCase()}
        </span>
        <span className="font-medium">{row.original.username}</span>
      </div>
    ),
  },
  { accessorKey: "totalPicks", header: "Picks", cell: (c) => <span className="tabular-nums">{c.getValue<number>()}</span> },
  { accessorKey: "firstPick", header: "First Pick", cell: (c) => <span className="tabular-nums text-muted-foreground">{formatTime(c.getValue<number>())}</span> },
  { accessorKey: "lastPick", header: "Last Pick", cell: (c) => <span className="tabular-nums text-muted-foreground">{formatTime(c.getValue<number>())}</span> },
  { accessorKey: "idleMinutes", header: "Idle Min", cell: (c) => <span className="tabular-nums font-medium text-[hsl(var(--warning))]">{round1(c.getValue<number>())}</span> },
  { accessorKey: "averageIdle", header: "Avg Idle", cell: (c) => <span className="tabular-nums">{round1(c.getValue<number>())}</span> },
  { accessorKey: "longestIdle", header: "Longest", cell: (c) => <span className="tabular-nums">{formatMinutes(c.getValue<number>())}</span> },
  { accessorKey: "idleEvents", header: "Events", cell: (c) => <span className="tabular-nums">{c.getValue<number>()}</span> },
  {
    accessorKey: "productivityScore",
    header: "Productivity",
    cell: ({ row }) => (
      <div className="flex items-center gap-2">
        <div className="w-16">
          <Progress value={row.original.productivityScore} />
        </div>
        <span className="tabular-nums text-xs font-medium">{row.original.productivityScore}</span>
        <BandBadge band={row.original.productivityBand} />
      </div>
    ),
  },
  { accessorKey: "status", header: "Status", cell: ({ row }) => <StatusBadge status={row.original.status} /> },
];

export function AssociateTable({ data }: { data: AssociateSummary[] }) {
  const router = useRouter();
  const [sorting, setSorting] = React.useState<SortingState>([{ id: "idleMinutes", desc: true }]);

  const table = useReactTable({
    data,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
    initialState: { pagination: { pageSize: 15 } },
  });

  return (
    <div className="rounded-lg border border-border bg-card">
      <div className="max-h-[65vh] overflow-auto">
        <table className="w-full text-sm">
          <thead className="sticky top-0 z-10 bg-card">
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id} className="border-b border-border">
                {hg.headers.map((header) => {
                  const sorted = header.column.getIsSorted();
                  return (
                    <th
                      key={header.id}
                      className="whitespace-nowrap px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide text-muted-foreground"
                    >
                      <button
                        className={cn(
                          "flex items-center gap-1.5",
                          header.column.getCanSort() && "cursor-pointer select-none hover:text-foreground",
                        )}
                        onClick={header.column.getToggleSortingHandler()}
                      >
                        {flexRender(header.column.columnDef.header, header.getContext())}
                        {header.column.getCanSort() &&
                          (sorted === "asc" ? (
                            <ArrowUp className="h-3 w-3" />
                          ) : sorted === "desc" ? (
                            <ArrowDown className="h-3 w-3" />
                          ) : (
                            <ChevronsUpDown className="h-3 w-3 opacity-40" />
                          ))}
                      </button>
                    </th>
                  );
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {table.getRowModel().rows.map((row) => (
              <tr
                key={row.id}
                onClick={() => router.push(`/associates/${encodeURIComponent(row.original.username)}`)}
                className="cursor-pointer border-b border-border/60 transition-colors last:border-0 hover:bg-accent/40"
              >
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id} className="whitespace-nowrap px-4 py-2.5">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            ))}
            {table.getRowModel().rows.length === 0 && (
              <tr>
                <td colSpan={columns.length} className="px-4 py-10 text-center text-sm text-muted-foreground">
                  No associates match the current filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between gap-3 border-t border-border px-4 py-3">
        <div className="text-xs text-muted-foreground">
          Page {table.getState().pagination.pageIndex + 1} of {table.getPageCount() || 1} ·{" "}
          {data.length} associates
        </div>
        <div className="flex items-center gap-2">
          <select
            className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            value={table.getState().pagination.pageSize}
            onChange={(e) => table.setPageSize(Number(e.target.value))}
          >
            {[15, 25, 50, 100].map((n) => (
              <option key={n} value={n}>
                {n} / page
              </option>
            ))}
          </select>
          <Button size="icon" variant="outline" onClick={() => table.previousPage()} disabled={!table.getCanPreviousPage()} aria-label="Previous page">
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <Button size="icon" variant="outline" onClick={() => table.nextPage()} disabled={!table.getCanNextPage()} aria-label="Next page">
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
      </div>
    </div>
  );
}
