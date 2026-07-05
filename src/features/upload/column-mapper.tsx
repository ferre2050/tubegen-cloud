"use client";

import * as React from "react";
import { Label, Select } from "@/components/ui/input";
import type { CanonicalField, ColumnMapping } from "@/types";

const FIELDS: { key: CanonicalField; label: string; required?: boolean }[] = [
  { key: "username", label: "Username", required: true },
  { key: "pickTime", label: "Pick Time", required: true },
  { key: "tote", label: "Tote" },
  { key: "bin", label: "Bin" },
  { key: "pickProcess", label: "Pick Process" },
];

/** Lets the user override auto-detected column → field mapping. */
export function ColumnMapper({
  headers,
  mapping,
  onChange,
}: {
  headers: string[];
  mapping: ColumnMapping;
  onChange: (mapping: ColumnMapping) => void;
}) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {FIELDS.map(({ key, label, required }) => (
        <div key={key} className="space-y-1.5">
          <Label>
            {label}
            {required && <span className="ml-1 text-danger">*</span>}
          </Label>
          <Select
            value={mapping[key]}
            onChange={(e) => onChange({ ...mapping, [key]: e.target.value })}
          >
            <option value="">— none —</option>
            {headers.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </Select>
        </div>
      ))}
    </div>
  );
}
