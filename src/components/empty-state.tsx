"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { PackageOpen, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";

export function EmptyState({
  title = "No data loaded yet",
  description = "Upload a warehouse pick-history Excel file to start analyzing associate idle time.",
}: {
  title?: string;
  description?: string;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="flex min-h-[60vh] flex-col items-center justify-center rounded-xl border border-dashed border-border bg-card/40 p-10 text-center"
    >
      <div className="flex h-16 w-16 items-center justify-center rounded-full bg-primary/10 text-primary">
        <PackageOpen className="h-8 w-8" />
      </div>
      <h2 className="mt-5 text-xl font-semibold">{title}</h2>
      <p className="mt-2 max-w-sm text-sm text-muted-foreground">{description}</p>
      <Link href="/upload" className="mt-6">
        <Button>
          <Upload className="h-4 w-4" /> Upload data
        </Button>
      </Link>
    </motion.div>
  );
}
