import { type ColumnDef, flexRender, getCoreRowModel, getSortedRowModel, type SortingState, useReactTable } from "@tanstack/react-table";
import { useMemo, useState } from "react";
import type { Holding } from "../api/client";
import { money, price, qty, signedPct, tone } from "../format";

export function HoldingsTable({
  holdings, selected, onSelect,
}: { holdings: Holding[]; selected: string | null; onSelect: (isin: string) => void }) {
  const [sorting, setSorting] = useState<SortingState>([{ id: "weight_pct", desc: true }]);

  const columns = useMemo<ColumnDef<Holding>[]>(() => [
    {
      accessorKey: "name", header: "Stock",
      cell: (c) => (
        <div className="min-w-0">
          <div className="truncate font-medium">{c.row.original.name}</div>
          <div className="truncate text-xs text-stone-500">
            {c.row.original.sector}
            {c.row.original.note && <span title="Has notes"> · 📝</span>}
          </div>
        </div>
      ),
    },
    { accessorKey: "quantity", header: "Qty", cell: (c) => qty(c.getValue<number>()) },
    { accessorKey: "avg_buy_price", header: "Avg buy", cell: (c) => price(c.getValue<number>()) },
    { accessorKey: "closing_price", header: "Price", cell: (c) => price(c.getValue<number>()) },
    { accessorKey: "closing_value", header: "Value", cell: (c) => money(c.getValue<number>()) },
    { accessorKey: "weight_pct", header: "Weight", cell: (c) => `${c.getValue<number>().toFixed(1)}%` },
    {
      accessorKey: "pnl_pct", header: "P&L",
      cell: (c) => (
        <span className={tone(c.row.original.unrealised_pnl)}>
          {signedPct(c.getValue<number>())}
          <span className="block text-xs">{money(c.row.original.unrealised_pnl)}</span>
        </span>
      ),
    },
  ], []);

  const table = useReactTable({
    data: holdings, columns, state: { sorting }, onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(), getSortedRowModel: getSortedRowModel(),
  });

  return (
    <div className="overflow-x-auto rounded-lg border border-stone-200 bg-white dark:border-stone-800 dark:bg-stone-900">
      <table className="w-full min-w-[44rem] text-sm">
        <thead className="border-b border-stone-200 text-left text-xs uppercase tracking-wide text-stone-500 dark:border-stone-800">
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id}>
              {hg.headers.map((h, i) => {
                const dir = h.column.getIsSorted();
                return (
                  <th key={h.id} scope="col" aria-sort={dir === "asc" ? "ascending" : dir === "desc" ? "descending" : "none"}
                      className={`px-3 py-2 font-medium ${i > 0 ? "text-right" : ""}`}>
                    <button type="button" onClick={h.column.getToggleSortingHandler()}
                            className="inline-flex items-center gap-1 uppercase tracking-wide hover:text-stone-900 dark:hover:text-stone-100">
                      {flexRender(h.column.columnDef.header, h.getContext())}
                      <span aria-hidden>{dir === "asc" ? "▲" : dir === "desc" ? "▼" : ""}</span>
                    </button>
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((row) => {
            const isin = row.original.isin;
            return (
              <tr key={row.id} tabIndex={0} aria-selected={selected === isin}
                  onClick={() => onSelect(isin)}
                  onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(isin); } }}
                  className={`cursor-pointer border-b border-stone-100 last:border-0 hover:bg-stone-50 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-stone-900 dark:border-stone-800 dark:hover:bg-stone-800/60 dark:focus-visible:outline-stone-100 ${selected === isin ? "bg-stone-100 dark:bg-stone-800" : ""}`}>
                {row.getVisibleCells().map((cell, i) => (
                  <td key={cell.id} className={`px-3 py-2.5 tabular-nums ${i > 0 ? "text-right" : ""}`}>
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
