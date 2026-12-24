import type { Portfolio } from "../api/client";
import { signedPct } from "../format";

export function SectorBars({ sectors }: { sectors: Portfolio["sectors"] }) {
  return (
    <section aria-label="Sector allocation" className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
      <h2 className="text-sm font-medium">Sector allocation</h2>
      <ul className="mt-3 space-y-2">
        {sectors.map((s) => (
          <li key={s.sector} className="grid grid-cols-[9rem_1fr_3.5rem] items-center gap-3 text-sm">
            <span className="truncate" title={s.sector}>{s.sector}</span>
            <span className="h-2 rounded-full bg-stone-100 dark:bg-stone-800">
              <span
                className="block h-2 rounded-full bg-stone-700 dark:bg-stone-300"
                style={{ width: `${Math.min(100, s.weight_pct)}%` }}
              />
            </span>
            <span className="text-right tabular-nums">{signedPct(s.weight_pct).replace(/^\+/, "")}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
