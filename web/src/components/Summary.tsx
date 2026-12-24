import type { Portfolio } from "../api/client";
import { money, signedMoney, signedPct, tone } from "../format";

function Stat({ label, value, sub, subClass }: { label: string; value: string; sub?: string; subClass?: string }) {
  return (
    <div className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
      <div className="text-xs uppercase tracking-wide text-stone-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums">{value}</div>
      {sub && <div className={`mt-0.5 text-sm tabular-nums ${subClass ?? "text-stone-500"}`}>{sub}</div>}
    </div>
  );
}

export function Summary({ totals }: { totals: Portfolio["totals"] }) {
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
      <Stat label="Current value" value={money(totals.current_value)} />
      <Stat label="Invested" value={money(totals.invested)} />
      <Stat
        label="Unrealised P&L"
        value={signedMoney(totals.unrealised_pnl)}
        sub={signedPct(totals.pnl_pct)}
        subClass={tone(totals.unrealised_pnl)}
      />
      <Stat
        label="Holdings"
        value={String(totals.holdings_count)}
        sub={`${totals.losers_count} in loss`}
        subClass={totals.losers_count > totals.holdings_count / 2 ? "text-red-700 dark:text-red-400" : undefined}
      />
    </div>
  );
}
