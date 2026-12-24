import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, errorMessage, uploadMacroIndicators } from "../api/client";

export function MacroCockpit() {
  const qc = useQueryClient();
  const [notice, setNotice] = useState<string | null>(null);

  const macro = useQuery({
    queryKey: ["macro"],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/macro");
      if (error) throw new Error(errorMessage(error));
      return data!;
    },
  });

  const refresh = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/macro/refresh", {
        params: { query: { allow_web: true } },
      });
      if (error) throw new Error(errorMessage(error));
      return data!;
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["macro"] }),
  });

  const upload = useMutation({
    mutationFn: uploadMacroIndicators,
    onSuccess: (res) => {
      setNotice(`Imported ${res.imported_count} indexed macro indicator rows.`);
      qc.invalidateQueries({ queryKey: ["macro"] });
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const d = macro.data;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
        <div>
          <h2 className="text-base font-semibold">Global Macro Cockpit (India + US + China)</h2>
          <p className="text-xs text-stone-500">
            Indexed CSV/DB series override web-fetched values automatically.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="cursor-pointer rounded border border-stone-300 px-3 py-1.5 text-xs font-medium hover:bg-stone-100 dark:border-stone-700 dark:hover:bg-stone-800">
            {upload.isPending ? "Importing…" : "Import Macro CSV/JSON"}
            <input
              type="file"
              accept=".csv,.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) upload.mutate(f);
                e.currentTarget.value = "";
              }}
            />
          </label>
          <button
            type="button"
            disabled={refresh.isPending}
            onClick={() => refresh.mutate()}
            className="rounded bg-stone-900 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50 dark:bg-stone-100 dark:text-stone-900"
          >
            {refresh.isPending ? "Fetching Web Macro…" : "Refresh via Web"}
          </button>
        </div>
      </div>

      {notice && <p className="rounded border border-stone-300 bg-white p-3 text-xs dark:border-stone-700 dark:bg-stone-900">{notice}</p>}
      {(refresh.isError || upload.isError) && (
        <p role="alert" className="text-xs text-red-700 dark:text-red-400">
          {((refresh.error || upload.error) as Error).message}
        </p>
      )}

      {d && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            {[
              ["Rates & Carry", d.rates_carry_regime, d.in_us_10y_spread_bps != null ? `IN–US 10Y: ${d.in_us_10y_spread_bps} bps` : "Spread pending"],
              ["Liquidity & Flows", d.liquidity_flow_regime, "DXY / HY OAS / FPI"],
              ["India Growth & Credit", d.domestic_growth_credit, "Credit / PMI / Capex"],
              ["China & Commodities", d.china_supply_commodity, "China PPI / Brent"],
            ].map(([lbl, val, sub]) => (
              <div key={lbl} className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
                <div className="text-xs uppercase tracking-wide text-stone-500">{lbl}</div>
                <div className="mt-1 text-base font-semibold">{val}</div>
                <div className="mt-0.5 text-xs text-stone-500">{sub}</div>
              </div>
            ))}
          </div>

          {d.alerts.length > 0 && (
            <div className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-xs dark:border-amber-900 dark:bg-amber-950/40">
              <div className="font-semibold">Regime Alerts</div>
              <ul className="mt-1 list-disc space-y-0.5 pl-5">
                {d.alerts.map((a) => <li key={a}>{a}</li>)}
              </ul>
            </div>
          )}

          <div className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
            <h3 className="text-sm font-semibold">Indicators ({d.indicators.length})</h3>
            {d.indicators.length === 0 ? (
              <p className="mt-2 text-xs text-stone-500">No macro indicators loaded yet. Click "Refresh via Web" or import a CSV.</p>
            ) : (
              <div className="mt-2 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-stone-200 text-stone-500 dark:border-stone-800">
                    <tr>
                      <th className="py-1.5">Indicator</th>
                      <th className="py-1.5">Market</th>
                      <th className="py-1.5 text-right">Value</th>
                      <th className="py-1.5">Provenance</th>
                      <th className="py-1.5">Source / As Of</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-stone-100 dark:divide-stone-800">
                    {d.indicators.map((ind) => (
                      <tr key={ind.series_id}>
                        <td className="py-1.5 font-medium">{ind.label}</td>
                        <td className="py-1.5">{ind.market}</td>
                        <td className="py-1.5 text-right tabular-nums font-medium">{ind.value} {ind.unit}</td>
                        <td className="py-1.5 uppercase text-[11px]">{ind.provenance}</td>
                        <td className="py-1.5 text-stone-500">{ind.source_ref || ind.as_of}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
