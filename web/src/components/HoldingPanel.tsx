import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, errorMessage, type Holding, type SingleStockDossier } from "../api/client";
import { money, price, qty, signedPct, tone } from "../format";

const PROMPT = `Why do you own this?\n\nWhat would prove the thesis wrong? (a price, a metric, a date)\n\nWhen would you add, and when would you exit?`;

export function HoldingPanel({ holding, onClose }: { holding: Holding; onClose: () => void }) {
  const qc = useQueryClient();
  const [draft, setDraft] = useState(holding.note);
  // Reset the draft when a different stock is opened or the saved note changes.
  useEffect(() => setDraft(holding.note), [holding.isin, holding.note]);

  const sectors = useQuery({
    queryKey: ["sectors"],
    queryFn: async () => (await api.GET("/api/sectors")).data?.sectors ?? [],
    staleTime: Infinity,
  });

  const saveNote = useMutation({
    mutationFn: async () => {
      const { error } = await api.PUT("/api/holdings/{isin}/note", {
        params: { path: { isin: holding.isin } }, body: { note: draft },
      });
      if (error) throw new Error(errorMessage(error));
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["portfolio"] }),
  });

  const setSector = useMutation({
    mutationFn: async (sector: string) => {
      const { error } = await api.PUT("/api/securities/{isin}/sector", {
        params: { path: { isin: holding.isin } }, body: { sector },
      });
      if (error) throw new Error(errorMessage(error));
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["portfolio"] }),
  });

  const dossierQuery = useQuery({
    queryKey: ["stock-dossier", holding.isin],
    queryFn: async () => {
      const { data, error } = await api.GET("/v1/stock/{query}", {
        params: { path: { query: holding.isin } },
      });
      if (error) return null;
      return data ?? null;
    },
    retry: false,
  });

  const verifyStock = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/v1/stock/{query}/verify", {
        params: { path: { query: holding.isin } },
        body: { force_refresh: true },
      });
      if (error) throw new Error(errorMessage(error));
      return data as SingleStockDossier;
    },
    onSuccess: (updated) => {
      qc.setQueryData(["stock-dossier", holding.isin], updated);
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const dossier = dossierQuery.data;

  const dirty = draft !== holding.note;
  const row = (k: string, v: string, cls = "") => (
    <div className="flex justify-between py-1"><dt className="text-stone-500">{k}</dt><dd className={`tabular-nums ${cls}`}>{v}</dd></div>
  );

  return (
    <aside aria-label={`${holding.name} details`}
           className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="truncate text-lg font-semibold">{holding.name}</h2>
          <p className="text-xs text-stone-500">{holding.isin}</p>
        </div>
        <button type="button" onClick={onClose} aria-label="Close details"
                className="rounded px-2 py-1 text-stone-500 hover:bg-stone-100 dark:hover:bg-stone-800">✕</button>
      </div>

      <dl className="mt-3 divide-y divide-stone-100 text-sm dark:divide-stone-800">
        {row("Quantity", qty(holding.quantity))}
        {row("Avg buy price", price(holding.avg_buy_price))}
        {row("Current price", price(holding.closing_price))}
        {row("Invested", money(holding.buy_value))}
        {row("Current value", money(holding.closing_value))}
        {row("Weight", `${holding.weight_pct.toFixed(1)}%`)}
        {row("Unrealised", `${signedPct(holding.pnl_pct)} (${money(holding.unrealised_pnl)})`, tone(holding.unrealised_pnl))}
      </dl>

      <label className="mt-4 block text-sm">
        <span className="text-stone-500">Sector{holding.sector_source === "manual" ? " (set by you)" : " (auto-classified)"}</span>
        <select value={holding.sector} disabled={setSector.isPending}
                onChange={(e) => setSector.mutate(e.target.value)}
                className="mt-1 w-full rounded border border-stone-300 bg-white px-2 py-1.5 dark:border-stone-700 dark:bg-stone-900">
          {(sectors.data ?? [holding.sector]).map((s) => <option key={s}>{s}</option>)}
        </select>
      </label>
      {setSector.isError && <p role="alert" className="mt-1 text-sm text-red-700 dark:text-red-400">{(setSector.error as Error).message}</p>}

      {dossier && (
        <section className="mt-4 space-y-2 rounded border border-stone-200 bg-stone-50 p-3 text-xs dark:border-stone-800 dark:bg-stone-950">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-stone-800 dark:text-stone-200">
              Quant + Qual + Macro X-Ray
            </span>
            <span className="rounded bg-stone-200 px-1.5 py-0.5 font-mono text-[11px] dark:bg-stone-800">
              Stage {dossier.company_stage ?? "?"} · Score {dossier.learning_score ?? "?"} · {dossier.data_mix} ({dossier.enrichment_tier})
            </span>
          </div>

          {dossier.sector_view && (
            <div className="space-y-1 text-stone-600 dark:text-stone-300">
              <p>
                <span className="font-medium">Sector:</span> {String(dossier.sector_view.rating ?? "")} (Macro{" "}
                {Number(dossier.sector_view.net_macro_score ?? 0).toFixed(1)}, Cap{" "}
                {String(dossier.company_cap_pct ?? dossier.sector_view.max_position_pct ?? "?")}%)
              </p>
              {Array.isArray(dossier.sector_view.policy_citations) &&
                (dossier.sector_view.policy_citations as string[]).slice(0, 3).map((c, i) => (
                  <p key={i} className="truncate text-[11px] text-stone-500" title={String(c)}>• {String(c)}</p>
                ))}
            </div>
          )}

          {dossier.sub_sector_execution && (
            <p className="text-stone-600 dark:text-stone-300">
              <span className="font-medium">Sub-sector:</span>{" "}
              {String(dossier.sub_sector_execution.execution_verdict ?? "")} (
              {String(dossier.sub_sector_execution.verdict_note ?? "").slice(0, 120)})
            </p>
          )}

          {Boolean(dossier.execution_trend?.trend_regime) && (
            <p className="text-stone-600 dark:text-stone-300">
              <span className="font-medium">Series Trend:</span>{" "}
              {String(dossier.execution_trend?.trend_regime ?? "")} · {String(dossier.execution_trend?.dma_state ?? "")}
              {Array.isArray(dossier.execution_trend?.detected_patterns) && dossier.execution_trend.detected_patterns.length > 0
                ? ` (${(dossier.execution_trend.detected_patterns as string[]).join(", ")})`
                : ""}
            </p>
          )}

          {Array.isArray(dossier.risk_transmission?.triggered_risks) &&
            dossier.risk_transmission.triggered_risks.length > 0 && (
              <div className="space-y-0.5 text-red-700 dark:text-red-400">
                <p className="font-medium">Triggered Risk Transmission:</p>
                {dossier.risk_transmission.triggered_risks.map((r: { severity?: string; risk_code?: string; metric_breach?: string }, i: number) => (
                  <p key={i}>• [{r.severity}] {r.risk_code}: {r.metric_breach}</p>
                ))}
              </div>
            )}

          {dossier.policy_promise_checks && dossier.policy_promise_checks.length > 0 && (
            <div className="space-y-0.5 text-stone-700 dark:text-stone-300">
              <p className="font-medium">Policy Promise Checks:</p>
              {dossier.policy_promise_checks.map((chk, i) => (
                <p key={i}>• [{chk.status?.toUpperCase()}] {chk.claim_or_theme}: {chk.evidence}</p>
              ))}
            </div>
          )}

          <div className="pt-1">
            <button
              type="button"
              disabled={verifyStock.isPending}
              onClick={() => verifyStock.mutate()}
              className="rounded border border-stone-300 bg-white px-2.5 py-1 text-[11px] font-medium text-stone-800 hover:bg-stone-100 disabled:opacity-50 dark:border-stone-700 dark:bg-stone-900 dark:text-stone-200"
            >
              {verifyStock.isPending ? "Verifying Moat & Promises…" : "Verify Qualitative Moat & Promises"}
            </button>
            {verifyStock.isError && (
              <p role="alert" className="mt-1 text-red-700 dark:text-red-400">{(verifyStock.error as Error).message}</p>
            )}
          </div>
        </section>
      )}

      <label className="mt-4 block text-sm">
        <span className="font-medium">Thesis &amp; notes</span>
        <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={9} maxLength={20000}
                  placeholder={PROMPT}
                  className="mt-1 w-full resize-y rounded border border-stone-300 bg-white p-2 leading-relaxed dark:border-stone-700 dark:bg-stone-900" />
      </label>
      <div className="mt-2 flex items-center gap-3">
        <button type="button" disabled={!dirty || saveNote.isPending} onClick={() => saveNote.mutate()}
                className="rounded bg-stone-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-40 dark:bg-stone-100 dark:text-stone-900">
          {saveNote.isPending ? "Saving…" : "Save notes"}
        </button>
        {saveNote.isError && <span role="alert" className="text-sm text-red-700 dark:text-red-400">{(saveNote.error as Error).message}</span>}
        {saveNote.isSuccess && !dirty && <span className="text-sm text-stone-500">Saved</span>}
      </div>
    </aside>
  );
}
