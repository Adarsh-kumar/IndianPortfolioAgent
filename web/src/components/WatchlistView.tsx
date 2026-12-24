import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, errorMessage, uploadCompanyMetrics } from "../api/client";

export function WatchlistView({ snapshotId }: { snapshotId?: number }) {
  const qc = useQueryClient();
  const [isin, setIsin] = useState("");
  const [name, setName] = useState("");
  const [sector, setSector] = useState("Pharmaceuticals");
  const [targetSleeve, setTargetSleeve] = useState<"compounders" | "policy_cyclical" | "contra_early">("compounders");
  const [notice, setNotice] = useState<string | null>(null);

  const sectors = useQuery({
    queryKey: ["sectors"],
    queryFn: async () => (await api.GET("/api/sectors")).data?.sectors ?? [],
    staleTime: Infinity,
  });

  const watchlist = useQuery({
    queryKey: ["watchlist"],
    queryFn: async () => (await api.GET("/api/watchlist")).data ?? [],
  });

  const alignment = useQuery({
    queryKey: ["alignment", snapshotId],
    queryFn: async () => (await api.GET("/api/portfolio/alignment", {
      params: { query: { snapshot_id: snapshotId } },
    })).data ?? null,
  });

  const addWatch = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/watchlist", {
        body: { isin, name, sector, target_sleeve: targetSleeve, note: "" },
      });
      if (error) throw new Error(errorMessage(error));
    },
    onSuccess: () => {
      setIsin("");
      setName("");
      qc.invalidateQueries({ queryKey: ["watchlist"] });
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const removeWatch = useMutation({
    mutationFn: async (code: string) => {
      const { error } = await api.DELETE("/api/watchlist/{isin}", { params: { path: { isin: code } } });
      if (error) throw new Error(errorMessage(error));
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["watchlist"] });
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const uploadMetrics = useMutation({
    mutationFn: uploadCompanyMetrics,
    onSuccess: (res) => {
      setNotice(`Imported grounded metrics for ${res.imported_count} companies.`);
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const scorecards = Object.values(alignment.data?.company_scorecards ?? {}) as Array<{
    isin: string;
    name?: string;
    sector?: string;
    learning_score: number;
    company_stage: number;
    company_stage_name: string;
    company_cap_pct: number;
    broken_link_flags?: string[];
    provenance?: string;
    dimensions?: Record<string, { score: number }>;
  }>;

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
          <h2 className="text-sm font-semibold">Watchlist Candidates ({watchlist.data?.length ?? 0})</h2>
          <form
            className="mt-3 grid grid-cols-2 gap-2 text-xs"
            onSubmit={(e) => { e.preventDefault(); if (isin && name) addWatch.mutate(); }}
          >
            <input placeholder="ISIN (e.g. INE794A01010)" value={isin} onChange={(e) => setIsin(e.target.value)}
                   className="rounded border border-stone-300 bg-white px-2 py-1.5 dark:border-stone-700 dark:bg-stone-900" />
            <input placeholder="Company Name" value={name} onChange={(e) => setName(e.target.value)}
                   className="rounded border border-stone-300 bg-white px-2 py-1.5 dark:border-stone-700 dark:bg-stone-900" />
            <select value={sector} onChange={(e) => setSector(e.target.value)}
                    className="rounded border border-stone-300 bg-white px-2 py-1.5 dark:border-stone-700 dark:bg-stone-900">
              {(sectors.data ?? [sector]).map((s) => <option key={s}>{s}</option>)}
            </select>
            <select value={targetSleeve} onChange={(e) => setTargetSleeve(e.target.value as typeof targetSleeve)}
                    className="rounded border border-stone-300 bg-white px-2 py-1.5 dark:border-stone-700 dark:bg-stone-900">
              <option value="compounders">Compounders</option>
              <option value="policy_cyclical">Policy / Cyclical</option>
              <option value="contra_early">Contra / Early</option>
            </select>
            <button type="submit" disabled={addWatch.isPending}
                    className="col-span-2 rounded bg-stone-900 py-1.5 font-medium text-white disabled:opacity-50 dark:bg-stone-100 dark:text-stone-900">
              Add to Watchlist
            </button>
          </form>
          <div className="mt-3 divide-y divide-stone-100 text-xs dark:divide-stone-800">
            {(watchlist.data ?? []).map((w) => (
              <div key={w.isin} className="flex items-center justify-between py-1.5">
                <div>
                  <span className="font-medium">{w.name}</span>{" "}
                  <span className="text-stone-500">({w.isin} · {w.sector} · {w.target_sleeve})</span>
                </div>
                <button type="button" onClick={() => removeWatch.mutate(w.isin)} className="text-red-700 dark:text-red-400">
                  Remove
                </button>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
          <h2 className="text-sm font-semibold">Ground Company Financials (CSV / JSON)</h2>
          <p className="mt-1 text-xs text-stone-500">
            Upload Screener-style financial rows (<code>isin, name, rev_growth_yoy_pct, ebitda_growth_yoy_pct, roce_pct, cfo_inr_cr, wc_days, fwd_ev_ebitda</code>) to compute deterministic GARP &amp; value-trap scores with <code>indexed</code> provenance.
          </p>
          <label className="mt-3 inline-block cursor-pointer rounded border border-stone-300 px-3 py-1.5 text-xs font-medium hover:bg-stone-100 dark:border-stone-700 dark:hover:bg-stone-800">
            {uploadMetrics.isPending ? "Importing…" : "Upload Company Metrics CSV/JSON"}
            <input
              type="file"
              accept=".csv,.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) uploadMetrics.mutate(f);
                e.currentTarget.value = "";
              }}
            />
          </label>
          {notice && <p className="mt-2 text-xs text-emerald-700 dark:text-emerald-400">{notice}</p>}
          {uploadMetrics.isError && <p role="alert" className="mt-2 text-xs text-red-700 dark:text-red-400">{(uploadMetrics.error as Error).message}</p>}
        </section>
      </div>

      <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
        <h3 className="text-sm font-semibold">Company Learning-System &amp; GARP Scorecards ({scorecards.length})</h3>
        {scorecards.length === 0 ? (
          <p className="mt-2 text-xs text-stone-500">
            No company scorecards yet. Import a CSV above or click "Run Full Macro &amp; Company Analysis" in the Alignment tab.
          </p>
        ) : (
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-stone-200 text-stone-500 dark:border-stone-800">
                <tr>
                  <th className="py-1.5">Company</th>
                  <th className="py-1.5">Stage</th>
                  <th className="py-1.5 text-right">Score</th>
                  <th className="py-1.5 text-right">Cap %</th>
                  <th className="py-1.5">Provenance</th>
                  <th className="py-1.5">Broken-Link Flags</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100 dark:divide-stone-800">
                {scorecards.sort((a, b) => b.learning_score - a.learning_score).map((s) => (
                  <tr key={s.isin}>
                    <td className="py-1.5">
                      <div className="font-medium">{s.name ?? s.isin}</div>
                      <div className="text-stone-500">{s.isin} · {s.sector ?? ""}</div>
                    </td>
                    <td className="py-1.5">Stage {s.company_stage} ({s.company_stage_name})</td>
                    <td className="py-1.5 text-right tabular-nums font-medium">{s.learning_score.toFixed(1)}</td>
                    <td className="py-1.5 text-right tabular-nums">{s.company_cap_pct.toFixed(2)}%</td>
                    <td className="py-1.5 uppercase text-[11px]">{s.provenance ?? "web"}</td>
                    <td className="py-1.5 text-amber-700 dark:text-amber-300">{(s.broken_link_flags ?? []).join(", ") || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
