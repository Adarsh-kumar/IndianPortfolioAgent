import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, errorMessage, type PortfolioAnalysis, type ProfileIn } from "../api/client";
import { money, signedMoney, signedPct, tone } from "../format";

const SLEEVE_NAMES: Record<string, string> = {
  core: "Core (Index & ETFs)",
  compounders: "Compounders (GARP)",
  policy_cyclical: "Policy / Cyclical",
  contra_early: "Contra / Early",
  ballast: "Ballast (Debt / Gold)",
  tracking: "Tracking (< Floor)",
  unassigned: "Unassigned",
};

export function AlignmentView({ snapshotId }: { snapshotId?: number }) {
  const qc = useQueryClient();

  const profileQuery = useQuery({
    queryKey: ["profile"],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/profile");
      if (error) throw new Error(errorMessage(error));
      return data!;
    },
  });

  const alignmentQuery = useQuery({
    queryKey: ["alignment", snapshotId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/portfolio/alignment", {
        params: { query: { snapshot_id: snapshotId } },
      });
      if (error) throw new Error(errorMessage(error));
      return data ?? null;
    },
  });

  const [riskBand, setRiskBand] = useState<"low" | "medium" | "high">("medium");
  const [minInr, setMinInr] = useState("50000");
  const [extBallast, setExtBallast] = useState("0");
  const [extCore, setExtCore] = useState("0");
  const [lastRunResult, setLastRunResult] = useState<PortfolioAnalysis | null>(null);

  useEffect(() => {
    const p = profileQuery.data;
    if (!p) return;
    setRiskBand(p.risk_band);
    setMinInr(String(p.min_analysis_inr));
    setExtBallast(String(p.external_values?.ballast ?? 0));
    setExtCore(String(p.external_values?.core ?? 0));
  }, [profileQuery.data]);

  const saveProfile = useMutation({
    mutationFn: async () => {
      const body: ProfileIn = {
        risk_band: riskBand,
        min_analysis_inr: Math.max(0, Number(minInr) || 0),
        target_max_active_holdings: profileQuery.data?.target_max_active_holdings ?? 30,
        external_values: {
          ballast: Math.max(0, Number(extBallast) || 0),
          core: Math.max(0, Number(extCore) || 0),
        },
      };
      const { data, error } = await api.PUT("/api/profile", { body });
      if (error) throw new Error(errorMessage(error));
      return data!;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["profile"] });
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const runFullAnalysis = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/analyse-portfolio", {
        params: { query: { snapshot_id: snapshotId } },
        body: { force_refresh: false, allow_web: true, run_sector_analysis: true, run_company_analysis: true },
      });
      if (error) throw new Error(errorMessage(error));
      return data ?? null;
    },
    onSuccess: (data) => {
      if (data) setLastRunResult(data);
      qc.invalidateQueries({ queryKey: ["alignment"] });
      qc.invalidateQueries({ queryKey: ["macro"] });
    },
  });

  const data = lastRunResult ?? alignmentQuery.data;
  const al = data?.alignment;

  return (
    <div className="space-y-4">
      {/* Persisted Strategy Profile & Run Trigger */}
      <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold">Strategy Mandate &amp; External Wealth</h2>
            <p className="text-xs text-stone-500">
              Persisted in SQLite. Positions below the tracking floor stay isolated from active company analysis.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={saveProfile.isPending}
              onClick={() => saveProfile.mutate()}
              className="rounded border border-stone-300 px-3 py-1.5 text-xs font-medium hover:bg-stone-100 disabled:opacity-50 dark:border-stone-700 dark:hover:bg-stone-800"
            >
              {saveProfile.isPending ? "Saving…" : "Save Mandate"}
            </button>
            <button
              type="button"
              disabled={runFullAnalysis.isPending}
              onClick={() => runFullAnalysis.mutate()}
              className="rounded bg-stone-900 px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50 dark:bg-stone-100 dark:text-stone-900"
            >
              {runFullAnalysis.isPending ? "Running Web + Macro Agent…" : "Run Full Macro & Company Analysis"}
            </button>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
          <label className="block text-xs">
            <span className="text-stone-500">Risk band</span>
            <select
              value={riskBand}
              onChange={(e) => setRiskBand(e.target.value as "low" | "medium" | "high")}
              className="mt-1 w-full rounded border border-stone-300 bg-white px-2 py-1.5 text-sm dark:border-stone-700 dark:bg-stone-900"
            >
              <option value="low">Low (55/15/7/3/20)</option>
              <option value="medium">Medium (45/25/15/5/10)</option>
              <option value="high">High (30/35/20/10/5)</option>
            </select>
          </label>
          <label className="block text-xs">
            <span className="text-stone-500">Tracking floor (₹)</span>
            <input
              type="number"
              value={minInr}
              onChange={(e) => setMinInr(e.target.value)}
              className="mt-1 w-full rounded border border-stone-300 bg-white px-2 py-1.5 text-sm tabular-nums dark:border-stone-700 dark:bg-stone-900"
            />
          </label>
          <label className="block text-xs">
            <span className="text-stone-500">External Core (₹ MFs)</span>
            <input
              type="number"
              value={extCore}
              onChange={(e) => setExtCore(e.target.value)}
              className="mt-1 w-full rounded border border-stone-300 bg-white px-2 py-1.5 text-sm tabular-nums dark:border-stone-700 dark:bg-stone-900"
            />
          </label>
          <label className="block text-xs">
            <span className="text-stone-500">External Ballast (₹ FD/Gold)</span>
            <input
              type="number"
              value={extBallast}
              onChange={(e) => setExtBallast(e.target.value)}
              className="mt-1 w-full rounded border border-stone-300 bg-white px-2 py-1.5 text-sm tabular-nums dark:border-stone-700 dark:bg-stone-900"
            />
          </label>
        </div>

        {(saveProfile.isError || runFullAnalysis.isError) && (
          <p role="alert" className="mt-2 text-xs text-red-700 dark:text-red-400">
            {((saveProfile.error || runFullAnalysis.error) as Error).message}
          </p>
        )}
      </section>

      {alignmentQuery.isLoading && <p className="text-sm text-stone-500">Computing portfolio alignment…</p>}

      {al && (
        <>
          {/* Alerts & Actions */}
          {al.actions.length > 0 && (
            <section className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm dark:border-amber-900 dark:bg-amber-950/40">
              <h3 className="font-semibold text-amber-900 dark:text-amber-200">Portfolio Alignment Flags</h3>
              <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs text-amber-900/90 dark:text-amber-200/90">
                {al.actions.map((a) => <li key={a}>{a}</li>)}
              </ul>
            </section>
          )}

          {/* Sleeves vs Target + Macro Clusters */}
          <div className="grid gap-4 lg:grid-cols-2">
            <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold">Growth Sleeves ({al.risk_band})</h3>
                <span className="text-xs text-stone-500">Total {money(al.total_value)}</span>
              </div>
              <div className="mt-3 space-y-2.5">
                {al.sleeves.map((s) => (
                  <div key={s.sleeve} className="text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-medium">{SLEEVE_NAMES[s.sleeve] ?? s.sleeve}</span>
                      <span className="tabular-nums text-stone-600 dark:text-stone-400">
                        <strong className="text-stone-900 dark:text-stone-100">{s.actual_pct.toFixed(1)}%</strong>
                        {s.target_pct != null ? ` / ${s.target_pct.toFixed(0)}%` : ""} · {money(s.value)} ({s.action})
                      </span>
                    </div>
                    <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-stone-100 dark:bg-stone-800">
                      <div
                        className={`h-full rounded-full ${s.breached ? "bg-amber-500" : "bg-emerald-600"}`}
                        style={{ width: `${Math.min(100, s.actual_pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold">Macro-Factor Clusters (Direct Equity)</h3>
                <span className="text-xs text-stone-500">
                  {al.active_direct_count} active (eff {al.effective_holdings})
                </span>
              </div>
              <div className="mt-3 space-y-2 text-xs">
                {al.factor_clusters.map((c) => (
                  <div key={c.cluster} className="flex items-center justify-between border-b border-stone-100 py-1 dark:border-stone-800">
                    <span>
                      <span className="font-medium">{c.cluster}</span>{" "}
                      <span className="text-stone-500">({c.holdings_count} stocks)</span>
                    </span>
                    <span className={`tabular-nums font-medium ${c.over_limit ? "text-amber-700 dark:text-amber-300" : ""}`}>
                      {c.share_pct.toFixed(1)}% {c.over_limit ? "(>30% limit)" : ""}
                    </span>
                  </div>
                ))}
              </div>
              {al.tracking_holdings.length > 0 && (
                <p className="mt-3 text-xs text-stone-500">
                  Tracking (&lt; floor, {al.tracking_holdings.length}): {al.tracking_holdings.join(", ")}
                </p>
              )}
            </section>
          </div>

          {/* Cap Flags & Loser Triage */}
          <div className="grid gap-4 lg:grid-cols-2">
            <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
              <h3 className="text-sm font-semibold">Single-Stock Cap Flags ({al.position_flags.length})</h3>
              {al.position_flags.length === 0 ? (
                <p className="mt-2 text-xs text-stone-500">No active holdings exceed their cap.</p>
              ) : (
                <div className="mt-2 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-stone-200 text-stone-500 dark:border-stone-800">
                      <tr><th className="py-1.5">Stock</th><th className="py-1.5 text-right">Wt / Cap</th><th className="py-1.5 text-right">Trim</th></tr>
                    </thead>
                    <tbody className="divide-y divide-stone-100 dark:divide-stone-800">
                      {al.position_flags.map((f) => (
                        <tr key={f.isin}>
                          <td className="py-1.5">
                            <div className="font-medium">{f.name}</div>
                            <div className="text-stone-500">{f.reason}</div>
                          </td>
                          <td className="py-1.5 text-right tabular-nums">{f.weight_pct.toFixed(1)}% / {f.cap_pct.toFixed(1)}%</td>
                          <td className="py-1.5 text-right tabular-nums font-medium text-amber-700 dark:text-amber-300">{money(f.suggested_trim_value)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
              <h3 className="text-sm font-semibold">Loser Triage ({al.loser_triage.length})</h3>
              {al.loser_triage.length === 0 ? (
                <p className="mt-2 text-xs text-stone-500">
                  No deep drawdowns flagged with value-trap/cash/headwind stress (import or run company scorecards to evaluate).
                </p>
              ) : (
                <div className="mt-2 space-y-2 text-xs">
                  {al.loser_triage.map((l) => (
                    <div key={l.isin} className="rounded border border-stone-200 p-2 dark:border-stone-800">
                      <div className="flex justify-between font-medium">
                        <span>{l.name}</span>
                        <span className={tone(l.unrealised_pnl)}>{signedPct(l.unrealised_pnl_pct)} ({signedMoney(l.unrealised_pnl)})</span>
                      </div>
                      <div className="mt-0.5 text-stone-500">Flags: {l.reasons.join(", ")}</div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* Ranked Deployment Ideas */}
          {al.deployment_ideas.length > 0 && (
            <section className="rounded-lg border border-stone-200 bg-white p-4 dark:border-stone-800 dark:bg-stone-900">
              <h3 className="text-sm font-semibold">Ranked Capital Deployment Ideas ({al.deployment_ideas.length})</h3>
              <div className="mt-2 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-stone-200 text-stone-500 dark:border-stone-800">
                    <tr>
                      <th className="py-1.5">Candidate</th>
                      <th className="py-1.5">Source</th>
                      <th className="py-1.5">Sleeve</th>
                      <th className="py-1.5 text-right">Headroom</th>
                      <th className="py-1.5 text-right">Priority</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-stone-100 dark:divide-stone-800">
                    {al.deployment_ideas.slice(0, 12).map((d) => (
                      <tr key={d.isin}>
                        <td className="py-1.5">
                          <div className="font-medium">{d.name}</div>
                          <div className="text-stone-500">{d.sector} · {d.rationale}</div>
                        </td>
                        <td className="py-1.5">{d.source}</td>
                        <td className="py-1.5">{d.target_sleeve}</td>
                        <td className="py-1.5 text-right tabular-nums">{money(d.headroom_value)}</td>
                        <td className="py-1.5 text-right tabular-nums font-medium">{d.priority_score.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
