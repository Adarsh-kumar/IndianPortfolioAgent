import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, errorMessage, type UploadResult, uploadStatement } from "./api/client";
import { AlignmentView } from "./components/AlignmentView";
import { HoldingPanel } from "./components/HoldingPanel";
import { HoldingsTable } from "./components/HoldingsTable";
import { MacroCockpit } from "./components/MacroCockpit";
import { SectorBars } from "./components/SectorBars";
import { Summary } from "./components/Summary";
import { UploadButton } from "./components/UploadButton";
import { WatchlistView } from "./components/WatchlistView";

type TabKey = "holdings" | "alignment" | "macro" | "watchlist";

export default function App() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<TabKey>("holdings");
  const [snapshotId, setSnapshotId] = useState<number | undefined>();
  const [selected, setSelected] = useState<string | null>(null);
  const [notice, setNotice] = useState<UploadResult | null>(null);

  const portfolio = useQuery({
    queryKey: ["portfolio", snapshotId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/portfolio", { params: { query: { snapshot_id: snapshotId } } });
      if (error) throw new Error(errorMessage(error));
      return data ?? null;
    },
  });
  const snapshots = useQuery({
    queryKey: ["snapshots"],
    queryFn: async () => (await api.GET("/api/snapshots")).data ?? [],
  });

  const upload = useMutation({
    mutationFn: uploadStatement,
    onSuccess: (result) => {
      setNotice(result);
      setSnapshotId(undefined);
      qc.invalidateQueries({ queryKey: ["portfolio"] });
      qc.invalidateQueries({ queryKey: ["snapshots"] });
      qc.invalidateQueries({ queryKey: ["alignment"] });
    },
  });

  const data = portfolio.data;
  const holding = data?.holdings.find((h) => h.isin === selected) ?? null;

  const tabs: Array<[TabKey, string]> = [
    ["holdings", "Holdings"],
    ["alignment", "Alignment & Rebalance"],
    ["macro", "Macro Cockpit (IN / US / China)"],
    ["watchlist", "Watchlist & Scorecards"],
  ];

  return (
    <div className="mx-auto max-w-6xl px-4 py-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-xl font-semibold">Indian Portfolio Agent PMS</h1>
        {data && (
          <div className="flex items-center gap-3">
            {(snapshots.data?.length ?? 0) > 1 && (
              <label className="text-sm text-stone-500">
                Statement{" "}
                <select value={data.snapshot.id} onChange={(e) => { setSnapshotId(Number(e.target.value)); setSelected(null); }}
                        className="rounded border border-stone-300 bg-white px-2 py-1 text-stone-900 dark:border-stone-700 dark:bg-stone-900 dark:text-stone-100">
                  {snapshots.data!.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.as_of_date ?? `uploaded ${new Date(s.uploaded_at).toLocaleDateString()}`}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <UploadButton onFile={(f) => upload.mutate(f)} busy={upload.isPending} />
          </div>
        )}
      </header>

      <nav className="mt-4 flex gap-2 overflow-x-auto border-b border-stone-200 pb-2 dark:border-stone-800">
        {tabs.map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTab(key)}
            className={`whitespace-nowrap rounded px-3 py-1.5 text-sm font-medium ${
              tab === key
                ? "bg-stone-900 text-white dark:bg-stone-100 dark:text-stone-900"
                : "text-stone-600 hover:bg-stone-100 dark:text-stone-400 dark:hover:bg-stone-800"
            }`}
          >
            {label}
          </button>
        ))}
      </nav>

      {upload.isError && (
        <p role="alert" className="mt-4 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
          {(upload.error as Error).message}
        </p>
      )}

      {notice && (
        <div role="status" className="mt-4 rounded border border-stone-300 bg-white p-3 text-sm dark:border-stone-700 dark:bg-stone-900">
          <div className="flex justify-between gap-3">
            <p>
              {notice.duplicate
                ? "This exact statement was already imported."
                : `Imported ${notice.snapshot.holdings_count} holdings.`}
            </p>
            <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss" className="text-stone-500">✕</button>
          </div>
          {notice.unmapped_isins.length > 0 && (
            <p className="mt-1 text-amber-800 dark:text-amber-300">
              {notice.unmapped_isins.length} stock(s) could not be assigned a sector. Open them and pick one.
            </p>
          )}
          {notice.warnings.length > 0 && (
            <details className="mt-1">
              <summary className="cursor-pointer text-amber-800 dark:text-amber-300">
                {notice.warnings.length} data warning(s) in the statement
              </summary>
              <ul className="mt-1 list-disc pl-5 text-stone-600 dark:text-stone-400">
                {notice.warnings.map((w) => <li key={w}>{w}</li>)}
              </ul>
            </details>
          )}
        </div>
      )}

      {tab === "macro" && <main className="mt-5"><MacroCockpit /></main>}
      {tab === "watchlist" && <main className="mt-5"><WatchlistView snapshotId={snapshotId} /></main>}

      {(tab === "holdings" || tab === "alignment") && (
        <>
          {portfolio.isLoading && <p className="mt-10 text-stone-500">Loading…</p>}
          {portfolio.isError && (
            <p role="alert" className="mt-10 text-red-700 dark:text-red-400">{(portfolio.error as Error).message}</p>
          )}

          {portfolio.isSuccess && !data && (
            <div className="mt-16 flex flex-col items-center gap-3 text-center">
              <h2 className="text-lg font-medium">Import your holdings to get started</h2>
              <p className="max-w-md text-sm text-stone-500">
                In Groww, download the holdings statement as .xlsx. The file is parsed on your machine;
                your name and client code are never stored.
              </p>
              <UploadButton primary onFile={(f) => upload.mutate(f)} busy={upload.isPending} />
            </div>
          )}

          {data && tab === "holdings" && (
            <main className="mt-5 space-y-4">
              <Summary totals={data.totals} />
              <div className={`grid gap-4 ${holding ? "lg:grid-cols-[1fr_22rem]" : ""}`}>
                <div className="min-w-0 space-y-4">
                  <HoldingsTable holdings={data.holdings} selected={selected} onSelect={setSelected} />
                  <SectorBars sectors={data.sectors} />
                </div>
                {holding && <HoldingPanel holding={holding} onClose={() => setSelected(null)} />}
              </div>
            </main>
          )}

          {data && tab === "alignment" && (
            <main className="mt-5">
              <AlignmentView snapshotId={snapshotId} />
            </main>
          )}
        </>
      )}
    </div>
  );
}
