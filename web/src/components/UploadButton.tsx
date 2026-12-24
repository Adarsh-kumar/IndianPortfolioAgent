import { useRef } from "react";

export function UploadButton({ onFile, busy, primary }: { onFile: (f: File) => void; busy: boolean; primary?: boolean }) {
  const ref = useRef<HTMLInputElement>(null);
  return (
    <>
      <input ref={ref} type="file" accept=".xlsx" className="sr-only" aria-label="Holdings statement (.xlsx)"
             onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
      <button type="button" disabled={busy} onClick={() => ref.current?.click()}
              className={`rounded px-3 py-1.5 text-sm font-medium disabled:opacity-50 ${
                primary ? "bg-stone-900 text-white dark:bg-stone-100 dark:text-stone-900"
                        : "border border-stone-300 hover:bg-stone-100 dark:border-stone-700 dark:hover:bg-stone-800"}`}>
        {busy ? "Importing…" : primary ? "Upload Groww holdings (.xlsx)" : "Upload new statement"}
      </button>
    </>
  );
}
