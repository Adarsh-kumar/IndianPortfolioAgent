import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type Portfolio = components["schemas"]["PortfolioOut"];
export type Holding = components["schemas"]["HoldingOut"];
export type UploadResult = components["schemas"]["UploadResult"];
export type Snapshot = components["schemas"]["SnapshotOut"];
export type Profile = components["schemas"]["ProfileOut"];
export type ProfileIn = components["schemas"]["ProfileIn"];
export type WatchlistItem = components["schemas"]["WatchlistOut"];
export type GlobalMacro = components["schemas"]["GlobalMacroOut"];
export type PortfolioAnalysis = components["schemas"]["PortfolioAnalysisOut"];
export type GroundingResult = components["schemas"]["GroundingImportResult"];
export type SingleStockDossier = components["schemas"]["SingleStockDossierOut"];

export const api = createClient<paths>({ baseUrl: "" });

/** FastAPI errors carry {detail: string | validation[]}; show something readable. */
export function errorMessage(error: unknown): string {
  const detail = (error as { detail?: unknown } | undefined)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => (d as { msg?: string }).msg).join("; ");
  return "Something went wrong. Is the API running?";
}

async function postFile<T>(url: string, file: File): Promise<T> {
  const body = new FormData();
  body.append("file", file);
  const res = await fetch(url, { method: "POST", body });
  const json = await res.json().catch(() => undefined);
  if (!res.ok) throw new Error(errorMessage(json));
  return json as T;
}

export const uploadStatement = (file: File) => postFile<UploadResult>("/api/holdings/upload", file);
export const uploadCompanyMetrics = (file: File) =>
  postFile<GroundingResult>("/api/grounding/company-metrics", file);
export const uploadMacroIndicators = (file: File) =>
  postFile<GroundingResult>("/api/grounding/macro-indicators", file);
