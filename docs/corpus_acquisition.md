# Policy corpus acquisition

Builds the 10-15 year document corpus for macro-driven backtesting.

```bash
python -m indian_portfolio_agent.cli.acquire discover            # list documents (read-only, ~20 min, polite)
python -m indian_portfolio_agent.cli.acquire download            # core documents only (default)
python -m indian_portfolio_agent.cli.acquire download --tier all # also the ~2,500 per-ministry/notification files
python -m indian_portfolio_agent.cli.acquire status              # coverage by source and fiscal year
python -m indian_portfolio_agent.cli.acquire export-manual       # documents you must download in a browser (see below)
python -m indian_portfolio_agent.cli.acquire register-manual     # record the ones you saved
```

Use `.venv/bin/python` if the venv is not activated. Re-running is safe: finished documents are skipped.
Files go to `policy_docs/archive/<source>/<period>/`; the manifest is `data/corpus/manifest.db`.

## What the backtest must respect

Every document carries `published_date` (when it became public) and `date_basis`:

| date_basis | meaning | backtest use |
|---|---|---|
| `header` | read from the document's own page (RBI press releases) | use |
| `curated` | from `acquire/sources/release_dates.py`, entered from the public record | **spot-check before trusting** |
| `conservative_lag` | an upper bound, not the real date (DEA Monthly Review: end of the next month; RBI Annual Report with no press release: 30 Sept of the release year) | use: it can only make you act *later* than possible, never earlier |
| `unknown` | not determined | **exclude** |

A document may only influence a decision dated on or after its `published_date`. Using a survey's
fiscal year (e.g. 2014) instead of its release date (Feb 2015) is look-ahead bias.

## Rules the downloader follows

Honest client name (`IndianPortfolioAgent/0.1`, no browser impersonation); robots.txt per RFC 9309;
1.5 s between requests to a host (3 s for rbi.org.in, whose robots.txt is itself blocked so its rules cannot be read); retries on 429/5xx; **a 403/418 is an access block and is
recorded as `blocked`, never retried with different headers**; TLS verification stays on, against the OS trust store (some `.gov.in` hosts use CAs newer than Python's `certifi` bundle; `verify=False` is never used); every
file must be a real PDF (magic bytes) and is written atomically with its SHA-256.

## Sources

Pass any of these to `--source`:

| Source | Status | Coverage |
|---|---|---|
| `economic_survey` (indiabudget.gov.in) | working | FY2010-11 .. 2024-25, English only, volumes + chapters |
| `union_budget` (indiabudget.gov.in) | working | FY2010-11 .. 2025-26 incl. interim budgets; speeches parsed from one archive table |
| `dea_mer` (dea.gov.in) | working | Monthly Economic Review, Apr 2010 on, one request to list |
| `rbi_policy` (rbi.org.in) | working | Monetary policy statements + MPC minutes (2016+), quarterly/mid-quarter reviews and "Macroeconomic and Monetary Developments" (earlier). Stored as the press-release page (HTML, full text) |
| `rbi_fsr` (rbi.org.in) | partial | Financial Stability Report *press release* (June, Dec) as HTML; the full report PDF is on the protected host |
| `rbi_annual_report` | **manual** | 16 full reports (+ chapters) are listed, but the PDF host blocks scripts, so you download them yourself |
| NITI Aayog | existing downloader only; `niti.gov.in` returns 403 to this client | 315 PDFs, ~90% undatable from the filename |
| RBI Bulletin (monthly "State of the Economy") | not built | 2 MB multi-section postback page |
| PIB press releases | reachable, not built | very large; needs scoping |

### Manual downloads (RBI Annual Report)

`rbidocs.rbi.org.in`, where RBI keeps its PDFs, answers scripted requests with an F5 bot-defense
JavaScript challenge. Passing it would mean executing the challenge or imitating a browser, which
this project does not do. Those documents are marked `fetch_mode='manual'`:

1. `acquire export-manual` writes `data/corpus/manual_downloads.csv` (core documents; `--tier all` adds chapters)
   with each URL and the exact `save_as` path.
2. Open each URL in your browser and save the PDF at that path.
3. `acquire register-manual` checks that each file is a real PDF and records it.

RBI archive pages are ASP.NET forms: year tabs fill a hidden field and click the page's own button.
The client submits that same form. Policy documents are announced as press-release pages, and the page
holds the same full text as its PDF attachment, so the page's HTML is stored (named by document id).

Known gaps: FY2010-11 and FY2020-21 Budgets have few core documents (older/odd page layouts);
the same speech can appear under two URLs (dedupe on `sha256` at extraction time).
