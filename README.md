# Indian Portfolio Agent

An AI pipeline that reads hundreds of pages of Indian government policy PDFs and produces citation-backed investability ratings for equity sectors.

---

## The Problem

Every year, the Indian government publishes the **Economic Survey** (200+ pages of policy intent — what the government *plans* to do) and **NITI Aayog** publishes execution reports (hundreds more pages of ground reality — what *actually* happened). Together, these documents contain the most valuable signal for Indian macro investing. But they are nearly impossible to use systematically because:

| Problem | What happens |
|---|---|
| **Size** | Each document is 200–400 pages. Reading one takes hours. Tracking five years of policy evolution is infeasible. |
| **Traditional RAG fails** | Standard "chunk every 1000 characters" approaches shatter tables, orphan sentences, lose section context, and make timeline comparison impossible. |
| **Policy vs. Reality gap** | The Economic Survey says "we will build X." NITI Aayog says "X is 30% complete, delayed by regulation Y." There is no existing system that connects these two sources. |
| **Sector mapping** | Government documents don't use standard equity sector names. They talk about "PLI schemes for bulk drugs" — a human investor knows this means Pharmaceuticals, but a naive search system doesn't. |

**The result:** Most investors relying on these documents either skim headlines or miss the execution-vs-intent gap entirely.

---

## What This System Does

Instead of "dumb chunking," this pipeline uses an LLM during ingestion to **parse PDFs into structured, schema-bound JSON records** — each tagged with sector, policy area, year, statistics, execution status, challenges, and source page numbers.

Then it runs a LangGraph agent that combines these structured policy records with live web research to produce an **investability assessment** for each sector.

```
Raw PDFs    →   Structured JSON    →   ChromaDB    →   Sector Dossier    →   Investability Rating
(econ survey,     (sector, year,         (searchable     (chronological         (BUY/HOLD/AVOID
 niti aayog)      stats, execution)       by sector)      timeline)              with evidence)
```

---

## Example Output

Here's what the system produces when asked to analyze the **Pharmaceuticals** sector:

### Structured policy record (ingestion output)
```json
{
  "sector": "Pharmaceuticals",
  "policy_area": "PLI Scheme for Bulk Drugs",
  "proposal": "Rs 6,940 crore outlay to boost domestic API manufacturing",
  "challenges_mentioned": "Heavy import dependence on China for critical APIs",
  "key_statistics": "35 APIs targeted; 53 applications approved",
  "context": "Reduce supply chain vulnerability exposed during COVID-19",
  "year": 2023,
  "source_heading": "INDUSTRY: MAKING INDIA A MANUFACTURING HUB",
  "source_pages": [286, 292]
}
```

### Investability assessment (analysis output)
```
Sector: Pharmaceuticals
Rating: BUY
Confidence: HIGH
Horizon: MEDIUM_TERM (1-3 years)

Policy Trajectory:
Government commitment to the pharmaceutical sector has intensified over five years,
with clear evolution from foundational PLI schemes (Rs 15,000 crore for pharma) to
targeted R&D initiatives (PRIP scheme with Rs 5,000 crore outlay).

Tailwinds:
  ✓ PLI schemes attracted Rs 41,943 crore in investment (vs. Rs 17,275 crore committed)
  ✓ API exports surpassed imports in FY25: Rs 41,500 crore exports
  ✓ Jan Aushadhi Scheme: Rs 1,470 crore in sales, 10-12 lakh daily visitors

Headwinds:
  ✗ 74% of API imports still come from China (Rs 29,064 crore)
  ✗ MSMEs struggling with revised Schedule M compliance costs
  ✗ Limited venture funding for pharma R&D

Key Risks:
  ⚠ Geopolitical dependency on Chinese API supply chain
  ⚠ USFDA warning letters could disrupt export momentum

Web Sources (10): pib.gov.in, economictimes.com, pharma-dept.gov.in
```

Every claim is traced back to either a specific Economic Survey section or a cited
web source. `source_pages` is narrowed to the pages spanned by the supporting text
where that text can be located, and otherwise falls back to the source section's
full page range — so treat it as a locator, not a precise citation.

---

## How It Works (3 Phases)

### Phase 1: Ingestion

```
PDF bytes → Font-aware parsing → Section splitting → LLM extraction → Structured JSON
```

1. **Font-aware PDF parsing** (`src/indian_portfolio_agent/parse/pdf.py`): Uses PyMuPDF to detect heading hierarchy from actual font sizes and boldness — not regex guessing. It auto-detects the body text size, then identifies headings as larger + bolder fonts. Filters out chart noise (small-font numeric fragments).

2. **Semantic section splitting** (`src/indian_portfolio_agent/parse/section_splitter.py`): Splits the PDF at detected chapter/section headings. Small sections (<300 chars) are merged forward. Glossary, appendix, and table-of-contents sections are skipped.

3. **LLM structured extraction** (`src/indian_portfolio_agent/parse/structured_extractor.py`): Sections are batched into ~16,000-character windows and sent to a 120B-parameter model. The model extracts structured records matching schemas tailored to each document type:
   - **Economic Survey schema**: captures `proposal`, `challenges_mentioned`, `prior_execution_status`, `key_statistics`
   - **NITI Aayog schema**: captures `policy_change_details`, `on_ground_execution`, `bottlenecks`, `recommendations`

4. **Checkpointing**: Each document's progress is tracked in `extraction_state.json`. If the pipeline is interrupted, it resumes exactly where it left off. Extraction runs multi-threaded (up to 12 workers) to handle API rate limits efficiently.

5. **Vector indexing**: Extracted records are stored in ChromaDB with metadata (`canonical_sector`, `year`, `doc_type`, `policy_area`) enabling exact-match retrieval by sector.

### Phase 2: Sector Normalization

Raw sector names from the LLM (e.g., "Pharma", "Pharmaceutical Industry", "Bulk Drugs") are mapped to a canonical set using `data/sector_map.json`. This ensures that searching for "Pharmaceuticals" finds records tagged with any variant.

### Phase 3: Analysis (LangGraph Agent)

The analysis runs as a 4-node LangGraph workflow (`src/indian_portfolio_agent/graph/workflow.py`):

```
gap_analysis → web_research → sector_analysis → report
```

1. **Gap Analysis** (`gap_analysis_node`): For each sector, a cheap model reads the policy dossier and identifies missing information (e.g., "No recent market size data," "Missing private sector response"). It generates targeted search queries.

2. **Web Research** (`web_research_node`): Uses OpenRouter's web-search plugin to gather live data from authoritative Indian sources (pib.gov.in, rbi.org.in, economictimes.com, etc.), specifically targeting the gaps identified in step 1.

3. **Sector Analysis** (`sector_analysis_node`): A frontier model receives **both** the policy dossier (Source A) and the web research (Source B). It triangulates policy intent against ground reality, producing a rating (STRONG_BUY / BUY / HOLD / CAUTIOUS / AVOID) with tailwinds, headwinds, risks, and a detailed rationale.

4. **Report** (`report_node`): Results are saved as a JSON artifact in `outputs/` with full citation trails.

Each sector result also carries an **evidence stage** (0-4: none / announced / funded / converting / earnings confirmed), an execution score, and a maximum position size. The model scores four evidence questions 0-3 with cited figures; code derives the stage, so the same evidence always gives the same stage. See [docs/rebalancing.md](docs/rebalancing.md).

### Phase 4: Portfolio rebalancing

Upload a Groww holdings statement and the API sorts each holding into a **sleeve** (core, policy, option, ballast), compares the portfolio with targets for your risk band (low / medium / high), and flags drift, over-sized positions and concentration:

```bash
curl -X POST localhost:8000/api/rebalance -H 'content-type: application/json' \
  -d '{"risk_band": "medium", "external_values": {"ballast": 250000}}'
```

`external_values` is the rupee value you hold outside the statement (FDs, debt funds, gold), by sleeve. Rebalancing is on bands (the 5/25 rule), reviewed quarterly, with new money used before selling. Position sizes follow the evidence stage, so you scale into a policy as it is actually executed rather than when it is announced. Full design, limits and next steps: [docs/rebalancing.md](docs/rebalancing.md).

---

## Project Layout

```
IndianPortfolioAgent/
├── src/indian_portfolio_agent/
│   ├── cli/
│   │   ├── ingest.py              # Phase 1: PDF → structured JSON + ChromaDB
│   │   ├── analyse.py             # Phase 3: run investability analysis
│   │   └── run_demo.py            # Minimal wiring test
│   ├── analysis/
│   │   └── evidence.py            # Evidence scores -> stage, execution score, position cap
│   ├── api/
│   │   ├── app.py                 # FastAPI app: holdings upload, portfolio, rebalance, sleeves
│   │   └── schemas.py             # Request/response models
│   ├── db/
│   │   └── models.py              # SQLAlchemy models (snapshots, holdings, securities, sleeves)
│   ├── portfolio/
│   │   ├── parser.py              # Groww holdings statement parser
│   │   ├── sectors.py             # ISIN -> canonical sector (LLM)
│   │   ├── service.py             # Portfolio views (weights, P&L, sector weights)
│   │   ├── allocation.py          # Sleeves, targets by risk band, limits
│   │   ├── risk.py                # Effective bets, risk contribution, 5/25 band test
│   │   ├── sleeves.py             # Latest sector analysis; default sleeve per holding
│   │   ├── rebalance.py           # Pure rebalance report builder
│   │   └── rebalance_service.py   # Loads from the DB, calls the builder
│   ├── graph/
│   │   ├── state.py               # LangGraph state (TypedDict)
│   │   ├── nodes.py               # gap_analysis, web_research, sector_analysis, report
│   │   └── workflow.py            # Graph definition + async runner
│   ├── llm/
│   │   └── openrouter.py          # OpenRouter chat client (supports web-search plugin)
│   ├── parse/
│   │   ├── pdf.py                 # Font-aware PDF extraction (PyMuPDF)
│   │   ├── section_splitter.py    # Heading-based section splitting
│   │   └── structured_extractor.py # LLM extraction into schema-bound JSON
│   ├── retrieve/
│   │   ├── dossier.py             # ChromaDB → chronological sector dossier
│   │   └── web_research.py        # Gap-targeted web research (OpenRouter)
│   └── store/
│       ├── extraction_state.py    # Checkpointing state machine
│       ├── sector_map.py          # Raw→canonical sector name mapping
│       └── paths.py               # Directory resolution
├── data/
│   ├── structured/                # Extracted JSON records (per document)
│   ├── vector_db/                 # ChromaDB persistent storage
│   ├── state/                     # extraction_state.json
│   └── sector_map.json            # LLM-generated sector name mapping
├── tests/                         # pytest suite (parsing, extraction, retrieval, portfolio, rebalance)
├── docs/                          # corpus_acquisition.md, rebalancing.md
├── outputs/                       # Analysis run results (JSON)
├── policy_docs/                   # Source PDFs (economic_survey/, niti_aayog/)
├── scripts/
│   ├── run_all_extractions.sh     # Batch extraction for all years
│   └── normalize_sectors.py       # Generate sector_map.json
└── pyproject.toml
```

---

## Quickstart

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Set up OpenRouter

Create a `.env` file with your API key. Note the `IPA_` prefix — settings are
read with `env_prefix="IPA_"`, so an unprefixed variable is ignored:

```
IPA_OPENROUTER_API_KEY=sk-or-v1-...
```

### 3. Get the data

The `policy_docs/` and `data/` directories are **not committed to this repo** — they contain large PDFs and auto-generated extraction artifacts. Use the steps below to set them up.

**NITI Aayog reports** — automatically scraped and downloaded:

```bash
python -m indian_portfolio_agent.cli.ingest download --pages 5
```

This scrapes the [NITI Aayog website](https://niti.gov.in/reports-and-publication) for publicly available PDF reports and places them in `policy_docs/niti_aayog/`. The `--pages` flag controls how many pages of results to scrape (default: 5, yielding ~315 reports).

**Economic Survey chapters** — downloaded manually:

The Economic Survey PDFs must be placed manually in `policy_docs/economic_survey/`. Download the chapter-wise PDFs from [indiabudget.gov.in](https://www.indiabudget.gov.in/economicsurvey/) for each year you want to analyze. Name them consistently (e.g., `echapter_2025.pdf`, `echapter_2026.pdf`).

**After extraction** (step 4 below), the pipeline populates `data/` with:
- `data/structured/` — per-document JSON records from LLM extraction
- `data/vector_db/` — ChromaDB persistent index
- `data/state/` — checkpoint files for resumable extraction

### 4. Extract structured records

```bash
python -m indian_portfolio_agent.cli.ingest extract
```

This runs the full pipeline: font-aware section splitting → LLM extraction → ChromaDB indexing.

Extraction is resumable and fails loudly. A batch whose response cannot be read
is left un-checkpointed and the document is marked `partial`, so simply re-running
the command retries only the gaps. Use `--force` to discard progress and re-extract
from scratch, and `--pdf <name>` to process a single document.

To rebuild the vector index from the extracted JSON without re-calling the LLM:

```bash
python -m indian_portfolio_agent.cli.ingest reindex
```

### 5. Run analysis

```bash
# Analyze one sector
python -m indian_portfolio_agent.cli.analyse --sector "Pharmaceuticals"

# Analyze multiple sectors
python -m indian_portfolio_agent.cli.analyse --sector "Healthcare" "Infrastructure" "Agriculture"

# Analyze all known sectors
python -m indian_portfolio_agent.cli.analyse --all

# See everything (prompts, dossiers, raw LLM output)
python -m indian_portfolio_agent.cli.analyse --sector "Pharmaceuticals" --verbose

# List available sectors
python -m indian_portfolio_agent.cli.analyse --list
```

---

## Key Design Decisions

**Why font-aware PDF parsing instead of naive text extraction?**
PDF text extraction tools like pypdf give you a flat stream of characters. You lose all structural information — what's a heading, what's body text, what's a chart. This system uses PyMuPDF to inspect font sizes and boldness, auto-detects the heading hierarchy, and splits at semantic boundaries. This means the LLM receives coherent chapters instead of garbage fragments.

**Why extract structured JSON at ingestion time instead of at query time?**
Traditional RAG stores raw text chunks and hopes the LLM can answer questions from them. This doesn't work for policy analysis because:
- You need chronological comparison ("how has this policy evolved from 2022 to 2026?")
- You need cross-document joins ("what did the Economic Survey promise vs what NITI Aayog says happened?")
- You need consistent sector tagging across years

By extracting structured records upfront, all of this becomes a database query on metadata fields.

**Why gap-targeted web research instead of a generic search?**
If the dossier already has 50 records on a sector's PLI scheme execution, searching again for "PLI scheme status" wastes API calls and duplicates information. The gap analysis step identifies what's *missing* (e.g., "no FDI data for 2025") and generates queries only for those gaps.

---

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite covers the ingestion failure modes directly: truncated-response salvage,
unreadable responses being reported as failures rather than empty results,
section-header propagation across sub-split windows, the font-size threshold that
decides section boundaries, running-header detection, checkpoint/resume behaviour,
and the dossier's prompt budget.

The rebalancing tests (`test_evidence.py`, `test_risk.py`, `test_sleeves.py`, `test_rebalance.py`) are pure Python with hand-worked expected numbers. `test_rebalance_api.py` exercises the endpoints with SQLite and FastAPI's test client. See "Verification status" in [docs/rebalancing.md](docs/rebalancing.md) for what has and has not been run.

---

## What This Is Not

- **Not a real-time stock screener** — this is periodic macro research, not a trading bot
- **Not financial advice** — the ratings are AI-generated assessments; they carry no regulatory standing
- **Not a generic RAG system** — it's purpose-built for Indian government policy documents with specific schemas

---

## Dependencies

- **LangGraph** — agent workflow orchestration
- **PyMuPDF + pdfplumber** — font-aware PDF parsing and table extraction
- **ChromaDB** — vector store with metadata filtering
- **OpenRouter** — LLM API (models: `gpt-oss-120b` for extraction, `gpt-4.1` for analysis, `gpt-4.1-mini` for gap analysis)
- **Rich** — terminal output formatting
