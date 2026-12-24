# Indian Portfolio Agent - System Design Document

## 1. Project Context & Motivation

The **Indian Portfolio Agent** is an AI system designed to analyze massive, unstructured Indian government policy documents (such as the Economic Survey and NITI Aayog reports) to generate macroeconomic insights and equity sector recommendations.

**The Problem:**
Government documents contain critical economic indicators—intentions (what the government plans to do) and reality (how execution is actually progressing). However, these documents are hundreds of pages long. Traditional RAG (Retrieval-Augmented Generation) uses "fixed-window chunking" (e.g., cutting the text every 1,000 characters). This shatters the context, destroys tables, orphans sentences, and makes it impossible to track policy execution over time.

**The Solution:**
We transitioned from "dumb chunking" to a **Structured Extraction Pipeline**. Instead of feeding raw text chunks to the Agent, we use an LLM during the *ingestion phase* to parse the PDFs into highly structured, schema-bound JSON records. These records preserve macroeconomic context, sector mapping, and chronological order.

---

## 2. Architecture Overview

The system operates in two distinct phases: **Ingestion/Extraction** and **Agentic Retrieval**.

```mermaid
graph TD
    A[Raw PDFs] --> B(Layer 1: Semantic Parser)
    B --> C(Layer 2: LLM Extractor)
    C --> D[(JSON Disk Storage)]
    D --> E[(ChromaDB Vector DB)]
    E --> F(Layer 3: Dossier Assembly)
    F --> G[LangGraph Agent Node]
```

### 2.1. Ingestion Layer
Scripts automatically scrape the NITI Aayog website and local directories for PDF reports, categorizing them by source (`economic_survey` or `niti_aayog`) and publication year.

### 2.2. The Parsing Layer
The `section_splitter.py` relies on targeted Regex heuristics to split the raw PDF text based on actual **Chapter Headings** rather than arbitrary character counts. This guarantees that semantic boundaries are respected.

### 2.3. The LLM Extraction Layer
The `structured_extractor.py` processes these chapters. If a chapter is exceptionally large, it utilizes a "Sub-section Windowing" technique:
- **Max Section Limit**: 24,000 characters.
- **Window Size**: 16,000 characters (~3,500 words).
- **Overlap**: 1,000 characters.

These massive windows are fed into a powerful 120B parameter model (`gpt-oss-120b`). The model forces the unstructured text into strict JSON schemas based on the document type.

### 2.4. Storage & State Tracking
To manage the heavy API workload and API rate limits, the `ingest.py` CLI uses a **Checkpointing System**:
- `extraction_state.json` tracks completed sections.
- A ThreadPool executes API calls concurrently (4 workers).
- If interrupted, the script resumes exactly where it left off.
- Extracted data is saved as `[doc_id]_structured.json` for manual review before being embedded into the ChromaDB `structured_records` collection.

---

## 3. Data Schema & Metadata Strategy

The core innovation of this system is the metadata design. By enforcing a structured schema, we transform scattered paragraphs into searchable database records.

### Economic Survey Schema (The "Intent")
Captures the government's forward-looking goals and proposals.
```json
{
  "sector": "Infrastructure",
  "policy_area": "National Monetisation Pipeline",
  "proposal": "Monetize brownfield infrastructure assets...",
  "challenges_mentioned": "Lack of private sector participation in certain asset classes.",
  "key_statistics": "Targeting Rs 6 lakh crore over 4 years.",
  "context": "Needed to fund the National Infrastructure Pipeline without expanding fiscal deficit."
}
```

### NITI Aayog Schema (The "Reality")
Captures on-the-ground execution and bottlenecks.
```json
{
  "sector": "Infrastructure",
  "policy_area": "National Monetisation Pipeline",
  "policy_change_details": "Revised bidding norms for highway toll projects.",
  "on_ground_execution": "Only 30% of year-1 targets met in railway sector.",
  "bottlenecks": "Regulatory delays and pricing disputes.",
  "recommendations": "Streamline dispute resolution mechanisms.",
  "context": "Initial investor hesitation due to opaque contract structures."
}
```

---

## 4. The Retrieval Layer: Dossier Assembly

When the LangGraph Agent needs information on the "Infrastructure" sector, it no longer searches for raw text chunks. Instead, `dossier.py` queries ChromaDB via metadata filters (`sector = 'Infrastructure'`) and assembles a **Sector Dossier**.

The Dossier organizes the structured records chronologically and groups them by `policy_area`, allowing the Agent to instantly visualize the trajectory of a policy.

**Example Dossier Format:**
> **── Policy Area: National Monetisation Pipeline ──**
> **[INTENT 2021]**: Target Rs 6 lakh crore. Context: Fiscal constraints.
> **[EXECUTION 2022]**: Target missed. Bottlenecks: Regulatory delays.
> **[INTENT 2023]**: Revised bidding norms introduced to attract capital.

By feeding this highly synthesized, noise-free dossier into the LangGraph `sector_analysis_node`, the final Agent operates with unparalleled clarity, resulting in professional-grade macroeconomic analysis.

## 5. Portfolio Rebalancing Layer

The policy agent answers *what* to own. This layer answers *how much* and *when to trim*, so a portfolio is neither all contrarian bets (missing execution-backed winners) nor all current winners (ruining accumulation).

- **Evidence stages.** The sector analysis scores four questions 0-3 with cited figures: is the policy announced, funded, converting to orders or capacity, and showing in earnings. Code derives a stage 0-4 (a stage needs it and every earlier question at 2 or more) and a maximum single-position size. Position size follows evidence, not conviction or price.
- **Sleeves.** Holdings are sorted into core, policy, option and ballast. Funds are recognised by name, direct stocks follow their sector's analysis, and a manual choice always wins.
- **Targets and bands.** Targets per risk band apply to the whole portfolio, including assets held outside the broker statement. Rebalancing triggers on the 5/25 rule, reviewed quarterly, with new money used before selling.
- **Caps and concentration.** Direct stocks are capped (8% single-stock limit, tighter by sleeve and evidence stage); a stock over its cap is trimmed by at most a third per review so winners are cut back, not sold out. Concentration is measured as effective number of holdings and sectors.

The model reports evidence; code decides stages, caps and actions. Details, API, code map, verification status and the backlog (prediction scoring, tax lots, price history) are in [docs/rebalancing.md](docs/rebalancing.md).
