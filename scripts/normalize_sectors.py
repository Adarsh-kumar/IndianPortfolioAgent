"""
One-time LLM-based sector normalization.

Collects all unique sector names from structured JSONs,
asks a frontier LLM to map them to ~25-30 canonical sectors,
and saves the mapping to data/sector_map.json.
"""
import json
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # scripts/ -> repo root
sys.path.insert(0, str(ROOT / "src"))

from indian_portfolio_agent.llm import openrouter_chat, ChatMessage


def collect_raw_sectors() -> list[str]:
    """Return sorted unique sector names across all structured JSONs."""
    sectors = set()
    # Every document type, not just echapter_*: the narrower glob excluded all
    # NITI Aayog labels, so their sectors never entered the map and every one
    # of their records fell through to the fallback bucket.
    for f in sorted(glob.glob(str(ROOT / "data/structured/*_structured.json"))):
        if Path(f).name.startswith("test_"):
            continue
        for rec in json.loads(Path(f).read_text()):
            s = rec.get("sector", "").strip()
            if s:
                sectors.add(s)
    return sorted(sectors)


def build_sector_map(raw_sectors: list[str]) -> dict[str, str]:
    """Ask LLM to map raw sectors to canonical names."""
    prompt = (
        "You are a financial data analyst. Below is a list of sector labels extracted "
        "from Indian Economic Survey documents (2022-2026). Many are duplicates or "
        "variants of the same sector.\n\n"
        "YOUR TASK: Map every label to a CANONICAL sector name from this master list. "
        "If a label truly doesn't fit any, map it to the closest match.\n\n"
        "MASTER CANONICAL SECTORS (use these exact names):\n"
        "Agriculture, Automotive, Aviation, Banking & Finance, Capital Markets, "
        "Chemicals & Petrochemicals, Coal & Mining, Consumer Goods, Defence, "
        "Digital & IT Services, Education & Skills, Employment & Labour, "
        "Energy & Power, Environment & Climate, External Trade, "
        "Food Processing, Healthcare, Housing & Real Estate, "
        "Infrastructure, Insurance, Logistics & Transport, "
        "Manufacturing, Media & Entertainment, MSME, "
        "Oil & Gas, Pharmaceuticals, Rural Development, "
        "Services (General), Social Welfare, Steel & Metals, "
        "Telecom, Textiles & Apparel, Tourism & Hospitality, "
        "Urban Development, Water & Sanitation, Macro Economy\n\n"
        "If a label spans multiple sectors (e.g. 'Banking/Finance/SME'), map to the PRIMARY one.\n"
        "If a label is generic like 'All Sectors' or 'Governance', map to 'Macro Economy'.\n\n"
        "RAW LABELS:\n"
    )
    for s in raw_sectors:
        prompt += f"  - {s}\n"

    prompt += (
        "\nReturn ONLY a JSON object where keys are the raw labels (exactly as listed) "
        "and values are the canonical sector names from the master list above.\n"
        "Return raw JSON, no markdown fences."
    )

    response = openrouter_chat(
        messages=[
            ChatMessage(role="system", content="You produce valid JSON only. No commentary."),
            ChatMessage(role="user", content=prompt),
        ],
        model="openai/gpt-4.1-mini",
        max_tokens=8192,
    )

    # Parse - handle potential markdown fences
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3]

    mapping = json.loads(text)

    # Validate all raw sectors are mapped
    missing = [s for s in raw_sectors if s not in mapping]
    if missing:
        print(f"WARNING: {len(missing)} sectors unmapped: {missing[:10]}...")

    return mapping


def main():
    raw_sectors = collect_raw_sectors()
    print(f"Found {len(raw_sectors)} unique raw sector names")

    map_file = ROOT / "data" / "sector_map.json"
    existing: dict[str, str] = {}
    to_map = raw_sectors

    if map_file.exists():
        existing = json.loads(map_file.read_text())
        # Only ask the LLM about labels we have not already resolved.
        to_map = [s for s in raw_sectors if s not in existing]
        if not to_map:
            print(f"All {len(raw_sectors)} sectors already mapped in {map_file}")
            canonical = sorted(set(existing.values()))
            print(f"\n{len(canonical)} canonical sectors:")
            for c in canonical:
                count = sum(1 for v in existing.values() if v == c)
                print(f"  {c}: {count} raw names")
            return
        print(f"{len(to_map)} new sectors to map (keeping {len(existing)} existing)")

    print("Calling LLM for sector normalization...")
    # Merge rather than overwrite: the previous version re-mapped every label
    # and replaced the file wholesale, despite promising to keep the existing
    # entries — churning already-good mappings on every run.
    mapping = {**existing, **build_sector_map(to_map)}

    map_file.write_text(json.dumps(mapping, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(mapping)} mappings to {map_file} "
          f"({len(mapping) - len(existing)} new)")

    # Show distribution
    canonical = sorted(set(mapping.values()))
    print(f"\n{len(canonical)} canonical sectors:")
    for c in canonical:
        count = sum(1 for v in mapping.values() if v == c)
        print(f"  {c}: {count} raw names")


if __name__ == "__main__":
    main()
