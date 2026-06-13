from .dossier import retrieve_sector_dossier
from .web_research import (
    research_sector,
    research_sector_targeted,
    format_web_research_for_prompt,
    WebResearchResult,
)

__all__ = [
    "retrieve_sector_dossier",
    "research_sector",
    "research_sector_targeted",
    "format_web_research_for_prompt",
    "WebResearchResult",
]
