"""
Short, high-signal Indian policy release fetchers (PIB, RBI, SEBI).

Step 2 of the Dual-Horizon Policy Engine:
Targets clean 1-3 page dated HTML/RSS releases (avoiding 600-page PDF
extraction loops) so official policy changes compile deterministically into
typed ``PolicyClaim`` records.
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.acquire.sources import rbi as rbi_source

log = logging.getLogger(__name__)

PIB_RSS_URL = "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Reg=3"
SEBI_RSS_URL = "https://www.sebi.gov.in/sebirss.xml"

EQUITY_RELEVANT_MINISTRIES: tuple[str, ...] = (
    "finance",
    "defence",
    "commerce",
    "industry",
    "power",
    "new and renewable energy",
    "chemicals",
    "fertilizers",
    "pharmaceuticals",
    "electronics",
    "information technology",
    "railways",
    "road transport",
    "telecommunications",
    "steel",
    "mines",
    "textiles",
    "housing",
    "urban affairs",
    "civil aviation",
    "ports",
    "jal shakti",
    "cabinet",
)


@dataclass(frozen=True)
class PolicyReleaseDoc:
    doc_id: str
    source_type: str       # "pib" | "rbi" | "sebi"
    title: str
    url: str
    published_date: str    # YYYY-MM-DD
    ministry_or_dept: str
    text: str


def _clean_text(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()


def _parse_rss_date(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    try:
        return parsedate_to_datetime(text).date().isoformat()
    except Exception:
        pass
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d %b %Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def _parse_rss_items(xml_text: str) -> list[dict[str, str]]:
    """Parse standard RSS 2.0 or Atom XML feed items safely."""
    cleaned = xml_text.strip().lstrip("\ufeff")
    # Some servers serve UTF-8 BOM mis-decoded as latin-1 ('ï»¿') before '<?xml'
    lt_idx = cleaned.find("<")
    if lt_idx > 0:
        cleaned = cleaned[lt_idx:]
    if not cleaned:
        return []
    root = ET.fromstring(cleaned)
    items: list[dict[str, str]] = []

    for node in root.findall(".//item"):
        title = _clean_text(node.findtext("title") or "")
        link = (node.findtext("link") or "").strip()
        pub_raw = (node.findtext("pubDate") or node.findtext("date") or "").strip()
        desc = _clean_text(BeautifulSoup(node.findtext("description") or "", "html.parser").get_text(" "))
        cat = _clean_text(node.findtext("category") or "")
        if link:
            items.append({
                "title": title,
                "link": link,
                "published_date": _parse_rss_date(pub_raw),
                "description": desc,
                "category": cat,
            })

    # Fallback for Atom feeds (<entry>)
    if not items:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for node in root.findall(".//atom:entry", ns):
            title = _clean_text(node.findtext("atom:title", "", ns))
            link_el = node.find("atom:link", ns)
            link = (link_el.get("href") or "").strip() if link_el is not None else ""
            pub_raw = node.findtext("atom:updated", "", ns) or node.findtext("atom:published", "", ns)
            summary = _clean_text(node.findtext("atom:summary", "", ns))
            if link:
                items.append({
                    "title": title,
                    "link": link,
                    "published_date": _parse_rss_date(pub_raw),
                    "description": summary,
                    "category": "",
                })
    return items


def parse_pib_release_html(
    html: str,
    url: str,
    *,
    fallback_title: str = "",
    fallback_date: str = "",
) -> PolicyReleaseDoc | None:
    """Extract ministry, release date, and full body text from a PIB release page."""
    soup = BeautifulSoup(html, "html.parser")
    ministry_el = soup.select_one(".MinistryNameSubhead, #MinistryName, .ministry")
    ministry = _clean_text(ministry_el.get_text(" ")) if ministry_el else ""

    title_el = soup.select_one("#Titleh1, h2#Titleh1, .ReleaseLang h2, h1")
    title = _clean_text(title_el.get_text(" ")) if title_el else fallback_title

    date_el = soup.select_one(".ReleaseDateSubHeaddateTime, #ReleaseDate, .date")
    pub_date = ""
    if date_el:
        raw_d = date_el.get_text(" ", strip=True)
        m = re.search(r"(\d{1,2}\s+[A-Z]{3,9}\s+\d{4}|\d{4}-\d{2}-\d{2})", raw_d, re.I)
        if m:
            pub_date = _parse_rss_date(m.group(1))
    pub_date = pub_date or fallback_date
    if not pub_date:
        return None

    # Remove nav/script/header boilerplate
    for tag in soup.select("script, style, nav, header, footer"):
        tag.decompose()
    body_el = soup.select_one(".innner-page-main-about-us-content-right-part, #ltrBody, .content-area, main")
    raw_body = body_el.get_text(" ", strip=True) if body_el else soup.get_text(" ", strip=True)
    text = _clean_text(raw_body)
    if not text:
        return None

    qs = parse_qs(urlparse(url).query)
    prid = next((v[0] for k, v in qs.items() if k.upper() == "PRID"), "")
    doc_id = f"pib:{prid}" if prid else f"pib:{pub_date}:{abs(hash(url)) % 100000}"

    return PolicyReleaseDoc(
        doc_id=doc_id,
        source_type="pib",
        title=title or doc_id,
        url=url,
        published_date=pub_date,
        ministry_or_dept=ministry or "PIB",
        text=text[:12_000],
    )


def parse_rbi_release_html(html: str, prid: int, url: str = "") -> PolicyReleaseDoc | None:
    """Reuse ``acquire/sources/rbi.py`` parser and extract release body text."""
    pr = rbi_source.parse_press_release(html, prid)
    if pr.published is None:
        return None
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, nav, header, footer"):
        tag.decompose()
    body_el = soup.select_one(".tablecontent2, #doublescroll, td.tdclass")
    text = _clean_text(body_el.get_text(" ", strip=True) if body_el else soup.get_text(" ", strip=True))
    if not text:
        return None
    return PolicyReleaseDoc(
        doc_id=f"rbi:{prid}",
        source_type="rbi",
        title=pr.title or f"RBI Release {prid}",
        url=url or rbi_source.PR_URL.format(prid),
        published_date=pr.published.isoformat(),
        ministry_or_dept="RBI",
        text=text[:12_000],
    )


def parse_sebi_circular_html(
    html: str,
    url: str,
    *,
    fallback_title: str = "",
    fallback_date: str = "",
) -> PolicyReleaseDoc | None:
    """Extract clean HTML text from a SEBI circular/press-release landing page."""
    if not fallback_date:
        m = re.search(r"([A-Z][a-z]{2,8}\s+\d{1,2},\s+\d{4})", html)
        if m:
            fallback_date = _parse_rss_date(m.group(1))
    if not fallback_date:
        return None

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, nav, header, footer"):
        tag.decompose()
    title_el = soup.select_one("h1, .title_inner, .section_title")
    title = _clean_text(title_el.get_text(" ")) if title_el else fallback_title
    body_el = soup.select_one(".cover_area, .main_content, #main_content, article")
    text = _clean_text(body_el.get_text(" ", strip=True) if body_el else soup.get_text(" ", strip=True))
    if not text:
        return None
    slug = urlparse(url).path.rstrip("/").split("/")[-1].replace(".html", "") or str(abs(hash(url)) % 100000)
    return PolicyReleaseDoc(
        doc_id=f"sebi:{slug}",
        source_type="sebi",
        title=title or slug,
        url=url,
        published_date=fallback_date,
        ministry_or_dept="SEBI",
        text=text[:12_000],
    )


_EQUITY_TITLE_KEYWORDS: tuple[str, ...] = (
    "cabinet",
    "ccpa",
    "capex",
    "tariff",
    "anti-dumping",
    "qco",
    "pli",
    "subsidy",
    "gst",
    "rbi",
    "sebi",
    "export",
    "import",
    "customs",
    "solar",
    "renewable",
    "grid",
    "rail",
    "highway",
    "port",
    "shipbuild",
    "acquisition",
    "aon",
    "semiconductor",
    "chemical",
    "fertilizer",
    "pharma",
    "steel",
    "mining",
    "textile",
    "gdp",
    "inflation",
    "cpi",
    "iip",
    "manufacturing",
    "infra",
    "fdi",
)


def is_equity_relevant_pib(item: dict[str, str], min_text: str = "") -> bool:
    blob = f"{item.get('title', '')} {item.get('category', '')} {min_text}".lower()
    return any(m in blob for m in EQUITY_RELEVANT_MINISTRIES) or any(
        kw in blob for kw in _EQUITY_TITLE_KEYWORDS
    )


def _is_sebi_policy_item(item: dict[str, str]) -> bool:
    link = (item.get("link") or "").lower()
    title = (item.get("title") or "").lower()
    if "/enforcement/" in link:
        return False
    if any(tok in title for tok in ("settlement order", "adjudication order", "appeal no.", "recovery proceeding")):
        return False
    return True


def fetch_recent_policy_releases(
    *,
    sources: tuple[str, ...] = ("pib", "rbi", "sebi"),
    limit_per_source: int = 8,
    client: PoliteClient | None = None,
) -> list[PolicyReleaseDoc]:
    """Fetch recent dated short policy releases from PIB, RBI, and SEBI."""
    http = client or PoliteClient(min_delay=1.0, timeout=30)
    docs: list[PolicyReleaseDoc] = []

    if "pib" in sources:
        try:
            xml = http.get_text(PIB_RSS_URL)
            rss_items = [x for x in _parse_rss_items(xml) if is_equity_relevant_pib(x)][:limit_per_source]
            for it in rss_items:
                try:
                    html = http.get_text(it["link"])
                    doc = parse_pib_release_html(
                        html, it["link"],
                        fallback_title=it["title"],
                        fallback_date=it["published_date"],
                    )
                    if doc is not None:
                        docs.append(doc)
                except Exception as exc:
                    log.warning("Skipping PIB release %s: %s", it["link"], exc)
        except Exception as exc:
            log.warning("PIB RSS fetch failed: %s", exc)

    if "rbi" in sources:
        try:
            landing = http.get_text(rbi_source.POLICY_PAGE)
            prids = rbi_source.press_release_ids(landing)[:limit_per_source]
            for prid in prids:
                url = rbi_source.PR_URL.format(prid)
                try:
                    html = http.get_text(url)
                    doc = parse_rbi_release_html(html, prid, url)
                    if doc is not None:
                        docs.append(doc)
                except Exception as exc:
                    log.warning("Skipping RBI PR %s: %s", prid, exc)
        except Exception as exc:
            log.warning("RBI policy listing fetch failed: %s", exc)

    if "sebi" in sources:
        try:
            xml = http.get_text(SEBI_RSS_URL)
            rss_items = [x for x in _parse_rss_items(xml) if _is_sebi_policy_item(x)][:limit_per_source]
            for it in rss_items:
                try:
                    html = http.get_text(it["link"])
                    doc = parse_sebi_circular_html(
                        html, it["link"],
                        fallback_title=it["title"],
                        fallback_date=it["published_date"],
                    )
                    if doc is not None:
                        docs.append(doc)
                except Exception as exc:
                    log.warning("Skipping SEBI item %s: %s", it["link"], exc)
        except Exception as exc:
            log.warning("SEBI RSS fetch failed: %s", exc)

    return docs
