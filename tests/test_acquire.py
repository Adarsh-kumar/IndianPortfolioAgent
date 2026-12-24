"""Acquisition layer: client behaviour, manifest, and the indiabudget adapter, all offline."""
import os

import pytest

from indian_portfolio_agent.acquire.http import (
    USER_AGENT,
    BlockedError,
    FetchError,
    HostGivenUp,
    PoliteClient,
    RobotsDisallowed,
)
from indian_portfolio_agent.acquire.manifest import DocRef, Manifest
from indian_portfolio_agent.acquire.sources import indiabudget as ib

PDF = b"%PDF-1.4 test document body"


class FakeResponse:
    def __init__(self, status=200, text="", content=b"", headers=None):
        self.status_code, self.text, self._content = status, text, content or text.encode()
        self.headers = {"Content-Type": "text/html", **(headers or {})}

    def iter_content(self, chunk_size=65536):
        yield self._content


class FakeSession:
    """Maps url -> response (or list of responses, consumed in order)."""

    def __init__(self, routes):
        self.routes, self.calls, self.headers = routes, [], {}

    def post(self, url, data=None, timeout=None, stream=False):
        self.posts = getattr(self, "posts", []) + [(url, data)]
        return self.get(url, timeout, stream)

    def get(self, url, timeout=None, stream=False):
        self.calls.append(url)
        r = self.routes.get(url, FakeResponse(404))
        if isinstance(r, list):
            r = r.pop(0) if len(r) > 1 else r[0]
        return r


def client(routes, **kw):
    sleeps = []
    c = PoliteClient(session=FakeSession(routes), sleep=sleeps.append, clock=lambda: 0.0, **kw)
    c.sleeps = sleeps
    return c


# ── http ────────────────────────────────────────────────────────────────

def test_identifies_honestly_and_never_pretends_to_be_a_browser():
    c = client({})
    assert c.session.headers["User-Agent"] == USER_AGENT == "IndianPortfolioAgent/0.1"
    assert "Mozilla" not in USER_AGENT


def test_missing_robots_means_no_restrictions():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(404),
                "https://a.gov.in/x": FakeResponse(200, "ok")})
    assert c.get_text("https://a.gov.in/x") == "ok"


def test_robots_forbidden_page_is_not_treated_as_a_block_of_the_whole_site():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(403),
                "https://a.gov.in/x": FakeResponse(200, "ok")})
    assert c.allowed("https://a.gov.in/x")


def test_robots_server_error_means_do_not_crawl():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(503)})
    with pytest.raises(RobotsDisallowed):
        c.get_text("https://a.gov.in/x")


def test_robots_rules_are_honoured():
    robots = FakeResponse(200, "User-agent: *\nDisallow: /private/\n", headers={"Content-Type": "text/plain"})
    c = client({"https://a.gov.in/robots.txt": robots, "https://a.gov.in/public": FakeResponse(200, "ok")})
    assert c.get_text("https://a.gov.in/public") == "ok"
    with pytest.raises(RobotsDisallowed):
        c.get_text("https://a.gov.in/private/doc")


def test_robots_junk_html_body_is_ignored_not_parsed():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(200, "<html>Untitled Page</html>"),
                "https://a.gov.in/x": FakeResponse(200, "ok")})
    assert c.allowed("https://a.gov.in/x")


def test_403_is_a_block_and_is_not_retried():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/x": FakeResponse(403)})
    with pytest.raises(BlockedError):
        c.get_text("https://a.gov.in/x")
    assert c.session.calls.count("https://a.gov.in/x") == 1  # no retry, no header tricks


def test_429_is_retried_then_succeeds():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(404),
                "https://a.gov.in/x": [FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse(200, "ok")]})
    assert c.get_text("https://a.gov.in/x") == "ok"
    assert 3.0 in c.sleeps  # honoured Retry-After


def test_404s_do_not_make_the_client_give_up_on_a_host():
    routes = {"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/ok": FakeResponse(200, "ok")}
    c = client(routes, max_consecutive_failures=3)
    for i in range(10):
        with pytest.raises(FetchError):
            c.get_text(f"https://a.gov.in/dead{i}")
    assert c.get_text("https://a.gov.in/ok") == "ok"


def test_repeated_server_failures_make_the_client_give_up_on_that_host():
    routes = {"https://a.gov.in/robots.txt": FakeResponse(404)}
    routes.update({f"https://a.gov.in/e{i}": FakeResponse(500) for i in range(5)})
    c = client(routes, max_consecutive_failures=2, max_attempts=1)
    for i in range(2):
        with pytest.raises(FetchError):
            c.get_text(f"https://a.gov.in/e{i}")
    with pytest.raises(HostGivenUp):
        c.get_text("https://a.gov.in/e2")


def test_requests_to_one_host_are_spaced_out():
    t = [0.0]
    sleeps = []
    c = PoliteClient(session=FakeSession({"https://a.gov.in/robots.txt": FakeResponse(404),
                                          "https://a.gov.in/1": FakeResponse(200, "x"),
                                          "https://a.gov.in/2": FakeResponse(200, "x")}),
                     min_delay=2.0, sleep=lambda s: (sleeps.append(s), t.__setitem__(0, t[0] + s)),
                     clock=lambda: t[0])
    c.get_text("https://a.gov.in/1")
    c.get_text("https://a.gov.in/2")
    assert any(s == pytest.approx(2.0) for s in sleeps)


def test_download_writes_valid_pdf_atomically(tmp_path):
    c = client({"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/d.pdf": FakeResponse(200, content=PDF)})
    dest = tmp_path / "sub" / "d.pdf"
    sha, size = c.download("https://a.gov.in/d.pdf", dest)
    assert dest.read_bytes() == PDF and size == len(PDF) and len(sha) == 64
    assert [p.name for p in dest.parent.iterdir()] == ["d.pdf"]  # no .part left behind


def test_download_rejects_html_error_page_served_as_200(tmp_path):
    c = client({"https://a.gov.in/robots.txt": FakeResponse(404),
                "https://a.gov.in/d.pdf": FakeResponse(200, "<html>Access Denied</html>")})
    dest = tmp_path / "d.pdf"
    with pytest.raises(FetchError, match="not a PDF"):
        c.download("https://a.gov.in/d.pdf", dest)
    assert not dest.exists() and os.listdir(tmp_path) == []


# ── manifest ────────────────────────────────────────────────────────────

def ref(url, **kw):
    base = dict(source="s", doc_type="t", title="T", url=url, period_label="2020-21", fiscal_year=2020)
    return DocRef(**{**base, **kw})


def test_manifest_counts_new_and_known_and_keeps_download_state(tmp_path):
    m = Manifest(tmp_path / "m.db")
    assert m.add_discovered([ref("https://x/1.pdf"), ref("https://x/2.pdf")]) == (2, 0)
    row = m.pending()[0]
    m.mark_downloaded(row["id"], local_path="/p", sha256="abc", size=10)
    # Rediscovery (e.g. with a corrected release date) must not reset a downloaded document.
    assert m.add_discovered([ref("https://x/1.pdf", published_date="2021-01-29", date_basis="curated"),
                             ref("https://x/2.pdf"), ref("https://x/3.pdf")]) == (1, 2)
    assert {r["url"] for r in m.pending()} == {"https://x/2.pdf", "https://x/3.pdf"}
    done = m.db.execute("SELECT status, published_date, date_basis FROM documents WHERE status='downloaded'").fetchone()
    assert done["published_date"] == "2021-01-29" and done["date_basis"] == "curated"


def test_manifest_tracks_failures_blocks_and_undated(tmp_path):
    m = Manifest(tmp_path / "m.db")
    m.add_discovered([ref("https://x/1.pdf"), ref("https://x/2.pdf", published_date="2020-01-01", date_basis="curated")])
    a, b = m.pending()
    m.mark_failed(a["id"], "HTTP 500")
    m.mark_failed(b["id"], "blocked", blocked=True)
    assert m.pending() == [] and len(m.pending(retry_failed=True)) == 1  # blocked is not auto-retried
    stats = {(r["status"]): (r["n"], r["undated"]) for r in m.stats()}
    assert stats["failed"] == (1, 1) and stats["blocked"] == (1, 0)


# ── indiabudget adapter ─────────────────────────────────────────────────

INDEX = """<table><tr>
<td><a href="https://www.indiabudget.gov.in/budget2024-25/economicsurvey/index.php">2023-2024</a></td>
<td><a href="https://www.indiabudget.gov.in/budget2011-2012/survey.asp">2010-2011</a></td>
<td><a href="https://www.indiabudget.gov.in/budget2025-26/economicsurvey/index.php">2025-2026</a></td>
<td><a href="doc/Budget_at_Glance/x.pdf">2024-2025(I)</a></td>
<td><a href="about.php">About us</a></td></tr></table>"""


def test_parse_label_and_period():
    assert ib.parse_label("2024-2025(I)") == (2024, True)
    assert ib.parse_label(" 2009-2010 ") == (2009, False)
    assert ib.parse_label("Budget Speech") is None
    assert ib.period_label(2024, True) == "2024-25-interim" and ib.period_label(2009) == "2009-10"


def test_year_pages_listed_newest_first_and_skip_non_years():
    pages = ib.list_year_pages(INDEX, ib.ES_INDEX)
    assert [(y, i) for y, i, _ in pages] == [(2025, False), (2023, False), (2010, False)]


@pytest.mark.parametrize("url,title,hindi", [
    ("https://x/doc/hechapter.pdf", "", True), ("https://x/doc/hechap10_vol2.pdf", "", True),
    ("https://x/Volume-I/Hindi-Volume-1.pdf", "", True), ("https://x/a.pdf", "आर्थिक समीक्षा", True),
    ("https://x/doc/echapter.pdf", "Economic Survey", False), ("https://x/doc/echap01_vol1.pdf", "", False),
])
def test_hindi_detection(url, title, hindi):
    assert ib.is_hindi(url, title) is hindi


def test_budget_doc_classification():
    assert ib.classify_budget_doc("https://x/bspeech.pdf", "Budget Speech") == "budget_speech"
    assert ib.classify_budget_doc("https://x/budget_at_a_glance.pdf", "") == "budget_at_a_glance"
    assert ib.classify_budget_doc("https://x/doc/eb/allsbe.pdf", "Expenditure Budget") == "expenditure_budget"
    assert ib.classify_budget_doc("https://x/other.pdf", "Misc") == "union_budget_other"


ES_PAGE = """<a href="doc/echapter.pdf">Vol 1 full</a><a href="doc/hechapter.pdf">हिंदी</a>
<a href="doc/vol1chapter/echap01_vol1.pdf">Chapter 1</a><a href="appendixPDF/tab1.1A.pdf">Table</a>
<a href="doc/estat1.pdf">Statistical appendix</a>"""


def test_economic_survey_discovery_filters_and_dates():
    routes = {
        "https://www.indiabudget.gov.in/robots.txt": FakeResponse(404),
        ib.ES_INDEX: FakeResponse(200, INDEX),
        "https://www.indiabudget.gov.in/budget2024-25/economicsurvey/index.php": FakeResponse(200, ES_PAGE),
        "https://www.indiabudget.gov.in/budget2011-2012/survey.asp": FakeResponse(200, "<a href='es2010-11/echap-01.pdf'>Ch 1</a>"),
        "https://www.indiabudget.gov.in/budget2025-26/economicsurvey/index.php": FakeResponse(200, ES_PAGE),
    }
    docs = list(ib.discover_economic_survey(client(routes), from_year=2010))
    by_url = {d.url.rsplit("/", 1)[-1]: d for d in docs if d.fiscal_year == 2023}
    assert set(by_url) == {"echapter.pdf", "echap01_vol1.pdf", "estat1.pdf"}  # no Hindi, no per-table PDFs
    assert by_url["echapter.pdf"].granularity == "volume" and by_url["echap01_vol1.pdf"].granularity == "chapter"
    assert {d.published_date for d in docs if d.fiscal_year == 2023} == {"2024-07-22"}
    old = next(d for d in docs if d.fiscal_year == 2010)
    assert old.published_date == "2011-02-25" and old.date_basis == "curated" and old.period_label == "2010-11"
    undated = [d for d in docs if d.fiscal_year == 2025]  # no curated date for 2025-26: must say so, not guess
    assert undated and all(d.published_date is None and d.date_basis == "unknown" for d in undated)


def test_crawl_does_not_leave_the_year_folder_or_abort_on_a_dead_subpage():
    start = "https://www.indiabudget.gov.in/budget2020-21/index.php"
    routes = {
        "https://www.indiabudget.gov.in/robots.txt": FakeResponse(404),
        start: FakeResponse(200, """<a href="sub.php">Sub</a><a href="dead.php">Dead</a>
            <a href="https://www.indiabudget.gov.in/budget2019-20/other.php">Other year</a>
            <a href="a.pdf">A</a>"""),
        "https://www.indiabudget.gov.in/budget2020-21/sub.php": FakeResponse(200, "<a href='b.pdf'>B</a>"),
    }
    c = client(routes)
    found = [u.rsplit("/", 1)[-1] for u, _ in ib.crawl_pdfs(c, start, prefix="https://www.indiabudget.gov.in/budget2020-21/")]
    assert sorted(found) == ["a.pdf", "b.pdf"]
    assert not any("budget2019-20" in call for call in c.session.calls)


def test_page_extension_check_is_not_vacuously_true():
    # Regression: endswith(("", ...)) matched every path, so files were fetched as web pages.
    start = "https://www.indiabudget.gov.in/budget2020-21/index.php"
    routes = {"https://www.indiabudget.gov.in/robots.txt": FakeResponse(404),
              start: FakeResponse(200, "<a href='f.zip'>zip</a><a href='d.xls'>xls</a><a href='d.docx'>doc</a><a href='p.php'>page</a>"),
              "https://www.indiabudget.gov.in/budget2020-21/p.php": FakeResponse(200, "")}
    c = client(routes)
    list(ib.crawl_pdfs(c, start, prefix="https://www.indiabudget.gov.in/budget2020-21/"))
    fetched = [u.rsplit("/", 1)[-1] for u in c.session.calls if "robots" not in u]
    assert fetched == ["index.php", "p.php"]


def test_page_cap_bounds_the_crawl():
    start = "https://www.indiabudget.gov.in/budget2020-21/index.php"
    links = "".join(f"<a href='p{i}.php'>p</a>" for i in range(30))
    routes = {"https://www.indiabudget.gov.in/robots.txt": FakeResponse(404), start: FakeResponse(200, links)}
    c = client(routes)
    list(ib.crawl_pdfs(c, start, prefix="https://www.indiabudget.gov.in/budget2020-21/", max_pages=5))
    assert len([u for u in c.session.calls if "robots" not in u]) == 5


@pytest.mark.parametrize("url,title,tier", [
    ("https://x/budget2022-23/doc/eb/dg100.pdf", "100- Ministry of Tribal Affairs", "detail"),
    ("https://x/budget2022-23/doc/eb/sbe100.pdf", "100- Ministry of Tribal Affairs", "detail"),
    ("https://x/budget2022-23/doc/cen/cus0222.pdf", "Notification No. 02/2022-Customs", "detail"),
    ("https://x/budget2022-23/doc/AFS/afs4.pdf", "Capital Account - Disbursements", "detail"),
    ("https://x/budget2022-23/doc/rec/receipts4a.pdf", "4A. Statement showing State-wise Distribution", "detail"),
    ("https://x/budget2022-23/doc/AFS/allafs.pdf", "Annual Financial Statement (Full)", "core"),
    ("https://x/budget2022-23/doc/Budget_Speech.pdf", "Speech", "core"),
    ("https://x/budget2022-23/doc/bh1.pdf", "Budget Highlights (Key Features)", "core"),
    ("https://x/budget2022-23/doc/eb/vol1.pdf", "Expenditure Profile Full", "core"),
    ("https://x/budget2022-23/doc/fb.pdf", "Memorandum Explaining the Provisions in the Finance Bill", "core"),
])
def test_budget_tiering(url, title, tier):
    assert ib.classify_tier(url, title) == tier


def test_manifest_tier_filter_and_in_place_upgrade(tmp_path):
    import sqlite3
    old = tmp_path / "old.db"  # a manifest created before tiers existed
    db = sqlite3.connect(old)
    db.executescript("""CREATE TABLE documents (id TEXT PRIMARY KEY, source TEXT NOT NULL, doc_type TEXT NOT NULL,
        title TEXT NOT NULL, url TEXT NOT NULL UNIQUE, period_label TEXT NOT NULL, fiscal_year INTEGER,
        published_date TEXT, date_basis TEXT NOT NULL DEFAULT 'unknown', granularity TEXT NOT NULL DEFAULT 'document',
        status TEXT NOT NULL DEFAULT 'discovered', local_path TEXT, sha256 TEXT, bytes INTEGER, error TEXT,
        discovered_at TEXT NOT NULL, fetched_at TEXT);
        INSERT INTO documents (id,source,doc_type,title,url,period_label,discovered_at) VALUES ('1','s','t','T','https://x/old.pdf','p','2020-01-01T00:00:00+00:00');""")
    db.commit(); db.close()
    m = Manifest(old)
    m.add_discovered([ref("https://x/core.pdf"), ref("https://x/detail.pdf", tier="detail")])
    assert {r["url"] for r in m.pending(tiers=("core",))} == {"https://x/old.pdf", "https://x/core.pdf"}
    assert len(m.pending(tiers=("core", "detail"))) == 3


def test_crawl_never_files_other_years_documents_under_this_year():
    # Regression: a year's page links to a speeches archive listing every year back to 1947.
    # Those PDFs got this year's release date, which is look-ahead bias in a backtest.
    base = "https://www.indiabudget.gov.in/"
    start = base + "budget2022-23/index.php"
    routes = {
        base + "robots.txt": FakeResponse(404),
        start: FakeResponse(200, """<a href="doc/Budget_Speech.pdf">Speech</a>
            <a href="bspeech.php">Budget Speeches archive</a>
            <a href="https://www.indiabudget.gov.in/budget2011-2012/ub2011-12/bs/bs.pdf">2011 - 2012</a>"""),
        base + "budget2022-23/bspeech.php": FakeResponse(200, "<a href='old/1948.pdf'>1948 - 1949</a>"),
    }
    c = client(routes)
    prefix = base + "budget2022-23/"
    found = [u for u, _ in ib.crawl_pdfs(c, start, prefix=prefix, exclude=ib._UB_EXCLUDE, pdf_prefix=prefix)]
    assert found == [prefix + "doc/Budget_Speech.pdf"]
    assert not any("bspeech" in call for call in c.session.calls)  # the archive page was not even fetched


SPEECHES = """<a href="doc/bspeech/bs2026_27.pdf">2026 - 2027</a><a href="doc/bspeech/bs201112.pdf">2011 - 2012</a>
<a href="doc/bspeech/bs201920(I).pdf">2019 - 2020(I)</a><a href="doc/bspeech/bs201920.pdf">2019 - 2020</a>
<a href="doc/bspeech/bs200910.pdf">2009 - 2010</a><a href="index.php">Home</a><a href="doc/bspeech/bs201112.pdf">2011 - 2012</a>"""


def test_budget_speeches_take_their_year_from_the_row_label():
    routes = {"https://www.indiabudget.gov.in/robots.txt": FakeResponse(404), ib.SPEECH_INDEX: FakeResponse(200, SPEECHES)}
    docs = {d.period_label: d for d in ib.discover_budget_speeches(client(routes), 2010, 9999)}
    assert set(docs) == {"2026-27", "2011-12", "2019-20-interim", "2019-20"}  # 2009 excluded, duplicate row collapsed
    assert docs["2011-12"].published_date == "2011-02-28" and docs["2011-12"].url.endswith("bs201112.pdf")
    assert docs["2019-20-interim"].published_date == "2019-02-01" and docs["2019-20"].published_date == "2019-07-05"
    assert docs["2026-27"].published_date is None and docs["2026-27"].date_basis == "unknown"  # not guessed
    assert all(d.tier == "core" and d.doc_type == "budget_speech" for d in docs.values())


# ══ DEA Monthly Economic Review ═════════════════════════════════════════

from indian_portfolio_agent.acquire.sources import dea, rbi  # noqa: E402

DEA_HTML = """
<div id="collapse2026" class="accordion-collapse"><div class="accordion-body"><div class="row">
 <div class="col-lg-3 col-md-6">
  <div class="views-field views-field-field-monthly-economic-month"><div class="field-content"> February</div></div>
  <div class="views-field views-field-field-monthly-economic-document"><div class="field-content">
   <a href=" /files/monthly_economic_report_documents/Monthly%20Economic%20Review%20February%202026.pdf" class="viewBtn">VIEW</a></div></div>
 </div>
 <div class="col-lg-3 col-md-6">
  <div class="views-field views-field-field-monthly-economic-month"><div class="field-content">December</div></div>
  <div class="field-content"><a href="/files/monthly_economic_report_documents/MER_Dec.pdf" class="viewBtn">VIEW</a></div>
 </div>
 <div class="col-lg-3 col-md-6">
  <div class="views-field views-field-field-monthly-economic-month"><div class="field-content">Special Issue</div></div>
  <div class="field-content"><a href="/files/x.pdf" class="viewBtn">VIEW</a></div>
 </div>
 <div class="col-lg-3 col-md-6">
  <div class="views-field views-field-field-monthly-economic-month"><div class="field-content">March</div></div>
  <div class="field-content">no document yet</div>
 </div>
</div></div></div>
<div id="collapse2010" class="accordion-collapse"><div class="accordion-body"><div class="row">
 <div class="col-lg-3"><div class="views-field-field-monthly-economic-month"><div class="field-content">March</div></div>
  <a href="/files/monthly_economic_report_documents/old_mar10.pdf" class="viewBtn">VIEW</a></div>
 <div class="col-lg-3"><div class="views-field-field-monthly-economic-month"><div class="field-content">April</div></div>
  <a href="/files/monthly_economic_report_documents/old_apr10.pdf" class="viewBtn">VIEW</a></div>
</div></div></div>"""


def test_dea_parse_pairs_months_with_their_own_pdf_and_skips_unreadable_entries():
    got = dea.parse_mer_page(DEA_HTML)
    assert (2026, 2, "https://dea.gov.in/files/monthly_economic_report_documents/Monthly%20Economic%20Review%20February%202026.pdf") in got
    assert (2026, 12, "https://dea.gov.in/files/monthly_economic_report_documents/MER_Dec.pdf") in got
    assert not any(m == 3 and y == 2026 for y, m, _ in got)   # no document link
    assert len([g for g in got if g[0] == 2026]) == 2          # "Special Issue" is not a month


def test_dea_dates_are_conservative_and_labelled_as_such():
    assert dea.conservative_release(2026, 2) == "2026-03-31"
    assert dea.conservative_release(2025, 12) == "2026-01-31"      # December rolls into the next year
    assert dea.conservative_release(2024, 1) == "2024-02-29"       # leap year


def test_dea_discovery_assigns_fiscal_year_and_filters_by_it():
    c = client({"https://dea.gov.in/robots.txt": FakeResponse(404), dea.MER_URL: FakeResponse(200, DEA_HTML)})
    docs = {d.period_label: d for d in dea.discover_dea_mer(c, from_year=2025, to_year=2026)}
    assert set(docs) == {"2026-02", "2026-12"}                      # Mar/Apr 2010 are FY2009 / FY2010: out of range
    assert docs["2026-02"].fiscal_year == 2025 and docs["2026-12"].fiscal_year == 2026
    assert all(d.date_basis == "conservative_lag" and d.source == "dea_mer" and d.tier == "core" for d in docs.values())
    older = {d.period_label for d in dea.discover_dea_mer(client({"https://dea.gov.in/robots.txt": FakeResponse(404), dea.MER_URL: FakeResponse(200, DEA_HTML)}), 2010, 2010)}
    assert older == {"2010-04"}                                      # March 2010 belongs to FY2009-10


# ══ RBI ═════════════════════════════════════════════════════════════════

RBI_PAGE = """<html><body><form method="post" action="./Annualpolicy.aspx" id="form1">
<input type="hidden" name="__VIEWSTATE" value="VS123" /><input type="hidden" name="__EVENTVALIDATION" value="EV456" />
<input type="hidden" name="hdnYear" id="hdnYear" /><input type="submit" name="btn" id="btn" value="Go" />
<a class="year" href="#" id="2026" onclick='GetYear("2026")'>2026</a>
<a class="year" href="#" id="2019" onclick='GetYear("2019")'>2019</a>
<a class="year" href="#" id="2012" onclick='GetYear("2012")'>2012</a>
</form></body></html>"""


def pr_page(prid, title, date_text, pdf=None, body="Full text of the statement."):
    attach = f"<a href='{pdf}'><img></a>" if pdf else ""
    return f"""<html><body><table><tr><td class="tableheader">{attach} ( 330 kb )</td></tr>
<tr><td align="right" class="tableheader"><b> Date : {date_text}</b></td></tr>
<tr><td class="tableheader"><b>{title}</b></td></tr>
<tr class="tablecontent1"><td>{body}</td></tr></table>
<div class="footer">Today: Nov 30, 2026</div></body></html>"""


def test_rbi_year_tabs_and_form_replicate_the_pages_own_button():
    assert rbi.available_years(RBI_PAGE) == [2026, 2019, 2012]
    action, data = rbi.build_year_form(RBI_PAGE, rbi.POLICY_PAGE, 2019)
    assert action == "https://www.rbi.org.in/Scripts/Annualpolicy.aspx"
    assert data == {"__VIEWSTATE": "VS123", "__EVENTVALIDATION": "EV456", "hdnYear": "2019", "btn": "Go"}


def test_rbi_press_release_ids_handle_every_link_style_and_dedupe():
    html = """<a href="BS_PressReleaseDisplay.aspx?prid=26124">Press Release</a>
      <a href="../scripts/BS_PressReleaseDisplay.aspx?prid=25835">Press Release</a>
      <a href="http://rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=25841">Governor's Press Statement</a>
      <a href="https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=26124">dup</a>
      <a href="/scripts/BS_PressReleaseDisplay.aspx">Press Releases</a><a href="BS_SpeechesView.aspx?Id=15">speech</a>"""
    assert rbi.press_release_ids(html) == [26124, 25835, 25841]


def test_rbi_press_release_parse_reads_the_documents_date_not_the_page_chrome():
    pdf = "https://rbidocs.rbi.org.in/rdocs/PressRelease/PDFs/PR15309ABC.PDF"
    pr = rbi.parse_press_release(pr_page(48982, "RBI releases December 2019 Financial Stability Report", "Dec 27, 2019", pdf), 48982)
    assert pr.published.isoformat() == "2019-12-27"            # not the "Nov 30, 2026" footer
    assert pr.title == "RBI releases December 2019 Financial Stability Report" and pr.pdf_url == pdf
    no_pdf = rbi.parse_press_release(pr_page(1, "Governor's Statement", "October 7, 2026"), 1)
    assert no_pdf.pdf_url is None and no_pdf.published.isoformat() == "2026-10-07"   # full month name also works
    assert rbi.parse_press_release("<html>nothing</html>", 2).published is None


@pytest.mark.parametrize("title,default,expected", [
    ("Minutes of the Monetary Policy Committee Meeting February 5-7, 2019", "rbi_policy", "rbi_mpc_minutes"),
    ("Third Quarter Review of Monetary Policy 2011-12 Press Statement by Dr. D. Subbarao, Governor", "rbi_policy", "rbi_policy_statement"),
    ("Governor's Statement: October 7, 2026", "rbi_policy", "rbi_policy_statement"),
    ("Statement on Developmental and Regulatory Policies", "rbi_policy", "rbi_policy_statement"),
    ("RBI releases June 2019 Financial Stability Report", "rbi_fsr", "rbi_fsr"),
    ("Some unrelated notice", "rbi_policy", "rbi_policy_other"),
])
def test_rbi_classification(title, default, expected):
    assert rbi.classify(title, default) == expected


def test_rbi_fiscal_year_boundary():
    from datetime import date as d
    assert rbi.fiscal_year_of(d(2019, 3, 31)) == 2018 and rbi.fiscal_year_of(d(2019, 4, 1)) == 2019


def rbi_client(extra=None):
    routes = {
        "https://www.rbi.org.in/robots.txt": FakeResponse(418),       # RBI's robots.txt is itself blocked
        "https://rbidocs.rbi.org.in/robots.txt": FakeResponse(404),
        rbi.POLICY_PAGE: FakeResponse(200, RBI_PAGE),
        "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=101": FakeResponse(200, pr_page(101, "Minutes of the Monetary Policy Committee Meeting February 5-7, 2019", "Feb 21, 2019", "https://rbidocs.rbi.org.in/rdocs/PressRelease/PDFs/M101.PDF")),
        "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=102": FakeResponse(200, pr_page(102, "Governor's Statement", "Feb 7, 2019")),
        "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=103": FakeResponse(200, "<html>no header cells</html>"),
        "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=104": FakeResponse(500),
        "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=105": FakeResponse(200, pr_page(105, "Old statement", "Jan 24, 2012")),
    }
    routes.update(extra or {})
    return client(routes, max_attempts=1)


def test_rbi_policy_discovery_end_to_end_with_a_fake_site():
    # The POST (year form submit) returns the year page listing prids; routes are keyed by URL so the
    # same URL serves both the landing GET and the POST: the year page is what we want back.
    year_page = RBI_PAGE + """<a href="BS_PressReleaseDisplay.aspx?prid=101">Minutes</a>
      <a href="BS_PressReleaseDisplay.aspx?prid=102">Statement</a><a href="BS_PressReleaseDisplay.aspx?prid=103">x</a>
      <a href="BS_PressReleaseDisplay.aspx?prid=104">y</a><a href="BS_PressReleaseDisplay.aspx?prid=105">old</a>"""
    c = rbi_client()
    landing = FakeResponse(200, RBI_PAGE)
    c.session.routes[rbi.POLICY_PAGE] = [landing, FakeResponse(200, year_page)]  # GET then POST
    docs = {d.landing_url.rsplit("=", 1)[-1]: d for d in rbi.discover_rbi_policy(c, from_year=2018, to_year=2019)}
    assert set(docs) == {"101", "102"}                    # 103 undated, 104 server error, 105 out of range: all skipped
    minutes, stmt = docs["101"], docs["102"]
    # The PDF host is behind bot-defense, so the press-release page (which holds the full text) is the document.
    assert minutes.doc_type == "rbi_mpc_minutes" and minutes.content_type == "html" and minutes.url.endswith("prid=101")
    assert minutes.published_date == "2019-02-21" and minutes.date_basis == "header" and minutes.fiscal_year == 2018
    assert stmt.content_type == "html" and stmt.url.endswith("prid=102") and stmt.source == "rbi_policy"
    assert all(d.fetch_mode == "auto" and "rbidocs" not in d.url for d in docs.values())
    url, data = c.session.posts[0]
    assert url == rbi.POLICY_PAGE and data["hdnYear"] == "2019" and data["__VIEWSTATE"] == "VS123"


def test_rbi_known_press_releases_are_not_refetched():
    year_page = RBI_PAGE + '<a href="BS_PressReleaseDisplay.aspx?prid=101">m</a><a href="BS_PressReleaseDisplay.aspx?prid=102">s</a>'
    c = rbi_client()
    c.session.routes[rbi.POLICY_PAGE] = [FakeResponse(200, RBI_PAGE), FakeResponse(200, year_page)]
    known = {"https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=101"}
    docs = list(rbi.discover_rbi_policy(c, from_year=2018, to_year=2019, known=known))
    assert [d.landing_url.rsplit("=", 1)[-1] for d in docs] == ["102"]
    assert not any("prid=101" in call for call in c.session.calls)


AR_HTML = """<a href="https://rbidocs.rbi.org.in/rdocs/AnnualReport/PDFs/0AR29052026F5B9.PDF"></a>
<a href="https://rbidocs.rbi.org.in/rdocs/AnnualReport/PDFs/04CREDIT29052026693.PDF"></a>
<a href="https://rbidocs.rbi.org.in/rdocs/AnnualReport/PDFs/0AR29052026F5B9.PDF"></a>
<a href="BS_PressReleaseDisplay.aspx?prid=62821">Press Release</a><a href="BS_PressReleaseDisplay.aspx?prid=999">Other news</a>"""


def test_rbi_annual_report_page_parse_and_tiering():
    pdfs, prid = rbi.parse_annual_report_page(AR_HTML)
    assert len(pdfs) == 2 and prid == 62821
    ar_landing = RBI_PAGE.replace("Annualpolicy.aspx", "AnnualReportPublications.aspx")
    c = rbi_client({
        "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=62821": FakeResponse(200, pr_page(62821, "Annual Report", "May 29, 2026")),
    })
    c.session.routes[rbi.AR_PAGE] = [FakeResponse(200, ar_landing), FakeResponse(200, AR_HTML)]
    docs = list(rbi.discover_rbi_annual_report(c, from_year=2025, to_year=2025))
    assert len(docs) == 2 and all(d.fiscal_year == 2025 and d.period_label == "2025-26" for d in docs)
    full = next(d for d in docs if d.granularity == "volume")
    assert full.tier == "core" and next(d for d in docs if d.granularity == "chapter").tier == "detail"
    assert full.published_date == "2026-05-29" and full.date_basis == "header"


# ══ client: forms, HTML, and local paths ═════════════════════════════════

def test_post_form_sends_the_data_and_is_still_throttled_and_blockable():
    c = client({"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/f": FakeResponse(200, "year page")})
    assert c.post_form("https://a.gov.in/f", {"hdnYear": "2019"}) == "year page"
    assert c.session.posts == [("https://a.gov.in/f", {"hdnYear": "2019"})]
    blocked = client({"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/f": FakeResponse(403)})
    with pytest.raises(BlockedError):
        blocked.post_form("https://a.gov.in/f", {})


def test_html_download_validates_that_it_is_html(tmp_path):
    ok = client({"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/p": FakeResponse(200, "<!DOCTYPE html><html>text</html>")})
    sha, size = ok.download("https://a.gov.in/p", tmp_path / "p.html", kind="html")
    assert (tmp_path / "p.html").read_text().startswith("<!DOCTYPE") and size > 0 and len(sha) == 64
    bad = client({"https://a.gov.in/robots.txt": FakeResponse(404), "https://a.gov.in/q": FakeResponse(200, content=b"\x00\x01binary")})
    with pytest.raises(FetchError, match="not an HTML"):
        bad.download("https://a.gov.in/q", tmp_path / "q.html", kind="html")
    assert not (tmp_path / "q.html").exists()


def test_html_documents_are_named_by_id_so_query_string_urls_cannot_collide():
    from indian_portfolio_agent.cli.acquire import local_path_for
    a = local_path_for("rbi_policy", "2019-02", "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=1", "html", "abc")
    b = local_path_for("rbi_policy", "2019-02", "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=2", "html", "def")
    assert a.name == "abc.html" and b.name == "def.html" and a != b
    assert local_path_for("s", "p", "https://x/doc/a.pdf").name == "doc__a.pdf"


def test_manifest_upgrades_old_schema_with_new_columns(tmp_path):
    import sqlite3
    old = tmp_path / "v1.db"
    db = sqlite3.connect(old)
    db.executescript("""CREATE TABLE documents (id TEXT PRIMARY KEY, source TEXT NOT NULL, doc_type TEXT NOT NULL,
        title TEXT NOT NULL, url TEXT NOT NULL UNIQUE, period_label TEXT NOT NULL, fiscal_year INTEGER, published_date TEXT,
        date_basis TEXT NOT NULL DEFAULT 'unknown', granularity TEXT NOT NULL DEFAULT 'document', tier TEXT NOT NULL DEFAULT 'core',
        status TEXT NOT NULL DEFAULT 'discovered', local_path TEXT, sha256 TEXT, bytes INTEGER, error TEXT,
        discovered_at TEXT NOT NULL, fetched_at TEXT);
        INSERT INTO documents (id,source,doc_type,title,url,period_label,discovered_at) VALUES ('1','s','t','T','https://x/o.pdf','p','2020-01-01T00:00:00+00:00');""")
    db.commit(); db.close()
    m = Manifest(old)
    m.add_discovered([ref("https://x/n.html", content_type="html", landing_url="https://x/page")])
    rows = {r["url"]: r for r in m.pending()}
    assert rows["https://x/o.pdf"]["content_type"] == "pdf" and rows["https://x/n.html"]["content_type"] == "html"
    assert m.known_landing_urls() == {"https://x/page"}


def test_default_session_verifies_tls_with_the_os_trust_store():
    from indian_portfolio_agent.acquire.http import _OSTrustAdapter, make_session
    session = make_session()
    assert isinstance(session.get_adapter("https://dea.gov.in/"), _OSTrustAdapter)
    assert session.verify is True  # verification is never turned off
    assert PoliteClient().session.get_adapter("https://dea.gov.in/").__class__ is _OSTrustAdapter


@pytest.mark.parametrize("stem,full", [
    ("0AR29052026F5B9", True), ("0ANNUALREPORT2ABC", True), ("00A157C1B5ECBE6984", True),
    ("01LETTER290526A5A7", False), ("04CREDIT29052026693", False), ("12ACCOUNTS29052026", False),
])
def test_rbi_annual_report_full_document_detection(stem, full):
    assert bool(rbi._AR_FULL.match(stem)) is full


def test_rbi_annual_report_without_a_press_release_gets_a_conservative_date_not_an_unknown_one():
    html = """<a href="https://rbidocs.rbi.org.in/rdocs/AnnualReport/PDFs/0ANNUALREPORT2ABC.PDF"></a>
              <a href="https://rbidocs.rbi.org.in/rdocs/AnnualReport/PDFs/02CENTRAL5A.PDF"></a>"""
    ar_landing = RBI_PAGE.replace("Annualpolicy.aspx", "AnnualReportPublications.aspx")
    c = rbi_client()
    c.session.routes[rbi.AR_PAGE] = [FakeResponse(200, ar_landing), FakeResponse(200, html)]
    docs = list(rbi.discover_rbi_annual_report(c, from_year=2018, to_year=2018))   # tab 2019 = FY2018-19
    assert {d.published_date for d in docs} == {"2019-09-30"} and {d.date_basis for d in docs} == {"conservative_lag"}
    full = next(d for d in docs if d.granularity == "volume")
    assert full.tier == "core" and full.title == "RBI Annual Report 2018-19: Annualreport"
    assert next(d for d in docs if d.granularity == "chapter").tier == "detail"


def test_rbi_annual_reports_are_manual_because_their_host_runs_bot_defense():
    html = """<a href="https://rbidocs.rbi.org.in/rdocs/AnnualReport/PDFs/0ANNUALREPORT2ABC.PDF"></a>"""
    ar_landing = RBI_PAGE.replace("Annualpolicy.aspx", "AnnualReportPublications.aspx")
    c = rbi_client()
    c.session.routes[rbi.AR_PAGE] = [FakeResponse(200, ar_landing), FakeResponse(200, html)]
    docs = list(rbi.discover_rbi_annual_report(c, from_year=2018, to_year=2018))
    assert docs and all(d.fetch_mode == "manual" and "rbidocs.rbi.org.in" in d.url for d in docs)
    assert not any("rbidocs" in call and "robots" not in call for call in c.session.calls)  # never requested


def test_manual_documents_are_never_auto_downloaded_and_can_be_registered(tmp_path, monkeypatch):
    import argparse

    from indian_portfolio_agent.cli import acquire as cli
    monkeypatch.setattr(cli, "manifest_path", lambda: tmp_path / "corpus" / "manifest.db")
    monkeypatch.setattr(cli, "archive_root", lambda: tmp_path / "archive")
    m = Manifest(tmp_path / "corpus" / "manifest.db")
    m.add_discovered([ref("https://x/auto.pdf"), ref("https://x/m1.pdf", fetch_mode="manual", source="rbi_annual_report"),
                      ref("https://x/m2.pdf", fetch_mode="manual", source="rbi_annual_report")])
    assert [r["url"] for r in m.pending()] == ["https://x/auto.pdf"]           # manual rows are skipped by `download`
    assert len(m.manual_documents()) == 2

    cli.cmd_export_manual(argparse.Namespace(source=None, tier="all"))
    csv_text = (tmp_path / "corpus" / "manual_downloads.csv").read_text()
    assert "https://x/m1.pdf" in csv_text and "save_as" in csv_text and "auto.pdf" not in csv_text

    first = cli._manual_dest(m.manual_documents()[0])
    first.parent.mkdir(parents=True)
    first.write_bytes(b"%PDF-1.4 real")
    second = cli._manual_dest(m.manual_documents()[1])
    second.write_bytes(b"<html>saved the error page by mistake</html>")
    cli.cmd_register_manual(argparse.Namespace(source=None))
    m2 = Manifest(tmp_path / "corpus" / "manifest.db")
    assert [r["status"] for r in m2.db.execute("select status from documents where fetch_mode='manual' order by url")].count("downloaded") == 1
    assert len(m2.manual_documents()) == 1   # the non-PDF was rejected and stays outstanding
