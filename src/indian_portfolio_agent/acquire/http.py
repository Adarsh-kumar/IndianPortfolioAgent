"""
A polite HTTP client for government sites.

* Identifies as ``IndianPortfolioAgent/<version>``. It does not impersonate a browser.
* Honours robots.txt using RFC 9309 semantics: unavailable (4xx) means no
  restrictions; a server error or unreachable host means do not crawl.
* Waits between requests to the same host (and honours ``Crawl-delay``).
* Retries transient failures (429/5xx) with backoff, but treats 403/418 as an
  access block: it raises immediately and never retries with different headers.
* After repeated failures on a host it stops talking to it for the rest of the run.
"""
from __future__ import annotations

import hashlib
import os
import ssl
import time
from collections.abc import Callable
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
import truststore
from requests.adapters import HTTPAdapter

USER_AGENT = "IndianPortfolioAgent/0.1"

# Hosts that publish a longer crawl delay than our default.
# RBI's robots.txt is itself blocked, so its crawl rules cannot be read: stay slow there.
HOST_DELAYS: dict[str, float] = {
    "prsindia.org": 10.0, "rbi.org.in": 3.0, "rbidocs.rbi.org.in": 2.0, "dea.gov.in": 2.0,
}


class _OSTrustAdapter(HTTPAdapter):
    """Verify TLS against the operating system's trust store instead of certifi's bundle.

    Some government hosts (e.g. dea.gov.in) use certificate authorities newer than the bundle
    shipped with ``certifi``. Verification stays fully on; only the list of trusted roots differs.
    """

    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        super().init_poolmanager(*args, **kwargs)


def make_session() -> requests.Session:
    session = requests.Session()
    session.mount("https://", _OSTrustAdapter())
    return session


class FetchError(RuntimeError):
    def __init__(self, url: str, message: str, status: int | None = None):
        super().__init__(f"{url}: {message}")
        self.url, self.status = url, status


class BlockedError(FetchError):
    """The site refused us (403/418). We do not retry or disguise the client."""


class RobotsDisallowed(FetchError):
    pass


class HostGivenUp(FetchError):
    """Too many consecutive failures on one host in this run."""


class PoliteClient:
    def __init__(
        self,
        *,
        min_delay: float = 1.5,
        timeout: float = 60,
        max_attempts: int = 3,
        max_consecutive_failures: int = 5,
        host_delays: dict[str, float] | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.min_delay, self.timeout, self.max_attempts = min_delay, timeout, max_attempts
        self.max_consecutive_failures = max_consecutive_failures
        self.host_delays = {**HOST_DELAYS, **(host_delays or {})}
        self.session = session or make_session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._sleep, self._clock = sleep, clock
        self._last: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}  # None = no restrictions
        self._failures: dict[str, int] = {}

    # -- robots.txt -------------------------------------------------------
    def _robots_for(self, host: str, scheme: str) -> RobotFileParser | None:
        if host in self._robots:
            return self._robots[host]
        url = f"{scheme}://{host}/robots.txt"
        parser: RobotFileParser | None
        try:
            self._throttle(host)
            r = self.session.get(url, timeout=self.timeout)
        except requests.RequestException:
            r = None
        if r is None or r.status_code >= 500:
            # Unreachable / server error: RFC 9309 says assume full disallow.
            parser = RobotFileParser()
            parser.disallow_all = True
        elif r.status_code == 200 and "html" not in r.headers.get("Content-Type", "").lower():
            parser = RobotFileParser()
            parser.parse(r.text.splitlines())
        else:
            parser = None  # 4xx (incl. our own 403) or a non-robots body: no restrictions
        self._robots[host] = parser
        return parser

    def allowed(self, url: str) -> bool:
        u = urlparse(url)
        parser = self._robots_for(u.netloc, u.scheme)
        return True if parser is None else parser.can_fetch(USER_AGENT, url)

    # -- pacing -----------------------------------------------------------
    def _delay_for(self, host: str) -> float:
        delay = max(self.min_delay, self.host_delays.get(host.removeprefix("www."), 0.0))
        parser = self._robots.get(host)
        if parser is not None and parser.crawl_delay(USER_AGENT):
            delay = max(delay, float(parser.crawl_delay(USER_AGENT)))
        return delay

    def _throttle(self, host: str) -> None:
        wait = self._last.get(host, float("-inf")) + self._delay_for(host) - self._clock()
        if wait > 0:
            self._sleep(wait)
        self._last[host] = self._clock()

    # -- requests ---------------------------------------------------------
    def _request(
        self, url: str, *, stream: bool = False, data: dict[str, str] | None = None
    ) -> requests.Response:
        host = urlparse(url).netloc
        if self._failures.get(host, 0) >= self.max_consecutive_failures:
            raise HostGivenUp(url, f"giving up on {host} for this run after repeated failures")
        if not self.allowed(url):
            raise RobotsDisallowed(url, "disallowed by robots.txt")

        last_err = "unknown error"
        for attempt in range(self.max_attempts):
            self._throttle(host)
            try:
                if data is None:
                    r = self.session.get(url, timeout=self.timeout, stream=stream)
                else:
                    r = self.session.post(url, data=data, timeout=self.timeout, stream=stream)
            except requests.RequestException as exc:  # incl. TLS errors: we keep verification on
                last_err = f"{type(exc).__name__}: {exc}"
            else:
                if r.status_code == 200:
                    self._failures[host] = 0
                    return r
                if r.status_code in (403, 418):
                    self._failures[host] = self._failures.get(host, 0) + 1
                    raise BlockedError(url, f"access blocked (HTTP {r.status_code})", r.status_code)
                last_err = f"HTTP {r.status_code}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    # 404 and friends are one dead link, not evidence the host is unhealthy,
                    # so they must not count toward giving up on the host.
                    raise FetchError(url, last_err, r.status_code)
                retry_after = r.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    self._sleep(min(float(retry_after), 120))
            if attempt < self.max_attempts - 1:
                self._sleep(2.0 ** (attempt + 1))
        self._failures[host] = self._failures.get(host, 0) + 1
        raise FetchError(url, last_err)

    def get_text(self, url: str) -> str:
        return self._request(url).text

    def post_form(self, url: str, data: dict[str, str]) -> str:
        """Submit a form exactly as the page's own button would (used for year-archive tabs)."""
        return self._request(url, data=data).text

    def download(
        self, url: str, dest: str | os.PathLike[str], kind: str = "pdf"
    ) -> tuple[str, int]:
        """Download to ``dest``. Returns (sha256, bytes). ``kind`` is "pdf" or "html"; the content
        is validated against it, so an error page can never be stored as a document."""
        r = self._request(url, stream=True)
        tmp = f"{dest}.part-{os.getpid()}"
        os.makedirs(os.path.dirname(os.fspath(dest)) or ".", exist_ok=True)
        digest, size, first = hashlib.sha256(), 0, b""
        try:
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=65_536):
                    if not chunk:
                        continue
                    if not first:
                        first = chunk[:2048]
                        if kind == "pdf" and first[:5] != b"%PDF-":
                            raise FetchError(url, "not a PDF (bad magic bytes)", 200)
                        if kind == "html" and b"<html" not in first.lower() and b"<!doctype" not in first.lower():
                            raise FetchError(url, "not an HTML page", 200)
                    fh.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size == 0:
                raise FetchError(url, "empty response", 200)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return digest.hexdigest(), size
