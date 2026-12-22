"""Client for the xROAD public API of the national road-bridge inspection database.

The API (公開用 API 仕様書 道路橋DB 定期点検データ編, 2023-07) serves the periodic inspection
records of the bridges the Ministry manages: the facility IDs inspected in a year, each record form
(様式) of one inspection as JSON, the images the forms reference, and the whole report of one
inspection as a PDF. A request carries the key in an ``API-key`` header. The endpoints open years
separately: since 2025-11 the list and the PDF serve FY2024, the JSON forms and images stop at
FY2023 (the operator's notice 「定期点検データ公開用API 対応年度限定公開のお知らせ」).

The terms of use forbid excessive load on the service and automated collection beyond normal use,
so the client spaces its requests and keeps every response on disk: a repeated call is served from
the cache, and an interrupted pull resumes where it stopped.

- **Spacing** (``Pacing.min_interval``) holds across every process that shares the cache: the
  start of the last request is kept in ``.pace`` under a file lock.
- **Limits**: ``Pacing.daily_cap`` network requests per day (Japan time, counted in
  ``.daily/<date>``, all processes together) and ``Pacing.hours``, the hours of the day (Japan
  time) in which requests may start. Outside them the client raises ``XroadQuotaError`` with the
  time it may go on, and sends nothing.
- **Misses**: a 404 (no such record) and a 400 (a request the service refuses) are kept on disk
  like answers, so a resumed pull never sends them again; 401, 403 and other errors are not. A
  kept 400 goes stale after ``Pacing.refused_days`` (a year not yet open is refused until it
  opens); ``year_open`` asks whether a year is open without the cache.
- **Images** keep their file name, percent-encoded; a name too long for the file system (long
  Japanese names) is stored under its SHA-256 instead, with the original name beside it.
- **Log**: each network request appends a line to ``fetch_log.jsonl`` in the cache (time, path,
  status, size, attempt, seconds taken), which records when the data were taken and how many
  requests were made. A request that gets no answer (a timeout, a dropped connection) is logged
  too, with status 0 and the error's name.
- **PDFs**: a whole report of a large bridge can take minutes to build, so a PDF waits
  ``Pacing.pdf_timeout`` and is sent again at most ``Pacing.pdf_retries`` times, not
  ``max_retries`` times: a heavy request is not repeated on a timeout.
"""

import fcntl
import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BASE_URL = "https://road-structures-db-bridge.mlit.go.jp/xROAD/api/v1/bridges/tenken"
KEY_ENV = "XROAD_API_KEY"
DEFAULT_KEY_PATH = Path.home() / ".config" / "xroad" / "api_key"
USER_AGENT = "civil-graph-model-xroad/0.1 (academic research)"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
HTTP_OK = 200
NOT_FOUND = 404
BAD_REQUEST = 400
JST = timezone(timedelta(hours=9), "JST")
MAX_NAME_BYTES = 200  # longest percent-encoded image name kept as is (file systems allow 255)
_SUFFIX = re.compile(r"\.[a-z0-9]{1,5}")
PAGE = 100  # the list API's default ``limit``
_PRIVATE_MODE = 0o077
_BODY_SNIPPET = 300


class XroadError(RuntimeError):
    def __init__(self, status: int, path: str, body: bytes = b"") -> None:
        snippet = body[:_BODY_SNIPPET].decode("utf-8", errors="replace")
        super().__init__(f"xROAD {path}: HTTP {status} {snippet}".rstrip())
        self.status = status
        self.path = path


class XroadNotFoundError(XroadError):
    """The service has no such record (HTTP 404); the miss is cached like a hit."""


class XroadBadRequestError(XroadError):
    """The service refused the request (HTTP 400); cached like a miss, never sent again."""


class XroadQuotaError(RuntimeError):
    """The day's cap is reached or the hour is outside ``Pacing.hours``; nothing was sent.

    ``resume_at`` (epoch seconds) is when requests may start again.
    """

    def __init__(self, reason: str, resume_at: float) -> None:
        when = datetime.fromtimestamp(resume_at, JST).isoformat(timespec="minutes")
        super().__init__(f"xROAD: {reason}; requests may resume at {when}")
        self.resume_at = resume_at


class Op(IntEnum):
    """Comparison of a list query (``op`` in the specification)."""

    EQ = 1
    NE = 2
    LT = 3
    GT = 4
    LE = 5
    GE = 6
    CONTAINS = 7  # partial match; names, bureaus, offices and addresses only


@dataclass(frozen=True)
class Query:
    """One condition of the year's bridge list.

    Example: ``Query("area_value", "東北", Op.CONTAINS)``.
    """

    key: str
    value: str
    op: Op = Op.EQ


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)


Transport = Callable[[urllib.request.Request, float], Response]


def urllib_transport(request: urllib.request.Request, timeout: float) -> Response:
    """Send ``request``; HTTP errors come back as a ``Response`` so the caller can retry them."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310 (https BASE_URL)
            return Response(reply.status, reply.read(), dict(reply.headers.items()))
    except urllib.error.HTTPError as error:
        headers = dict(error.headers.items()) if error.headers else {}
        return Response(error.code, error.read(), headers)


@dataclass(frozen=True)
class Pacing:
    """How the client spaces and retries its requests."""

    min_interval: float = 1.0  # seconds between the starts of two requests, across processes
    max_retries: int = 5
    backoff: float = 5.0  # seconds before the first retry; doubled for each further one
    timeout: float = 120.0
    pdf_timeout: float = 600.0  # a whole report of a large bridge takes minutes to build
    pdf_retries: int = 1  # a PDF is sent again at most this often (heavy for the service)
    daily_cap: int | None = None  # network requests per day (Japan time), all processes together
    refused_days: float = 30.0  # a kept 400 is sent again after this many days
    hours: tuple[int, int] | None = None  # [start, end) hours (Japan time); (19, 7) spans midnight
    clock: Callable[[], float] = time.time  # epoch seconds, shared with other processes via .pace
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        if self.hours is not None and not all(0 <= h <= 24 for h in self.hours):  # noqa: PLR2004
            msg = f"hours {self.hours}: two hours of the day, 0-24"
            raise ValueError(msg)
        if self.daily_cap is not None and self.daily_cap < 1:
            msg = f"daily_cap {self.daily_cap}: at least 1"
            raise ValueError(msg)


def load_api_key(path: Path = DEFAULT_KEY_PATH) -> str:
    """Read the key from ``$XROAD_API_KEY``, else from ``path``, which only its owner may read."""
    key = os.environ.get(KEY_ENV, "").strip()
    if key:
        return key
    if not path.is_file():
        msg = f"no xROAD API key: set {KEY_ENV} or write the key to {path} (chmod 600)"
        raise FileNotFoundError(msg)
    if path.stat().st_mode & _PRIVATE_MODE:
        msg = f"{path} is readable by others; run: chmod 600 {path}"
        raise PermissionError(msg)
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        msg = f"{path} is empty"
        raise ValueError(msg)
    return key


def _part(text: str) -> str:
    """``text`` as one file name: percent-encoded, so distinct values never collide."""
    name = urllib.parse.quote(text, safe="")
    if name in {"", ".", ".."}:
        msg = f"unusable path part: {text!r}"
        raise ValueError(msg)
    return name


def _image_name(file_name: str) -> tuple[str, bool]:
    """Return the cache's name for an image, and whether it is a hash (the name was too long)."""
    name = _part(file_name)
    if len(name.encode()) <= MAX_NAME_BYTES:
        return name, False
    suffix = Path(file_name).suffix.lower()
    suffix = suffix if _SUFFIX.fullmatch(suffix) else ""
    return f"sha256-{hashlib.sha256(file_name.encode()).hexdigest()}{suffix}", True


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _read_number(path: Path) -> float | None:
    try:
        return float(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def _in_hours(hour: int, hours: tuple[int, int]) -> bool:
    start, end = hours
    return start <= hour < end if start <= end else hour >= start or hour < end


def _next_start(now: datetime, start_hour: int) -> datetime:
    """Return the next time the clock (Japan time) reads ``start_hour``:00."""
    candidate = now.replace(hour=start_hour % 24, minute=0, second=0, microsecond=0)
    return candidate if candidate > now else candidate + timedelta(days=1)


class XroadClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: Path,
        pacing: Pacing | None = None,
        transport: Transport = urllib_transport,
    ) -> None:
        if not api_key:
            msg = "empty API key"
            raise ValueError(msg)
        self._key = api_key
        self.cache_dir = cache_dir
        self.pacing = pacing or Pacing()
        self._transport = transport
        self.requests = 0  # network requests made by this client (cache hits excluded)

    def bridges(self, year: int, queries: Sequence[Query] = (), *, page: int = PAGE) -> list[str]:
        """Facility IDs of the bridges inspected in ``year`` that meet every query (all pages)."""
        ids: list[str] = []
        offset = 0
        while True:
            body = {
                "querys": [{"key": q.key, "value": q.value, "op": int(q.op)} for q in queries],
                "limit": page,
                "offset": offset,
            }
            payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
            digest = hashlib.sha1(payload, usedforsecurity=False).hexdigest()[:16]
            cached = self.cache_dir / "list" / str(year) / f"{digest}.json"
            path = f"/list/{year}"
            result = self._json(path, cached, payload).get("result")
            if not isinstance(result, list):
                raise XroadError(200, path, cached.read_bytes())
            ids.extend(str(i) for i in result)
            if len(result) < page:
                return ids
            offset += page

    def year_open(self, year: int) -> bool:
        """Return whether the service now accepts ``year``.

        One list request for one bridge, sent past the cache (paced, counted and logged like any
        other).
        """
        body = {"querys": [], "limit": 1, "offset": 0}
        reply = self._send(f"/list/{year}", json.dumps(body, sort_keys=True).encode())
        if reply.status == BAD_REQUEST:
            return False
        if reply.status != HTTP_OK:
            raise XroadError(reply.status, f"/list/{year}", reply.body)
        return True

    def report_open(self, year: int, facility_id: str, form: int = 11) -> bool:
        """Return whether the service now serves reports of ``year``.

        One report request for ``facility_id``, sent past the cache. The list of a year can open
        before its reports do (FY2024, 2026-11-22), so this asks the report endpoint itself: a 400
        means the year's reports are closed; 200 or 404 (no such record) mean they are open.
        """
        path = f"/report/{year}/{urllib.parse.quote(facility_id, safe=',')}/{form}"
        reply = self._send(path, None)
        return reply.status != BAD_REQUEST

    def report(self, year: int, facility_id: str, form: int) -> dict[str, Any]:
        """Record form (様式) ``form`` of the inspection of ``facility_id`` in ``year``."""
        path = f"/report/{year}/{urllib.parse.quote(facility_id, safe=',')}/{form}"
        cached = self.cache_dir / "report" / str(year) / _part(facility_id) / f"{form}.json"
        return self._json(path, cached)

    def image(self, year: int, facility_id: str, form: int, file_name: str) -> Path:
        """Download an image that form ``form`` references; return where the cache keeps it."""
        quoted = urllib.parse.quote(file_name, safe=":")
        path = f"/image/{year}/{urllib.parse.quote(facility_id, safe=',')}/{form}/{quoted}"
        name, hashed = _image_name(file_name)
        cached = self.cache_dir / "image" / str(year) / _part(facility_id) / str(form) / name
        self._fetch(path, cached)
        if hashed and not cached.with_name(name + ".name").is_file():
            _write(cached.with_name(name + ".name"), file_name.encode())
        return cached

    def pdf(self, year: int, facility_id: str) -> Path:
        """Download the whole report (定期点検調書一式) of the inspection in ``year`` as one PDF.

        The service leaves out the inspectors' names and puts a dummy in place of any photograph
        that may show a person. A body that is not a PDF is set aside (``.unexpected``) and raised.
        """
        path = f"/pdf/{year}/{urllib.parse.quote(facility_id, safe=',')}"
        cached = self.cache_dir / "pdf" / str(year) / f"{_part(facility_id)}.pdf"
        p = self.pacing
        data = self._fetch(path, cached, timeout=p.pdf_timeout, retries=p.pdf_retries)
        if not data.startswith(b"%PDF-"):
            cached.replace(cached.with_name(cached.name + ".unexpected"))
            raise XroadError(HTTP_OK, path, data[:500])
        return cached

    def _json(self, path: str, cached: Path, payload: bytes | None = None) -> dict[str, Any]:
        data = self._fetch(path, cached, payload)
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as error:
            raise XroadError(200, path, data) from error
        if not isinstance(parsed, dict):
            raise XroadError(200, path, data)
        return parsed

    def _fetch(
        self,
        path: str,
        cached: Path,
        payload: bytes | None = None,
        *,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> bytes:
        missing = cached.with_name(cached.name + ".missing")
        refused = cached.with_name(cached.name + ".invalid")
        if cached.is_file():
            return cached.read_bytes()
        if missing.is_file():
            raise XroadNotFoundError(NOT_FOUND, path)
        if refused.is_file():
            age_days = (self.pacing.clock() - refused.stat().st_mtime) / 86400
            if age_days < self.pacing.refused_days:
                raise XroadBadRequestError(BAD_REQUEST, path, refused.read_bytes())
            refused.unlink()
        reply = self._send(path, payload, timeout=timeout, retries=retries)
        if reply.status == NOT_FOUND:
            _write(missing, reply.body)
            raise XroadNotFoundError(NOT_FOUND, path, reply.body)
        if reply.status == BAD_REQUEST:
            _write(refused, reply.body)
            raise XroadBadRequestError(BAD_REQUEST, path, reply.body)
        _write(cached, reply.body)
        return reply.body

    def _send(
        self,
        path: str,
        payload: bytes | None,
        *,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> Response:
        headers = {"API-key": self._key, "User-Agent": USER_AGENT, "Accept": "*/*"}
        if payload is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        method = "GET" if payload is None else "POST"
        p = self.pacing
        timeout = p.timeout if timeout is None else timeout
        retries = p.max_retries if retries is None else retries
        for attempt in range(retries + 1):
            request = urllib.request.Request(  # noqa: S310 (https BASE_URL)
                BASE_URL + path, data=payload, headers=headers, method=method
            )
            self._wait()
            started = p.clock()
            try:
                reply = self._transport(request, timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                logger.warning("xROAD %s: %s (attempt %d)", path, error, attempt + 1)
                self._log(path, None, attempt + 1, p.clock() - started, type(error).__name__)
                reply = None
            if reply is not None:
                self._log(path, reply, attempt + 1, p.clock() - started)
                if reply.status not in RETRY_STATUSES:
                    if reply.status in {200, NOT_FOUND, BAD_REQUEST}:
                        return reply
                    raise XroadError(reply.status, path, reply.body)
            if attempt < retries:
                p.sleep(_retry_after(reply) or p.backoff * 2**attempt)
        status = 0 if reply is None else reply.status
        raise XroadError(status, path, b"" if reply is None else reply.body)

    def _wait(self) -> None:
        """Check the limits and space this request from the last one, under the cache's lock.

        The last start of any process sharing the cache is in ``.pace``; this start is recorded
        there and counted in the day's file.
        """
        p = self.pacing
        with _locked(self.cache_dir / ".pace.lock"):
            now = datetime.fromtimestamp(p.clock(), JST)
            if p.hours is not None and not _in_hours(now.hour, p.hours):
                reason = f"outside the hours {p.hours} (Japan time)"
                raise XroadQuotaError(reason, _next_start(now, p.hours[0]).timestamp())
            counter = self.cache_dir / ".daily" / f"{now.date().isoformat()}.count"
            done = int(_read_number(counter) or 0)
            if p.daily_cap is not None and done >= p.daily_cap:
                reason = f"{done} requests today (cap {p.daily_cap})"
                raise XroadQuotaError(reason, _next_start(now, 0).timestamp())
            last = _read_number(self.cache_dir / ".pace")
            if last is not None:
                gap = p.clock() - last
                if gap < p.min_interval:
                    p.sleep(p.min_interval - max(gap, 0.0))
            _write(self.cache_dir / ".pace", repr(p.clock()).encode())
            _write(counter, str(done + 1).encode())
        self.requests += 1

    def _log(
        self,
        path: str,
        reply: Response | None,
        attempt: int,
        seconds: float,
        error: str | None = None,
    ) -> None:
        """One line per request sent; without a reply, status 0 and the error's name."""
        line: dict[str, Any] = {
            "t": datetime.now(UTC).isoformat(timespec="seconds"),
            "path": path,
            "status": 0 if reply is None else reply.status,
            "bytes": 0 if reply is None else len(reply.body),
            "attempt": attempt,
            "seconds": round(seconds, 3),
        }
        if error is not None:
            line["error"] = error
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with (self.cache_dir / "fetch_log.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(line, ensure_ascii=False) + "\n")


def _retry_after(reply: Response | None) -> float | None:
    if reply is None:
        return None
    value = {k.lower(): v for k, v in reply.headers.items()}.get("retry-after", "")
    return float(value) if value.strip().isdigit() else None
