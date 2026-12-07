"""arXiv papers from a local copy of arXiv's metadata, harvested over OAI-PMH, instead of the arXiv search API.

Why: the search API answers our crawls with 429s, and since 2026-12-02 with a 403 to our whole network, while
OAI-PMH (arXiv's service for harvesting metadata in bulk) keeps answering. One harvest serves every project: each
night fetches what changed since the last harvest (a few requests), and the keywords are matched here, so a crawl
sends arXiv no search requests at all. Plan: docs/PLAN_arxiv_oai.md.

The copy is a separate SQLite file (ARXIV_MIRROR_DB, default arxiv_mirror.db next to the app's DB), kept out of
the app DB so the daily backup doesn't copy it; it can always be harvested again. Format arXivRaw: it has every
version with its date (v1 = the submission date the API's submittedDate filter used, the latest = the card's
Version), comments, journal ref and DOI. Records with a datestamp on or after `covered_from` are complete, so a
window starting there or later can be searched here; scripts/arxiv_harvest.py --full fills in everything older.

Keyword matching: full-text index on title + abstract with porter stemming, each keyword as a phrase (its words in
order, any word form with the same stem), which is close to what the API did (search()).
"""
import fcntl
import json
import logging
import os
import re
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Optional

import arxiv
from pylatexenc.latex2text import LatexNodes2Text

from app.biorxiv import matched_keywords
from app.utils import _ArxivLockCtx, _http_client, base_arxiv_id

_log = logging.getLogger(__name__)

OAI_URL = "https://oaipmh.arxiv.org/oai"
FIRST_DATE = date(1986, 1, 1)  # before arXiv's oldest paper (some were submitted with old dates)
INITIAL_DAYS = 35  # a copy that was never harvested starts this far back (covers the 5-day crawl window easily)
HARVEST_MIN_AGE = timedelta(hours=1)  # a crawl starts a harvest only if the last one is older than this
LOOKUP_MIN_AGE = timedelta(minutes=10)  # same for an id lookup that missed (a run of misses harvests once)
MAX_STALE_DAYS = 2  # a copy not harvested for longer is not used: crawls fall back to the API, so it fails loudly
# The first harvest of a day goes back at least this many days: OAI can list a day's records days late, dated back
# (Thursday 2026-12-04's announcement was still not listed on Monday), and a harvest from the last day would skip them
HARVEST_REPEAT_DAYS = 4
# The nightly run emails ADMIN_EMAIL when this many announcement days (weekdays) after the copy's newest record are
# missing. Normally 0 at night: a day's records are listed by the evening (Fri's by Monday night, nothing at weekends)
LAG_ALERT_WEEKDAYS = 2
_NS = {"o": "http://www.openarchives.org/OAI/2.0/", "r": "http://arxiv.org/OAI/arXivRaw/"}
_latex = LatexNodes2Text()
_harvest_lock = threading.Lock()  # one harvest per process; the file lock below covers other pods

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    rid INTEGER PRIMARY KEY,
    id TEXT UNIQUE NOT NULL,          -- unversioned arXiv id
    title TEXT, abstract TEXT,
    authors TEXT,                     -- JSON list of names
    categories TEXT,                  -- space-separated, primary first
    comments TEXT, journal_ref TEXT, doi TEXT,
    created TEXT,                     -- v1 date (YYYY-MM-DD)
    updated TEXT,                     -- latest version's date
    version INTEGER,                  -- latest version number
    datestamp TEXT                    -- OAI datestamp: when arXiv last changed the record
);
CREATE INDEX IF NOT EXISTS papers_created ON papers(created);
CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
    title, abstract, content='papers', content_rowid='rid', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS papers_ai AFTER INSERT ON papers BEGIN
    INSERT INTO papers_fts(rowid, title, abstract) VALUES (new.rid, new.title, new.abstract);
END;
CREATE TRIGGER IF NOT EXISTS papers_ad AFTER DELETE ON papers BEGIN
    INSERT INTO papers_fts(papers_fts, rowid, title, abstract) VALUES ('delete', old.rid, old.title, old.abstract);
END;
CREATE TRIGGER IF NOT EXISTS papers_au AFTER UPDATE ON papers BEGIN
    INSERT INTO papers_fts(papers_fts, rowid, title, abstract) VALUES ('delete', old.rid, old.title, old.abstract);
    INSERT INTO papers_fts(rowid, title, abstract) VALUES (new.rid, new.title, new.abstract);
END;
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""


def mirror_path() -> str:
    if os.environ.get("ARXIV_MIRROR_DB"):
        return os.environ["ARXIV_MIRROR_DB"]
    db_url = os.environ.get("DATABASE_URL", "sqlite:////tmp/test.db")
    return os.path.join(os.path.dirname(db_url.removeprefix("sqlite:///")), "arxiv_mirror.db")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(mirror_path(), timeout=120)
    conn.row_factory = sqlite3.Row
    # Rollback journal, not WAL: the app, the cronjob and a harvest Job may run on different nodes, and WAL's
    # shared memory only works within one machine; the rollback journal needs just file locks, which CephFS has
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.executescript(_SCHEMA)
    return conn


def _get_state(conn, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def _set_state(conn, key: str, value: str) -> None:
    conn.execute("INSERT INTO state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (key, value))


def state() -> dict:
    with connect() as conn:
        return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM state")}


def covered_from() -> Optional[date]:
    value = state().get("covered_from")
    return date.fromisoformat(value) if value else None


def covers(d_from: date) -> bool:
    """True if every paper submitted on or after d_from is in the copy."""
    start = covered_from()
    return start is not None and start <= d_from


def fresh() -> bool:
    """True if the copy was harvested in the last MAX_STALE_DAYS days. Harvests that keep failing would otherwise
    leave crawls searching an old copy without anyone noticing, and papers drop out of the 5-day window."""
    through = state().get("harvested_through")
    return bool(through) and date.fromisoformat(through) >= datetime.now(timezone.utc).date() - timedelta(days=MAX_STALE_DAYS)


def announcement_days_missing(today: date) -> Optional[int]:
    """Weekdays after the newest record in the copy and before today (arXiv announces Sunday to Thursday evening
    US time; those records are dated Monday to Friday). None until a harvest has recorded the newest datestamp."""
    newest = state().get("newest_datestamp")
    if not newest:
        return None
    d, n = date.fromisoformat(newest) + timedelta(days=1), 0
    while d < today:
        n += d.weekday() < 5
        d += timedelta(days=1)
    return n


def lag_alert_due(today: date) -> bool:
    """True once per day (the first caller), so the hourly nightly runs email about a lagging feed only once."""
    with connect() as conn:
        if _get_state(conn, "lag_alert_sent") == today.isoformat():
            return False
        _set_state(conn, "lag_alert_sent", today.isoformat())
    return True


def full_resume_from(until: date) -> Optional[date]:
    """Where an interrupted --full harvest goes on: the newest datestamp it stored (arXiv lists records in datestamp
    order; that day is fetched again, storing is idempotent). None: start from the beginning."""
    with connect() as conn:
        row = conn.execute("SELECT MAX(datestamp) FROM papers WHERE datestamp < ?", (until.isoformat(),)).fetchone()
    return date.fromisoformat(row[0]) if row[0] else None


# --- Parsing ---

def _clean(text: Optional[str]) -> str:
    return " ".join((text or "").split())


def split_authors(raw: str) -> list[str]:
    """arXiv's author line ("A, B, and C", TeX accents, sometimes "(affiliation)") as a list of names."""
    text = _clean(_latex.latex_to_text(raw or ""))
    while re.search(r"\([^()]*\)", text):  # affiliations, possibly nested
        text = re.sub(r"\s*\([^()]*\)", "", text)
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", text)
    return [p.strip() for p in parts if p.strip()]


def parse_page(xml_bytes: bytes) -> tuple[list[dict], list[str], Optional[str]]:
    """(records, deleted ids, resumption token or None) of one ListRecords answer."""
    root = ET.fromstring(xml_bytes)
    error = root.find("o:error", _NS)
    if error is not None:
        if error.get("code") == "noRecordsMatch":
            return [], [], None
        raise RuntimeError(f"OAI-PMH error {error.get('code')}: {error.text}")
    records, deleted = [], []
    for rec in root.iterfind("o:ListRecords/o:record", _NS):
        header = rec.find("o:header", _NS)
        oai_id = header.findtext("o:identifier", "", _NS).removeprefix("oai:arXiv.org:")
        if header.get("status") == "deleted":
            deleted.append(base_arxiv_id(oai_id))
            continue
        raw = rec.find("o:metadata/r:arXivRaw", _NS)
        versions = []
        for v in raw.iterfind("r:version", _NS):
            versions.append((int(v.get("version", "v0").lstrip("v")),
                             parsedate_to_datetime(v.findtext("r:date", "", _NS)).date()))
        versions.sort()
        records.append({
            "id": base_arxiv_id(raw.findtext("r:id", "", _NS).strip()),
            "title": _clean(raw.findtext("r:title", "", _NS)),
            "abstract": _clean(raw.findtext("r:abstract", "", _NS)),
            "authors": json.dumps(split_authors(raw.findtext("r:authors", "", _NS)), ensure_ascii=False),
            "categories": _clean(raw.findtext("r:categories", "", _NS)),
            "comments": _clean(raw.findtext("r:comments", "", _NS)) or None,
            "journal_ref": _clean(raw.findtext("r:journal-ref", "", _NS)) or None,
            "doi": _clean(raw.findtext("r:doi", "", _NS)).split(" ")[0] or None,  # a few list several
            "created": versions[0][1].isoformat(),
            "updated": versions[-1][1].isoformat(),
            "version": versions[-1][0],
            "datestamp": header.findtext("o:datestamp", "", _NS),
        })
    token = root.findtext("o:ListRecords/o:resumptionToken", None, _NS)
    return records, deleted, (token or None)


_UPSERT = """
INSERT INTO papers (id, title, abstract, authors, categories, comments, journal_ref, doi, created, updated, version, datestamp)
VALUES (:id, :title, :abstract, :authors, :categories, :comments, :journal_ref, :doi, :created, :updated, :version, :datestamp)
ON CONFLICT(id) DO UPDATE SET title = excluded.title, abstract = excluded.abstract, authors = excluded.authors,
    categories = excluded.categories, comments = excluded.comments, journal_ref = excluded.journal_ref,
    doi = excluded.doi, created = excluded.created, updated = excluded.updated, version = excluded.version,
    datestamp = excluded.datestamp
"""


def store(conn, records: list[dict], deleted: list[str]) -> None:
    conn.executemany(_UPSERT, records)
    conn.executemany("DELETE FROM papers WHERE id = ?", [(d,) for d in deleted])


# --- Harvesting ---

def _get(http, params: dict) -> bytes:
    """One OAI-PMH request, through the arXiv rate limit. A 503 with Retry-After is OAI-PMH's flow control
    (the protocol's way of saying "come back in N seconds"), so it is waited out; anything else raises."""
    while True:
        with _ArxivLockCtx():
            r = http.get(OAI_URL, params=params)
        if r.status_code == 503 and r.headers.get("Retry-After", "").isdigit():
            wait = min(int(r.headers["Retry-After"]), 600)
            _log.warning("[arxiv-oai] 503, Retry-After %ds", wait)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.content


def harvest(from_date: Optional[date], until: Optional[date] = None,
            progress: Callable[[str], None] = None) -> int:
    """Fetch every record arXiv changed in [from_date, until] (None = from the start / up to now) into the copy,
    one commit per page. Returns the number of records stored. Raises on any failure; pages already stored stay."""
    progress = progress or (lambda msg: _log.info("%s", msg))
    params = {"verb": "ListRecords", "metadataPrefix": "arXivRaw"}
    if from_date:
        params["from"] = from_date.isoformat()
    if until:
        params["until"] = until.isoformat()
    total, page, t0 = 0, 0, time.time()
    newest = None
    with _http_client(timeout=300.0) as http, connect() as conn:
        while True:
            records, deleted, token = parse_page(_get(http, params))
            store(conn, records, deleted)
            conn.commit()
            page += 1
            total += len(records)
            if records:
                newest = max([newest or "", *(r["datestamp"] for r in records)])
            progress(f"[arxiv-oai] page {page}: {total:,} records so far ({len(deleted)} deleted on this page), "
                     f"newest datestamp {newest}, {time.time() - t0:.0f}s")
            if not token:
                break
            params = {"verb": "ListRecords", "resumptionToken": token}
        if newest and newest > (_get_state(conn, "newest_datestamp") or ""):
            _set_state(conn, "newest_datestamp", newest)
            conn.commit()
    return total


@contextmanager
def file_lock(blocking: bool):
    """Lock for harvests of new records across processes and pods (the app, the nightly cronjob, a harvest Job).
    Yields False if not blocking and someone else holds it."""
    with open(mirror_path() + ".lock", "w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def harvest_new(progress: Callable[[str], None] = None, force: bool = False,
                min_age: timedelta = HARVEST_MIN_AGE) -> Optional[int]:
    """Bring the copy up to date: everything changed since the last harvest (a never-harvested copy starts
    INITIAL_DAYS back). Skipped (returns None) if the last harvest is under `min_age` old (unless `force`), or another
    process or thread is harvesting right now. Each harvest repeats the last day, and the first of a UTC day goes
    back HARVEST_REPEAT_DAYS, since a day's records can arrive after we read it; storing is idempotent."""
    if not _harvest_lock.acquire(blocking=False):
        return None
    try:
        with file_lock(blocking=False) as locked:
            if not locked:
                return None
            st = state()
            now = datetime.now(timezone.utc)
            last_at = datetime.fromisoformat(st["harvested_at"]) if st.get("harvested_at") else None
            if not force and last_at and now - last_at < min_age:
                return None
            today = now.date()
            if st.get("harvested_through"):
                start = date.fromisoformat(st["harvested_through"])
                if not last_at or last_at.date() < today:  # first of the day; the later ones stay quick
                    start = min(start, today - timedelta(days=HARVEST_REPEAT_DAYS))
            else:
                start = today - timedelta(days=INITIAL_DAYS)
            n = harvest(start, progress=progress)
            with connect() as conn:
                _set_state(conn, "harvested_through", today.isoformat())
                _set_state(conn, "harvested_at", now.isoformat())
                if not st.get("covered_from"):
                    _set_state(conn, "covered_from", start.isoformat())
            _log.info("[arxiv-oai] harvest from %s: %d records", start, n)
            return n
    finally:
        _harvest_lock.release()


def mark_full(until: date) -> None:
    """After a harvest of everything up to `until` (scripts/arxiv_harvest.py --full): if the recent harvests
    reach back to `until`, the copy is complete from arXiv's start."""
    with connect() as conn:
        start = _get_state(conn, "covered_from")
        if start and date.fromisoformat(start) <= until:
            _set_state(conn, "covered_from", FIRST_DATE.isoformat())


# --- Reading ---

def _paper(row) -> dict:
    """A row in the shape crawl._fetch_arxiv_window gives for an API result."""
    created = date.fromisoformat(row["created"])
    meta = {
        "arxiv_version": row["version"],
        "arxiv_updated": date.fromisoformat(row["updated"]) if row["updated"] else None,
        "arxiv_comment": row["comments"],
        "journal_ref": row["journal_ref"],
        "doi": row["doi"],
    }
    return {
        "arxiv_id": row["id"],
        "title": row["title"],
        "authors": json.loads(row["authors"] or "[]"),
        "abstract": row["abstract"],
        "pdf_url": f"https://arxiv.org/pdf/{row['id']}",
        "published_date": created,
        "year": created.year,
        "categories": (row["categories"] or "").split(),
        "doi": row["doi"],
        "arxiv_meta": meta,
    }


def _fts_query(keywords: list[str]) -> str:
    return " OR ".join('"' + k.replace('"', '""') + '"' for k in keywords if k.strip())


def search(keywords: list[str], d_from: date, d_to: date, strict: bool = False) -> list[dict]:
    """Papers first submitted in [d_from, d_to] whose title or abstract contains any keyword as a phrase,
    newest first. strict: the words as written (plural "s" ignored, biorxiv.matched_keywords); otherwise any word
    form with the same porter stem ("robotic manipulation" for "robot manipulation", as the API matched, but also
    "general" for "generator"). Stemmed is the default: on November 2026 it found 201 of the 202 papers the API's
    keyword search added (strict: 195), for ~7% more candidates (scripts/arxiv_oai_backtest.py)."""
    if not keywords:
        return []
    with connect() as conn:
        rows = conn.execute(
            "SELECT p.* FROM papers_fts JOIN papers p ON p.rid = papers_fts.rowid "
            "WHERE papers_fts MATCH ? AND p.created BETWEEN ? AND ? ORDER BY p.created DESC, p.id DESC",
            (_fts_query(keywords), d_from.isoformat(), d_to.isoformat())).fetchall()
    return [_paper(r) for r in rows if not strict or matched_keywords(f"{r['title']} {r['abstract']}", keywords)]


def get(arxiv_id: str) -> Optional[dict]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM papers WHERE id = ?", (base_arxiv_id(arxiv_id),)).fetchone()
    return _paper(row) if row else None


def as_result(paper: dict) -> arxiv.Result:
    """The paper as an arxiv.Result, for code written against the arxiv library's answers."""
    v = paper["arxiv_meta"]["arxiv_version"]
    published = datetime.combine(paper["published_date"], datetime.min.time(), tzinfo=timezone.utc)
    updated = paper["arxiv_meta"]["arxiv_updated"]
    return arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{paper['arxiv_id']}v{v}",
        published=published,
        updated=datetime.combine(updated, datetime.min.time(), tzinfo=timezone.utc) if updated else published,
        title=paper["title"],
        authors=[arxiv.Result.Author(a) for a in paper["authors"]],
        summary=paper["abstract"],
        comment=paper["arxiv_meta"]["arxiv_comment"] or "",
        journal_ref=paper["arxiv_meta"]["journal_ref"] or "",
        doi=paper["doi"] or "",
        primary_category=paper["categories"][0] if paper["categories"] else "",
        categories=paper["categories"],
        links=[arxiv.Result.Link(f"http://arxiv.org/pdf/{paper['arxiv_id']}v{v}", title="pdf", rel="related")],
    )


def lookup(arxiv_id: str) -> Optional[arxiv.Result]:
    """A paper by id from the copy; if it isn't there yet (announced since the last harvest), after bringing the
    copy up to date (unless that happened in the last LOOKUP_MIN_AGE). None if arXiv has no such paper (or the harvest is skipped/failed)."""
    paper = get(arxiv_id)
    if paper is None:
        try:
            harvest_new(min_age=LOOKUP_MIN_AGE)
        except Exception as e:
            _log.error("[arxiv-oai] harvest for lookup of %s failed: %s", arxiv_id, e)
        paper = get(arxiv_id)
    return as_result(paper) if paper else None


def search_title(title: str, limit: int = 3) -> list[arxiv.Result]:
    """Papers whose title contains the words of `title` in order (for matching a web page to its arXiv paper)."""
    words = re.findall(r"\w+", title or "")
    if not words:
        return []
    with connect() as conn:
        rows = conn.execute(
            "SELECT p.* FROM papers_fts JOIN papers p ON p.rid = papers_fts.rowid WHERE papers_fts MATCH ? LIMIT ?",
            ('title : "' + " ".join(words) + '"', limit)).fetchall()
    return [as_result(_paper(r)) for r in rows]
