"""The local arXiv copy (app/arxiv_oai.py): parsing OAI-PMH arXivRaw pages, harvesting, keyword search, id lookups,
and how a crawl uses it (local first, the API alongside during the shadow period)."""

import json
import os
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from app import arxiv_oai, utils
from app.arxiv_meta import _fetch as REAL_META_FETCH  # conftest stubs it for every test

PAGE = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
<ListRecords>
{records}
{token}
</ListRecords>
</OAI-PMH>"""

RAW = """<record><header><identifier>oai:arXiv.org:{id}</identifier><datestamp>{stamp}</datestamp></header>
<metadata><arXivRaw xmlns="http://arxiv.org/OAI/arXivRaw/">
<id>{id}</id>
{versions}
<title>{title}</title>
<authors>{authors}</authors>
<categories>cs.CL cs.LG</categories>
{extra}
<abstract>  {abstract}
  </abstract>
</arXivRaw></metadata></record>"""


def _version(n, day):
    return (f'<version version="v{n}"><date>{day.strftime("%a, %d %b %Y")} 10:00:00 GMT</date>'
            f'<size>1kb</size></version>')


def record(arxiv_id, title, abstract, created, versions=1, stamp=None, authors="Ann Lee and Bo Chen", extra=""):
    vs = "".join(_version(i + 1, created + timedelta(days=i)) for i in range(versions))
    return RAW.format(id=arxiv_id, stamp=(stamp or created).isoformat(), versions=vs, title=title,
                      authors=authors, extra=extra, abstract=abstract)


def page(*records, token=None):
    tok = f"<resumptionToken>{token}</resumptionToken>" if token else "<resumptionToken/>"
    return PAGE.format(records="\n".join(records), token=tok).encode()


DELETED = """<record><header status="deleted"><identifier>oai:arXiv.org:2601.00009</identifier>
<datestamp>2026-11-20</datestamp></header></record>"""


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    monkeypatch.setenv("ARXIV_MIRROR_DB", str(tmp_path / "mirror.db"))
    return tmp_path / "mirror.db"


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)  # the arXiv lock's 5 s gap


def fill(*records, covered="2026-01-01"):
    recs, deleted, _ = arxiv_oai.parse_page(page(*records))
    with arxiv_oai.connect() as conn:
        arxiv_oai.store(conn, recs, deleted)
        arxiv_oai._set_state(conn, "covered_from", covered)
        if not arxiv_oai._get_state(conn, "harvested_through"):
            arxiv_oai._set_state(conn, "harvested_through", datetime.now(timezone.utc).date().isoformat())


# --- Parsing ---

def test_parse_page_reads_fields_versions_and_deletions():
    xml = page(record("2611.00001v2", "A  Title\n   on two lines", "Text\n  of the abstract.", date(2026, 11, 3),
                      versions=2, authors=r"Michal Dvo\v{r}\'ak, Jan Pokorn\'y (TU Wien), and Ann Lee",
                      extra="<comments>12 pages</comments><journal-ref>ACL 2026</journal-ref><doi>10.1/x 10.2/y</doi>"),
               DELETED, token="abc")
    recs, deleted, token = arxiv_oai.parse_page(xml)
    assert token == "abc" and deleted == ["2601.00009"]
    r = recs[0]
    assert r["id"] == "2611.00001" and r["title"] == "A Title on two lines" and r["abstract"] == "Text of the abstract."
    assert json.loads(r["authors"]) == ["Michal Dvořák", "Jan Pokorný", "Ann Lee"]
    assert (r["created"], r["updated"], r["version"]) == ("2026-11-03", "2026-11-04", 2)
    assert (r["comments"], r["journal_ref"], r["doi"]) == ("12 pages", "ACL 2026", "10.1/x")


@pytest.mark.parametrize("raw, names", [
    ("Ann Lee", ["Ann Lee"]),
    ("Ann Lee and Bo Chen", ["Ann Lee", "Bo Chen"]),
    ("A. Lee, B. Chen, and C. Diaz", ["A. Lee", "B. Chen", "C. Diaz"]),
    ("Maxime Lucas and Damien Francois and Laurent Mombaerts", ["Maxime Lucas", "Damien Francois", "Laurent Mombaerts"]),
    ("Ann Lee (MIT, Boston (USA)), Bo Chen", ["Ann Lee", "Bo Chen"]),
    (r"G\"unter M\"uller", ["Günter Müller"]),
])
def test_split_authors(raw, names):
    assert arxiv_oai.split_authors(raw) == names


def test_no_records_is_an_empty_page_and_other_errors_raise():
    empty = b'<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><error code="noRecordsMatch"/></OAI-PMH>'
    assert arxiv_oai.parse_page(empty) == ([], [], None)
    with pytest.raises(RuntimeError, match="badResumptionToken"):
        arxiv_oai.parse_page(empty.replace(b"noRecordsMatch", b"badResumptionToken"))


# --- Search ---

def test_stemmed_search_matches_robotic_for_robot(mirror):
    fill(record("2611.00001", "X", "Reliable robotic manipulation needs both.", date(2026, 11, 20)))
    assert arxiv_oai.search(["robot manipulation"], date(2026, 11, 1), date(2026, 11, 30), strict=True) == []
    assert [p["arxiv_id"] for p in arxiv_oai.search(["robot manipulation"], date(2026, 11, 1), date(2026, 11, 30))] \
        == ["2611.00001"]


def test_search_matches_phrases_in_title_or_abstract_within_the_window(mirror):
    fill(record("2611.00001", "Looped transformers think longer", "We study depth.", date(2026, 11, 20)),
         record("2611.00002", "Other", "A study of looped transformer models.", date(2026, 11, 22)),  # singular
         record("2611.00003", "Other", "Transformers that are looped.", date(2026, 11, 21)),  # words, not a phrase
         record("2611.00004", "Old", "Looped transformers again.", date(2026, 10, 1)),  # outside the window
         record("2611.00005", "General", "A general model.", date(2026, 11, 21)),  # "generator" must not match
         record("2611.00006", "Vision-language", "A vision-language model.", date(2026, 11, 21)))
    kws = ["looped transformers", "generator", "vision language model"]
    found = arxiv_oai.search(kws, date(2026, 11, 15), date(2026, 11, 30), strict=True)
    assert [p["arxiv_id"] for p in found] == ["2611.00002", "2611.00006", "2611.00001"]  # newest first
    # Stemmed (the default): word forms with the same stem match too, "general" for "generator" included
    assert [p["arxiv_id"] for p in arxiv_oai.search(kws, date(2026, 11, 15), date(2026, 11, 30))] == \
        ["2611.00002", "2611.00006", "2611.00005", "2611.00001"]
    p = found[-1]
    assert p["published_date"] == date(2026, 11, 20) and p["authors"] == ["Ann Lee", "Bo Chen"]
    assert p["pdf_url"] == "https://arxiv.org/pdf/2611.00001" and p["categories"] == ["cs.CL", "cs.LG"]
    assert p["arxiv_meta"]["arxiv_version"] == 1


def test_updates_replace_and_deletions_remove(mirror):
    fill(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)))
    fill(record("2611.00001", "Recurrent depth", "x", date(2026, 11, 20), versions=2))
    assert arxiv_oai.search(["looped transformers"], date(2026, 11, 1), date(2026, 11, 30)) == []
    assert arxiv_oai.get("2611.00001v1")["arxiv_meta"]["arxiv_version"] == 2
    fill(DELETED.replace("2601.00009", "2611.00001"))
    assert arxiv_oai.get("2611.00001") is None


def test_as_result_reads_like_an_api_answer(mirror):
    from app import arxiv_meta
    fill(record("2611.00001", "Looped", "x", date(2026, 11, 20), versions=3,
                extra="<comments>code at github.com/a/b</comments>"))
    r = arxiv_oai.as_result(arxiv_oai.get("2611.00001"))
    assert r.pdf_url == "http://arxiv.org/pdf/2611.00001v3" and r.published.date() == date(2026, 11, 20)
    assert [str(a) for a in r.authors] == ["Ann Lee", "Bo Chen"]
    meta = arxiv_meta.from_result(r)
    assert meta["arxiv_version"] == 3 and meta["arxiv_updated"] == date(2026, 11, 22)
    assert meta["arxiv_comment"] == "code at github.com/a/b"


def test_search_title(mirror):
    fill(record("2611.00001", "A Mechanistic Analysis of Looped Reasoning Language Models", "x", date(2026, 11, 20)))
    assert [r.title for r in arxiv_oai.search_title("a mechanistic analysis of looped reasoning language models")] \
        == ["A Mechanistic Analysis of Looped Reasoning Language Models"]
    assert arxiv_oai.search_title("Something else entirely") == []


# --- Harvesting ---

def _serve(monkeypatch, pages, seen):
    """_http_client answering OAI requests with `pages` in order (a 503 entry answers with Retry-After)."""
    real = httpx.Client

    def handler(request):
        seen.append(dict(request.url.params))
        body = pages.pop(0)
        if body == 503:
            return httpx.Response(503, headers={"Retry-After": "7"})
        return httpx.Response(200, content=body)
    monkeypatch.setattr(arxiv_oai, "_http_client", lambda **kw: real(transport=httpx.MockTransport(handler)))


@pytest.mark.oai_harvest
def test_harvest_follows_tokens_waits_out_503_and_records_state(mirror, monkeypatch):
    seen = []
    _serve(monkeypatch, [page(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)), token="t1"),
                         503,
                         page(record("2611.00002", "Looped transformers", "x", date(2026, 11, 21)))], seen)
    assert arxiv_oai.harvest_new() == 2
    today = datetime.now(timezone.utc).date()
    assert seen[0] == {"verb": "ListRecords", "metadataPrefix": "arXivRaw",
                       "from": (today - timedelta(days=arxiv_oai.INITIAL_DAYS)).isoformat()}
    assert seen[1] == seen[2] == {"verb": "ListRecords", "resumptionToken": "t1"}
    st = arxiv_oai.state()
    assert st["covered_from"] == (today - timedelta(days=arxiv_oai.INITIAL_DAYS)).isoformat()
    assert st["harvested_through"] == today.isoformat()
    assert arxiv_oai.covers(today - timedelta(days=5)) and not arxiv_oai.covers(date(2020, 1, 1))

    assert arxiv_oai.harvest_new() is None  # harvested under an hour ago
    _serve(monkeypatch, [page()], seen)
    assert arxiv_oai.harvest_new(force=True) == 0
    assert seen[-1]["from"] == today.isoformat()  # repeats the last day
    assert arxiv_oai.state()["covered_from"] == st["covered_from"]  # unchanged


@pytest.mark.oai_harvest
def test_first_harvest_of_a_day_goes_back_and_records_the_newest_datestamp(mirror, monkeypatch):
    """OAI listed Thursday 2026-12-04's announcement days late; a harvest from the last day alone would skip it."""
    today = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)
    with arxiv_oai.connect() as conn:
        arxiv_oai._set_state(conn, "harvested_through", yesterday.isoformat())
        arxiv_oai._set_state(conn, "harvested_at", datetime.now(timezone.utc).replace(
            year=yesterday.year, month=yesterday.month, day=yesterday.day).isoformat())
        arxiv_oai._set_state(conn, "newest_datestamp", (today - timedelta(days=9)).isoformat())
    seen = []
    late = today - timedelta(days=3)
    _serve(monkeypatch, [page(record("2612.00001", "Late", "x", late, stamp=late),
                              record("2612.00002", "Older", "x", late, stamp=late - timedelta(days=1))),
                         page()], seen)
    assert arxiv_oai.harvest_new(force=True) == 2
    assert seen[0]["from"] == (today - timedelta(days=arxiv_oai.HARVEST_REPEAT_DAYS)).isoformat()
    assert arxiv_oai.state()["newest_datestamp"] == late.isoformat()
    assert arxiv_oai.harvest_new(force=True) == 0  # later the same day: from today only
    assert seen[1]["from"] == today.isoformat()
    assert arxiv_oai.state()["newest_datestamp"] == late.isoformat()  # an empty harvest keeps it


def test_announcement_days_missing_counts_weekdays_and_alerts_once_a_day(mirror):
    assert arxiv_oai.announcement_days_missing(date(2026, 12, 7)) is None
    with arxiv_oai.connect() as conn:
        arxiv_oai._set_state(conn, "newest_datestamp", "2026-12-04")  # a Friday
    assert arxiv_oai.announcement_days_missing(date(2026, 12, 5)) == 0
    assert arxiv_oai.announcement_days_missing(date(2026, 12, 7)) == 0  # Monday night: the weekend has none
    assert arxiv_oai.announcement_days_missing(date(2026, 12, 8)) == 1  # Monday's not listed (yet)
    assert arxiv_oai.announcement_days_missing(date(2026, 12, 9)) == 2
    assert arxiv_oai.lag_alert_due(date(2026, 12, 9)) is True
    assert arxiv_oai.lag_alert_due(date(2026, 12, 9)) is False
    assert arxiv_oai.lag_alert_due(date(2026, 12, 10)) is True


def test_nightly_emails_admin_once_when_the_feed_lags(mirror, monkeypatch):
    from unittest.mock import patch
    from scripts import nightly_crawl
    today = datetime.now(timezone.utc).date()
    with arxiv_oai.connect() as conn:
        arxiv_oai._set_state(conn, "newest_datestamp", (today - timedelta(days=7)).isoformat())  # 4–5 weekdays
    monkeypatch.delenv("ADMIN_EMAIL", raising=False)
    with patch.object(nightly_crawl, "send_notification") as send:
        nightly_crawl._check_arxiv_lag()
        send.assert_not_called()
        monkeypatch.setenv("ADMIN_EMAIL", "admin@example.org")
        nightly_crawl._check_arxiv_lag()
        nightly_crawl._check_arxiv_lag()  # the next hourly run: no second email
    assert send.call_count == 1
    assert send.call_args.kwargs["project_emails"] == "admin@example.org"
    assert "announcement days behind" in send.call_args.kwargs["subject"]
    with arxiv_oai.connect() as conn:
        arxiv_oai._set_state(conn, "newest_datestamp", (today - timedelta(days=1)).isoformat())
        arxiv_oai._set_state(conn, "lag_alert_sent", "")
    with patch.object(nightly_crawl, "send_notification") as send:
        nightly_crawl._check_arxiv_lag()
    send.assert_not_called()


@pytest.mark.oai_harvest
def test_a_failed_harvest_keeps_pages_already_stored_and_raises(mirror, monkeypatch):
    real = httpx.Client
    pages = [page(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)), token="t1")]

    def handler(request):
        return httpx.Response(200, content=pages.pop(0)) if pages else httpx.Response(500)
    monkeypatch.setattr(arxiv_oai, "_http_client", lambda **kw: real(transport=httpx.MockTransport(handler)))
    with pytest.raises(httpx.HTTPStatusError):
        arxiv_oai.harvest_new()
    assert arxiv_oai.get("2611.00001") is not None
    assert "harvested_through" not in arxiv_oai.state()  # the next harvest starts from the same place


def test_mark_full_only_when_the_recent_part_reaches_back(mirror):
    fill(covered="2026-10-01")
    arxiv_oai.mark_full(date(2026, 9, 1))
    assert arxiv_oai.covered_from() == date(2026, 10, 1)
    arxiv_oai.mark_full(date(2026, 10, 1))
    assert arxiv_oai.covered_from() == arxiv_oai.FIRST_DATE


# --- How a crawl uses it ---

def _api_paper(arxiv_id):
    return {"arxiv_id": arxiv_id, "title": "T", "authors": [], "abstract": "looped transformers",
            "pdf_url": "", "published_date": date(2026, 11, 21), "year": 2026, "categories": [], "doi": None}


def test_crawl_uses_the_copy_and_the_api_alongside(mirror, monkeypatch, caplog):
    from app import crawl
    fill(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)),
         record("2611.00003", "Looped transformers", "x", date(2026, 11, 20)))
    calls = []
    monkeypatch.setattr(crawl, "_arxiv_api_paused_until", None)
    monkeypatch.setattr(crawl, "ARXIV_SHADOW", True)
    monkeypatch.setattr(crawl, "_collect_arxiv", lambda *a, **kw: calls.append(a) or
                        [_api_paper("2611.00001"), _api_paper("2611.00002")])
    with caplog.at_level("INFO"):
        found = crawl.search_arxiv_with_full_papers(["looped transformers"], date(2026, 11, 15), date(2026, 11, 30))
    assert [p["arxiv_id"] for p in found] == ["2611.00003", "2611.00001", "2611.00002"]  # both kept
    line = next(r.message for r in caplog.records if "[arxiv-shadow]" in r.message)
    assert "local 2, API 2, both 1" in line and "not in copy: ['2611.00002']" in line and "local only: ['2611.00003']" in line

    monkeypatch.setattr(crawl, "ARXIV_SHADOW", False)
    calls.clear()
    found = crawl.search_arxiv_with_full_papers(["looped transformers"], date(2026, 11, 15), date(2026, 11, 30))
    assert len(found) == 2 and calls == []


def test_an_api_that_does_not_answer_is_paused(mirror, monkeypatch):
    from app import crawl
    fill(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)))
    calls = []

    def failing(kws, d_from, d_to, max_results, warnings, failed):
        calls.append(1)
        failed.extend(kws)
        return []
    monkeypatch.setattr(crawl, "_arxiv_api_paused_until", None)
    monkeypatch.setattr(crawl, "ARXIV_SHADOW", True)
    monkeypatch.setattr(crawl, "_collect_arxiv", failing)
    failed_keywords = []
    for _ in range(3):
        found = crawl.search_arxiv_with_full_papers(["looped transformers"], date(2026, 11, 15), date(2026, 11, 30),
                                                    failed_keywords=failed_keywords)
        assert [p["arxiv_id"] for p in found] == ["2611.00001"]
    assert calls == [1] and failed_keywords == []  # asked once; the crawl counts as answered


def test_a_window_before_the_copy_uses_the_api(mirror, monkeypatch):
    from app import crawl
    fill(covered="2026-11-01")
    monkeypatch.setattr(crawl, "_collect_arxiv", lambda *a, **kw: [_api_paper("2601.00001")])
    found = crawl.search_arxiv_with_full_papers(["looped transformers"], date(2026, 1, 1), date(2026, 1, 31))
    assert [p["arxiv_id"] for p in found] == ["2601.00001"]


def test_id_lookup_reads_the_copy_before_the_api(mirror, monkeypatch):
    from app import crawl
    fill(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)))

    class NoApi:
        def __init__(self, *a, **kw):
            raise AssertionError("API asked")
    monkeypatch.setattr(crawl.arxiv, "Client", NoApi)
    assert crawl._arxiv_by_id("2611.00001v2").title == "Looped transformers"
    with pytest.raises(AssertionError, match="API asked"):
        crawl._arxiv_by_id("2611.09999")  # not in the copy: the API is asked


def test_card_metadata_reads_the_copy_and_asks_the_api_only_for_the_rest(mirror, monkeypatch):
    from app import arxiv_meta
    fill(record("2611.00001", "Looped", "x", date(2026, 11, 20), versions=2, extra="<journal-ref>ACL 2026</journal-ref>"))
    asked = []

    class Api:
        def __init__(self, *a, **kw):
            pass

        def results(self, search):
            asked.append(search.id_list)
            return []
    monkeypatch.setattr(arxiv_meta.arxiv, "Client", Api)
    monkeypatch.setattr(arxiv_meta, "_fetch", REAL_META_FETCH)
    metas = arxiv_meta._fetch(["2611.00001v1", "2611.09999"])
    assert metas["2611.00001"]["arxiv_version"] == 2 and metas["2611.00001"]["journal_ref"] == "ACL 2026"
    assert asked == [["2611.09999"]]
    asked.clear()
    arxiv_meta._fetch(["2611.00001"])
    assert asked == []


def test_a_stale_copy_is_not_used(mirror, monkeypatch):
    from app import crawl
    fill(record("2611.00001", "Looped transformers", "x", date(2026, 11, 20)))
    with arxiv_oai.connect() as conn:
        arxiv_oai._set_state(conn, "harvested_through", (datetime.now(timezone.utc).date() - timedelta(days=3)).isoformat())
    monkeypatch.setattr(crawl, "_collect_arxiv", lambda *a, **kw: [_api_paper("2611.00002")])
    found = crawl.search_arxiv_with_full_papers(["looped transformers"], date(2026, 11, 15), date(2026, 11, 30))
    assert [p["arxiv_id"] for p in found] == ["2611.00002"]  # the API, not the old copy
    with arxiv_oai.connect() as conn:
        arxiv_oai._set_state(conn, "harvested_through", datetime.now(timezone.utc).date().isoformat())
    monkeypatch.setattr(crawl, "ARXIV_SHADOW", False)
    found = crawl.search_arxiv_with_full_papers(["looped transformers"], date(2026, 11, 15), date(2026, 11, 30))
    assert [p["arxiv_id"] for p in found] == ["2611.00001"]


def test_full_harvest_resumes_from_the_newest_old_datestamp(mirror):
    fill(record("2611.00001", "Recent", "x", date(2026, 11, 20)), covered="2026-10-01")
    assert arxiv_oai.full_resume_from(date(2026, 10, 1)) is None
    fill(record("1001.00001", "Old", "x", date(2010, 1, 1)), record("1501.00001", "Old", "x", date(2015, 1, 1)),
         covered="2026-10-01")
    assert arxiv_oai.full_resume_from(date(2026, 10, 1)) == date(2015, 1, 1)


@pytest.mark.slow
def test_live_oai_page_parses():
    """One real ListRecords page (1300 records) from arXiv's OAI-PMH service."""
    with utils._http_client(timeout=300.0) as http:
        body = arxiv_oai._get(http, {"verb": "ListRecords", "metadataPrefix": "arXivRaw",
                                     "from": "2026-11-20", "until": "2026-11-20"})
    recs, _, token = arxiv_oai.parse_page(body)
    assert len(recs) > 1000 and token
    assert all(r["id"] and r["title"] and r["created"] and r["version"] >= 1 for r in recs)
    assert sum(len(json.loads(r["authors"])) for r in recs) > len(recs)
    assert not any("\\'" in r["authors"] or "\\v{" in r["authors"] for r in recs)  # TeX accents decoded
