"""Which keyword brought in which papers (app/keyword_stats.py): naming them with the local arXiv copy's
stemmed matching, the counts a crawl keeps, the warning for a keyword that brings in too much (email, count
step), and the numbers under each keyword in the Find papers panel."""
import json
from html import unescape
import re
import time
from datetime import date
from unittest.mock import patch

from app import crawl, keyword_stats
from app.models import CrawlLog, Project
from tests.test_citing_papers import D_FROM, D_TO, proj  # noqa: F401 (fixture)


def _p(aid, title, abstract="", found_via=None):
    return {"arxiv_id": aid, "title": title, "authors": ["A"], "abstract": abstract, "pdf_url": "",
            "published_date": date(2026, 10, 12), "year": 2026, "categories": [], "source": "arxiv",
            "found_via": found_via if found_via is not None else [{"via": "keyword", "name": "kw"}]}


def test_keywords_are_named_by_phrase_with_word_forms_like_the_search():
    papers = [_p("1", "Robotic manipulation from video"),  # word form with the same stem
              _p("2", "Sparse Attention in LMs", "We study layer-wise  pruning."),
              _p("3", "Manipulation by robots", "attention that is sparse")]  # words, but not as the phrase
    kws = ["robot manipulation", "sparse attention", "layer wise pruning", 'say "hi"', "!!"]
    assert keyword_stats.matched(papers, kws) == [["robot manipulation"], ["sparse attention", "layer wise pruning"], []]
    assert keyword_stats.matched([], kws) == []


def test_counts_and_the_warning_for_a_keyword_that_brings_in_too_much(monkeypatch):
    papers = [_p(str(i), "t", found_via=[{"via": "keyword", "name": "generator"}]) for i in range(12)]
    papers += [_p("x", "t", found_via=[{"via": "keyword", "name": "flow matching"}, {"via": "recommended"}]),
               _p("y", "t", found_via=[{"via": "keyword"}])]
    counts = keyword_stats.counts(papers, ["generator", "flow matching", "unused"])
    assert counts == {"generator": 12, "flow matching": 1, "unused": 0}
    monkeypatch.setattr(keyword_stats, "WARN_PER_DAY", 2)  # 5 days: more than 10
    broad = keyword_stats.broad(counts, D_FROM, D_TO)
    assert broad == [("generator", 12)]
    assert keyword_stats.warning_text(broad, D_FROM, D_TO).startswith('"generator" matched 12 papers in 5 days')


def test_a_crawl_keeps_the_counts_the_email_warns_and_the_panel_shows_them(app, proj, client, monkeypatch):  # noqa: F811
    from tests.test_crawl import MockPatches

    monkeypatch.setattr(keyword_stats, "WARN_PER_DAY", 0)  # any match warns
    found = [_p("2610.00051", "Kw paper one"), _p("2610.00052", "Kw paper two")]
    with app.app_context():
        with MockPatches([]), patch.object(crawl, "gather_candidates", return_value=found), \
                patch.object(crawl, "send_notification", return_value=True) as send:
            log = crawl.run_crawl(proj, D_FROM, D_TO, keywords_override=["kw", "other"])
        assert json.loads(log.keyword_counts) == {"kw": 2, "other": 0}
        Project.query.get(proj).saved_keywords = json.dumps(["kw", "other"])
        from app import db
        db.session.commit()
    text = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", send.call_args.kwargs["content_html"])))
    assert 'A keyword brings in a lot: "kw" matched 2 papers in 5 days' in text
    assert 'A keyword brings in a lot: "kw" matched 2 papers in 5 days' in send.call_args.args[1]

    with client.session_transaction() as sess:
        sess["logged_in"] = True
    page = client.get("/projects/citations-proj").get_data(as_text=True)
    stats = json.loads(re.search(r"const keywordStats = (\{.*?\});", page).group(1))
    assert stats["kw"]["matches"] == 2 and stats["kw"]["days"] == 5
    assert stats["kw"]["added"] == 2 and stats["kw"]["collected"] == 0  # both added to New Papers
    assert stats["other"] == {"matches": 0, "days": 5, "added": 0, "collected": 0}


def test_no_counts_kept_when_arxiv_did_not_answer(app, proj):  # noqa: F811
    from tests.test_crawl import MockPatches

    def failing(keywords, *a, failed_keywords=None, **kw):
        failed_keywords.extend(keywords)
        return []
    with app.app_context():
        with MockPatches([]), patch.object(crawl, "gather_candidates", side_effect=failing):
            log = crawl.run_crawl(proj, D_FROM, D_TO, keywords_override=["kw"])
        assert CrawlLog.query.get(log.id).keyword_counts is None


def test_the_count_step_returns_the_counts_and_the_warning(app, proj, client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(keyword_stats, "WARN_PER_DAY", 0)
    with client.session_transaction() as sess:
        sess["logged_in"] = True
    with patch("app.routes.projects.gather_candidates", return_value=[_p("2610.00061", "Kw paper")]):
        r = client.post("/projects/citations-proj/arxiv-count",
                        data={"keywords_json": json.dumps(["kw", "other"]), "date_from": D_FROM.isoformat(),
                              "date_to": D_TO.isoformat(), "use_scholar": "0", "use_citations": "0"})
        task = r.get_json()["task_id"]
        for _ in range(50):
            data = client.get(f"/projects/citations-proj/arxiv-count-status/{task}").get_json()
            if data["status"] != "running":
                break
            time.sleep(0.1)
    assert data["status"] == "done", data
    assert data["keyword_counts"] == {"kw": 1, "other": 0} and data["keyword_days"] == 5
    assert data["keyword_warning"].startswith('"kw" matched 1 papers in 5 days')
