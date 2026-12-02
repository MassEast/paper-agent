"""Compare the local arXiv copy's keyword matching (app/arxiv_oai.py) with what the arXiv API found on past nights.
Read only. For every project with nightly crawls in the period: run each crawl's keywords and window against the
copy, and compare with
  - papers the crawls added via the arXiv keyword search (ProjectPaper.found_via has "keyword"): the API found
    these for sure, so the copy should find them too (recall);
  - all arXiv papers screened in the period (any source): the copy's extra finds that were never screened are
    papers the API did not return.
Usage (in the app pod): python scripts/arxiv_oai_backtest.py 2026-11-01 2026-12-01 [--stem]
"""
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import arxiv_oai, create_app  # noqa: E402
from app.models import CrawlLog, Project, ProjectPaper, ScreenedPaper, Paper  # noqa: E402
from app.utils import base_arxiv_id  # noqa: E402


def main(start: date, end: date, strict: bool) -> None:
    app = create_app()
    totals = defaultdict(int)
    missed_all = []
    with app.app_context():
        assert arxiv_oai.covers(start - timedelta(days=7)), f"copy starts {arxiv_oai.covered_from()}"
        logs = (CrawlLog.query.filter(CrawlLog.triggered_by == "cron", CrawlLog.status == "success",
                                      CrawlLog.started_at >= start, CrawlLog.started_at < end + timedelta(days=1))
                .order_by(CrawlLog.started_at).all())
        by_project = defaultdict(list)
        for log in logs:
            if log.keywords_used and log.date_from:
                by_project[log.project_id].append(log)
        print(f"{len(logs)} nightly crawls, {len(by_project)} projects, {start}..{end}", flush=True)
        for i, (pid, plogs) in enumerate(sorted(by_project.items()), 1):
            project = Project.query.get(pid)
            local: dict[str, list] = {}
            for log in plogs:
                kws = json.loads(log.keywords_used) if log.keywords_used.startswith("[") else log.keywords_used.split(",")
                for p in arxiv_oai.search(kws, log.date_from, log.date_to, strict=strict):
                    local[p["arxiv_id"]] = kws
            t0, t1 = plogs[0].started_at, plogs[-1].finished_at or plogs[-1].started_at
            added = (ProjectPaper.query.join(Paper).filter(ProjectPaper.project_id == pid, ProjectPaper.added_at >= t0,
                                                           ProjectPaper.added_at <= t1 + timedelta(hours=1),
                                                           ~Paper.arxiv_id.like("web:%")).all())
            keyword_added = {base_arxiv_id(pp.paper.arxiv_id) for pp in added
                             if any(v.get("via") == "keyword" for v in json.loads(pp.found_via or "[]"))}
            # Screened at any time before the period ended (a paper screened before is skipped by the cache), or in
            # the project already (skipped as a duplicate): the API returned it at some point
            screened = {base_arxiv_id(s.arxiv_id) for s in ScreenedPaper.query.filter(
                ScreenedPaper.project_id == pid, ScreenedPaper.screened_at <= t1 + timedelta(hours=1))
                if not s.arxiv_id.startswith("web:")}
            screened |= {base_arxiv_id(pp.paper.arxiv_id) for pp in ProjectPaper.query.filter_by(project_id=pid)}
            missed = sorted(keyword_added - set(local))
            extra = sorted(set(local) - screened)
            print(f"[{i}/{len(by_project)}] {project.name}: {len(plogs)} crawls | local finds {len(local)} | API keyword "
                  f"adds {len(keyword_added)}, of these local finds {len(keyword_added) - len(missed)} | local finds "
                  f"never screened (API did not return them): {len(extra)}", flush=True)
            for aid in missed:
                p = arxiv_oai.get(aid)
                why = "not in copy" if p is None else f"submitted {p['published_date']}, no phrase match"
                print(f"    missed {aid}: {why}: {p['title'][:90] if p else ''}", flush=True)
                missed_all.append(aid)
            for aid in extra[:5]:
                p = arxiv_oai.get(aid)
                print(f"    extra  {aid}: {p['title'][:90]} [{', '.join(local[aid][:3])}...]", flush=True)
            totals["keyword_added"] += len(keyword_added)
            totals["found"] += len(keyword_added) - len(missed)
            totals["extra"] += len(extra)
            totals["local"] += len(local)
    k = totals["keyword_added"]
    print(f"\nSUMMARY ({'strict' if strict else 'stemmed'} matching): of {k} papers the API keyword search added, the local copy finds {totals['found']} "
          f"({100 * totals['found'] / max(k, 1):.1f}%); missed: {missed_all}. The copy finds {totals['local']} papers "
          f"in all, {totals['extra']} of them never reached screening (the API did not return them).", flush=True)


if __name__ == "__main__":
    main(date.fromisoformat(sys.argv[1]), date.fromisoformat(sys.argv[2]), strict="--stem" not in sys.argv)
