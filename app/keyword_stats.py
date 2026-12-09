"""Which keyword brought in which papers (2026-12-09).

All keywords go into one search (arxiv_oai.search, one OR query), so the search doesn't say which keyword
matched a paper. matched() works it out afterwards with the same full-text matching as the local arXiv copy
(SQLite FTS5, porter stemming, phrase match on title + abstract), over just the papers the search returned,
in memory: a few ms per crawl. Counting each keyword in the copy itself would take minutes (a phrase like
"foundation model" runs over all of arXiv before the date filter; measured on prod 2026-12-09).

Used for: the keyword named on a card ("Found via keyword ..."), how many papers each keyword matched in a
crawl (CrawlLog.keyword_counts) with a warning in the email and the count step when one brings in too many,
and the numbers under each keyword in the Find papers panel.
"""
import json
import os
import re
import sqlite3
from collections import Counter

from app import members

# A keyword matching more than this many papers per day of the search window gets a warning (email, count
# step). Prod on 2026-12-09, 5-day window: the largest were 127 ("vision-language model"), 102, 97.
WARN_PER_DAY = int(os.environ.get("KEYWORD_WARN_PER_DAY", "50"))


def _phrase(keyword: str) -> str | None:
    """An FTS5 phrase query for the keyword, None if it has no word in it."""
    if not re.search(r"\w", keyword or ""):
        return None
    return '"' + keyword.replace('"', '""') + '"'


def matched(papers: list[dict], keywords: list[str]) -> list[list[str]]:
    """For each paper, the keywords its title or abstract contains as a phrase, word forms with the same
    porter stem counting (as the local arXiv copy's search matches)."""
    hits = [[] for _ in papers]
    if not papers:
        return hits
    mem = sqlite3.connect(":memory:")
    mem.execute("CREATE VIRTUAL TABLE f USING fts5(title, abstract, tokenize='porter unicode61')")
    mem.executemany("INSERT INTO f (rowid, title, abstract) VALUES (?, ?, ?)",
                    [(i, p.get("title") or "", p.get("abstract") or "") for i, p in enumerate(papers)])
    for k in dict.fromkeys(keywords):
        q = _phrase(k)
        if q:
            for (i,) in mem.execute("SELECT rowid FROM f WHERE f MATCH ?", (q,)):
                hits[i].append(k)
    mem.close()
    return hits


def counts(papers: list[dict], keywords: list[str]) -> dict:
    """{keyword: papers of the arXiv keyword search it matched}, every keyword listed (0 if none)."""
    c = Counter(fv["name"] for p in papers for fv in p.get("found_via") or []
                if fv.get("via") == "keyword" and fv.get("name"))
    return {k: c.get(k, 0) for k in keywords}


def window_days(date_from, date_to) -> int:
    return max(1, (date_to - date_from).days)


def broad(kw_counts: dict, date_from, date_to) -> list[tuple[str, int]]:
    """Keywords over WARN_PER_DAY papers a day in the window, most first."""
    limit = WARN_PER_DAY * window_days(date_from, date_to)
    return sorted(((k, n) for k, n in (kw_counts or {}).items() if n > limit), key=lambda kn: -kn[1])


def warning_text(broad_list: list[tuple[str, int]], date_from, date_to) -> str:
    days = window_days(date_from, date_to)
    names = ", ".join(f'"{k}" matched {n:,} papers' for k, n in broad_list)
    return (f"{names} in {days} days, and each of them gets screened. "
            f"Consider a more specific phrase, or remove it in Find papers → Keywords.")


def panel(project, keywords: list[str]) -> dict:
    """Numbers under each keyword in the Find papers panel: {keyword: {"matches", "days", "added",
    "collected"}}. matches: papers it matched in the latest crawl that searched arXiv (None if no crawl since
    the counts were kept, or the keyword is newer). added: papers in this project it found (named on the card;
    any section), collected: of those, how many are in Collection (this person's, in a per-person project)."""
    from app.models import CrawlLog, ProjectPaper
    log = (CrawlLog.query.filter(CrawlLog.project_id == project.id, CrawlLog.keyword_counts.isnot(None))
           .order_by(CrawlLog.started_at.desc()).first())
    last = json.loads(log.keyword_counts) if log else {}
    days = window_days(log.date_from, log.date_to) if log and log.date_from and log.date_to else None
    me = members.current(project)
    added, collected = Counter(), Counter()
    for pp in ProjectPaper.query.filter_by(project_id=project.id).all():
        names = {fv.get("name") for fv in pp.found_via_list if fv.get("via") == "keyword" and fv.get("name")}
        in_col = bool(names) and members.section_for(pp, me) == "col"
        for k in names:
            added[k] += 1
            collected[k] += in_col
    return {k: {"matches": last.get(k), "days": days if k in last else None,
                "added": added.get(k, 0), "collected": collected.get(k, 0)} for k in keywords}
