"""The three paper sections of a project page (New Papers, Collection, Trash), sorted and filtered on
the server and sent a page at a time.

A long project (several hundred cards, ~20 KB each) was one multi-MB page that phones struggled to render,
and every collect/trash click re-sent all of it. Now each section renders PAGE_SIZE cards; a sentinel at
the end of a list fetches the next page when it scrolls into view (/projects/<slug>/papers/more), and a
card action re-renders only the section the paper moved into.

The page keeps the sort/filter state in JS (window._paperSort / _paperFilter, see paper_list.html) and
sends it with every htmx request; list_state() reads it back. Defaults match the JS defaults.
"""

import re
import unicodedata
from datetime import datetime

from flask import has_request_context, request
from sqlalchemy import func

from app import members, venues
from app.models import Paper, ProjectPaper

PAGE_SIZE = 10
SECTIONS = ("new", "col", "trash")
TAGS = ("important", "to_read", "to_discuss")
_TAG_GROUP_ORDER = {"to_read": 0, "to_discuss": 1, "important": 2}  # "Group by tag" order, untagged last


def list_state(values) -> dict:
    """Sort/filter state from request args/form (sent by the page with every htmx request)."""
    def _by(key):
        v = values.get(key)
        return v if v in ("pub", "vote", "cites", "stars") and (v != "vote" or key == "col_by") else "added"

    def _dir(key):
        return "asc" if values.get(key) == "asc" else "desc"

    return {
        "new_by": _by("new_by"), "new_dir": _dir("new_dir"),
        "col_by": _by("col_by"), "col_dir": _dir("col_dir"),
        "col_group": values.get("col_group") == "1",
        "col_tags": [t for t in (values.get("col_tags") or "").split(",") if t in TAGS],
        "search": (values.get("search") or "").strip(),
        # All / Peer-reviewed / Preprints (app/venues.py), one choice for all three tabs, kept per browser and project
        # in a cookie (path /projects/<slug>); "all" without one
        "venue": _venue_filter(values),
        # A paper opened from a link (?paper=<arXiv id or Paper.id>, Paper.by_ref): shown first in whichever section
        "focus": _focus(values.get("paper")),
    }


def _venue_filter(values):
    v = values.get("venue") or (request.cookies.get("venue_filter") if has_request_context() else None)
    return v if v in venues.FILTERS else "all"


def _focus(ref):
    """The Paper.id a link names; -1 for a link to a paper that doesn't exist (the page says it is gone)."""
    from app.models import Paper
    if not ref:
        return None
    paper = Paper.by_ref(ref)
    return paper.id if paper else -1


def added_key(pp):
    """'Date added': for a Collection paper, when it was collected (older links have no collected_at)."""
    return (pp.collected_at if pp.manual_tag and pp.collected_at else pp.added_at) or datetime.min


# Citations (only once Semantic Scholar answered) and GitHub stars (only papers with a repo); papers without one
# go last either way, newest added first
_NUMBERS = {"cites": lambda p: p.citation_count if p.citation_fetched_at is not None else None,
            "stars": lambda p: p.github_stars}


def _date_sort(papers, by, direction):
    if by in _NUMBERS:
        val = _NUMBERS[by]
        known = sorted((pp for pp in papers if val(pp.paper) is not None), key=lambda pp: val(pp.paper),
                       reverse=direction == "desc")
        return known + _date_sort([pp for pp in papers if val(pp.paper) is None], "added", "desc")
    if by == "vote":  # average vote of everyone (per_person projects); unvoted last either way
        from app.members import average_vote
        voted = sorted((pp for pp in papers if average_vote(pp) is not None), key=average_vote,
                       reverse=direction == "desc")
        return voted + _date_sort([pp for pp in papers if average_vote(pp) is None], "added", "desc")
    if by == "pub":
        key = lambda pp: pp.paper.published_date.isoformat() if pp.paper.published_date else ""
    else:
        key = lambda pp: added_key(pp).isoformat()
    return sorted(papers, key=key, reverse=direction == "desc")


def _tag_group(tags):
    return min((_TAG_GROUP_ORDER[t] for t in tags if t in _TAG_GROUP_ORDER), default=3)


_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/\S+)", re.I)
_APP_LINK_RE = re.compile(r"[?&]paper=([^&#\s]+)")


def fold(text):
    """Lower case without accents: "Štefánik" → "stefanik". Registered as SQLite function fold() in app/__init__.py."""
    if text is None:
        return None
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def _search_filter(text):
    """What the search box matches: the words in title, abstract, authors, institutions or notes (case and
    accents ignored), and a paper named by its arXiv id, an arXiv/DOI link, a DOI, or a link to its card here
    (?paper=...)."""
    q = f"%{text}%"
    fq = f"%{fold(text)}%"
    cond = (func.fold(Paper.title).like(fq) | func.fold(Paper.abstract).like(fq) | func.fold(Paper.authors).like(fq)
            | func.fold(Paper.institutions).like(fq) | func.fold(ProjectPaper.notes).like(fq)
            | Paper.arxiv_id.ilike(q) | Paper.doi.ilike(q) | Paper.page_url.ilike(q))
    if m := _APP_LINK_RE.search(text):
        if paper := Paper.by_ref(m.group(1)):
            cond = cond | (Paper.id == paper.id)
    if m := _ARXIV_ID_RE.search(text):
        cond = cond | (Paper.arxiv_id == m.group(1))  # stored unversioned
        cond = cond | Paper.doi.ilike(f"10.48550/arxiv.{m.group(1)}")
    if m := _DOI_RE.search(text):
        cond = cond | Paper.doi.ilike(m.group(1).rstrip(".,;)"))
    return cond


def sections(project, state) -> dict:
    """Every section's papers, sorted and filtered, plus the counts the headers show."""
    query = ProjectPaper.query.filter_by(project_id=project.id)
    if state["search"]:
        query = query.join(Paper).filter(_search_filter(state["search"]))
    me = members.current(project)  # per_person projects: New Papers and tags are this person's own
    lists = {"new": [], "col": [], "trash": []}
    for pp in query.all():
        lists[members.section_for(pp, me)].append(pp)
    new, col, trash = lists["new"], lists["col"], lists["trash"]
    new_total, trash_total = len(new), len(trash)

    tags = {pp.id: members.tags_for(pp, me) for pp in col}
    tag_counts = {t: sum(t in tags[pp.id] for pp in col) for t in TAGS}
    col_total = len(col)
    if state["col_tags"]:
        col = [pp for pp in col if any(t in tags[pp.id] for t in state["col_tags"])]
    # The switch's numbers count what each tab would show (search and tag filter applied), then it filters
    kinds = {pp.id: venues.info(pp.paper)["kind"] for pp in new + col + trash}
    unreviewed = {pp_id for pp_id, k in kinds.items() if k in ("pre", "web")}  # blog posts go with the preprints
    venue_counts = {name: {"all": len(lst), "pre": sum(pp.id in unreviewed for pp in lst)}
                    for name, lst in (("new", new), ("col", col), ("trash", trash))}
    for c in venue_counts.values():
        c["peer"] = c["all"] - c["pre"]
    if state.get("venue", "all") != "all":
        keep = lambda pp: (pp.id in unreviewed) == (state["venue"] == "pre")
        new, col, trash = [pp for pp in new if keep(pp)], [pp for pp in col if keep(pp)], [pp for pp in trash if keep(pp)]
    col = _date_sort(col, state["col_by"], state["col_dir"])
    if state["col_group"]:
        col = sorted(col, key=lambda pp: _tag_group(tags[pp.id]))  # stable: date order kept inside each group
    trash.sort(key=lambda pp: pp.trashed_at, reverse=True)
    new = _date_sort(new, state["new_by"], state["new_dir"])
    if state.get("focus"):
        for lst in (new, col, trash):  # first in its list on every page request, so pages neither skip nor repeat it
            lst.sort(key=lambda pp: pp.paper_id != state["focus"])
    return {
        "new": new,
        "col": col,
        "trash": trash,
        "col_total": col_total,
        "new_total": new_total,
        "trash_total": trash_total,
        "tag_counts": tag_counts,
        "venue_counts": venue_counts,
    }


def focus_status(project, paper_id):
    """(ProjectPaper or None, where it is now) for the paper opened from the email."""
    pp = ProjectPaper.query.filter_by(project_id=project.id, paper_id=paper_id).first()
    if pp is None:
        return None, "gone"
    return pp, members.shared_section(pp)
