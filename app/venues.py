"""Peer-reviewed or preprint: the venue badge in the title list and the All / Peer-reviewed / Preprints switch
(2026-12-08).

A paper counts as peer-reviewed when one of these names a venue, in this order:
1. the paper itself (Paper.venue, app/resources.py: the venue it says it was accepted at, from its first page or
   the arXiv comment; read again when a new arXiv version comes out),
2. the journal reference the authors gave on arXiv (Paper.journal_ref, re-read weekly, app/arxiv_meta.py),
3. Semantic Scholar's venue or journal (Paper.scholar_venue, asked with the monthly citation refresh),
4. a paper the crawl found as a journal article on Semantic Scholar (source "journal").
Workshops count as peer-reviewed but keep their own badge. "Preprint" only means none of these named a venue:
measured on prod 2026-12-08, half the arXiv papers released before Jun 2026 had a venue, and where the paper and
Semantic Scholar both named one they never disagreed (52 papers).
"""
import re

FILTERS = ("all", "peer", "pre")

# Semantic Scholar names these as a paper's venue too; they are no publication
PREPRINT_SERVERS = {"arxiv", "arxiv.org", "corr", "biorxiv", "medrxiv", "ssrn", "research square", "preprints",
                    "preprints.org", "techrxiv", "chemrxiv", "psyarxiv", "osf preprints", "socarxiv", "edarxiv",
                    "zenodo", "authorea", "eartharxiv", "engrxiv"}

# "NeurIPS 2026 Workshop", "GeoExT@ECIR", "... Workshops (CVPRW)"
_WORKSHOP_RE = re.compile(r"(?i:workshop)|@|\b[A-Z]{3,}W\b")

PREPRINT_TIP = ("No venue found yet. We look in the paper itself, in arXiv's journal reference and in Semantic "
                "Scholar. arXiv is re-checked weekly (and the paper re-read when a new version comes out), Semantic "
                "Scholar monthly, so a paper accepted in the last weeks can still show as a preprint.")


def from_scholar(item: dict) -> tuple:
    """(full name, short name or None) of the venue in a Semantic Scholar paper record, or (None, None)."""
    pv = item.get("publicationVenue") or {}
    for name in (item.get("venue"), (item.get("journal") or {}).get("name"), pv.get("name")):
        name = (name or "").strip()
        if name and name.lower() not in PREPRINT_SERVERS:
            return name, _acronym(pv.get("alternate_names") or [])
    return None, None


def _acronym(names: list) -> str | None:
    """The short form among a venue's other names: "ICLR" from ["ICLR", "Int Conf Learn Represent"]."""
    short = [n for n in names if re.fullmatch(r"[A-Z][A-Za-z\-]{1,11}", n or "") and sum(c.isupper() for c in n) >= 2]
    if not short:
        return None
    best = min(short, key=len)
    return "NeurIPS" if best == "NIPS" else best  # Semantic Scholar still lists the old name first


def _short_name(name: str) -> str:
    """A badge-sized venue name: "Proceedings of the 15th International Joint Conference on X" → "International
    Joint Conference on X" (the whole name stays in the hover)."""
    return re.sub(r"^(?:Proceedings of (?:the )?)?(?:\d{4} )?(?:\d+(?:st|nd|rd|th) )?", "", name).strip() or name


def _short_journal_ref(ref: str) -> str:
    """The first part of a journal reference: "Nat Mach Intell (2025)", not the pages and volume after it."""
    ref = re.split(r",\s*(?:pp\.|vol|pages|\d{4}\b)|\s+pp\.", ref, maxsplit=1, flags=re.I)[0].strip()
    return ref if len(ref) <= 60 else ref[:57].rstrip() + "…"


def info(paper) -> dict:
    """{kind: "peer" | "workshop" | "pre" | "web" (a blog post: listed with the preprints), label (badge), full (whole name), source, tip (hover)}"""
    if paper.venue:
        label, full, source = _short_name(paper.venue), paper.venue, "From the paper"
    elif paper.journal_ref:
        label, full, source = _short_journal_ref(paper.journal_ref), paper.journal_ref, "From arXiv's journal reference"
    elif paper.scholar_venue:
        label = paper.scholar_venue_short or _short_name(paper.scholar_venue)
        full, source = paper.scholar_venue, "From Semantic Scholar"
    elif paper.source == "journal":
        label, full, source = "Journal", "Journal article", "Found as a journal article on Semantic Scholar"
    elif paper.source == "web" and not paper.doi:  # added by hand from a page (Substack, LessWrong, a lab's blog)
        return {"kind": "web", "label": "Blog post", "full": None, "source": None,
                "tip": "Added from a web page (a blog post or announcement), not a paper with a venue"}
    else:
        return {"kind": "pre", "label": "Preprint", "full": None, "source": None, "tip": "No venue found yet"}
    kind = "workshop" if _WORKSHOP_RE.search(full) or _WORKSHOP_RE.search(label) else "peer"
    if kind == "workshop" and "workshop" not in label.lower():
        label = "Workshop · " + label
    tip = source + (f": {full}" if full != label else "")
    return {"kind": kind, "label": label, "full": full, "source": source, "tip": tip}

