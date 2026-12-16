"""Peer-reviewed or preprint (app/venues.py): where a venue comes from, the All / Peer-reviewed / Preprints switch
on the project page, and Semantic Scholar's venue stored by the monthly citation refresh."""
import re
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from app import db, venues
from app.models import Paper, Project, ProjectPaper


def _p(**kw):
    kw.setdefault("arxiv_id", "2601.00001")
    kw.setdefault("source", "arxiv")
    return Paper(title="t", **kw)


class TestInfo:
    def test_order_of_sources(self):
        assert venues.info(_p(venue="NeurIPS 2026", journal_ref="x", scholar_venue="y"))["source"] == "From the paper"
        jr = venues.info(_p(journal_ref="Nat Mach Intell (2025), vol. 7, pp. 1-10"))
        assert (jr["label"], jr["source"], jr["kind"]) == ("Nat Mach Intell (2025)", "From arXiv's journal reference", "peer")
        sch = venues.info(_p(scholar_venue="International Conference on Learning Representations", scholar_venue_short="ICLR"))
        assert (sch["label"], sch["kind"]) == ("ICLR", "peer")
        assert "International Conference on Learning Representations" in sch["tip"]
        assert venues.info(_p(arxiv_id="web:x", source="journal"))["kind"] == "peer"
        long = venues.info(_p(scholar_venue="Proceedings of the 15th International Joint Conference on NLP"))
        assert long["label"] == "International Joint Conference on NLP" and long["full"].startswith("Proceedings")

    def test_blog_posts_added_by_hand(self):
        blog = venues.info(_p(arxiv_id="web:a", source="web"))
        assert (blog["kind"], blog["label"]) == ("web", "Blog post")
        assert venues.info(_p(arxiv_id="web:a", source="web", doi="10.1/x"))["kind"] == "pre"  # a journal page
        assert venues.info(_p(arxiv_id="web:a", source="web", scholar_venue="ICLR"))["kind"] == "peer"

    def test_preprints(self):
        assert venues.info(_p())["kind"] == "pre"
        assert venues.info(_p(arxiv_id="web:b", source="biorxiv"))["label"] == "Preprint"

    @pytest.mark.parametrize("name", ["NeurIPS 2026 Workshop", "GeoExT@ECIR",
                                      "2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)"])
    def test_workshops_count_as_peer_reviewed_with_their_own_badge(self, name):
        i = venues.info(_p(scholar_venue=name))
        assert i["kind"] == "workshop"
        assert "workshop" in i["label"].lower()

    def test_scholar_preprint_servers_are_no_venue(self):
        assert venues.from_scholar({"venue": "arXiv.org", "journal": {"name": "ArXiv"}}) == (None, None)
        assert venues.from_scholar({"venue": "bioRxiv"}) == (None, None)
        assert venues.from_scholar({"venue": "", "journal": None, "publicationVenue": None}) == (None, None)
        assert venues.from_scholar({"venue": "International Conference on Learning Representations",
                                    "publicationVenue": {"alternate_names": ["Int Conf Learn Represent", "ICLR"]}}) \
            == ("International Conference on Learning Representations", "ICLR")
        assert venues.from_scholar({"venue": "", "journal": {"name": "Neural Networks"}}) == ("Neural Networks", None)
        assert venues.from_scholar({"venue": "Neural Information Processing Systems",
                                    "publicationVenue": {"alternate_names": ["NIPS", "NeurIPS", "Neural Inf Process Syst"]}})[1] == "NeurIPS"


@pytest.fixture
def mixed_project(app):
    """New Papers: one from NeurIPS (the paper says so), one workshop (Semantic Scholar), two preprints.
    Collection: one preprint. Trash: one with a journal ref."""
    with app.app_context():
        project = Project(name="Venue Proj", slug="venue-proj")
        db.session.add(project)
        db.session.flush()
        rows = [("2690.00001", dict(venue="NeurIPS 2026"), {}),
                ("2690.00002", dict(scholar_venue="BioNLP@ACL"), {}),
                ("2690.00003", {}, {}),
                ("2690.00004", {}, {}),
                ("2690.00005", {}, dict(manual_tag="related")),
                ("2690.00006", dict(journal_ref="ICML 2019 (PMLR 97:2424-2433)"), dict(trashed_at=datetime.utcnow())),
                ("2690.00007", dict(source="web"), {})]  # a blog post: listed with the preprints
        ids = []
        for i, (aid, paper_kw, pp_kw) in enumerate(rows):
            p = Paper(arxiv_id=aid, title=f"Venue paper {aid}", **{"source": "arxiv", **paper_kw})
            db.session.add(p)
            db.session.flush()
            ids.append(p.id)
            db.session.add(ProjectPaper(project_id=project.id, paper_id=p.id,
                                        added_at=datetime.utcnow() - timedelta(days=i), **pp_kw))
        db.session.commit()
        pid = project.id
    yield pid
    with app.app_context():
        ProjectPaper.query.filter_by(project_id=pid).delete()
        Paper.query.filter(Paper.id.in_(ids)).delete()
        Project.query.filter_by(id=pid).delete()
        db.session.commit()


@pytest.fixture
def c(client):
    with client.session_transaction() as sess:
        sess["logged_in"] = True
    return client


def _cards(html):
    return sorted(re.findall(r'id="paper-card-(2690-\d{5})-\d+"', html))


def test_switch_filters_every_tab_and_counts_the_open_one(c, mixed_project):
    html = c.get("/projects/venue-proj").get_data(as_text=True)
    assert 'id="venue-switch"' in html
    assert len(_cards(html)) == 7
    assert 'data-venue="Blog post" data-venue-kind="web"' in html
    # counts per tab: New 5 (2 peer incl. the workshop, 2 preprints, a blog post), Collection 1 preprint, Trash 1 peer
    assert re.search(r'Peer-reviewed<span class="venue-switch-n" data-sec="new">2</span>'
                     r'<span class="venue-switch-n" data-sec="col">0</span><span class="venue-switch-n" data-sec="trash">1</span>', html)
    assert 'data-venue="Workshop · BioNLP@ACL" data-venue-kind="workshop"' in html

    peer = c.get("/projects/venue-proj/papers?venue=peer", headers={"HX-Request": "true"}).get_data(as_text=True)
    assert _cards(peer) == ["2690-00001", "2690-00002", "2690-00006"]
    assert "No peer-reviewed papers in Collection" in peer
    assert '<span id="new-count" class="paper-tab-count" hx-swap-oob="true">5</span>' in peer  # tab counts stay totals

    pre = c.get("/projects/venue-proj/papers?venue=pre", headers={"HX-Request": "true"}).get_data(as_text=True)
    assert _cards(pre) == ["2690-00003", "2690-00004", "2690-00005", "2690-00007"]
    assert "No preprints in Trash" in pre


def test_the_choice_is_kept_in_a_cookie_for_the_next_page_load(c, mixed_project):
    html = c.get("/projects/venue-proj").get_data(as_text=True)
    assert len(_cards(html)) == 7  # All without a saved choice
    assert "'venue_filter=' + v + '; path=/projects/' + window._paperSlug" in html  # saved per project
    c.set_cookie("venue_filter", "pre")
    html = c.get("/projects/venue-proj").get_data(as_text=True)
    assert _cards(html) == ["2690-00003", "2690-00004", "2690-00005", "2690-00007"]
    assert re.search(r'aria-checked="true"\s+class="focus-ring is-on" onclick="setVenueFilter\(\'pre\'\)"', html)
    c.set_cookie("venue_filter", "nonsense")
    assert len(_cards(c.get("/projects/venue-proj").get_data(as_text=True))) == 7


def test_card_names_where_the_venue_came_from(c, mixed_project):
    html = c.get("/projects/venue-proj").get_data(as_text=True)
    assert "NeurIPS 2026 <span class=\"venue-src\">· from the paper</span>" in html
    assert "Preprint <span class=\"venue-src\">· no venue found yet" in html
    assert "Blog post <span class=\"venue-src\">· added from a web page" in html
    assert venues.PREPRINT_TIP.replace("'", "&#39;") in html  # the caveats on hovering "Preprints"


def test_monthly_refresh_stores_the_scholar_venue_and_clears_a_dropped_one(app, mixed_project):
    from scripts import nightly_crawl
    with app.app_context():
        a = Paper.query.filter_by(arxiv_id="2690.00003").one()
        b = Paper.query.filter_by(arxiv_id="2690.00004").one()
        b.scholar_venue, b.scholar_venue_at = "Old Venue", datetime(2026, 1, 1)
        b.citation_fetched_at = datetime(2026, 1, 1)
        db.session.commit()
        answer = {"arXiv:2690.00003": {"citationCount": 1, "venue": "arXiv.org"},
                  "DOI:10.48550/arXiv.2690.00003": {"citationCount": 2, "venue": "International Conference on Machine Learning",
                                                    "publicationVenue": {"alternate_names": ["ICML"]}},
                  "arXiv:2690.00004": {"citationCount": 0, "venue": ""}}
        with patch.object(nightly_crawl, "get_scholar_records",
                          side_effect=lambda refs, answered=None: {r: answer[r] for r in refs if r in answer}):
            nightly_crawl._refresh_citations()
        assert (a.scholar_venue, a.scholar_venue_short, a.citation_count) == ("International Conference on Machine Learning", "ICML", 2)
        assert a.scholar_venue_at is not None
        assert b.scholar_venue is None  # Scholar answered without one
        assert venues.info(a)["label"] == "ICML"
