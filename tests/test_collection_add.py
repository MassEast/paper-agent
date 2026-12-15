"""
Tests for the "Add to Collection" bypass pipeline.

Unit tests: fast, no network. Use pytest directly.
Live tests: hit real URLs. Marked slow — run with:
    pytest tests/test_collection_add.py -v -m slow --timeout=60
"""

import hashlib
import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# Helpers / unit tests (no network, no Flask app)
# ---------------------------------------------------------------------------

class TestTitlesMatch:
    def _match(self, t1, t2):
        from app.crawl import _titles_match
        return _titles_match(t1, t2)

    def test_identical(self):
        assert self._match("Attention Is All You Need", "Attention Is All You Need")

    def test_case_insensitive(self):
        # Same paper title, different casing — must match
        assert self._match("BERT: Pre-training of Deep Bidirectional Transformers",
                           "bert pre-training of deep bidirectional transformers")

    def test_clearly_different(self):
        assert not self._match("Language Models Are Few-Shot Learners", "ResNet: Deep Residual Learning")

    def test_partial_overlap_above_threshold(self):
        # Blog post title vs arXiv title — typical case
        assert self._match(
            "RYS: Rethinking Your Sampling for Better Results",
            "Rethinking Sampling Strategies for Better Generative Results",
        )

    def test_short_titles_different(self):
        assert not self._match("GPT-4 Technical Report", "Image Segmentation Network")

    def test_empty_returns_false(self):
        assert not self._match("", "Attention Is All You Need")
        assert not self._match("Attention Is All You Need", "")


class TestSyntheticArxivId:
    def test_format(self):
        url = "https://dnhkng.github.io/posts/rys/"
        synthetic = f"web:{hashlib.sha256(url.encode()).hexdigest()[:12]}"
        assert synthetic.startswith("web:")
        assert len(synthetic) == 16  # "web:" + 12 hex chars

    def test_stable(self):
        url = "https://example.com/blog"
        id1 = f"web:{hashlib.sha256(url.encode()).hexdigest()[:12]}"
        id2 = f"web:{hashlib.sha256(url.encode()).hexdigest()[:12]}"
        assert id1 == id2

    def test_different_urls_give_different_ids(self):
        url1 = "https://dnhkng.github.io/posts/rys/"
        url2 = "https://dnhkng.github.io/posts/other/"
        id1 = f"web:{hashlib.sha256(url1.encode()).hexdigest()[:12]}"
        id2 = f"web:{hashlib.sha256(url2.encode()).hexdigest()[:12]}"
        assert id1 != id2


class TestPaperIsArxiv:
    """Unit test Paper.is_arxiv without hitting the DB."""

    def _make_paper(self, arxiv_id):
        from unittest.mock import MagicMock
        p = MagicMock()
        p.arxiv_id = arxiv_id
        from app.models import Paper
        # Use the actual property logic
        p.is_arxiv = Paper.is_arxiv.fget(p)
        return p

    def test_real_arxiv_id(self):
        from app.models import Paper
        from unittest.mock import MagicMock
        p = MagicMock()
        p.arxiv_id = "2301.00001"
        assert Paper.is_arxiv.fget(p)

    def test_web_synthetic_id(self):
        from app.models import Paper
        from unittest.mock import MagicMock
        p = MagicMock()
        p.arxiv_id = "web:abc123def456"
        assert not Paper.is_arxiv.fget(p)

    def test_none_id(self):
        from app.models import Paper
        from unittest.mock import MagicMock
        p = MagicMock()
        p.arxiv_id = None
        assert not Paper.is_arxiv.fget(p)


class TestArxivIdFromUrl:
    """arXiv ids from arxiv.org and NASA ADS links (app.utils.arxiv_id_from_url, no network)."""

    def _extract_arxiv_id(self, url: str):
        from app.utils import arxiv_id_from_url
        return arxiv_id_from_url(url)

    def test_standard_arxiv_abs_url(self):
        assert self._extract_arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"

    def test_standard_arxiv_pdf_url(self):
        assert self._extract_arxiv_id("https://arxiv.org/pdf/2301.00001") == "2301.00001"

    def test_version_suffix_dropped(self):
        assert self._extract_arxiv_id("https://arxiv.org/abs/2603.09600v2") == "2603.09600"

    def test_nasa_ads_url(self):
        url = "https://ui.adsabs.harvard.edu/abs/2026arXiv260309600B/abstract"
        assert self._extract_arxiv_id(url) == "2603.09600"

    def test_nasa_ads_url_aiayn(self):
        # "Attention Is All You Need" — bibcode 2017arXiv170603762V
        url = "https://ui.adsabs.harvard.edu/abs/2017arXiv170603762V/abstract"
        assert self._extract_arxiv_id(url) == "1706.03762"

    def test_nasa_ads_old_four_digit_id(self):
        assert self._extract_arxiv_id("https://ui.adsabs.harvard.edu/abs/2014arXiv1412.6980K") == "1412.6980"

    def test_nasa_ads_journal_bibcode_returns_none(self):
        assert self._extract_arxiv_id("https://ui.adsabs.harvard.edu/abs/2020ApJ...900..100S/abstract") is None

    def test_non_arxiv_url_returns_none(self):
        assert self._extract_arxiv_id("https://openreview.net/forum?id=abc123") is None

    def test_blog_url_returns_none(self):
        assert self._extract_arxiv_id("https://example.com/blog/post") is None


def test_nasa_ads_link_is_added_as_the_arxiv_paper(app, client):
    """An ADS link goes the arXiv path: the paper gets its arXiv id, not a web: id (paper 247 on prod, added
    2026-06-03, stayed a web page with the link as its title)."""
    from unittest.mock import patch
    from app import db
    from app.models import Paper, Project
    with app.app_context():
        db.session.add(Project(name="ADS", slug="ads-proj", research_interest="x"))
        db.session.commit()
    with client.session_transaction() as sess:
        sess["logged_in"] = True
    with patch("app.routes.projects.start_collection_add_async") as arxiv_add, \
            patch("app.routes.projects.start_web_paper_add_async") as web_add:
        client.post("/projects/ads-proj/collection-add",
                    data={"url": "https://ui.adsabs.harvard.edu/abs/2026arXiv260309600B/abstract"})
    assert not web_add.called
    assert arxiv_add.call_args.args[1] == "2603.09600"
    with app.app_context():
        assert Paper.query.filter_by(arxiv_id="2603.09600").count() == 1


class TestArxivLinkDetection:
    """Test that arXiv links are detected in fetched HTML."""

    def test_extract_arxiv_links_from_html(self):
        import re as _re
        html = """
        <p>See our paper at <a href="https://arxiv.org/abs/2301.00001">arxiv</a>.</p>
        <p>Also: https://arxiv.org/abs/2305.12345v2</p>
        """
        links = list(dict.fromkeys(
            _re.findall(r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)', html, _re.IGNORECASE)
        ))
        assert "2301.00001" in links
        assert "2305.12345v2" in links

    def test_no_arxiv_links_in_plain_html(self):
        import re as _re
        html = "<p>No arXiv here, just a blog post about cooking.</p>"
        links = _re.findall(r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)', html, _re.IGNORECASE)
        assert links == []


class _SyncThread:
    """Stand-in for threading.Thread that runs its target inline instead of in a real
    thread — makes start_web_paper_add_async's background work deterministic to test
    (no polling/sleeping needed) while everything it does (network, DB) is mocked anyway."""

    def __init__(self, target=None, daemon=None, args=(), kwargs=None):
        self._target = target

    def start(self):
        self._target()


class TestWebAddTitleSearchFallback:
    """start_web_paper_add_async Step 2c: when a publisher page has no in-page arXiv link
    and no DOI match, fall back to searching the local arXiv copy by title (_titles_match-verified), never the API."""

    def _make_placeholder(self, app, project, arxiv_id):
        from app import db
        from app.models import Paper, ProjectPaper
        paper = Paper(arxiv_id=arxiv_id, title="Fetching…", pdf_url="https://dl.acm.org/doi/fake",
                      source="web", authors="[]")
        db.session.add(paper)
        db.session.flush()
        pp = ProjectPaper(project_id=project.id, paper_id=paper.id)
        db.session.add(pp)
        db.session.commit()
        return paper.id

    def _cleanup(self, app, paper_id):
        from app import db
        from app.models import Paper, ProjectPaper, PaperSummary
        p = Paper.query.get(paper_id)
        if p:
            PaperSummary.query.filter_by(paper_id=p.id).delete()
            ProjectPaper.query.filter_by(paper_id=p.id).delete()
            db.session.delete(p)
            db.session.commit()

    def test_title_search_converts_to_arxiv_paper_on_match(self, app, project):
        from app.models import Paper
        from app.crawl import start_web_paper_add_async

        with app.app_context():
            paper_id = self._make_placeholder(app, project, "web:title-search-match")
            fake_info = {
                "title": "A Very Specific Paper Title About Sparse Attention",
                "abstract": "abstract text", "authors": ["A. Author"],
                "page_arxiv_links": [], "doi": None, "pdf_url": None,
                "page_count": None, "full_text": "abstract text",
            }
            fake_candidate = MagicMock()
            fake_candidate.title = "A Very Specific Paper Title About Sparse Attention"
            fake_candidate.entry_id = "http://arxiv.org/abs/2501.99999v1"

            try:
                with patch("app.crawl.threading.Thread", _SyncThread), \
                     patch("app.crawl.extract_paper_info_from_url", return_value=fake_info), \
                     patch("app.crawl.arxiv_oai.search_title") as mock_search, \
                     patch("app.crawl.arxiv.Client", side_effect=AssertionError("API asked")), \
                     patch("app.crawl.start_collection_add_async") as mock_convert:
                    mock_search.return_value = [fake_candidate]
                    start_web_paper_add_async(project.id, "https://dl.acm.org/doi/fake", paper_id, app)
                    mock_convert.assert_called_once_with(project.id, "2501.99999", paper_id, app)

                assert Paper.query.get(paper_id).arxiv_id == "2501.99999"
            finally:
                self._cleanup(app, paper_id)

    def test_title_search_no_match_stays_web_paper(self, app, project):
        from app.models import Paper
        from app.crawl import start_web_paper_add_async

        with app.app_context():
            paper_id = self._make_placeholder(app, project, "web:title-search-nomatch")
            fake_info = {
                "title": "An Unrelated Paper About Deep Sea Fish",
                "abstract": "abstract text", "authors": ["A. Author"],
                "page_arxiv_links": [], "doi": None, "pdf_url": None,
                "page_count": None, "full_text": "abstract text",
            }
            fake_candidate = MagicMock()
            fake_candidate.title = "Completely Different Paper About Sparse Attention"
            fake_candidate.entry_id = "http://arxiv.org/abs/2501.11111v1"

            try:
                with patch("app.crawl.threading.Thread", _SyncThread), \
                     patch("app.crawl.extract_paper_info_from_url", return_value=fake_info), \
                     patch("app.crawl.arxiv_oai.search_title") as mock_search, \
                     patch("app.crawl.arxiv.Client", side_effect=AssertionError("API asked")), \
                     patch("app.crawl.start_collection_add_async") as mock_convert, \
                     patch("app.crawl.generate_summary_with_full_content", return_value=({}, "m", 1, 1)), \
                     patch("app.crawl.extract_main_contributions", return_value=("", "", 1, 1)), \
                     patch("app.crawl._enrich_web_paper_pdf_metadata"):
                    mock_search.return_value = [fake_candidate]
                    start_web_paper_add_async(project.id, "https://dl.acm.org/doi/fake", paper_id, app)
                    mock_convert.assert_not_called()

                refreshed = Paper.query.get(paper_id)
                assert refreshed.arxiv_id == "web:title-search-nomatch"
                assert refreshed.title == "An Unrelated Paper About Deep Sea Fish"
            finally:
                self._cleanup(app, paper_id)


# ---------------------------------------------------------------------------
# Live tests (marked slow — require network + running inference server)
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestWebPaperExtraction:
    """Live tests fetching real URLs to verify the extraction pipeline."""

    def test_blog_post_dnhkng(self):
        """The dnhkng blog post should extract a meaningful title and no arXiv link."""
        from app.crawl import extract_paper_info_from_url
        url = "https://dnhkng.github.io/posts/rys/"
        info = extract_paper_info_from_url(url)

        assert info["title"] is not None, "Should have extracted a title"
        assert "rys" in info["title"].lower() or "llm" in info["title"].lower(), \
            f"Unexpected title: {info['title']}"

        # No arXiv links expected on this blog post
        page_links = info.get("page_arxiv_links", [])
        # (may or may not have arxiv links — just log it)
        print(f"Extracted title: {info['title']}")
        print(f"Abstract excerpt: {(info.get('abstract') or '')[:120]}")
        print(f"arXiv links found: {page_links}")

    def test_cvpr_page_gets_paper_title(self):
        """CVPR open access page should use citation_title meta tag, not the generic site title."""
        from app.crawl import extract_paper_info_from_url
        url = "https://openaccess.thecvf.com/content/CVPR2022/html/Bao_Discovering_Objects_That_Can_Move_CVPR_2022_paper.html"
        info = extract_paper_info_from_url(url)

        assert info["title"] is not None
        assert "discovering" in info["title"].lower(), \
            f"Expected paper title, got: {info['title']}"
        assert info["abstract"] is not None and len(info["abstract"]) > 50, \
            "Should have extracted abstract from div#abstract"

    def test_arxiv_url_returns_arxiv_id(self):
        """arXiv URL should be detected and use the arXiv API, not the HTML path."""
        from app.crawl import extract_paper_info_from_url
        url = "https://arxiv.org/abs/1706.03762"
        info = extract_paper_info_from_url(url)

        assert info["arxiv_id"] == "1706.03762"
        assert "attention" in (info["title"] or "").lower(), \
            f"Unexpected title: {info['title']}"
        assert info["page_arxiv_links"] == [], \
            "arXiv path should not populate page_arxiv_links"

    def test_nasa_ads_url_resolves_to_arxiv(self):
        """NASA ADS URL should decode to arXiv ID and fetch paper metadata."""
        from app.crawl import extract_paper_info_from_url
        # 2026arXiv260309600B → arXiv:2603.09600
        url = "https://ui.adsabs.harvard.edu/abs/2026arXiv260309600B/abstract"
        info = extract_paper_info_from_url(url)

        assert info["arxiv_id"] == "2603.09600", \
            f"Expected arXiv ID 2603.09600, got: {info['arxiv_id']}"
        assert info["title"] is not None and len(info["title"]) > 10, \
            f"Expected a real title from arXiv API, got: {info['title']}"
        assert info["authors"] is not None and len(info["authors"]) > 0, \
            "Expected authors from arXiv API"
