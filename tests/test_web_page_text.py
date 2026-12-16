"""
A blog post added by URL (LessWrong, 2026-11-27) puts 1.2 MB of scripts before the post. The page must be read
whole, links must keep their targets (so the code repo is found), and with no text there is no summary rather
than one made up from the title.
"""

import httpx

from app import crawl

URL = "https://www.lesswrong.com/posts/abc/some-post"


def _page(body: str) -> str:
    return ("<html><head><title>Some Post</title>"
            '<meta name="citation_title" content="Some Post: A Lens">'
            f"<script>{'x' * 1_300_000}</script></head><body>{body}</body></html>")


def _extract(monkeypatch, html_text):
    monkeypatch.setattr(crawl, "_is_safe_external_url", lambda url: True)
    real = crawl._http_client
    handler = lambda request: httpx.Response(200, text=html_text)  # noqa: E731
    monkeypatch.setattr(crawl, "_http_client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return crawl.extract_paper_info_from_url(URL)


def test_post_after_long_scripts_is_read_with_link_targets(monkeypatch):
    post = ("<article><p>TL;DR: we filter noisy gradients &amp; read workspaces. We release "
            '<a href="https://github.com/org/repo">code</a> and a '
            '<a href="https://example.org/demo">demo</a>.</p>' + "<p>More text.</p>" * 300 + "</article>")
    info = _extract(monkeypatch, _page(post))
    assert info["title"] == "Some Post: A Lens"
    text = crawl.page_text_for_summary(info)
    assert text.startswith("TL;DR: we filter noisy gradients & read workspaces.")
    assert "code (https://github.com/org/repo)" in text
    assert "xxxx" not in text  # scripts are not text


def test_page_without_text_gives_no_summary_source(monkeypatch):
    info = _extract(monkeypatch, _page("<p>This website requires javascript.</p>"))
    assert info["full_text"]  # a few words
    assert crawl.page_text_for_summary(info) == ""  # too little: no summary at all
    assert crawl.page_text_for_summary({**info, "abstract": "An abstract."}) == "An abstract."


def test_regenerate_on_a_web_paper_reads_its_page_again(client, project):
    from unittest.mock import patch
    from app import db
    from app.models import Paper, ProjectPaper
    from app.routes import papers as routes
    paper = Paper(arxiv_id="web:test123", title="Some Post", source="web", page_url=URL, pdf_url=URL, abstract="")
    db.session.add(paper)
    db.session.commit()
    db.session.add(ProjectPaper(project_id=project.id, paper_id=paper.id))
    db.session.commit()
    with client.session_transaction() as sess:
        sess["logged_in"] = True
    text = "The post. " * 300
    try:
        with patch.object(routes, "extract_paper_info_from_url", return_value={"full_text": text}) as fetch, \
             patch.object(routes, "write_summary") as write, \
             patch.object(routes.resources, "extract_for", return_value=({}, 0)), \
             patch.object(routes.resources, "apply"), \
             patch.object(routes, "generate_relevance_reason", return_value="why"):
            r = client.post("/paper/web:test123/regenerate", data={"project_id": project.id},
                            headers={"HX-Request": "true"})  # runs inline in tests (conftest)
        assert r.status_code == 200 and "Regenerate" in r.get_data(as_text=True)  # button on web cards too
        fetch.assert_called_once_with(URL)
        assert write.call_args.args[1] == text and write.call_args.kwargs["web_page"] is True

        # While it runs: the card shows the step, not the old summary, and a second click starts nothing
        from app.crawl import _enriching
        from app.models import PaperSummary
        db.session.add(PaperSummary(paper_id=paper.id, summary_text="OLD SUMMARY", content_source="web_page"))
        db.session.commit()
        with patch.object(routes, "_start_regenerate") as start:
            r = client.post("/paper/web:test123/regenerate", data={"project_id": project.id},
                            headers={"HX-Request": "true"})
            page = r.get_data(as_text=True)
            assert start.call_count == 1
            assert "Waiting to start" in page and "OLD SUMMARY" not in page and "Regenerating" not in page
            client.post("/paper/web:test123/regenerate", data={"project_id": project.id},
                        headers={"HX-Request": "true"})
            assert start.call_count == 1
        _enriching.pop(paper.id, None)
        PaperSummary.query.filter_by(paper_id=paper.id).delete()
    finally:
        ProjectPaper.query.filter_by(paper_id=paper.id).delete()
        db.session.delete(paper)
        db.session.commit()


SUBSTACK = ("<html><head><title>Plato&#x27;s Key Doesn&#x27;t Need Attention</title>"
            '<meta data-rh="true" property="og:title" content="Plato&#x27;s Key Doesn&#x27;t Need Attention"/>'
            '<meta data-rh="true" property="og:description" content="An RNN swaps facts with transformers."/>'
            '<meta name="author" content="David Noel Ng" />'
            '<script type="application/ld+json">{"@type":"NewsArticle","datePublished":"2026-12-12T14:05:55+00:00",'
            '"author":[{"@type":"Person","name":"David Noel Ng"}]}</script>'
            "</head><body><p>Post text.</p></body></html>")


def test_blog_post_metadata_is_decoded_with_author_date_and_description(monkeypatch):
    """Substack, 2026-12-16: the title showed as "Plato&#x27;s Key", with no authors and no abstract."""
    info = _extract(monkeypatch, SUBSTACK)
    assert info["title"] == "Plato's Key Doesn't Need Attention"
    assert info["authors"] == ["David Noel Ng"]
    assert crawl._page_date(info["published"]).isoformat() == "2026-12-12"
    assert info["description"] == "An RNN swaps facts with transformers."
    assert info["abstract"] is None  # the description alone is no source for a summary
    assert crawl.page_text_for_summary(info) == ""


def test_meta_author_list_and_quotes_inside_content(monkeypatch):
    page = ('<html><head><meta property="og:type" content="article"><meta name="description" content="It&#39;s the \'best\' one">'
            '<meta name="author" content="Ada Lovelace and Alan Turing"></head><body></body></html>')
    info = _extract(monkeypatch, page)
    assert info["description"] == "It's the 'best' one"
    assert info["authors"] == ["Ada Lovelace", "Alan Turing"]


def test_page_link_loses_newsletter_tracking():
    url = ("https://dnhkng.substack.com/p/platos-key?utm_source=post-email-title&publication_id=8147746&post_id=1"
           "&utm_campaign=email-post-title&isFreemail=true&r=7vqzdw&triedRedirect=true&utm_medium=email")
    assert crawl.clean_page_url(url) == "https://dnhkng.substack.com/p/platos-key"
    assert crawl.clean_page_url("https://example.org/view?id=7&r=2&utm_source=x") == "https://example.org/view?id=7&r=2"
    assert crawl.clean_page_url("https://example.org/a") == "https://example.org/a"


def test_a_site_tagline_is_no_description(monkeypatch):
    """Hugging Face's blog: every post's description is the site's tagline, and og:type says "website"."""
    page = ('<html><head><meta property="og:type" content="website">'
            '<meta name="description" content="We are on a journey to advance AI."></head><body></body></html>')
    assert _extract(monkeypatch, page)["description"] is None
