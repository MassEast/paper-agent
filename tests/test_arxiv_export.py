"""What the server fetches from arxiv.org goes to export.arxiv.org (app/utils.py, _ArxivExportTransport):
arXiv asks programs to leave the main site to people (arxiv.org/denied.html)."""

import httpx
import pytest

from app import utils


def _client_seeing(seen, **kw):
    """_http_client whose network layer records the requests instead of sending them."""
    def handler(request):
        seen.append((str(request.url), request.headers["Host"]))
        if request.url.path == "/pdf/2401.00001.pdf":  # arXiv redirects the .pdf form
            return httpx.Response(301, headers={"Location": "https://arxiv.org/pdf/2401.00001"})
        return httpx.Response(200, text="ok")
    return utils._http_client(transport=httpx.MockTransport(handler), **kw)


def test_arxiv_requests_go_to_export_redirects_too():
    seen = []
    with _client_seeing(seen, follow_redirects=True) as http:
        http.get("https://arxiv.org/html/2401.00001")
        http.get("https://www.arxiv.org/abs/2401.00001")
        http.get("https://arxiv.org/pdf/2401.00001.pdf")
    assert seen == [("https://export.arxiv.org/html/2401.00001", "export.arxiv.org"),
                    ("https://export.arxiv.org/abs/2401.00001", "export.arxiv.org"),
                    ("https://export.arxiv.org/pdf/2401.00001.pdf", "export.arxiv.org"),
                    ("https://export.arxiv.org/pdf/2401.00001", "export.arxiv.org")]


def test_other_hosts_are_left_alone():
    seen = []
    with _client_seeing(seen) as http:
        for url in ("https://ar5iv.labs.arxiv.org/html/2401.00001", "https://export.arxiv.org/api/query",
                    "https://www.biorxiv.org/content/x", "https://notarxiv.org/abs/1"):
            http.get(url)
    assert [u for u, _ in seen] == ["https://ar5iv.labs.arxiv.org/html/2401.00001", "https://export.arxiv.org/api/query",
                                    "https://www.biorxiv.org/content/x", "https://notarxiv.org/abs/1"]


@pytest.mark.slow
def test_live_full_text_pdf_figure_and_versions_come_from_export(monkeypatch):
    """The real fetches of a crawl, against export.arxiv.org (2604.11791: HTML, PDF and two versions)."""
    from app import crawl, versions

    hosts = []
    real = utils._ArxivExportTransport.handle_request

    def spy(self, request):
        response = real(self, request)
        if "arxiv.org" in request.url.host:
            hosts.append((request.url.host, response.status_code))
        return response
    monkeypatch.setattr(utils._ArxivExportTransport, "handle_request", spy)

    text = utils.fetch_paper_full_text("2604.11791")
    assert text and "Looped" in text and len(text) > 20_000
    pdf = utils.fetch_pdf_text("https://arxiv.org/pdf/2604.11791", arxiv=True)
    assert pdf and "Looped" in pdf
    figure_url, _ = crawl.get_paper_figure("2604.11791")
    assert figure_url
    assert len(versions.history("2604.11791")) >= 2
    assert hosts and {h for h, _ in hosts} == {"export.arxiv.org"}, hosts
    assert all(code == 200 for _, code in hosts), hosts
