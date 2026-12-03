"""How often each address gets crawl emails, and the weekly email (app/weekly.py, 2026-12-03)."""

import json
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from app import crawl, db, members, weekly
from app.models import CrawlLog, Paper, Project, ProjectMember, ProjectPaper

SLUG = "weekly-proj"
MONDAY = datetime(2026, 12, 7, 4, 30)  # a Monday


@pytest.fixture
def team(app):
    """A per-person project with Ann and Ben; three papers the crawl added last week, one Ann collected."""
    with app.app_context():
        project = Project(name="Weekly Proj", slug=SLUG, per_person=True,
                          notification_emails="ann@example.org,ben@example.org", research_interest="slots")
        db.session.add(project)
        db.session.flush()
        ProjectMember.query.filter_by(project_id=project.id).delete()
        members.sync_from_emails(project)
        weekly.sync(project)
        ann = members.by_email(project, "ann@example.org")
        ids = []
        for i in range(3):
            p = Paper(arxiv_id=f"2612.9000{i}", title=f"Weekly Paper {i}", source="arxiv")
            db.session.add(p)
            db.session.flush()
            ids.append(p.id)
            db.session.add(ProjectPaper(project_id=project.id, paper_id=p.id, origin="crawl",
                                        relevance_reason=f"Reason {i}.", added_at=MONDAY - timedelta(days=i + 1)))
        old = Paper(arxiv_id="2611.90009", title="Old Paper", source="arxiv")
        db.session.add(old)
        db.session.flush()
        ids.append(old.id)
        db.session.add(ProjectPaper(project_id=project.id, paper_id=old.id, origin="crawl",
                                    added_at=MONDAY - timedelta(days=10)))
        db.session.flush()
        pp0 = ProjectPaper.query.filter_by(project_id=project.id, paper_id=ids[0]).one()
        pp0.manual_tag = "related"
        members.moved(pp0, ann)
        pp0.moved_at = MONDAY - timedelta(hours=5)
        db.session.add(CrawlLog(project_id=project.id, status="success", triggered_by="cron", papers_found=120,
                                total_tokens=500_000, started_at=MONDAY - timedelta(days=2)))
        db.session.add(CrawlLog(project_id=project.id, status="success", triggered_by="manual", papers_found=40,
                                papers_added=2, started_at=MONDAY - timedelta(days=3),
                                date_from=datetime(2026, 11, 1).date(), date_to=datetime(2026, 11, 30).date()))
        db.session.commit()
        pid = project.id
    yield pid
    with app.app_context():
        for pp in ProjectPaper.query.filter_by(project_id=pid).all():
            for st in pp.member_states:
                db.session.delete(st)
            db.session.delete(pp)
        CrawlLog.query.filter_by(project_id=pid).delete()
        ProjectMember.query.filter_by(project_id=pid).delete()
        Paper.query.filter(Paper.id.in_(ids)).delete()
        Project.query.filter_by(id=pid).delete()
        db.session.commit()


def test_new_addresses_get_weekly_removed_are_forgotten(app, team):
    with app.app_context():
        p = Project.query.get(team)
        assert weekly.prefs(p) == {"ann@example.org": "weekly", "ben@example.org": "weekly"}
        weekly.set_setting(p, "Ann@example.org", "nightly")
        p.notification_emails = "ann@example.org,cat@example.org"
        weekly.sync(p)
        assert json.loads(p.email_prefs) == {"ann@example.org": "nightly", "cat@example.org": "weekly"}
        assert weekly.addresses(p, "nightly") == "ann@example.org"
        with pytest.raises(ValueError):
            weekly.set_setting(p, "ann@example.org", "daily")
        db.session.rollback()


def test_settings_route(app, client, team):
    with client.session_transaction() as sess:
        sess["logged_in"] = True
    r = client.post(f"/projects/{SLUG}/email-settings", data={"email": "ben@example.org", "setting": "off"})
    assert r.status_code == 200 and b"ben@example.org" in r.data
    assert client.post(f"/projects/{SLUG}/email-settings",
                       data={"email": "nobody@example.org", "setting": "off"}).status_code == 400
    with app.app_context():
        assert weekly.setting(Project.query.get(team), "ben@example.org") == "off"
    page = client.get(f"/projects/{SLUG}").data.decode()
    assert 'id="email-settings"' in page and "Weekly" in page
    assert "openDrawer('settings', 'email-settings')" in client.get(f"/projects/{SLUG}?settings=email").data.decode()


def test_nightly_email_only_to_nightly_addresses_with_footer(app, team):
    with app.app_context():
        p = Project.query.get(team)
        with patch.object(crawl, "send_notification", return_value=True) as send:
            assert crawl.notify_crawl_complete(p.name, p.slug, 5, 1, [], project_id=p.id) is True
        send.assert_not_called()  # everyone is on weekly
        weekly.set_setting(p, "ben@example.org", "nightly")
        db.session.commit()
        with patch.object(crawl, "send_notification", return_value=True) as send:
            crawl.notify_crawl_complete(p.name, p.slug, 5, 1, [], project_id=p.id)
        assert [c.kwargs["project_emails"] for c in send.call_args_list] == ["ben@example.org"]
        assert "settings=email" in send.call_args.kwargs["content_html"]
        assert "one summary a week" in send.call_args.kwargs["content_html"]


def test_weekly_email_per_person(app, team):
    with app.app_context():
        p = Project.query.get(team)
        with patch.object(crawl, "send_notification", return_value=True) as send:
            assert weekly.maybe_send(p, MONDAY) is True  # 2 papers still in New Papers: both picks, no LLM call
        bodies = {c.kwargs["project_emails"]: c.kwargs["content_html"] for c in send.call_args_list}
        assert set(bodies) == {"ann@example.org", "ben@example.org"}
        subject = send.call_args.args[0]
        assert "3 new papers" in subject
        ann_body, ben_body = bodies["ann@example.org"], bodies["ben@example.org"]
        assert "Old Paper" not in ann_body  # added before the window
        # Ann collected paper 0 herself: not new for her; Ben still has it in his New Papers (Ann's move)
        assert "Weekly Paper 0" not in ann_body and "Weekly Paper 0" in ben_body
        assert "Picks of the week" in ann_body and "Weekly Paper 2" in ann_body and "Reason 1." in ann_body
        assert "Ann collected 1" in ben_body
        assert "Hi Ann" in ann_body and "?as=" in ann_body
        assert "160" in ann_body  # checked
        assert "a manual crawl (Fri Dec 04 for Nov 01 – Nov 30, 2026: 2 papers)" in ann_body
        assert Project.query.get(team).weekly_sent_at == MONDAY
        # Once a Monday, and not on other days
        with patch.object(crawl, "send_notification") as send:
            assert weekly.maybe_send(p, MONDAY + timedelta(hours=1)) is False
            assert weekly.maybe_send(p, MONDAY + timedelta(days=1)) is False
        send.assert_not_called()


def test_weekly_skips_off_and_nightly_and_empty_weeks(app, team):
    with app.app_context():
        p = Project.query.get(team)
        weekly.set_setting(p, "ann@example.org", "off")
        weekly.set_setting(p, "ben@example.org", "nightly")
        db.session.commit()
        assert not weekly.due(p, MONDAY)
        weekly.set_setting(p, "ben@example.org", "weekly")
        p.weekly_sent_at = MONDAY - timedelta(hours=1)  # nothing added since
        db.session.commit()
        with patch.object(crawl, "send_notification") as send:
            assert weekly.send(p, MONDAY) is False
        send.assert_not_called()


def test_migration_keeps_existing_addresses_nightly(app):
    """Projects from before the setting (email_prefs NULL) get nightly for their addresses at startup."""
    from app import create_app
    with app.app_context():
        p = Project(name="Old Proj", slug="old-proj-weekly", notification_emails="a@example.org, B@example.org")
        db.session.add(p)
        db.session.commit()
        db.session.execute(db.text("UPDATE projects SET email_prefs = NULL WHERE slug = 'old-proj-weekly'"))
        db.session.commit()
    create_app()
    with app.app_context():
        p = Project.query.filter_by(slug="old-proj-weekly").one()
        assert weekly.prefs(p) == {"a@example.org": "nightly", "b@example.org": "nightly"}
        ProjectMember.query.filter_by(project_id=p.id).delete()
        db.session.delete(p)
        db.session.commit()


def test_add_and_remove_addresses_in_settings(app, client, team):
    with client.session_transaction() as sess:
        sess["logged_in"] = True
    r = client.post(f"/projects/{SLUG}/email-settings", data={"add": "cat@example.org"})
    assert r.status_code == 200 and b"cat@example.org" in r.data and r.headers["HX-Trigger"] == "crawlSetupChanged"
    assert b"look like an email" in client.post(f"/projects/{SLUG}/email-settings", data={"add": "not an email"}).data
    client.post(f"/projects/{SLUG}/email-settings", data={"add": "CAT@example.org"})  # already there
    client.post(f"/projects/{SLUG}/email-settings", data={"remove": "ann@example.org"})
    with app.app_context():
        p = Project.query.get(team)
        assert p.notification_emails == "ben@example.org,cat@example.org"
        assert weekly.prefs(p) == {"ben@example.org": "weekly", "cat@example.org": "weekly"}
        assert members.by_email(p, "cat@example.org") is not None


def test_three_picks_from_the_llm_and_at_most_four_more(app, team):
    with app.app_context():
        p = Project.query.get(team)
        pps = []
        for i in range(8):
            paper = Paper(arxiv_id=f"2612.9100{i}", title=f"Extra {i}", source="arxiv",
                          figure_url="/figures/x.png" if i == 2 else None)
            db.session.add(paper)
            db.session.flush()
            pp = ProjectPaper(project_id=p.id, paper_id=paper.id, origin="crawl", added_at=MONDAY - timedelta(hours=i + 1))
            db.session.add(pp)
            pps.append(pp)
        db.session.commit()
        with patch("app.llm._llm_json", return_value=({"selected": [3, 3, 1, 2]}, "m", 1, {})) as llm, \
             patch.object(crawl, "figure_data_uri", return_value="data:image/png;base64,FIG") as fig, \
             patch.object(crawl, "send_notification", return_value=True) as send:
            weekly.send(p, MONDAY, to="ann@example.org")
        fig.assert_called_once_with("/figures/x.png", max_width=weekly.FIG_PX)  # only the pick with a figure
        assert "Why relevant" in llm.call_args.args[0][0]["content"]
        body = send.call_args.kwargs["content_html"]
        picks = body[body.index("Picks of the week"):body.index("Still in your New Papers")]
        assert [t for t in ("Extra 0", "Extra 1", "Extra 2") if t in picks] == ["Extra 0", "Extra 1", "Extra 2"]
        assert picks.index("Extra 2") < picks.index("Extra 0")  # best first
        assert picks.count('src="data:image/png;base64,FIG"') == 1
        rest = body[body.index("Still in your New Papers"):]
        assert rest.count("paper=") == weekly.LIST_MAX and "and 3 more" in rest  # 10 new - 3 picks - 4 listed
        for pp in pps:
            db.session.delete(pp)
            db.session.delete(pp.paper)
        db.session.commit()
