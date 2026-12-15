#!/usr/bin/env python3
"""
Nightly crawl entrypoint for CronJob.
Loops through all projects and crawls for new papers.
Uses project.saved_keywords if set, otherwise generates keywords fresh via LLM.
"""

import json
import logging
import os
import re
import time
import sys
from datetime import timedelta, datetime, timezone
from logging.handlers import RotatingFileHandler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env for local dev (no-op if python-dotenv not installed or .env absent)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app import create_app, db
from app.models import CrawlLog, Project, Paper, ProjectPaper
from app.utils import nightly_marker
from app import arxiv_oai
from app.crawl import run_crawl, refresh_from_full_text, send_carry_notification, _search_warning, backfill_missing_paper_metadata, get_scholar_records, apply_scholar_venue, _arxiv_doi_ref, send_notification
from app.utils import base_arxiv_id
from app import activity, weekly

_log = logging.getLogger(__name__)


def _setup_crawl_log():
    logs_dir = os.environ.get("LOGS_DIR", "/data/logs")
    os.makedirs(logs_dir, exist_ok=True)
    handler = RotatingFileHandler(
        f"{logs_dir}/crawl.log", maxBytes=10 * 1024 * 1024, backupCount=10
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]"
    ))
    logging.getLogger().addHandler(handler)
    # Suppress noisy third-party library logs
    for noisy in ("arxiv", "httpx", "httpcore", "urllib3", "werkzeug"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _citation_refs(paper) -> list[str]:
    """How Semantic Scholar may know a paper. An arXiv paper also by its arXiv DOI: Semantic Scholar sometimes keeps
    the citations on that second record (split_scholar_records), so both are asked and the larger count kept."""
    if paper.is_arxiv:
        return [f"arXiv:{base_arxiv_id(paper.arxiv_id)}", _arxiv_doi_ref(paper.arxiv_id)]
    if paper.doi:
        return [f"DOI:{paper.doi}"]
    return [paper.semantic_scholar_id] if paper.semantic_scholar_id else []


def _refresh_citations():
    """Update citation counts, older than 30 days, of every paper in New Papers or Collection of any project (not
    only Collection since 2026-11-27: the lists sort by citations), in /paper/batch requests. The same request
    brings Semantic Scholar's venue (app/venues.py, since 2026-12-08), so a preprint published later moves to
    Peer-reviewed within a month; papers never asked for it yet are taken too."""
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)
    live_ids = {row[0] for row in db.session.query(ProjectPaper.paper_id).filter(
        ProjectPaper.trashed_at.is_(None)).distinct().all()}
    papers = [p for p in Paper.query.filter(
        Paper.id.in_(live_ids),
        db.or_(Paper.citation_fetched_at.is_(None), Paper.citation_fetched_at < cutoff,
               Paper.scholar_venue_at.is_(None)),
    ).all() if _citation_refs(p)]
    _log.info("[nightly] citation refresh: %d paper(s) due (stale > 30 days or venue never asked)", len(papers))
    answered: set = set()
    records = get_scholar_records([ref for p in papers for ref in _citation_refs(p)], answered)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    updated = venues_found = unknown = 0
    for paper in papers:
        items = [records[ref] for ref in _citation_refs(paper) if ref in records]
        if not items:
            if all(ref in answered for ref in _citation_refs(paper)):
                # Semantic Scholar doesn't know the paper: ask again in 30 days, not every run (2607.13359 was
                # asked 4 times a night from at least 2026-12-09 to 12-15). Count and venue stay as they were.
                paper.citation_fetched_at = paper.scholar_venue_at = now
                unknown += 1
            continue
        apply_scholar_venue(paper, items, now)
        venues_found += paper.scholar_venue is not None
        count = max(item.get("citationCount") or 0 for item in items)
        if paper.citation_manual and count < paper.citation_count:
            _log.info("[nightly] citation refresh: keeping manual override for %s (%d > %d from Scholar)",
                      paper.arxiv_id, paper.citation_count, count)
        else:
            paper.citation_count = count
            paper.citation_manual = False
        paper.citation_fetched_at = now
        updated += 1
    db.session.commit()
    _log.info("[nightly] citation refresh: %d/%d updated, %d with a venue on Semantic Scholar, %d unknown to it "
              "(asked again in 30 days)", updated, len(papers), venues_found, unknown)
    return updated


def _notify_failure(project, message):
    """Log + email the project's notification addresses about a failed nightly crawl."""
    _log.error("[nightly] ✗ FAILED: %s — %s", project.name, message)
    if not weekly.addresses(project, "nightly"):
        return
    server_url = os.environ.get("SERVER_URL", "http://localhost:5001")
    project_url = f"{server_url}/projects/{project.slug}"
    send_notification(
        subject=f"[{project.name}] Nightly crawl failed",
        message="",
        project_emails=weekly.addresses(project, "nightly"),
        content_html=(
            f'<p style="margin:0 0 10px 0;">The nightly crawl for project '
            f'<strong>{project.name}</strong> failed:</p>'
            f'<p style="margin:0 0 10px 0; font-family:monospace; font-size:0.85em;">'
            f'{message or "unknown error"}</p>'
            f'<p style="margin:0;"><a href="{project_url}" '
            f'style="color:#7c3aed;">{project_url}</a></p>'
        ),
    )


def _notify_search_failed(project, tries):
    """arXiv never answered tonight and nothing else was found: say so plainly, not "crawl failed".
    Nothing is lost yet — each night searches the last CRAWL_DAYS_BACK days again."""
    _log.error("[nightly] ✗ arXiv did not answer for %s after %d tries", project.name, tries)
    if not weekly.addresses(project, "nightly"):
        return
    days_back = int(os.environ.get("CRAWL_DAYS_BACK", "5"))
    project_url = f"{os.environ.get('SERVER_URL', 'http://localhost:5001')}/projects/{project.slug}"
    send_notification(
        subject=f"[{project.name}] arXiv search could not run tonight",
        message="",
        project_emails=weekly.addresses(project, "nightly"),
        content_html=(
            f'<p style="margin:0 0 10px 0;">arXiv did not answer the search for <strong>{project.name}</strong> '
            f'tonight (rate limited or unavailable, {tries} tries), and Semantic Scholar recommended nothing new.</p>'
            f'<p style="margin:0 0 10px 0;">Nothing is lost yet: each night searches the last {days_back} days, '
            f'so the next nights cover these days again. If this email comes several nights in a row, '
            f'something needs a look.</p>'
            f'<p style="margin:0;"><a href="{project_url}" style="color:#7c3aed;">{project_url}</a></p>'
        ),
    )


def _inactivity_email(project, idle: int, off_on: datetime | None, turned_off: bool) -> bool:
    project_url = f"{os.environ.get('SERVER_URL', 'http://localhost:5001')}/projects/{project.slug}"
    link = f'<a href="{project_url}" style="color:#7c3aed;">{project_url}</a>'
    p = '<p style="margin:0 0 10px 0;">'
    if turned_off:
        subject = f"[{project.name}] Nightly crawl turned off"
        body = (f'{p}Nobody has used the project <strong>{project.name}</strong> for {idle} days, so its nightly '
                f'crawl is now turned off, as announced in the last two emails.</p>'
                f'{p}To turn it back on: open the project, Settings, Nightly crawl.</p>'
                f'<p style="margin:0;">{link}</p>')
    else:
        subject = f"IMPORTANT [{project.name}] Do you still need the nightly crawl?"
        body = (f'{p}Nobody has used the project <strong>{project.name}</strong> for {idle} days (opening it, '
                f'reading or sorting papers, notes, anything), but its nightly crawl still runs every night.</p>'
                f'{p}<strong>If you still want it, just open the project once:</strong> {link}</p>'
                f'{p}If nobody uses it, the nightly crawl turns off by itself on '
                f'<strong>{off_on.strftime("%B")} {off_on.day}, {off_on.year}</strong>. You can turn it back '
                f'on any time in the project\'s Settings. No longer needed? Turn it off there now.</p>')
    return send_notification(subject=subject, message="", project_emails=project.notification_emails,  # everyone, whatever their email setting
                             content_html=body, important=not turned_off)


def _check_inactivity(project, now: datetime | None = None) -> bool:
    """Nobody used the project for 30 or 60 days: ask by email whether the nightly crawl is still needed; after
    90 days (and both emails) turn it off. Returns False when the crawl was turned off (skip it tonight)."""
    now = now or datetime.utcnow()
    idle = activity.days_idle(project, now)
    sent = project.inactivity_reminders or 0
    off_on = (project.last_activity_at or now) + timedelta(days=activity.OFF_DAYS)
    if idle >= activity.OFF_DAYS and sent >= len(activity.REMIND_DAYS):
        project.crawl_hour = None
        db.session.commit()
        _log.warning("[inactive] %s: nobody used it for %d days, nightly crawl turned off", project.name, idle)
        _inactivity_email(project, idle, None, turned_off=True)
        return False
    due = sum(idle >= d for d in activity.REMIND_DAYS)
    if due > sent:
        ok = _inactivity_email(project, idle, off_on, turned_off=False)
        project.inactivity_reminders = due
        db.session.commit()
        _log.warning("[inactive] %s: nobody used it for %d days, reminder %d/%d %s", project.name, idle, due,
                     len(activity.REMIND_DAYS), "sent" if ok else "NOT sent (no address or send failed)")
    return True


def _log_arxiv_outcome(project, answered: bool, tries: int):
    """One machine-readable line per project and night: did arXiv's search answer, after how many tries.
    scripts/arxiv_misses.py counts these to decide whether the search API is still good enough."""
    _log.info("[arxiv-outcome] answered=%s tries=%d project_id=%d name=%s",
              "yes" if answered else "no", tries, project.id, project.name)


def _scheduled_time() -> datetime:
    """UTC time this run was scheduled for, not the time it happens to start at.

    With concurrencyPolicy Forbid a run that overlaps the previous one starts late (02:00 job began at
    02:27 on 2026-10-07); past the next full hour, wall-clock would pick the wrong projects. CronJob
    pods are named <job>-<scheduled minutes since epoch>-<suffix>; manual/local runs fall back to now.
    """
    m = re.search(r"-(\d{8,})-[a-z0-9]+$", os.environ.get("HOSTNAME", ""))
    if m:
        return datetime.fromtimestamp(int(m.group(1)) * 60, timezone.utc)
    return datetime.now(timezone.utc)


def _scheduled_hour() -> int:
    return _scheduled_time().hour


def _projects_for_run(all_projects, scheduled: datetime) -> tuple[list, list]:
    """Projects for this run: those scheduled for its hour, plus catch-ups, i.e. projects whose hour already
    passed today without a nightly crawl. With concurrencyPolicy Forbid, a run still going when the next
    hour comes means that hour's run never starts (the controller only starts the latest missed schedule):
    on 2026-10-16 the 02:00 run lasted until 04:05 and the 03:00 projects were not crawled at all.
    Returns (projects, caught_up), earliest hour first."""
    day_start = scheduled.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    crawled_today = {pid for (pid,) in db.session.query(CrawlLog.project_id).filter(
        CrawlLog.triggered_by == "cron", CrawlLog.started_at >= day_start)}
    caught_up = [p for p in all_projects
                 if p.crawl_hour is not None and p.crawl_hour < scheduled.hour and p.id not in crawled_today]
    due = [p for p in all_projects if p.crawl_hour == scheduled.hour]
    return sorted(caught_up, key=lambda p: p.crawl_hour) + due, caught_up


def nightly_crawl():
    with nightly_marker():  # the web app leaves this run most of the LLM quota and Semantic Scholar rate meanwhile
        _nightly_crawl()


def _check_arxiv_lag():
    """If arXiv's OAI feed is days behind, the copy misses those papers and crawls can't find them: log an ERROR
    every run and email ADMIN_EMAIL once a day (app/arxiv_oai.py, LAG_ALERT_WEEKDAYS)."""
    today = datetime.now(timezone.utc).date()
    missing = arxiv_oai.announcement_days_missing(today)
    if missing is None or missing < arxiv_oai.LAG_ALERT_WEEKDAYS:
        return
    newest = arxiv_oai.state()["newest_datestamp"]
    days_back = int(os.environ.get("CRAWL_DAYS_BACK", "5"))
    _log.error("[nightly] arXiv copy: newest record is from %s, %d announcement day(s) missing", newest, missing)
    admin = os.environ.get("ADMIN_EMAIL", "").strip()
    if not admin:
        _log.warning("[nightly] arXiv copy: ADMIN_EMAIL not set, no alert email")
        return
    if not arxiv_oai.lag_alert_due(today):
        return
    send_notification(
        subject=f"[Paper Agent] arXiv's feed is {missing} announcement days behind",
        message="",
        project_emails=admin,
        important=True,
        content_html=(
            f'<p style="margin:0 0 10px 0;">The newest record in the local arXiv copy is from <b>{newest}</b>: '
            f"arXiv's OAI-PMH feed has listed nothing for {missing} announcement day(s) since. Papers arXiv "
            f"announced since then are not in the copy, so the nightly crawls don't find them.</p>"
            f'<p style="margin:0 0 10px 0;">Crawls search {days_back} days back, and each night\'s first harvest '
            f"goes back {arxiv_oai.HARVEST_REPEAT_DAYS} days, so papers the feed lists late are still found if it "
            f"catches up within a few days. Papers submitted before "
            f"{(today - timedelta(days=days_back)).isoformat()} are already out of the crawl window.</p>"
            f'<p style="margin:0;">Check whether arXiv is on its holiday schedule; otherwise run '
            f"<code>scripts/arxiv_harvest.py --since {newest}</code> once the feed has them. This email comes at "
            f"most once a day.</p>"
        ),
    )


def _nightly_crawl():
    _setup_crawl_log()
    app = create_app()
    scheduled = _scheduled_time()
    current_hour = scheduled.hour

    with app.app_context():
        all_projects = Project.query.filter_by(trashed_at=None).all()

        hour_override = os.environ.get("CRAWL_HOUR_OVERRIDE", "").strip().lower()
        if hour_override == "all":
            projects = [p for p in all_projects if p.crawl_hour is not None]
            _log.info("[nightly] CRAWL_HOUR_OVERRIDE=all — crawling all %d enabled project(s)", len(projects))
        else:
            projects, caught_up = _projects_for_run(all_projects, scheduled)
            _log.info("[nightly] Hour %02d:00 UTC — %d/%d project(s) scheduled now", current_hour,
                      len(projects) - len(caught_up), len(all_projects))
            for p in caught_up:
                _log.warning("[nightly] catching up %s (scheduled for %02d:00 UTC, no nightly crawl yet today)",
                             p.name, p.crawl_hour)

        # The local arXiv copy (app/arxiv_oai.py): what arXiv changed since the last harvest, once for all projects
        try:
            n = arxiv_oai.harvest_new(progress=_log.info, force=True)
            _log.info("[nightly] arXiv copy: %s", f"{n:,} records harvested" if n is not None else
                      "another harvest is running, using the copy as it is")
        except Exception as e:  # the crawls then search the copy as it is (each searches 5 days back)
            _log.error("[nightly] arXiv copy: harvest failed: %s", e)
        _check_arxiv_lag()

        retry_queue: list = []
        for idx, project in enumerate(projects, 1):
            keywords_override = project.saved_keywords_list if project.saved_keywords else None
            _log.info("[nightly] ── project %d/%d: %s ──────────────────────", idx, len(projects), project.name)
            if not _check_inactivity(project):
                continue
            if keywords_override:
                _log.info("[nightly] using saved keywords (%d): %s", len(keywords_override), keywords_override)
            else:
                _log.info("[nightly] no saved keywords — will generate via LLM")

            # Skip and notify if the project has no research interest and no keywords —
            # run_crawl would raise ValueError, and generating keywords without any input is meaningless.
            if not project.research_interest and not keywords_override:
                _log.warning("[nightly] SKIP %s — no research interest and no keywords", project.name)
                if weekly.addresses(project, "nightly"):
                    server_url = os.environ.get("SERVER_URL", "http://localhost:5001")
                    project_url = f"{server_url}/projects/{project.slug}"
                    send_notification(
                        subject=f"[{project.name}] Nightly crawl skipped — setup required",
                        message="",
                        project_emails=weekly.addresses(project, "nightly"),
                        content_html=(
                            f'<p style="margin:0 0 10px 0;">The nightly crawl for project '
                            f'<strong>{project.name}</strong> was skipped because no research interest '
                            f'and no search keywords are set.</p>'
                            f'<p style="margin:0 0 10px 0;">Please visit your project to complete setup:</p>'
                            f'<p style="margin:0;"><a href="{project_url}" '
                            f'style="color:#7c3aed;">{project_url}</a></p>'
                        ),
                    )
                continue

            days_back = int(os.environ.get("CRAWL_DAYS_BACK", "5"))
            today_utc = datetime.now(timezone.utc).date()
            date_from = today_utc - timedelta(days=days_back)
            date_to = today_utc

            crawl_log = run_crawl(
                project.id,
                date_from,
                date_to,
                triggered_by="cron",
                keywords_override=keywords_override,
                defer_notification=True,  # if keywords fail, the retry pass sends one combined email
                use_biorxiv=bool(project.use_biorxiv),
            )
            failed_kws = getattr(crawl_log, "failed_keywords", None)
            if failed_kws:
                # arXiv throttled/unavailable — retry those keywords once after the other projects are done
                _log.error("[nightly] ⚠ arXiv failed for %d keyword(s) in %s: %s — will retry at end of run",
                           len(failed_kws), project.name, failed_kws)
                retry_queue.append((project, failed_kws, date_from, date_to, getattr(crawl_log, "notify_carry", None)))
            elif crawl_log and crawl_log.status == "error":
                _notify_failure(project, crawl_log.error_message)
            else:
                _log_arxiv_outcome(project, True, 1)
                _log.info("[nightly] ✓ done: %s", project.name)

        # arXiv throttled/unavailable: retry the failed search up to NIGHTLY_RETRY_ROUNDS times, each after
        # NIGHTLY_RETRY_WAIT_S. Rounds before the last defer their email too and add their numbers to the
        # carry, so a project still gets exactly one email per night.
        rounds = int(os.environ.get("NIGHTLY_RETRY_ROUNDS", "2"))
        wait = int(os.environ.get("NIGHTLY_RETRY_WAIT_S", "600"))
        for rnd in range(1, rounds + 1):
            if not retry_queue:
                break
            last = rnd == rounds
            _log.info("[nightly] ── retry %d/%d: arXiv search for %d project(s) in %ds ──", rnd, rounds, len(retry_queue), wait)
            time.sleep(wait)
            still_failing = []
            for project, kws, d_from, d_to, carry in retry_queue:
                # arXiv only: the first pass already screened the recommendations, citing papers and bioRxiv
                retry_log = run_crawl(project.id, d_from, d_to, triggered_by="cron", keywords_override=kws,
                                      use_scholar=False, use_citations=False,
                                      carry=carry, defer_notification=not last)
                failed = getattr(retry_log, "failed_keywords", None)
                if retry_log.status == "error" and not failed:
                    # not an arXiv answer problem (e.g. LLM down) — another round won't help
                    _notify_failure(project, retry_log.error_message)
                elif failed and not last:
                    _log.error("[nightly] ⚠ retry %d/%d still failing: %s — %s", rnd, rounds, project.name, retry_log.error_message)
                    still_failing.append((project, failed, d_from, d_to, getattr(retry_log, "notify_carry", None) or carry))
                elif failed:
                    _log_arxiv_outcome(project, False, rounds + 1)
                    _log.error("[nightly] ✗ retry still failing: %s — %s", project.name, retry_log.error_message)
                    if getattr(retry_log, "notified", False):
                        pass  # the crawl-complete email already carries the arXiv warning
                    elif carry and carry["papers_added"]:
                        send_carry_notification(project.id, carry, d_from, d_to,
                                                _search_warning(failed))
                    else:
                        _notify_search_failed(project, rounds + 1)
                else:
                    _log_arxiv_outcome(project, True, rnd + 1)
                    _log.info("[nightly] ✓ retry done: %s (%d added)", project.name, retry_log.papers_added or 0)
                    if not getattr(retry_log, "notified", False) and carry and carry["papers_added"]:
                        send_carry_notification(project.id, carry, d_from, d_to, None)  # retry found nothing new
            retry_queue = still_failing
        for project, *_ in retry_queue:  # only with NIGHTLY_RETRY_ROUNDS=0: no retry ran
            _log_arxiv_outcome(project, False, 1)

        # Monday: the weekly email to the addresses set to Weekly (app/weekly.py), after the retries so it has
        # all of tonight's papers
        for project in projects:
            try:
                weekly.maybe_send(project)
            except Exception as e:  # one project's email must not stop the backfill for all
                _log.exception("[weekly] %s: failed: %s", project.name, e)

        # New Papers screened without the full text (none could be fetched then): read it now. Rejects go to
        # Trash quietly, no email
        for project in projects:
            _log.info("[nightly] ── full-text re-read: %s ──────────────────────", project.name)
            refresh_from_full_text(project.id)

        _log.info("[nightly] ── backfill: enriching incomplete papers ──────────────────────")
        filled = backfill_missing_paper_metadata()
        _log.info("[nightly] backfill complete: %d paper(s) updated", filled)

        _log.info("[nightly] ── citation refresh: counts older than 30 days ──────────────────────")
        _refresh_citations()


if __name__ == "__main__":
    nightly_crawl()
