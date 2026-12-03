"""How often each notification address gets crawl emails, and the weekly email.

Every address in Project.notification_emails has a setting in Project.email_prefs (JSON {address: setting}):
- "nightly": an email on every night the crawl added papers (and the crawl-failed emails), as before.
- "weekly": one email a week (Monday, after the project's nightly crawl) about the papers the crawls added since
  the last one, for this person: what is still in their New Papers.
- "off": no crawl emails.
Notify emails (someone sends one paper) and the "do you still need the nightly crawl?" emails always go out.
Addresses from before this setting existed got "nightly" (the migration in create_app); new ones get "weekly".
"""
import html
import json
import logging
import os
from datetime import datetime, timedelta

from app import db
from app.models import CrawlLog, ProjectPaper

_log = logging.getLogger(__name__)

SETTINGS = ("nightly", "weekly", "off")
DEFAULT = "weekly"
WEEKDAY = 0  # Monday
PICKS = 3  # picks of the week
LIST_MAX = 4  # further papers listed under them; the rest are on the project page
# The picks are chosen among the newest this many papers still in New Papers: over all 321 of a week (LLM Anatomy,
# 2026-12) one LLM call took 76k tokens and 5 minutes
PICK_FROM = 60
FIG_PX = 1000  # a pick's Figure 1 is scaled to this width and shown across the box under the text


def _addresses(project) -> list:
    return [e.strip() for e in (project.notification_emails or "").split(",") if e.strip()]


def prefs(project) -> dict:
    """{address (lower case): setting} for every current address."""
    stored = {k.lower(): v for k, v in json.loads(project.email_prefs or "{}").items()}
    return {e.lower(): stored.get(e.lower(), DEFAULT) for e in _addresses(project)}


def setting(project, email: str) -> str:
    return prefs(project).get(email.strip().lower(), DEFAULT)


def set_setting(project, email: str, value: str) -> None:
    """Caller commits."""
    if value not in SETTINGS:
        raise ValueError(f"unknown email setting {value!r}")
    p = prefs(project)
    p[email.strip().lower()] = value
    project.email_prefs = json.dumps(p)


def sync(project) -> None:
    """After the address list changed: new addresses get the default, removed ones are forgotten. Caller commits."""
    project.email_prefs = json.dumps(prefs(project))


def addresses(project, value: str):
    """The addresses with this setting, comma-separated as send_notification takes them, or None."""
    p = prefs(project)
    picked = [e for e in _addresses(project) if p[e.lower()] == value]
    return ",".join(picked) or None


# ── The weekly email ────────────────────────────────────────────────────────────────────────────────────

def due(project, now: datetime) -> bool:
    return (now.weekday() == WEEKDAY and addresses(project, "weekly") is not None
            and (project.weekly_sent_at is None or project.weekly_sent_at.date() < now.date()))


def maybe_send(project, now: datetime | None = None) -> bool:
    """The nightly script calls this for every project it crawled. Returns True if it sent."""
    now = now or datetime.utcnow()
    if not due(project, now):
        return False
    sent = send(project, now)
    project.weekly_sent_at = now
    db.session.commit()
    return sent


def _window_start(project, now: datetime) -> datetime:
    return project.weekly_sent_at or (now - timedelta(days=7))


def send(project, now: datetime, to: str | None = None, subject_prefix: str = "") -> bool:
    """Send the weekly email to every weekly address (or only to `to`, for tests). Nothing added since the last
    one: nothing is sent."""
    from app import members
    from app.crawl import _personal_links, figure_data_uri, send_notification
    from app.usage import counted

    since = _window_start(project, now)
    added = (ProjectPaper.query.filter(ProjectPaper.project_id == project.id, ProjectPaper.origin == "crawl",
                                       ProjectPaper.added_at >= since, ProjectPaper.added_at < now)
             .order_by(ProjectPaper.added_at.desc()).all())
    recipients = [to] if to else [e for e in _addresses(project) if setting(project, e) == "weekly"]
    if not added or not recipients:
        _log.info("[weekly] %s: nothing to send (%d added, %d weekly address(es))", project.name, len(added),
                  len(recipients))
        return False

    logs = CrawlLog.query.filter(CrawlLog.project_id == project.id, CrawlLog.started_at >= since,
                                 CrawlLog.started_at < now).all()
    with counted(project.id, "crawl"):
        picks = _picks(project, [pp for pp in added if members.shared_section(pp) == "new"][:PICK_FROM])
    server_url = os.environ.get("SERVER_URL", "http://localhost:5001")
    dashboard_url = f"{server_url}/projects/{project.slug}"
    subject = (f"{subject_prefix}✨ {project.name}: your week, {len(added)} new paper{'s' if len(added) != 1 else ''}"
               f" ({since:%b %d} – {now:%b %d})")
    # Figure 1 of each pick, small on the right (read once for all recipients)
    figs = {pp.id: figure_data_uri(pp.paper.figure_url, max_width=FIG_PX) for pp in picks if pp.paper.figure_url}
    sent = True
    for email in recipients:
        member = members.by_email(project, email) if project.per_person else None
        body = _body(project, added, logs, picks, figs, member, since, now, dashboard_url)
        if member is not None:
            body = _personal_links(body, dashboard_url, member.id)
        sent &= bool(send_notification(subject, "", project_emails=email, content_html=body))
    _log.info("[weekly] %s: sent to %d address(es), %d papers", project.name, len(recipients), len(added))
    return sent


def _picks(project, candidates: list) -> list:
    """The PICKS project papers most worth reading, best first (one LLM call, prompts.WEEKLY_PICKS)."""
    from app import prompts
    from app.llm import _llm_json
    if len(candidates) <= PICKS:
        return candidates
    items = "\n\n".join(f"{i + 1}. {pp.paper.title}\n   Why relevant: {pp.relevance_reason or '(none)'}\n   "
                         f"{(pp.paper.abstract or '')[:200]}" for i, pp in enumerate(candidates))
    result, *_ = _llm_json([{"role": "user", "content": prompts.WEEKLY_PICKS.format(
        n=PICKS, research_interest=project.research_interest or "(not specified)", papers=items)}],
        temperature=0.1, max_tokens=4096)
    picked = [candidates[int(n) - 1] for n in result["selected"] if 1 <= int(n) <= len(candidates)]
    picked = list(dict.fromkeys(picked))[:PICKS]
    _log.info("[weekly] %s: picks %s", project.name, [pp.paper.title for pp in picked])
    return picked


def _still_new(pp, member) -> bool:
    from app import members
    return members.section_for(pp, member) == "new"


def _body(project, added, logs, picks, figs, member, since, now, dashboard_url) -> str:
    from app.crawl import _email_card_url, _email_usage_text
    from app import members

    esc = html.escape
    new = [pp for pp in added if _still_new(pp, member)]
    collected = [pp for pp in added if members.shared_section(pp) == "col"]
    checked = sum(l.papers_found or 0 for l in logs)
    failed = sum(1 for l in logs if l.status == "error")
    tokens = sum(l.total_tokens or 0 for l in logs)
    settings_url = f"{dashboard_url}?settings=email"

    def stat(n, label):
        return (f'<td style="padding: 0 18px 0 0; vertical-align: top;"><div style="font-size: 22px; font-weight: 700;'
                f' color: #111827;">{n:,}</div><div style="font-size: 12px; color: #6b7280;">{label}</div></td>')

    by = ""
    if member is not None and collected:
        names = {}
        for pp in collected:
            if pp.moved_by is not None:
                names[pp.moved_by.name] = names.get(pp.moved_by.name, 0) + 1
        by = " (" + ", ".join(f"{n} by {esc(k)}" for k, n in names.items()) + ")" if names else ""
    stats = ('<table cellpadding="0" cellspacing="0" style="margin: 14px 0 18px 0;"><tr>'
             + (stat(checked, "checked") if checked else "")
             + stat(len(added), "added to New Papers")
             + stat(len(new), "still new for you" if member is not None else "still in New Papers")
             + stat(len(collected), f"collected{by}")
             + '</tr></table>')

    # Papers from crawls someone started by hand count too; say which, so a big number makes sense
    manual = [l for l in logs if l.triggered_by != "cron" and l.papers_added]
    manual_html = ""
    if manual:
        def crawl_text(l):
            span = f" for {l.date_from:%b %d} – {l.date_to:%b %d, %Y}" if l.date_from and l.date_to else ""
            return f"{l.started_at:%a %b %d}{span}: {l.papers_added} paper{'s' if l.papers_added != 1 else ''}"
        manual_html = (f'<p style="margin: 0 0 16px 0; font-size: 13px; color: #6b7280;">Included: '
                       f'{"a manual crawl" if len(manual) == 1 else f"{len(manual)} manual crawls"} '
                       f'({"; ".join(esc(crawl_text(l)) for l in manual)}). The rest came from the nightly crawls.</p>')

    warn = (f'<div style="margin: 0 0 16px 0; padding: 10px 14px; background-color: #fffbeb; border: 1px solid #fde68a;'
            f' border-radius: 8px; font-size: 13px; color: #92400e;">The crawl failed on {failed} '
            f'night{"s" if failed != 1 else ""} this week. Each night searches the last days again, so papers are '
            f'only missing if it keeps failing.</div>' if failed else "")

    def section(title):
        return (f'<p style="margin: 22px 0 8px 0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;'
                f' color: #7c3aed; font-weight: 700;">{title}</p>')

    def paper_html(pp, box=False):
        p = pp.paper
        why = (f'<div style="font-size: 13px; color: #4b5563; margin-top: 3px;">{esc(pp.relevance_reason)}</div>'
               if pp.relevance_reason else "")
        insts = ", ".join(p.institutions_list[:2])
        meta = " · ".join(x for x in (pp.added_at.strftime("%a"), insts) if x)
        style = ('background-color: #f5f3ff; border: 1px solid #ddd6fe; border-radius: 10px; padding: 12px 14px;'
                 if box else 'border-top: 1px solid #f3f4f6; padding: 9px 0;')
        url = esc(_email_card_url(dashboard_url, p))
        text = (f'<a href="{url}" style="color: #111827; font-size: 14px; font-weight: 600; text-decoration: none;'
                f' line-height: 1.35;">{esc(p.title or "Untitled")}</a>{why}'
                f'<div style="font-size: 12px; color: #9ca3af; margin-top: 3px;">{esc(meta)}</div>')
        fig = figs.get(pp.id) if box else None
        if fig:
            text += (f'<a href="{url}"><img src="{fig}" alt="Figure 1" style="display: block; width: 100%;'
                     f' height: auto; max-height: 360px; object-fit: contain; margin-top: 10px; border-radius: 6px;'
                     f' border: 1px solid #e5e7eb; background: #ffffff;"></a>')
        return f'<div style="{style}">{text}</div>'

    pick = ""
    if picks:
        pick = (section("✨ Picks of the week" if len(picks) > 1 else "✨ Pick of the week")
                + "".join(f'<div style="margin-bottom: 8px;">{paper_html(pp, box=True)}</div>' for pp in picks))

    rest = [pp for pp in new if pp not in picks]
    listed = rest[:LIST_MAX]
    more = len(rest) - len(listed)
    still = ""
    if listed:
        still = (section(f"Still in your New Papers ({len(new)})" if member is not None
                         else f"Still in New Papers ({len(new)})")
                 + "".join(paper_html(pp) for pp in listed)
                 + (f'<p style="margin: 8px 0 0 0; font-size: 13px; color: #6b7280;">… and {more} more on the '
                    f'<a href="{dashboard_url}" style="color: #7c3aed;">project page</a>.</p>' if more > 0 else ""))
    elif not new:
        still = (f'<p style="margin: 16px 0 0 0; font-size: 14px; color: #374151;">You have gone through all of '
                 f'them already.</p>')

    others = ""
    if member is not None:
        lines = []
        for m in members.members(project):
            if m.id == member.id:
                continue
            moves = [pp for pp in project.papers if pp.moved_by_id == m.id and pp.moved_at and pp.moved_at >= since]
            col = sum(1 for pp in moves if members.shared_section(pp) == "col")
            tr = sum(1 for pp in moves if members.shared_section(pp) == "trash")
            if col or tr:
                parts = [f"collected {col}" if col else "", f"trashed {tr}" if tr else ""]
                lines.append(f"{esc(m.name)} {' and '.join(x for x in parts if x)}")
        if lines:
            others = (section("What others did")
                      + f'<p style="margin: 0; font-size: 13px; color: #374151;">{"; ".join(lines)}. Their moves are '
                        f'in your New Papers, marked with their name.</p>')

    usage = _email_usage_text(tokens).replace("for this crawl", "for this week's crawls") if tokens else ""
    greeting = f"Hi {esc(member.name)}, here" if member is not None else "Here"
    return (
        f'<p style="margin: 0 0 4px 0; font-size: 15px; color: #374151;"><strong>{esc(project.name)}</strong>, '
        f'your week</p>'
        f'<p style="margin: 0; font-size: 13px; color: #6b7280;">{greeting} is what the nightly crawl added from '
        f'{since:%a %b %d} to {now:%a %b %d}.</p>'
        + stats + manual_html + warn + pick + still + others
        + f'<div style="margin-top: 22px; text-align: center;"><a href="{dashboard_url}" style="color: #7c3aed;'
          f' font-size: 14px; font-weight: 600; text-decoration: none;">View and tag papers &#8594;</a></div>'
        + (f'<p style="margin: 20px 0 0 0; font-size: 12px; color: #9ca3af;">{esc(usage)}</p>' if usage else "")
        + f'<p style="margin: 10px 0 0 0; font-size: 12px; color: #9ca3af;">You get this once a week. Want an email '
          f'every night instead, or none? <a href="{settings_url}" style="color: #7c3aed;">Change it in the '
          f"project's settings</a>.</p>"
    )


def nightly_footer(dashboard_url: str) -> str:
    """The line at the bottom of the nightly crawl email."""
    return (f'<p style="margin: 10px 0 0 0; font-size: 12px; color: #9ca3af;">Too many emails? You can get one '
            f'summary a week instead: <a href="{dashboard_url}?settings=email" style="color: #7c3aed;">change it in '
            f"the project's settings</a>.</p>")
